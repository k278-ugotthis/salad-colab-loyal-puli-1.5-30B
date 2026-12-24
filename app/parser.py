"""Muse channel framing, chat_template preparation, and schema-aware <atem:function_calls> parser."""
from __future__ import annotations

import copy
import html
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

# Special framing tokens from tokenizer.json / chat_template.jinja
TOK_START_ASSISTANT = "<|start|>assistant"
TOK_START = "<|start|>"
TOK_MESSAGE = "<|message|>"
TOK_EOM = "<|eom|>"
TOK_EOT = "<|eot|>"
TOK_EOS = "<|end_of_text|>"

END_MARKERS = (TOK_EOM, TOK_EOT, TOK_EOS)
HEADER_RE = re.compile(r"^\s*(?:<\|start\|>assistant)?\s*to=([^\s<]+)\s*$")
ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>',
    re.DOTALL,
)
ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>',
    re.DOTALL,
)
SAFE_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
SAFE_FLOAT_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)(?:[eE][+-]?\d+)?$|^-?(?:0|[1-9]\d*)[eE][+-]?\d+$")

NON_TOOL_RECIPIENTS = {"self", "commentary", "user", "developer", ""}


@dataclass
class ParseEvent:
    """Incremental event emitted by ChannelStreamParser.

    kind:
      - "reasoning": chunk belonging to to=self
      - "content": chunk belonging to to=commentary or to=user
      - "tool_calls": completed list of OpenAI-format tool_call dicts
    """

    kind: str
    text: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    recipient: str = ""


def _longest_marker_prefix_len(buf: str, markers: tuple[str, ...]) -> int:
    """Return length of the longest suffix of `buf` that is a strict prefix of any marker."""
    max_len = 0
    for m in markers:
        limit = min(len(buf), len(m) - 1)
        for k in range(limit, 0, -1):
            if buf.endswith(m[:k]) and k > max_len:
                max_len = k
                break
    return max_len


def _find_first_marker(buf: str, markers: tuple[str, ...]) -> tuple[int, str | None]:
    best_idx = -1
    best_marker: str | None = None
    for m in markers:
        idx = buf.find(m)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_marker = m
    return best_idx, best_marker


def prepare_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI messages to satisfy Loyal Puli 1.5's chat_template.jinja constraints.

    Specifically:
    - chat_template.jinja line 56 raises if assistant tool_call.function.arguments is a JSON string.
    - Loyal Puli 1.5 is text-only: reject image/video content blocks explicitly.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        item = copy.deepcopy(msg)
        content = item.get("content")
        if isinstance(content, list):
            for part in content:
                ptype = (part.get("type") or "") if isinstance(part, dict) else ""
                if ptype in {"image", "input_image", "image_url", "video", "input_video", "video_url"}:
                    raise ValueError(
                        f"Loyal-Puli-1.5-30B is text-only; unsupported content part type: {ptype!r}"
                    )

        tool_calls = item.get("tool_calls")
        if tool_calls:
            normalized_tcs: list[dict[str, Any]] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    stripped = args.strip()
                    if not stripped:
                        parsed = {}
                    else:
                        try:
                            parsed = json.loads(stripped)
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                f"tool_call {fn.get('name', '?')!r} arguments must be valid JSON object: {exc}"
                            ) from exc
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"tool_call {fn.get('name', '?')!r} arguments JSON must deserialize to an object (dict)"
                        )
                    fn["arguments"] = parsed
                elif args is None:
                    fn["arguments"] = {}
                elif not isinstance(args, dict):
                    raise ValueError(
                        f"tool_call {fn.get('name', '?')!r} arguments must be a dict or JSON object string"
                    )
                tc["function"] = fn
                normalized_tcs.append(tc)
            item["tool_calls"] = normalized_tcs
        out.append(item)
    return out


def build_tool_schema_map(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map tool name (including namespace.fn) -> JSONSchema properties dict."""
    schemas: dict[str, dict[str, Any]] = {}
    if not tools:
        return schemas
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns = tool.get("name", "")
            for member in tool.get("tools") or []:
                fn = member.get("function", member) if isinstance(member, dict) else {}
                name = fn.get("name")
                params = fn.get("parameters") or {}
                props = params.get("properties") if isinstance(params, dict) else None
                if name and isinstance(props, dict):
                    schemas[f"{ns}.{name}"] = props
                    # Also allow bare name lookup only if not shadowed
                    schemas.setdefault(name, props)
        else:
            fn = tool.get("function", tool)
            name = fn.get("name")
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else None
            if name and isinstance(props, dict):
                schemas[name] = props
    return schemas


def _allowed_types(prop_schema: dict[str, Any] | None) -> set[str]:
    if not prop_schema or not isinstance(prop_schema, dict):
        return set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list):
        return {x for x in t if isinstance(x, str)}
    found: set[str] = set()
    for key in ("anyOf", "oneOf"):
        opts = prop_schema.get(key)
        if isinstance(opts, list):
            for opt in opts:
                found.update(_allowed_types(opt))
    return found


def coerce_parameter_value(raw: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce an ATEM parameter text value using JSONSchema when available.

    Preserves raw strings whenever the schema permits 'string' (fixes the class
    of bug tracked in vllm-project/vllm#76568 where numeric/bool strings get cast).
    """
    types = _allowed_types(prop_schema)
    stripped = raw.strip()

    if types:
        # Handle explicit null token when nullable
        if "null" in types and stripped == "null" and "string" not in types:
            return None
        # If schema permits string, keep raw text verbatim (no stripping per template spec)
        if "string" in types:
            return raw
        if "boolean" in types and stripped.lower() in {"true", "false"}:
            return stripped.lower() == "true"
        if "integer" in types:
            try:
                return int(stripped)
            except ValueError:
                pass
        if "number" in types:
            try:
                val = float(stripped)
                return int(stripped) if SAFE_INT_RE.fullmatch(stripped) else val
            except ValueError:
                pass
        if "array" in types or "object" in types:
            try:
                parsed = json.loads(stripped)
                if ("array" in types and isinstance(parsed, list)) or (
                    "object" in types and isinstance(parsed, dict)
                ):
                    return parsed
            except json.JSONDecodeError:
                pass
        if "null" in types and stripped == "null":
            return None
        return raw

    # No schema available: conservative fallback keeping leading-zero IDs as strings
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if stripped == "null":
        return None
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw
    if SAFE_INT_RE.fullmatch(stripped):
        return int(stripped)
    if SAFE_FLOAT_RE.fullmatch(stripped):
        return float(stripped)
    return raw


def parse_atem_invokes(
    body: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    index_offset: int = 0,
) -> list[dict[str, Any]]:
    """Parse <atem:invoke> blocks strictly inside a tool channel body."""
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(ATEM_INVOKE_RE.finditer(body)):
        name = html.unescape(m.group(1)).strip()
        inner = m.group(2)
        props = (tool_schemas or {}).get(name, {})
        args: dict[str, Any] = {}
        for pm in ATEM_PARAM_RE.finditer(inner):
            pname = html.unescape(pm.group(1))
            pval = pm.group(2)
            # Only trim the single leading/trailing newline if formatted across lines?
            # chat_template.jinja writes <atem:parameter name="k">VALUE</atem:parameter>
            # with no extra newlines, and explicitly warns spaces are not stripped.
            args[pname] = coerce_parameter_value(pval, props.get(pname))
        calls.append(
            {
                "index": index_offset + idx,
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    return calls


class ChannelStreamParser:
    """Stateful incremental parser for Muse channel-scoped assistant outputs.

    Segments raw decoded tokens (with skip_special_tokens=False) into:
    - to=self        -> reasoning_content (never inspected for tool calls)
    - to=commentary  -> content (intermediate updates)
    - to=user        -> content (final answer)
    - to=developer   -> dropped
    - to=<tool_name> -> buffered until channel end, then parsed for <atem:invoke>
    """

    def __init__(
        self,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        max_header_len: int = 256,
    ) -> None:
        self.tool_schemas = tool_schemas or {}
        self.max_header_len = max_header_len
        self.state = "header"
        self.buf = ""
        self.recipient = ""
        self.tool_body = ""
        self.tool_call_count = 0
        self.saw_tool_calls = False
        self.stop_marker: str | None = None

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        self.buf += chunk
        return self._drain(final=False)

    def finish(self) -> list[ParseEvent]:
        return self._drain(final=True)

    def _emit_tool_body(self) -> list[ParseEvent]:
        calls = parse_atem_invokes(
            self.tool_body,
            tool_schemas=self.tool_schemas,
            index_offset=self.tool_call_count,
        )
        raw_body = self.tool_body
        self.tool_body = ""
        if calls:
            self.tool_call_count += len(calls)
            self.saw_tool_calls = True
            return [ParseEvent(kind="tool_calls", tool_calls=calls, recipient=self.recipient)]
        # Fallback if a non-standard recipient emitted plain text without <atem:invoke>
        if raw_body.strip():
            return [ParseEvent(kind="content", text=raw_body, recipient=self.recipient)]
        return []

    def _classify_and_emit(self, text: str) -> list[ParseEvent]:
        if not text:
            return []
        if self.recipient == "self":
            return [ParseEvent(kind="reasoning", text=text, recipient=self.recipient)]
        if self.recipient == "developer":
            return []
        if self.recipient in {"commentary", "user"}:
            return [ParseEvent(kind="content", text=text, recipient=self.recipient)]
        # Tool channel: buffer until end marker / finish()
        self.tool_body += text
        return []

    def _drain(self, *, final: bool) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        while self.buf or (final and self.state == "body" and self.tool_body):
            if self.state == "header":
                # Stop immediately if an EOS/EOT appears before a header
                end_idx, end_marker = _find_first_marker(self.buf, (TOK_EOT, TOK_EOS))
                msg_idx = self.buf.find(TOK_MESSAGE)
                eom_idx = self.buf.find(TOK_EOM)

                if end_idx != -1 and (msg_idx == -1 or end_idx < msg_idx):
                    self.stop_marker = end_marker
                    self.buf = ""
                    break

                if eom_idx != -1 and (msg_idx == -1 or eom_idx < msg_idx):
                    # Empty/skipped header segment; drop up to <|eom|>
                    self.buf = self.buf[eom_idx + len(TOK_EOM) :]
                    continue

                if msg_idx != -1:
                    raw_header = self.buf[:msg_idx]
                    self.buf = self.buf[msg_idx + len(TOK_MESSAGE) :]
                    m = HEADER_RE.match(raw_header)
                    if m:
                        self.recipient = m.group(1)
                    else:
                        # Clean fallback for unexpected header shapes
                        if "to=" in raw_header:
                            self.recipient = raw_header.split("to=", 1)[1].strip().split()[0]
                        else:
                            self.recipient = "user"
                    self.state = "body"
                    self.tool_body = ""
                    continue

                # If malformed output has no <|message|> after max_header_len or on final flush
                if len(self.buf) >= self.max_header_len or final:
                    # Guard against splitting a marker at buffer tail when not final
                    if not final:
                        hold = _longest_marker_prefix_len(self.buf, (TOK_MESSAGE, TOK_EOT, TOK_EOS, TOK_EOM))
                        if hold and len(self.buf) - hold <= 0:
                            break
                        self.recipient = "user"
                        self.state = "body"
                        continue
                    self.recipient = "user"
                    self.state = "body"
                    continue
                break

            # state == "body"
            end_idx, end_marker = _find_first_marker(self.buf, END_MARKERS)
            if end_idx != -1:
                piece = self.buf[:end_idx]
                events.extend(self._classify_and_emit(piece))
                if self.recipient not in NON_TOOL_RECIPIENTS:
                    events.extend(self._emit_tool_body())
                self.buf = self.buf[end_idx + len(end_marker) :]
                if end_marker in (TOK_EOT, TOK_EOS):
                    self.stop_marker = end_marker
                    self.buf = ""
                    self.state = "header"
                    self.recipient = ""
                    break
                # <|eom|> moves to the next message header within the same assistant turn
                self.state = "header"
                self.recipient = ""
                continue

            if final:
                events.extend(self._classify_and_emit(self.buf))
                self.buf = ""
                if self.recipient not in NON_TOOL_RECIPIENTS and self.tool_body:
                    events.extend(self._emit_tool_body())
                break

            hold = _longest_marker_prefix_len(self.buf, END_MARKERS)
            emit_len = len(self.buf) - hold
            if emit_len > 0:
                events.extend(self._classify_and_emit(self.buf[:emit_len]))
                self.buf = self.buf[emit_len:]
            break

        return events


def parse_complete_output(
    raw_text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Parse a full assistant raw output into (reasoning_content, content, tool_calls)."""
    parser = ChannelStreamParser(tool_schemas=tool_schemas)
    events = parser.feed(raw_text) + parser.finish()
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for ev in events:
        if ev.kind == "reasoning":
            reasoning_parts.append(ev.text)
        elif ev.kind == "content":
            content_parts.append(ev.text)
        elif ev.kind == "tool_calls" and ev.tool_calls:
            tool_calls.extend(ev.tool_calls)
    return "".join(reasoning_parts), "".join(content_parts), tool_calls
