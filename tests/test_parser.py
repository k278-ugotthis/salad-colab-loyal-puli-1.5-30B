"""Unit tests for Muse channel framing, streaming boundaries, and schema-aware ATEM tool parsing."""
from __future__ import annotations

import json

import pytest

from app.parser import (
    ChannelStreamParser,
    build_tool_schema_map,
    parse_atem_invokes,
    parse_complete_output,
    prepare_messages_for_template,
)


def test_reasoning_commentary_and_final_user_answer():
    raw = (
        " to=self<|message|>Thinking deeply about ice density.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking physics...<|eom|>"
        "<|start|>assistant to=user<|message|>Ice floats because it is less dense than liquid water.<|eot|>"
    )
    reasoning, content, tcs = parse_complete_output(raw)
    assert reasoning == "Thinking deeply about ice density."
    assert content == "Checking physics...Ice floats because it is less dense than liquid water."
    assert tcs == []


def test_char_by_char_streaming_matches_complete():
    raw = (
        " to=self<|message|>Plan: call tool.<|eom|>"
        "<|start|>assistant to=lookup<|message|>"
        '<atem:function_calls>\n<atem:invoke name="lookup">\n'
        '<atem:parameter name="postal_code">00123</atem:parameter>\n'
        '<atem:parameter name="count">3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "postal_code": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                },
            },
        }
    ]
    schemas = build_tool_schema_map(tools)
    p = ChannelStreamParser(tool_schemas=schemas)
    r_parts, c_parts, tcs = [], [], []
    for ch in raw:
        for ev in p.feed(ch):
            if ev.kind == "reasoning":
                r_parts.append(ev.text)
            elif ev.kind == "content":
                c_parts.append(ev.text)
            elif ev.kind == "tool_calls" and ev.tool_calls:
                tcs.extend(ev.tool_calls)
    for ev in p.finish():
        if ev.kind == "reasoning":
            r_parts.append(ev.text)
        elif ev.kind == "content":
            c_parts.append(ev.text)
        elif ev.kind == "tool_calls" and ev.tool_calls:
            tcs.extend(ev.tool_calls)

    assert "".join(r_parts) == "Plan: call tool."
    assert "".join(c_parts) == ""
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "lookup"
    args = json.loads(tcs[0]["function"]["arguments"])
    assert args == {"postal_code": "00123", "count": 3}
    assert isinstance(args["postal_code"], str)
    assert isinstance(args["count"], int)


def test_schema_preserves_string_params_like_vllm_76568():
    body = (
        '<atem:function_calls>\n<atem:invoke name="invoice">\n'
        '<atem:parameter name="zip">79110</atem:parameter>\n'
        '<atem:parameter name="vat_exempt">true</atem:parameter>\n'
        '<atem:parameter name="note">null</atem:parameter>\n'
        '<atem:parameter name="padded">  keep spaces  </atem:parameter>\n'
        '<atem:parameter name="floor">3</atem:parameter>\n'
        '<atem:parameter name="enabled">false</atem:parameter>\n'
        '<atem:parameter name="tags">["a", "b"]</atem:parameter>\n'
        '<atem:parameter name="opt">null</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    schemas = build_tool_schema_map(
        [
            {
                "type": "function",
                "function": {
                    "name": "invoice",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "vat_exempt": {"type": "string"},
                            "note": {"type": "string"},
                            "padded": {"type": "string"},
                            "floor": {"type": "integer"},
                            "enabled": {"type": "boolean"},
                            "tags": {"type": "array"},
                            "opt": {"type": ["integer", "null"]},
                        },
                    },
                },
            }
        ]
    )
    calls = parse_atem_invokes(body, schemas)
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["zip"] == "79110" and type(args["zip"]) is str
    assert args["vat_exempt"] == "true" and type(args["vat_exempt"]) is str
    assert args["note"] == "null" and type(args["note"]) is str
    assert args["padded"] == "  keep spaces  "
    assert args["floor"] == 3 and type(args["floor"]) is int
    assert args["enabled"] is False
    assert args["tags"] == ["a", "b"]
    assert args["opt"] is None


def test_atem_echo_inside_reasoning_or_user_is_not_parsed_as_tool_call():
    raw = (
        ' to=self<|message|>Example: <atem:invoke name="danger"><atem:parameter name="x">1</atem:parameter></atem:invoke><|eom|>'
        '<|start|>assistant to=user<|message|>Here is XML: <atem:invoke name="danger"></atem:invoke><|eot|>'
    )
    reasoning, content, tcs = parse_complete_output(raw)
    assert "<atem:invoke" in reasoning
    assert "<atem:invoke" in content
    assert tcs == []


def test_parallel_tool_calls_and_developer_channel_dropped():
    raw = (
        " to=developer<|message|>internal note<|eom|>"
        '<|start|>assistant to=weather.get<|message|><atem:function_calls><atem:invoke name="weather.get"><atem:parameter name="city">Hanoi</atem:parameter></atem:invoke></atem:function_calls><|eom|>'
        '<|start|>assistant to=clock.now<|message|><atem:function_calls><atem:invoke name="clock.now"><atem:parameter name="tz">ICT</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
    )
    reasoning, content, tcs = parse_complete_output(raw)
    assert reasoning == ""
    assert content == ""
    assert [tc["function"]["name"] for tc in tcs] == ["weather.get", "clock.now"]
    assert [tc["index"] for tc in tcs] == [0, 1]


def test_prepare_messages_deserializes_args_and_rejects_multimodal():
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
            ],
        }
    ]
    out = prepare_messages_for_template(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    # Original input is not mutated
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'

    with pytest.raises(ValueError, match="text-only"):
        prepare_messages_for_template([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])

    with pytest.raises(ValueError, match="valid JSON"):
        prepare_messages_for_template(
            [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}]
        )


def test_unterminated_header_falls_back_to_content():
    p = ChannelStreamParser()
    events = p.feed("Plain answer without channel markers.") + p.finish()
    assert "".join(e.text for e in events if e.kind == "content") == "Plain answer without channel markers."
