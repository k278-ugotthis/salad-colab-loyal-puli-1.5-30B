"""Isolated Backend A subprocess: Packed CUDA OpenAI-compatible inference worker."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import (
    ATTRIBUTION_SHORT,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    VALID_REASONING_EFFORTS,
    VALIDATED_MAX_MODEL_LEN,
)
from app.parser import (
    ChannelStreamParser,
    build_tool_schema_map,
    prepare_messages_for_template,
)
from app.workers.packed_compat import (
    UTF8SafeIncrementalDecoder,
    load_packed_runtime,
    normalize_sampling_params,
)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
log = logging.getLogger("packed_worker")

MODEL_DIR = Path(os.environ["MODEL_DIR"])
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "puli1.5")
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", str(VALIDATED_MAX_MODEL_LEN)))
PREFILL_CHUNK = int(os.environ.get("PREFILL_CHUNK", "1024"))
DTYPE_MODE = os.environ.get("DTYPE_MODE", "auto")
ATTN_MODE = os.environ.get("ATTN_MODE", "auto")
DEFAULT_REASONING_EFFORT = os.environ.get("DEFAULT_REASONING_EFFORT", "low")
RECOVER_MODE = os.environ.get("RECOVER_MODE", "auto")
ENABLE_LOGIT_SOFTCAP = os.environ.get("ENABLE_LOGIT_SOFTCAP", "1") == "1"
WORKER_PORT = int(os.environ.get("WORKER_PORT", "8001"))

_state: dict[str, Any] = {
    "runtime": None,
    "busy": False,
    "queue_depth": 0,
    "requests_total": 0,
    "gen_lock": None,
}


def _vram_stats(rt: dict[str, Any] | None) -> dict[str, float]:
    if not rt:
        return {"vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0, "vram_peak_mb": 0.0}
    torch = rt["torch"]
    return {
        "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 1),
        "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 1),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024**2), 1),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _state["gen_lock"] = asyncio.Lock()
    log.info(
        "Loading packed model from %s (dtype=%s attn=%s max_ctx=%d prefill=%d softcap=%s)",
        MODEL_DIR,
        DTYPE_MODE,
        ATTN_MODE,
        MAX_MODEL_LEN,
        PREFILL_CHUNK,
        ENABLE_LOGIT_SOFTCAP,
    )
    rt = await asyncio.to_thread(
        load_packed_runtime,
        MODEL_DIR,
        dtype_mode=DTYPE_MODE,
        attn_mode=ATTN_MODE,
    )
    _state["runtime"] = rt
    log.info(
        "Loaded on %s (sm_%s, dtype=%s, attn=%s) in %.2fs | %s",
        rt["device_name"],
        rt["cc"],
        rt["dtype"],
        rt["attn_mode"],
        rt["load_seconds"],
        _vram_stats(rt),
    )
    yield
    _state["runtime"] = None


app = FastAPI(title="Loyal-Puli-1.5 Packed CUDA Worker", lifespan=lifespan)


@app.get("/internal/ready")
async def internal_ready() -> JSONResponse:
    rt = _state["runtime"]
    if rt is None:
        return JSONResponse({"ready": False}, status_code=503)
    return JSONResponse(
        {
            "ready": True,
            "backend": "packed_cuda",
            "device_name": rt["device_name"],
            "compute_cap": rt["cc"],
            "dtype": rt["dtype"],
            "attn_mode": rt["attn_mode"],
            "max_model_len": MAX_MODEL_LEN,
            "prefill_chunk": PREFILL_CHUNK,
            "load_seconds": rt["load_seconds"],
            "enable_logit_softcap": ENABLE_LOGIT_SOFTCAP,
            **_vram_stats(rt),
        }
    )


@app.get("/internal/health")
async def internal_health() -> JSONResponse:
    rt = _state["runtime"]
    return JSONResponse(
        {
            "ready": rt is not None,
            "busy": _state["busy"],
            "queue_depth": _state["queue_depth"],
            "requests_total": _state["requests_total"],
            **_vram_stats(rt),
        }
    )


def _extract_reasoning_effort(body: dict[str, Any]) -> str:
    kwargs = body.get("chat_template_kwargs") or {}
    effort = kwargs.get("reasoning_effort") or body.get("reasoning_effort") or DEFAULT_REASONING_EFFORT
    effort = str(effort).strip().lower()
    if effort not in VALID_REASONING_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort={effort!r}; expected {VALID_REASONING_EFFORTS}")
    return effort


def _should_use_recover(stream: bool, temperature: float, body: dict[str, Any]) -> bool:
    override = body.get("recover_repetition")
    if isinstance(override, bool):
        return override and temperature == 0.0
    if RECOVER_MODE == "off":
        return False
    if RECOVER_MODE == "strict":
        return temperature == 0.0
    # auto: disable full-response buffering for SSE streaming or sampled decoding
    return (not stream) and temperature == 0.0


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


@app.post("/internal/chat/completions")
async def internal_chat_completions(body: dict[str, Any]) -> Any:
    rt = _state["runtime"]
    if rt is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    messages_raw = body.get("messages")
    if not isinstance(messages_raw, list) or not messages_raw:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    try:
        messages = prepare_messages_for_template(messages_raw)
        effort = _extract_reasoning_effort(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tools = body.get("tools")
    tool_choice = body.get("tool_choice")
    if tool_choice == "none":
        active_tools = None
    else:
        active_tools = tools if isinstance(tools, list) and tools else None
    tool_schemas = build_tool_schema_map(active_tools)

    stream_req = bool(body.get("stream", False))
    temp, top_p, top_k = normalize_sampling_params(
        body.get("temperature"),
        body.get("top_p"),
        body.get("top_k"),
        default_temp=0.0,
        default_top_p=DEFAULT_TOP_P,
        default_top_k=DEFAULT_TOP_K,
    )
    seed = body.get("seed")
    recover = _should_use_recover(stream_req, temp, body)

    hf_tok = rt["hf_tokenizer"]
    raw_tok = rt["raw_tokenizer"]
    torch = rt["torch"]

    tpl_kwargs: dict[str, Any] = {
        "tokenize": True,
        "return_dict": False,
        "reasoning_effort": effort,
        "add_generation_prompt": True,
    }
    if active_tools:
        tpl_kwargs["tools"] = active_tools
    resp_fmt = body.get("response_format")
    if isinstance(resp_fmt, dict):
        tpl_kwargs["response_format"] = resp_fmt

    try:
        prompt_ids_list = hf_tok.apply_chat_template(messages, **tpl_kwargs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"chat_template error: {exc}") from exc

    prompt_len = len(prompt_ids_list)
    free_ctx = MAX_MODEL_LEN - prompt_len
    if free_ctx <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt ({prompt_len} tokens) fills MAX_MODEL_LEN ({MAX_MODEL_LEN}).",
        )
    req_max = body.get("max_completion_tokens") or body.get("max_tokens")
    if req_max is None:
        max_new = min(4096, free_ctx) if effort == "low" else min(16384, free_ctx)
    else:
        max_new = min(max(1, int(req_max)), free_ctx)

    req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model_name = body.get("model") or SERVED_MODEL_NAME
    stop_seqs = body.get("stop")
    if isinstance(stop_seqs, str):
        stop_seqs = [stop_seqs]
    elif not isinstance(stop_seqs, list):
        stop_seqs = []

    gen_lock: asyncio.Lock = _state["gen_lock"]
    _state["queue_depth"] += 1
    _state["requests_total"] += 1

    if not stream_req:
        try:
            async with gen_lock:
                _state["busy"] = True
                try:
                    t0 = time.perf_counter()
                    meta: dict[str, Any] = {}
                    cancel = threading.Event()

                    def _run_sync() -> tuple[list[int], float | None]:
                        ids_t = torch.tensor([prompt_ids_list], device="cuda")
                        st = rt["stream_cls"](prompt_len + max_new)
                        out_ids: list[int] = []
                        ttft_ms: float | None = None
                        try:
                            for tid in st.iter_generate(
                                ids_t,
                                max_new,
                                prefill_chunk=PREFILL_CHUNK,
                                temperature=temp,
                                top_p=top_p,
                                top_k=top_k,
                                seed=seed,
                                recover=recover,
                                enable_softcap=ENABLE_LOGIT_SOFTCAP,
                                cancel_event=cancel,
                                result_meta=meta,
                            ):
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                out_ids.append(tid)
                        finally:
                            st.close()
                            del st
                        return out_ids, ttft_ms

                    out_ids, ttft_ms = await asyncio.to_thread(_run_sync)
                    elapsed_s = max(1e-6, time.perf_counter() - t0)
                finally:
                    _state["busy"] = False
        except Exception as exc:
            log.exception("Non-stream generation error req=%s", req_id)
            return JSONResponse(
                {"error": {"message": str(exc), "type": "server_error"}},
                status_code=500,
            )
        finally:
            _state["queue_depth"] = max(0, _state["queue_depth"] - 1)

        raw_text = raw_tok.decode(out_ids, skip_special_tokens=False)
        parser = ChannelStreamParser(tool_schemas=tool_schemas)
        events = parser.feed(raw_text) + parser.finish()
        r_parts: list[str] = []
        c_parts: list[str] = []
        tcs: list[dict[str, Any]] = []
        for ev in events:
            if ev.kind == "reasoning":
                r_parts.append(ev.text)
            elif ev.kind == "content":
                c_parts.append(ev.text)
            elif ev.kind == "tool_calls" and ev.tool_calls:
                for tc in ev.tool_calls:
                    tcs.append({k: v for k, v in tc.items() if k != "index"})

        content_text = "".join(c_parts)
        for sseq in stop_seqs:
            if sseq and sseq in content_text:
                content_text = content_text.split(sseq, 1)[0]
                meta["finish_reason"] = "stop"

        reasoning_text = "".join(r_parts) or None
        finish_reason = "tool_calls" if tcs else meta.get("finish_reason", "stop")
        msg: dict[str, Any] = {"role": "assistant", "content": content_text or (None if tcs else "")}
        if reasoning_text:
            msg["reasoning_content"] = reasoning_text
        if tcs:
            msg["tool_calls"] = tcs

        decode_s = max(1e-6, elapsed_s - (meta.get("prefill_ms", 0.0) / 1000.0))
        return JSONResponse(
            {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "system_fingerprint": ATTRIBUTION_SHORT,
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": len(out_ids),
                    "total_tokens": prompt_len + len(out_ids),
                },
                "timings": {
                    "prefill_ms": round(meta.get("prefill_ms", 0.0), 1),
                    "ttft_ms": round(ttft_ms or 0.0, 1),
                    "decode_tok_s": round(len(out_ids) / decode_s, 2),
                    "total_ms": round(elapsed_s * 1000.0, 1),
                },
            }
        )

    # Streaming SSE mode
    async def _stream() -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel = threading.Event()
        meta: dict[str, Any] = {}
        t0 = time.perf_counter()

        def _producer() -> None:
            try:
                ids_t = torch.tensor([prompt_ids_list], device="cuda")
                st = rt["stream_cls"](prompt_len + max_new)
                try:
                    for tid in st.iter_generate(
                        ids_t,
                        max_new,
                        prefill_chunk=PREFILL_CHUNK,
                        temperature=temp,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        recover=recover,
                        enable_softcap=ENABLE_LOGIT_SOFTCAP,
                        cancel_event=cancel,
                        result_meta=meta,
                    ):
                        loop.call_soon_threadsafe(q.put_nowait, ("tok", tid))
                finally:
                    st.close()
                    del st
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", str(exc)))

        parser = ChannelStreamParser(tool_schemas=tool_schemas)
        decoder = UTF8SafeIncrementalDecoder(raw_tok)
        completion_tokens = 0
        first_role_sent = False
        saw_tool_calls = False
        had_error = False

        try:
            async with gen_lock:
                _state["busy"] = True
                worker_task = loop.run_in_executor(None, _producer)
                try:
                    yield _sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "system_fingerprint": ATTRIBUTION_SHORT,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )
                    first_role_sent = True

                    while True:
                        kind, payload = await q.get()
                        if kind == "err":
                            had_error = True
                            yield _sse({"error": {"message": payload, "type": "server_error"}})
                            break
                        if kind == "done":
                            break
                        completion_tokens += 1
                        text_delta = decoder.push(int(payload))
                        if not text_delta:
                            continue
                        for ev in parser.feed(text_delta):
                            if ev.kind == "reasoning":
                                delta_obj = {"reasoning_content": ev.text}
                            elif ev.kind == "content":
                                delta_obj = {"content": ev.text}
                            elif ev.kind == "tool_calls" and ev.tool_calls:
                                saw_tool_calls = True
                                delta_obj = {"tool_calls": ev.tool_calls}
                            else:
                                continue
                            yield _sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                                }
                            )

                    if not had_error:
                        tail = decoder.flush()
                        tail_events = (parser.feed(tail) if tail else []) + parser.finish()
                        for ev in tail_events:
                            if ev.kind == "reasoning":
                                delta_obj = {"reasoning_content": ev.text}
                            elif ev.kind == "content":
                                delta_obj = {"content": ev.text}
                            elif ev.kind == "tool_calls" and ev.tool_calls:
                                saw_tool_calls = True
                                delta_obj = {"tool_calls": ev.tool_calls}
                            else:
                                continue
                            yield _sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                                }
                            )

                        finish_reason = "tool_calls" if saw_tool_calls else meta.get("finish_reason", "stop")
                        final_chunk: dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        if (body.get("stream_options") or {}).get("include_usage"):
                            final_chunk["usage"] = {
                                "prompt_tokens": prompt_len,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_len + completion_tokens,
                            }
                        yield _sse(final_chunk)
                    yield b"data: [DONE]\n\n"
                finally:
                    cancel.set()
                    await worker_task
                    _state["busy"] = False
                    log.info(
                        "stream req=%s prompt=%d out=%d elapsed=%.2fs reason=%s",
                        req_id,
                        prompt_len,
                        completion_tokens,
                        time.perf_counter() - t0,
                        "tool_calls" if saw_tool_calls else meta.get("finish_reason", "stop"),
                    )
        finally:
            _state["queue_depth"] = max(0, _state["queue_depth"] - 1)
            if not first_role_sent:
                cancel.set()

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=WORKER_PORT, log_level=os.environ.get("LOG_LEVEL", "info").lower())
