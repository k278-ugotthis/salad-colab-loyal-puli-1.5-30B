#!/usr/bin/env python3
"""Benchmark TTFT, decode tok/s, peak VRAM, and disk usage across contexts 4K..131K."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from typing import Any


def _http_json(url: str, *, headers: dict[str, str], payload: dict[str, Any] | None = None, timeout: int = 900) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_filler_prompt(target_tokens: int) -> str:
    # ~1.35 tokens per repeated word block; deterministic & readable for NIAH-style smoke check
    block = "alpha beta gamma delta epsilon zeta eta theta iota kappa. "
    approx_chars = max(64, int(target_tokens * 4.0))
    repeats = max(1, approx_chars // len(block))
    return (block * repeats)[:approx_chars] + "\n\nSummarize the pattern in one short sentence."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "puli1.5"))
    ap.add_argument("--contexts", default="4096,16384,32768,65536,131072")
    ap.add_argument("--temps", default="0,1.0")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    ctxs = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]

    print("| Context (target) | Temp | Prompt tok | Out tok | TTFT (ms) | Decode (tok/s) | Total (s) | VRAM (MB) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ctx in ctxs:
        prompt = _make_filler_prompt(max(64, ctx - args.max_tokens - 256))
        for temp in temps:
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {"reasoning_effort": args.effort},
                "temperature": temp,
                "top_p": 0.95,
                "top_k": 64,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            t0 = time.perf_counter()
            res = _http_json(f"{args.base_url.rstrip('/')}/v1/chat/completions", headers=headers, payload=payload)
            wall_s = time.perf_counter() - t0
            health = _http_json(f"{args.base_url.rstrip('/')}/health", headers=headers)
            usage = res.get("usage", {})
            timings = res.get("timings", {})
            vram_used = (health.get("gpu") or {}).get("vram_used_mb", 0)
            print(
                f"| {ctx:>6d} | {temp:.1f} | {usage.get('prompt_tokens', 0)} | {usage.get('completion_tokens', 0)} "
                f"| {timings.get('ttft_ms', 0):.1f} | {timings.get('decode_tok_s', 0):.2f} | {wall_s:.2f} | {vram_used} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
