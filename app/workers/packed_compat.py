"""Compatibility patches for Loyal-Puli-1.5-30B packed CUDA runner.

Fixes verified directly against HF source code (revision a3a0fa4d2e87904e685058327d790f532a07efcf):
1. sm_70/sm_75 (V100/T4) lack native BF16 tensor cores -> auto-select FP16 + FP32 norms.
2. fa.py calls aten._flash_attention_forward directly (sm_80+ only) -> add chunked SDPA fallback.
3. streaming.py skips output_multiplier (0.196116) & final_logit_softcapping (20.0) -> restore
   upstream modeling_muse_glimmer.py scaling so temperature/top_p/top_k sampling is accurate.
4. streaming.py reloads 28 MB tokenizer.json per call when recover=True -> hoist cached Tokenizer.
5. Support temperature/top_p/top_k sampling, cancellation event, and immediate SSE streaming.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.config import (
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    STOP_TOKEN_IDS,
)

log = logging.getLogger(__name__)


def select_compute_dtype_name(cc: tuple[int, int], dtype_mode: str = "auto") -> str:
    mode = (dtype_mode or "auto").lower()
    if mode in {"bf16", "bfloat16"}:
        return "bf16"
    if mode in {"fp16", "float16"}:
        return "fp16"
    return "bf16" if cc >= (8, 0) else "fp16"


def choose_sdpa_q_chunk(n_kv: int, default_chunk: int = 256) -> int:
    """Bound attention score matrix memory during math/SDPA fallback at long context."""
    if n_kv > 65_536:
        return min(default_chunk, 64)
    if n_kv > 32_768:
        return min(default_chunk, 128)
    return min(default_chunk, 256)


def compute_kv_slice_bounds(m: int, n: int, q_start: int, q_end: int, win: int) -> tuple[int, int]:
    """Return [k_start, k_end) slice needed for query slice [q_start, q_end) under bottom-right causal+window."""
    offset = n - m
    k_end = offset + q_end
    if win < 0:
        return 0, k_end
    k_start = max(0, (offset + q_start) - win)
    return k_start, k_end


def apply_logit_scaling_ref(
    logits: list[float],
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    softcap: float | None = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
) -> list[float]:
    """Pure-Python reference for unit tests matching modeling_muse_glimmer.py lines 94-97."""
    import math

    out: list[float] = []
    for v in logits:
        x = v * output_multiplier
        if softcap and softcap > 0:
            x = math.tanh(x / softcap) * softcap
        out.append(x)
    return out


def normalize_sampling_params(
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    *,
    default_temp: float = 0.0,
    default_top_p: float = 0.95,
    default_top_k: int = 64,
) -> tuple[float, float, int]:
    temp = default_temp if temperature is None else max(0.0, float(temperature))
    tp = default_top_p if top_p is None else min(1.0, max(1e-5, float(top_p)))
    tk = default_top_k if top_k is None else max(0, int(top_k))
    return temp, tp, tk


def _resolve_utf8_safe_prefix_len(text: str) -> int:
    """Avoid emitting trailing replacement chars from split multi-byte UTF-8 BPE tokens."""
    idx = len(text)
    while idx > 0 and text[idx - 1] == "\ufffd":
        idx -= 1
    return idx


class UTF8SafeIncrementalDecoder:
    """Wraps a tokenizers.Tokenizer to emit valid UTF-8 deltas (critical for Vietnamese!)."""

    def __init__(self, tok: Any) -> None:
        self._tok = tok
        self._ids: list[int] = []
        self._emitted_len: int = 0

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        full = self._tok.decode(self._ids, skip_special_tokens=False)
        safe_end = _resolve_utf8_safe_prefix_len(full)
        if safe_end <= self._emitted_len:
            return ""
        delta = full[self._emitted_len : safe_end]
        self._emitted_len = safe_end
        return delta

    def flush(self) -> str:
        full = self._tok.decode(self._ids, skip_special_tokens=False)
        if len(full) <= self._emitted_len:
            return ""
        delta = full[self._emitted_len :]
        self._emitted_len = len(full)
        return delta


def load_packed_runtime(
    model_dir: Path,
    *,
    dtype_mode: str = "auto",
    attn_mode: str = "auto",
) -> dict[str, Any]:
    """Load Loyal-Puli-1.5-30B packed weights onto CUDA with sm_70/75/80/89/120 compatibility."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerTextModel,
        MuseGlimmerTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Loyal-Puli-1.5-30B packed runner.")

    model_dir_str = str(model_dir.resolve())
    if model_dir_str not in sys.path:
        sys.path.insert(0, model_dir_str)

    # Import upstream repo modules cleanly (codec, packed_ops, streaming)
    import codec  # type: ignore[import-not-found]
    import packed_ops  # type: ignore[import-not-found]
    import streaming as upstream_streaming  # type: ignore[import-not-found]

    cc = torch.cuda.get_device_capability(0)
    dtype_name = select_compute_dtype_name(cc, dtype_mode)
    compute_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16

    use_flash_requested = attn_mode in {"auto", "auto_flash", "flash"} and cc >= (8, 0)
    flash_state = {"enabled": use_flash_requested, "warned": False}

    def sdpa_chunked_attention(q: Any, k: Any, v: Any, win: int, scale: float) -> Any:
        """Offset-causal + sliding-window attention using F.scaled_dot_product_attention.

        q: (1, m, 32, 128), k/v: (1, n, 2, 128) -> returns (1, m, 32, 128).
        """
        _, m, _, _ = q.shape
        n = k.shape[1]
        offset = n - m

        # Fast decode path (m == 1): zero mask allocation!
        if m == 1:
            if win >= 0 and n > win + 1:
                k = k[:, -(win + 1) :]
                v = v[:, -(win + 1) :]
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=False,
                enable_gqa=True,
                scale=scale,
            )
            return out.transpose(1, 2).contiguous()

        q_chunk = choose_sdpa_q_chunk(n, 256)
        outputs = []
        for s in range(0, m, q_chunk):
            e = min(m, s + q_chunk)
            k_start, k_end = compute_kv_slice_bounds(m, n, s, e, win)
            qc = q[:, s:e].transpose(1, 2)  # (1, 32, qlen, 128)
            kc = k[:, k_start:k_end].transpose(1, 2)  # (1, 2, klen, 128)
            vc = v[:, k_start:k_end].transpose(1, 2)
            q_pos = torch.arange(offset + s, offset + e, device=q.device)[:, None]
            k_pos = torch.arange(k_start, k_end, device=q.device)[None, :]
            t = q_pos - k_pos
            mask = (t >= 0) if win < 0 else ((t >= 0) & (t <= win))
            try:
                yc = F.scaled_dot_product_attention(
                    qc, kc, vc, attn_mask=mask, enable_gqa=True, scale=scale
                )
            except (RuntimeError, TypeError):
                # Fallback if backend lacks enable_gqa with explicit mask
                yc = F.scaled_dot_product_attention(
                    qc,
                    kc.repeat_interleave(qc.shape[1] // kc.shape[1], dim=1),
                    vc.repeat_interleave(vc.shape[1] // vc.shape[1], dim=1),
                    attn_mask=mask,
                    scale=scale,
                )
            outputs.append(yc.transpose(1, 2))
        return torch.cat(outputs, dim=1).contiguous()

    def attend(q: Any, k: Any, v: Any, win: int, scale: float) -> Any:
        if flash_state["enabled"] and q.dtype in (torch.bfloat16, torch.float16) and q.is_cuda:
            try:
                m_len, n_len = q.shape[1], k.shape[1]
                out, *_ = torch.ops.aten._flash_attention_forward(
                    q,
                    k,
                    v,
                    None,
                    None,
                    m_len,
                    n_len,
                    0.0,
                    True,
                    False,
                    window_size_left=win,
                    window_size_right=0,
                )
                return out
            except (RuntimeError, NotImplementedError, AttributeError) as exc:
                if not flash_state["warned"]:
                    log.warning(
                        "aten._flash_attention_forward unavailable on sm_%d%d (%s); switching permanently to chunked SDPA.",
                        cc[0],
                        cc[1],
                        exc,
                    )
                    flash_state["warned"] = True
                flash_state["enabled"] = False
        return sdpa_chunked_attention(q, k, v, win, scale)

    class PatchedMatrix(nn.Module):
        def __init__(self, d: dict[str, Any], k: str) -> None:
            super().__init__()
            self.q = d[k + ".q"]
            self.s = d[k + ".s"]
            self.d = d[k + ".d"]
            self.g = d.get(k + ".g")
            self.r = d.get(k + ".r")

        def forward(self, x: Any) -> Any:
            z = codec.rot(x.float() * self.d.float())
            return packed_ops.linear(z.to(x.dtype), self.q, self.s, self.g, self.r)

    class PatchedEmbedding(nn.Module):
        def __init__(self, d: dict[str, Any], c: Any, target_dtype: Any) -> None:
            super().__init__()
            self.d = d
            self.eps = c.rms_norm_eps
            self.target_dtype = target_dtype

        def forward(self, ids: Any) -> Any:
            k = "model.language_model.embed_tokens.weight"
            sub = {s: (v[ids.flatten()] if v.ndim > 1 else v) for s, v in self.d.items()}
            a = codec.unpack(sub, k).float()
            normed = a * torch.pow(a.square().mean(-1, True) + self.eps, -0.5)
            return normed.to(self.target_dtype).view(*ids.shape, -1)

    class FP32SafeRMSNorm(nn.Module):
        """Ensures RMSNorm accumulates in FP32 (critical on FP16 where post_norm_eps=1e-8 underflows)."""

        def __init__(self, weight: Any, eps: float, target_dtype: Any) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight.to(target_dtype), requires_grad=False)
            self.eps = eps

        def forward(self, x: Any) -> Any:
            xf = x.float()
            y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
            return (y * self.weight.float()).to(x.dtype)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg_raw["text_config"]
    c = MuseGlimmerTextConfig(**text_cfg)
    c._attn_implementation = "sdpa"
    output_multiplier = float(text_cfg.get("output_multiplier", DEFAULT_OUTPUT_MULTIPLIER))
    softcap = float(text_cfg.get("final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAPPING))

    t0 = time.time()
    with torch.device("meta"):
        m = MuseGlimmerTextModel(c)
    dev = "cuda"
    m.rotary_emb = MuseGlimmerTextRotaryEmbedding(c).to(device=dev, dtype=compute_dtype)
    m.embed_tokens = PatchedEmbedding(load_file(model_dir / "embedding.st", device=dev), c, compute_dtype)

    h_sd = load_file(model_dir / "head.st", device=dev)
    m.norm = FP32SafeRMSNorm(h_sd["model.language_model.norm.weight"], c.rms_norm_eps, compute_dtype)
    head = PatchedMatrix(h_sd, "lm_head.weight")

    scales = load_file(model_dir / "scales.st")
    for i, b in enumerate(m.layers):
        ld = load_file(model_dir / f"layer-{i:02}.st", device=dev)
        ld.update({k.split(".", 1)[1]: v.to(dev) for k, v in scales.items() if k.startswith(f"{i}.")})
        for k, mod in list(b.named_modules()):
            if isinstance(mod, nn.Linear):
                b.set_submodule(k, PatchedMatrix(ld, k + ".weight"))
            elif "layernorm" in k:
                eps = getattr(mod, "eps", c.rms_norm_eps)
                b.set_submodule(k, FP32SafeRMSNorm(ld[k + ".weight"], eps, compute_dtype))
    assert not any(p.is_meta for p in m.parameters()), "Meta parameters left after packed load"
    m.eval()

    hf_tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    raw_tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    load_seconds = time.time() - t0

    def scale_logits(raw_logits: Any, *, enable_softcap: bool) -> Any:
        x = raw_logits.float()
        if enable_softcap:
            x = x * output_multiplier
            if softcap > 0:
                x = torch.tanh(x / softcap) * softcap
        return x

    def sample_next_token(scores: Any, temp: float, top_p: float, top_k: int, rng: Any) -> int:
        if temp <= 0.0:
            return int(scores.argmax())
        s = scores / temp
        if top_k > 0 and top_k < s.numel():
            vals, idx = torch.topk(s, top_k)
            if top_p < 1.0:
                probs = vals.softmax(dim=-1)
                sorted_probs, sorted_order = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                keep = cum - sorted_probs < top_p
                keep[0] = True
                filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                choice = int(torch.multinomial(filtered / filtered.sum(), 1, generator=rng)[0])
                return int(idx[sorted_order[choice]])
            probs = vals.softmax(dim=-1)
            choice = int(torch.multinomial(probs, 1, generator=rng)[0])
            return int(idx[choice])

        if top_p < 1.0:
            sorted_s, sorted_idx = torch.sort(s, descending=True)
            sorted_probs = sorted_s.softmax(dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)
            keep = cum - sorted_probs < top_p
            keep[0] = True
            filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
            choice = int(torch.multinomial(filtered / filtered.sum(), 1, generator=rng)[0])
            return int(sorted_idx[choice])

        probs = s.softmax(dim=-1)
        return int(torch.multinomial(probs, 1, generator=rng)[0])

    class PatchedStream:
        """Single-batch cached stream reusing Loyal's sliding/global KV layout with compat fixes."""

        def __init__(self, limit: int) -> None:
            if not 1 <= limit <= c.max_position_embeddings:
                raise ValueError("Sequence exceeds max_position_embeddings")
            self.end = limit
            self.cache: list[Any] = [None] * len(m.layers)
            self.at = 0

        def close(self) -> None:
            self.cache = [None] * len(m.layers)

        def _step(self, ids: Any) -> Any:
            size = ids.size(1)
            x = m.embed_tokens(ids)
            pos = torch.arange(self.at, self.at + size, device=x.device)[None]
            cos, sin = m.rotary_emb(x, pos)
            for i, b in enumerate(m.layers):
                a = b.self_attn
                h = b.input_layernorm(x)
                q = a.q_proj(h).view(1, size, 32, 128).transpose(1, 2)
                k = a.k_proj(h).view(1, size, 2, 128).transpose(1, 2)
                v = a.v_proj(h).view(1, size, 2, 128)
                q = a.qk_norm(q) * a.qk_scale_factor
                k = a.qk_norm(k)
                if c.layer_rope_theta[i]:
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k = k.transpose(1, 2).contiguous()
                q = q.transpose(1, 2).contiguous()
                past = self.cache[i]
                if c.layer_types[i] == "sliding_attention":
                    win = c.sliding_window - 1
                    if past is not None:
                        k = torch.cat((past[0], k), 1)
                        v = torch.cat((past[1], v), 1)
                    self.cache[i] = (k[:, -win:].clone(), v[:, -win:].clone())
                else:
                    win = -1
                    if past is None:
                        past = [x.new_empty((1, self.end, 2, 128)) for _ in range(2)]
                        self.cache[i] = past
                    past[0][:, self.at : self.at + size].copy_(k)
                    past[1][:, self.at : self.at + size].copy_(v)
                    k, v = [buf[:, : self.at + size] for buf in past]

                if not self.at and size <= c.sliding_window:
                    y = F.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        is_causal=size > 1,
                        enable_gqa=True,
                        scale=a.scaling,
                    ).transpose(1, 2)
                else:
                    y = attend(q, k, v, win, a.scaling)
                y = y.reshape(1, size, -1)
                x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
                x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))
            self.at += size
            return m.norm(x[:, -1:])

        def advance(self, ids: Any) -> Any:
            block = c.sliding_window
            first = self.cache[0]
            if first is not None and len(first) == 3:
                tail, prior = first[2]
                self.at -= tail.shape[1]
                ids = torch.cat((tail, ids), 1)
                self.cache = list(prior)
            h = None
            for part in ids.split(block, dim=1):
                partial = part.size(1) < block
                if partial:
                    prior = tuple(self.cache)
                h = self._step(part)
                if partial:
                    self.cache[0] = (*self.cache[0], (part.clone(), prior))
            return h

        @torch.inference_mode()
        def iter_generate(
            self,
            ids: Any,
            count: int,
            *,
            prefill_chunk: int = 1024,
            temperature: float = 0.0,
            top_p: float = 0.95,
            top_k: int = 64,
            seed: int | None = None,
            recover: bool = False,
            enable_softcap: bool = True,
            cancel_event: threading.Event | None = None,
            result_meta: dict[str, Any] | None = None,
        ) -> Iterator[int]:
            t_prefill_start = time.perf_counter()
            h = None
            for chunk in ids.split(prefill_chunk, dim=1):
                if cancel_event and cancel_event.is_set():
                    if result_meta is not None:
                        result_meta["finish_reason"] = "cancelled"
                    return
                h = self.advance(chunk)
            t_prefill_end = time.perf_counter()
            if result_meta is not None:
                result_meta["prefill_ms"] = (t_prefill_end - t_prefill_start) * 1000.0

            rng = None
            if temperature > 0.0:
                rng = torch.Generator(device=ids.device)
                if seed is not None:
                    rng.manual_seed(int(seed))
                else:
                    rng.seed()

            if not recover or temperature > 0.0:
                finish_reason = "length"
                for j in range(count):
                    if cancel_event and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    raw_scores = head(h)[0, 0]
                    scores = scale_logits(raw_scores, enable_softcap=enable_softcap)
                    token = sample_next_token(scores, temperature, top_p, top_k, rng)
                    if token in STOP_TOKEN_IDS:
                        finish_reason = "stop"
                        break
                    yield token
                    if j + 1 < count:
                        h = self._step(ids.new_tensor([[token]]))
                if result_meta is not None:
                    result_meta["finish_reason"] = finish_reason
                return

            # Strict greedy repetition-recovery mode reusing cached raw_tokenizer + Cycles/Recovery
            prompt_text = raw_tokenizer.decode(ids[0].tolist(), skip_special_tokens=False)
            user_text = prompt_text.rsplit("<|start|>user<|message|>", 1)[-1].split("<|eot|>", 1)[0]
            spec = upstream_streaming.copies(user_text)
            is_literal = upstream_streaming.literal_request(user_text) or bool(spec)
            if is_literal:
                seen: list[int] = []
                finish_reason = "length"
                for j in range(count):
                    if cancel_event and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break
                    token = int(head(h)[0, 0].argmax())
                    if token in STOP_TOKEN_IDS:
                        finish_reason = "stop"
                        break
                    if spec:
                        seen.append(token)
                        done_lit = upstream_streaming.literal_completed(seen, raw_tokenizer, spec)
                    else:
                        done_lit = False
                    yield token
                    if done_lit:
                        finish_reason = "stop"
                        break
                    if j + 1 < count:
                        h = self._step(ids.new_tensor([[token]]))
                if result_meta is not None:
                    result_meta["finish_reason"] = finish_reason
                return

            anchor = self.at
            saved = tuple(self.cache)

            def _respond(resample: bool) -> list[int]:
                nonlocal h
                ctrl = upstream_streaming.Recovery()
                r_rng = (
                    torch.Generator(device=ids.device).manual_seed(72431) if resample else None
                )
                y: list[int] = []
                ban: list[int] = []
                transition = False
                while len(y) < count:
                    if cancel_event and cancel_event.is_set():
                        break
                    scores = scale_logits(head(h)[0, 0], enable_softcap=enable_softcap)
                    if ban:
                        scores[ban] = -float("inf")
                    if transition:
                        token = 200007  # <|eom|>
                    elif resample:
                        token = sample_next_token(scores, 0.8, 1.0, 32, r_rng)
                    else:
                        token = int(scores.argmax())
                    if token in STOP_TOKEN_IDS:
                        break
                    y.append(token)
                    ban = []
                    transition = False
                    event = ctrl.feed(token)
                    if event is not None:
                        cut, ban, transition = event
                        del y[cut:]
                        self.at = anchor
                        self.cache = list(saved)
                        if y:
                            for part in ids.new_tensor([y]).split(c.sliding_window, dim=1):
                                h = self._step(part)
                    elif len(y) < count:
                        h = self._step(ids.new_tensor([[token]]))
                return y

            try:
                emitted = _respond(False)
            except upstream_streaming.RepetitionError:
                self.at = anchor
                self.cache = list(saved)
                emitted = _respond(True)
            if result_meta is not None:
                result_meta["finish_reason"] = "length" if len(emitted) == count else "stop"
            yield from emitted

    return {
        "model": m,
        "head": head,
        "hf_tokenizer": hf_tokenizer,
        "raw_tokenizer": raw_tokenizer,
        "stream_cls": PatchedStream,
        "dtype": dtype_name,
        "attn_mode": "flash_auto" if flash_state["enabled"] else "sdpa_chunked",
        "cc": f"{cc[0]}.{cc[1]}",
        "device_name": torch.cuda.get_device_name(0),
        "load_seconds": round(load_seconds, 2),
        "output_multiplier": output_multiplier,
        "softcap": softcap,
        "torch": torch,
    }
