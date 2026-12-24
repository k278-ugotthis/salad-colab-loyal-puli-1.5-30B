"""Pure-Python math tests for Packed CUDA compat helpers (dtype, SDPA bounds, softcap, UTF-8 streaming)."""
from __future__ import annotations

import math

from app.config import DEFAULT_FINAL_LOGIT_SOFTCAPPING, DEFAULT_OUTPUT_MULTIPLIER
from app.workers.packed_compat import (
    UTF8SafeIncrementalDecoder,
    apply_logit_scaling_ref,
    choose_sdpa_q_chunk,
    compute_kv_slice_bounds,
    normalize_sampling_params,
    select_compute_dtype_name,
)


def test_select_compute_dtype_by_sm():
    assert select_compute_dtype_name((7, 0)) == "fp16"  # V100
    assert select_compute_dtype_name((7, 5)) == "fp16"  # T4
    assert select_compute_dtype_name((8, 0)) == "bf16"  # A100
    assert select_compute_dtype_name((8, 6)) == "bf16"  # 3090
    assert select_compute_dtype_name((8, 9)) == "bf16"  # L4 / 4090
    assert select_compute_dtype_name((9, 0)) == "bf16"  # H100
    assert select_compute_dtype_name((12, 0)) == "bf16"  # RTX 5090
    assert select_compute_dtype_name((7, 5), "bf16") == "bf16"
    assert select_compute_dtype_name((8, 9), "fp16") == "fp16"


def test_sdpa_chunk_and_kv_slice_bounds():
    assert choose_sdpa_q_chunk(16_384) == 256
    assert choose_sdpa_q_chunk(40_000) == 128
    assert choose_sdpa_q_chunk(131_072) == 64

    # Local sliding window: m=512, n=4096, query slice [0:256], win=2047
    # offset = 3584 -> k_start = 3584-2047 = 1537, k_end = 3840
    assert compute_kv_slice_bounds(512, 4096, 0, 256, 2047) == (1537, 3840)
    # Global causal: k_start always 0
    assert compute_kv_slice_bounds(512, 4096, 0, 256, -1) == (0, 3840)


def test_logit_scaling_matches_muse_glimmer_and_preserves_argmax():
    raw = [-500.0, 0.0, 5.0, 10.0, 500.0]
    scaled = apply_logit_scaling_ref(raw, DEFAULT_OUTPUT_MULTIPLIER, DEFAULT_FINAL_LOGIT_SOFTCAPPING)
    # Strictly monotonic (argmax unchanged)
    assert all(scaled[i] < scaled[i + 1] for i in range(len(scaled) - 1))
    # Softcap bounded within (-20, +20)
    assert all(-20.0 <= x <= 20.0 for x in scaled)
    # Small logits are scaled down by ~0.196x vs raw streaming.py
    ratio = scaled[2] / raw[2]
    assert math.isclose(ratio, DEFAULT_OUTPUT_MULTIPLIER, rel_tol=0.01)


def test_normalize_sampling_params():
    assert normalize_sampling_params(None, None, None) == (0.0, 0.95, 64)
    assert normalize_sampling_params(-1.0, 2.0, -5) == (0.0, 1.0, 0)
    assert normalize_sampling_params(0.7, 0.9, 32) == (0.7, 0.9, 32)


def test_utf8_safe_incremental_decoder_for_vietnamese():
    raw_bytes = "Tiếng Việt đẹp lắm!".encode("utf-8")

    class ByteMockTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return bytes(ids).decode("utf-8", errors="replace")

    dec = UTF8SafeIncrementalDecoder(ByteMockTokenizer())
    chunks = [dec.push(b) for b in raw_bytes] + [dec.flush()]
    assert all("\ufffd" not in c for c in chunks)
    assert "".join(chunks) == "Tiếng Việt đẹp lắm!"


def test_packed_compat_preserves_centered_rmsnorm_and_fp32_rope():
    from pathlib import Path

    src = Path("app/workers/packed_compat.py").read_text(encoding="utf-8")
    # Decoder layers use MuseGlimmerTextCenteredRMSNorm (1.0 + weight); never replace with plain RMSNorm.
    assert "FP32SafeRMSNorm" not in src
    assert "mod.weight = nn.Parameter(" in src
    assert "m.norm.weight = nn.Parameter(" in src
    # Keep rotary_emb.inv_freq in FP32.
    assert "MuseGlimmerTextRotaryEmbedding(c).to(device=dev)" in src
    # GQA fallback repeat factor must divide qc by vc.
    assert "vc.repeat_interleave(qc.shape[1] // vc.shape[1]" in src

