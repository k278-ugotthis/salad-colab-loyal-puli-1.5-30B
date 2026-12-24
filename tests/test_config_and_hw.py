"""Tests for hardware preset auto-selection, cached SHA256SUMS, and SaladCloud deploy validator."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.hardware import GPUInfo, HardwareInfo, estimate_packed_vram_gb, recommend_preset
from app.model_manager import verify_sha256sums_cached
from scripts.deploy_salad import MAX_STORAGE_BYTES, _redact_payload, build_container_group_payload


def _hw(name: str, vram_mb: int, cc: str, driver: str = "580.82", ram_gb: float = 32.0, disk_free_gb: float = 100.0, vllm: bool = False) -> HardwareInfo:
    return HardwareInfo(
        gpus=[GPUInfo(name=name, vram_total_mb=vram_mb, vram_used_mb=0, compute_cap=cc, driver_version=driver)],
        ram_total_gb=ram_gb,
        ram_available_gb=ram_gb * 0.8,
        disk_total_gb=200.0,
        disk_free_gb=disk_free_gb,
        vllm_installed=vllm,
    )


def test_hardware_presets_across_gpu_matrix():
    # Colab Free T4 (16GB VRAM, 12.7GB RAM)
    t4 = recommend_preset(_hw("Tesla T4", 15360, "7.5", ram_gb=12.7))
    assert t4.backend == "packed_cuda" and t4.dtype == "fp16" and t4.attn_mode == "sdpa_chunked"
    assert t4.max_model_len == 16_384

    # V100 flags cu126 requirement
    v100 = recommend_preset(_hw("Tesla V100", 16384, "7.0", driver="535.104"))
    assert any("cu126" in w for w in v100.warnings)

    # RTX 4090 / L4
    r4090 = recommend_preset(_hw("RTX 4090", 24564, "8.9"))
    assert r4090.backend == "packed_cuda" and r4090.dtype == "bf16" and r4090.max_model_len == 131_072

    # RTX 5090 with old driver emits warning
    r5090_old = recommend_preset(_hw("RTX 5090", 32607, "12.0", driver="560.0"))
    assert any("R580" in w for w in r5090_old.warnings)

    # A100 80G with enough disk qualifies for vLLM BF16
    a100_vllm = recommend_preset(_hw("A100-SXM4-80GB", 81920, "8.0", disk_free_gb=90.0, vllm=True))
    assert a100_vllm.backend == "vllm_bf16" and a100_vllm.vllm_candidate is True

    # A100 80G without disk falls back to packed
    a100_nodisk = recommend_preset(_hw("A100-SXM4-80GB", 81920, "8.0", disk_free_gb=30.0, vllm=True))
    assert a100_nodisk.backend == "packed_cuda" and not a100_nodisk.vllm_candidate

    # VRAM math sanity check
    assert 8.0 <= estimate_packed_vram_gb(8192) <= 9.0
    assert 9.5 <= estimate_packed_vram_gb(131_072) <= 10.6


def test_cached_sha256sums_verification(tmp_path: Path):
    f1 = tmp_path / "a.bin"
    f2 = tmp_path / "b.bin"
    f1.write_bytes(b"hello")
    f2.write_bytes(b"world")
    h1 = hashlib.sha256(b"hello").hexdigest()
    h2 = hashlib.sha256(b"world").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{h1}  a.bin\n{h2}  b.bin\n", encoding="utf-8")

    res1 = verify_sha256sums_cached(tmp_path, "rev1234567890abcdef")
    assert res1 == {"total_files": 2, "hashed": 2, "cache_hits": 0}

    res2 = verify_sha256sums_cached(tmp_path, "rev1234567890abcdef")
    assert res2 == {"total_files": 2, "hashed": 0, "cache_hits": 2}

    # Tampering triggers failure
    f1.write_bytes(b"TAMPER")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_sha256sums_cached(tmp_path, "rev1234567890abcdef")


def test_salad_payload_limits_and_redaction():
    p = build_container_group_payload(
        name="puli-test",
        image="ghcr.io/x/y:packed-cu130",
        gpu_class_ids=["11111111-1111-1111-1111-111111111111"],
        storage_gb=250,
        priority="low",
        auto_load=False,
        api_key="secret-api",
        setup_password="secret-pw",
        ghcr_username="u",
        ghcr_token="secret-ghcr",
    )
    assert p["container"]["resources"]["storage_amount"] == MAX_STORAGE_BYTES
    assert p["startup_probe"]["failure_threshold"] <= 20
    assert p["readiness_probe"]["http"]["path"] == "/live"
    assert p["replicas"] == 1

    redacted = _redact_payload(p)
    assert redacted["container"]["environment_variables"]["API_KEY"] == "***REDACTED***"
    assert redacted["container"]["registry_authentication"]["basic"]["password"] == "***REDACTED***"

    p_auto = build_container_group_payload(
        name="puli-auto",
        image="ghcr.io/x/y:packed-cu130",
        gpu_class_ids=["11111111-1111-1111-1111-111111111111"],
        auto_load=True,
    )
    assert p_auto["readiness_probe"]["http"]["path"] == "/ready"

    with pytest.raises(ValueError, match="250"):
        build_container_group_payload(
            name="too-big",
            image="x",
            gpu_class_ids=["id"],
            storage_gb=251,
        )
    with pytest.raises(ValueError, match="failure_threshold"):
        build_container_group_payload(
            name="bad-probe",
            image="x",
            gpu_class_ids=["id"],
            startup_failure_threshold=21,
        )
    with pytest.raises(ValueError, match="priority"):
        build_container_group_payload(
            name="bad-prio",
            image="x",
            gpu_class_ids=["id"],
            priority="invalid",
        )
