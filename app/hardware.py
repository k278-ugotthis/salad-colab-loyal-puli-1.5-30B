"""GPU/SM/VRAM/RAM/Disk inspection without initializing a CUDA context in the gateway."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import VALIDATED_MAX_MODEL_LEN

# Exact per-token KV cache bytes for 13 global layers (2 KV heads, head_dim=128, K+V).
GLOBAL_KV_BYTES_PER_TOKEN_FP16 = 13 * 2 * 2 * 128 * 2  # 13,312 bytes
LOCAL_KV_MAX_BYTES_FP16 = 39 * 2 * 2 * 128 * 2 * 2047  # ~81.8 MB


@dataclass
class GPUInfo:
    name: str
    vram_total_mb: int
    vram_used_mb: int
    compute_cap: str
    driver_version: str
    cuda_version: str | None = None

    @property
    def sm_tuple(self) -> tuple[int, int]:
        parts = self.compute_cap.split(".")
        try:
            return int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return (0, 0)

    @property
    def driver_major(self) -> int:
        try:
            return int(self.driver_version.split(".")[0])
        except (ValueError, IndexError):
            return 0


@dataclass
class HardwareInfo:
    gpus: list[GPUInfo]
    ram_total_gb: float
    ram_available_gb: float
    disk_total_gb: float
    disk_free_gb: float
    vllm_installed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": [asdict(g) for g in self.gpus],
            "ram_total_gb": round(self.ram_total_gb, 2),
            "ram_available_gb": round(self.ram_available_gb, 2),
            "disk_total_gb": round(self.disk_total_gb, 2),
            "disk_free_gb": round(self.disk_free_gb, 2),
            "vllm_installed": self.vllm_installed,
        }


@dataclass
class RecommendedPreset:
    backend: str
    dtype: str
    attn_mode: str
    prefill_chunk: int
    max_model_len: int
    reason: str
    warnings: list[str]
    vllm_candidate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_packed_vram_gb(max_model_len: int) -> float:
    """Conservative peak VRAM estimate in decimal GB for Packed CUDA (batch=1)."""
    base_gb = 6.95 + 0.65 + 0.27 + 0.35
    kv_bytes = GLOBAL_KV_BYTES_PER_TOKEN_FP16 * max_model_len + LOCAL_KV_MAX_BYTES_FP16
    return round(base_gb + kv_bytes / 1e9, 2)


def _read_meminfo_gb() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    return total_kb / (1024 * 1024), avail_kb / (1024 * 1024)


def _disk_target(path: Path) -> Path:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _query_cuda_header_version() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


def detect_gpus() -> list[GPUInfo]:
    """Query GPUs via nvidia-smi without importing PyTorch or creating a CUDA context."""
    cuda_ver = _query_cuda_header_version()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []

    gpus: list[GPUInfo] = []
    for raw_line in out.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 5:
            continue
        try:
            total_mb = int(float(parts[1]))
            used_mb = int(float(parts[2]))
        except ValueError:
            total_mb, used_mb = 0, 0
        gpus.append(
            GPUInfo(
                name=parts[0],
                vram_total_mb=total_mb,
                vram_used_mb=used_mb,
                compute_cap=parts[3],
                driver_version=parts[4],
                cuda_version=cuda_ver,
            )
        )
    return gpus


def is_vllm_installed() -> bool:
    return shutil.which("vllm") is not None


def detect_hardware(data_dir: Path) -> HardwareInfo:
    ram_total, ram_avail = _read_meminfo_gb()
    target = _disk_target(data_dir)
    du = shutil.disk_usage(target)
    return HardwareInfo(
        gpus=detect_gpus(),
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_total_gb=du.total / 1e9,
        disk_free_gb=du.free / 1e9,
        vllm_installed=is_vllm_installed(),
    )


def recommend_preset(hw: HardwareInfo) -> RecommendedPreset:
    warnings: list[str] = []
    if not hw.gpus:
        return RecommendedPreset(
            backend="packed_cuda",
            dtype="fp16",
            attn_mode="sdpa_chunked",
            prefill_chunk=256,
            max_model_len=4096,
            reason="No NVIDIA GPU detected via nvidia-smi; CPU cannot run packed Triton kernels.",
            warnings=["NVIDIA CUDA GPU is required to load the packed model."],
            vllm_candidate=False,
        )

    gpu = hw.gpus[0]
    sm = gpu.sm_tuple
    vram_mb = gpu.vram_total_mb

    if gpu.driver_major and gpu.driver_major < 580:
        warnings.append(
            f"Host NVIDIA driver {gpu.driver_version} < R580. "
            "PyTorch 2.14+cu130 requires driver R580+; use the packed-cu126 image on older drivers (except sm_120)."
        )

    if sm < (7, 5):
        warnings.append(
            f"GPU compute capability {gpu.compute_cap} (pre-Turing, e.g. V100 sm_70) is not supported by cu130 wheels; "
            "build with --build-arg CUDA_FLAVOR=cu126."
        )

    if sm >= (12, 0) and gpu.driver_major and gpu.driver_major < 570:
        warnings.append(
            f"Blackwell GPU ({gpu.compute_cap}) requires NVIDIA driver R570+ (R580+ for cu130)."
        )

    if vram_mb < 20_000 or sm < (8, 0):
        # T4 16GB (sm_75) or V100 (sm_70): no native BF16 tensor cores, no FA2.
        ctx = 16_384 if (hw.ram_total_gb > 0 and hw.ram_total_gb < 20) else 32_768
        if sm < (8, 0):
            warnings.append(
                f"{gpu.name} (sm_{sm[0]}{sm[1]}) lacks native BF16 & FlashAttention-2; "
                "using FP16 + FP32 norms + chunked SDPA compatibility path."
            )
        return RecommendedPreset(
            backend="packed_cuda",
            dtype="fp16",
            attn_mode="sdpa_chunked",
            prefill_chunk=512,
            max_model_len=ctx,
            reason=f"VRAM {vram_mb} MiB / sm_{sm[0]}{sm[1]}: Packed CUDA FP16 + chunked SDPA.",
            warnings=warnings,
            vllm_candidate=False,
        )

    if vram_mb >= 70_000:
        vllm_ok = hw.disk_free_gb >= 70.0
        if not vllm_ok:
            warnings.append(
                f"Free disk {hw.disk_free_gb:.1f} GB < 70 GB required for unpacking BF16 (~55.7 GB + ~7 GB packed); "
                "using Packed CUDA until more disk is attached."
            )
        elif not hw.vllm_installed:
            warnings.append(
                "GPU/Disk qualify for Backend B (vLLM BF16), which lands in Phase 2 (vllm binary not found in this image); "
                "defaulting to Packed CUDA."
            )
        return RecommendedPreset(
            backend="vllm_bf16" if (vllm_ok and hw.vllm_installed) else "packed_cuda",
            dtype="bf16",
            attn_mode="auto_flash",
            prefill_chunk=1024,
            max_model_len=VALIDATED_MAX_MODEL_LEN,
            reason=(
                f"{gpu.name} ({vram_mb} MiB) qualifies for vLLM BF16 with 131K context."
                if (vllm_ok and hw.vllm_installed)
                else f"{gpu.name} ({vram_mb} MiB): Packed CUDA BF16 (131K context); vLLM BF16 optional when disk>=70GB and vLLM image used."
            ),
            warnings=warnings,
            vllm_candidate=vllm_ok,
        )

    # L4 24G, RTX 3090 24G, RTX 4090 24G, RTX 5090 32G, A100 40G
    if hw.disk_free_gb < 10.0:
        warnings.append(f"Low free disk ({hw.disk_free_gb:.1f} GB); packed weights need ~7.0 GB plus cache.")
    return RecommendedPreset(
        backend="packed_cuda",
        dtype="bf16",
        attn_mode="auto_flash",
        prefill_chunk=1024,
        max_model_len=VALIDATED_MAX_MODEL_LEN,
        reason=f"{gpu.name} ({vram_mb} MiB, sm_{sm[0]}{sm[1]}): Packed CUDA BF16 + Flash/SDPA auto, 131K context.",
        warnings=warnings,
        vllm_candidate=False,
    )
