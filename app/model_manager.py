"""Model download, cached SHA256SUMS verification, atomic unpack helper, and subprocess worker lifecycle."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.config import (
    MIN_DISK_PACKED_BYTES,
    MIN_DISK_UNPACK_BYTES,
    Settings,
    TOTAL_PACKED_BYTES,
)
from app.hardware import HardwareInfo, detect_hardware, recommend_preset

log = logging.getLogger(__name__)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def parse_sha256sums(sums_path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {raw!r}")
        digest, name = parts[0].strip(), parts[1].strip()
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unsafe path in SHA256SUMS: {name!r}")
        entries.append((digest, name))
    return entries


def verify_sha256sums_cached(
    model_dir: Path,
    revision: str,
    *,
    force: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Verify SHA256SUMS with a size+mtime cache stamp to avoid re-hashing 7 GB on every load."""
    sums_path = model_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing {sums_path}")

    cache_path = model_dir / f".verified.{revision[:16]}.json"
    cached: dict[str, dict[str, Any]] = {}
    if not force and cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("revision") == revision:
                cached = payload.get("files", {})
        except (OSError, json.JSONDecodeError):
            cached = {}

    entries = parse_sha256sums(sums_path)
    hashed_count = 0
    cache_hits = 0
    new_cache: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def _check_one(item: tuple[str, str]) -> None:
        nonlocal hashed_count, cache_hits
        digest, name = item
        p = model_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing model file listed in SHA256SUMS: {name}")
        st = p.stat()
        prev = cached.get(name)
        if (
            prev
            and prev.get("size") == st.st_size
            and prev.get("mtime_ns") == st.st_mtime_ns
            and prev.get("sha256") == digest
        ):
            with lock:
                cache_hits += 1
                new_cache[name] = prev
            return

        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA256 mismatch for {name}: expected {digest}, got {actual}")
        with lock:
            hashed_count += 1
            new_cache[name] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": actual,
            }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_check_one, entries))

    tmp_cache = cache_path.with_suffix(".tmp")
    tmp_cache.write_text(
        json.dumps({"revision": revision, "verified_at": time.time(), "files": new_cache}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_cache, cache_path)
    return {"total_files": len(entries), "hashed": hashed_count, "cache_hits": cache_hits}


def atomic_unpack_bf16(
    model_dir: Path,
    unpack_dir: Path,
    *,
    device: str = "cuda",
    threads: int = 8,
) -> None:
    """Safely unpack glimmer-ternary-v1 to BF16 using a temp directory and atomic rename."""
    if (unpack_dir / "COMPLETE").is_file():
        return
    unpack_dir.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(unpack_dir.parent).free
    if free < MIN_DISK_UNPACK_BYTES:
        raise RuntimeError(
            f"Need at least {MIN_DISK_UNPACK_BYTES / 1e9:.0f} GB free disk to unpack BF16; found {free / 1e9:.1f} GB"
        )
    tmp_dir = unpack_dir.parent / f".{unpack_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    cmd = [
        sys.executable,
        str(model_dir / "unpack.py"),
        str(tmp_dir),
        "--device",
        device,
        "--threads",
        str(threads),
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not (tmp_dir / "COMPLETE").is_file():
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"unpack.py failed with exit code {res.returncode}")
    if unpack_dir.exists():
        shutil.rmtree(unpack_dir)
    os.replace(tmp_dir, unpack_dir)


@dataclass
class LifecycleState:
    status: str = "idle"  # idle|downloading|verifying|loading|ready|stopping|error
    backend: str | None = None
    revision: str = ""
    served_model_name: str = ""
    max_model_len: int | None = None
    default_reasoning_effort: str = "low"
    worker_pid: int | None = None
    worker_url: str | None = None
    download_bytes: int = 0
    download_total_bytes: int = TOTAL_PACKED_BYTES
    verified: bool = False
    verify_summary: dict[str, Any] = field(default_factory=dict)
    last_error: str | None = None
    started_at: float | None = None
    ready_at: float | None = None
    worker_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelManager:
    """Manages HF downloads, cached checksums, and isolated GPU worker subprocesses."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = LifecycleState(
            revision=settings.hf_revision,
            served_model_name=settings.served_model_name,
            default_reasoning_effort=settings.default_reasoning_effort,
        )
        self._op_lock = asyncio.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log_thread: threading.Thread | None = None
        self._logs: deque[str] = deque(maxlen=250)
        self._download_thread: threading.Thread | None = None
        self._last_worker_health: dict[str, Any] = {}

    @property
    def worker_url(self) -> str:
        return f"http://127.0.0.1:{self.settings.internal_worker_port}"

    def is_downloaded(self) -> bool:
        return (self.settings.model_dir / "SHA256SUMS").is_file() and (
            self.settings.model_dir / "layer-51.st"
        ).is_file()

    def is_unpacked(self) -> bool:
        return (self.settings.unpack_dir / "COMPLETE").is_file()

    def recent_logs(self, lines: int = 80) -> list[str]:
        return list(self._logs)[-lines:]

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {line.rstrip()}")

    def hardware_snapshot(self) -> tuple[HardwareInfo, dict[str, Any]]:
        hw = detect_hardware(self.settings.data_dir)
        preset = recommend_preset(hw)
        return hw, preset.to_dict()

    def status_dict(self, *, include_logs: bool = False) -> dict[str, Any]:
        hw, preset = self.hardware_snapshot()
        self._check_worker_alive()
        data: dict[str, Any] = {
            "state": self.state.to_dict(),
            "downloaded": self.is_downloaded(),
            "unpacked": self.is_unpacked(),
            "packed_disk_gb": round(_dir_size_bytes(self.settings.model_dir) / 1e9, 2),
            "bf16_disk_gb": round(_dir_size_bytes(self.settings.unpack_dir) / 1e9, 2),
            "hardware": hw.to_dict(),
            "recommended_preset": preset,
            "worker_health": self._last_worker_health,
        }
        if include_logs:
            data["logs"] = self.recent_logs()
        return data

    def _check_worker_alive(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            rc = self._proc.returncode
            self._append_log(f"Worker process exited unexpectedly with code {rc}")
            self._proc = None
            self.state.worker_pid = None
            self.state.worker_url = None
            if self.state.status in {"loading", "ready"}:
                self.state.status = "error"
                self.state.last_error = f"Worker exited with code {rc}"

    def is_ready(self) -> bool:
        self._check_worker_alive()
        return self.state.status == "ready" and self._proc is not None

    async def refresh_worker_health(self) -> None:
        if not self.is_ready():
            self._last_worker_health = {}
            return
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{self.worker_url}/internal/health")
                if r.status_code == 200:
                    self._last_worker_health = r.json()
        except httpx.HTTPError:
            pass

    async def download_model(self, *, revision: str | None = None, verify: bool = True) -> dict[str, Any]:
        async with self._op_lock:
            if self.state.status in {"downloading", "verifying"}:
                raise RuntimeError("Download/verification already in progress")
            rev = (revision or self.settings.hf_revision).strip()
            self.settings.model_dir.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.settings.model_dir).free
            if free < MIN_DISK_PACKED_BYTES and not self.is_downloaded():
                raise RuntimeError(
                    f"Need at least {MIN_DISK_PACKED_BYTES / 1e9:.0f} GB free disk; found {free / 1e9:.1f} GB"
                )
            self.state.status = "downloading"
            self.state.revision = rev
            self.state.last_error = None
            self.state.download_bytes = _dir_size_bytes(self.settings.model_dir)
            self._append_log(f"Downloading {self.settings.hf_repo_id} @ {rev} -> {self.settings.model_dir}")

            stop_poll = threading.Event()

            def _poll_size() -> None:
                while not stop_poll.wait(1.0):
                    self.state.download_bytes = _dir_size_bytes(self.settings.model_dir)

            poller = threading.Thread(target=_poll_size, daemon=True)
            poller.start()

            def _run_dl() -> dict[str, Any]:
                from huggingface_hub import snapshot_download

                os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
                snapshot_download(
                    repo_id=self.settings.hf_repo_id,
                    revision=rev,
                    local_dir=str(self.settings.model_dir),
                    token=self.settings.hf_token,
                    ignore_patterns=["assets/*.png"],
                )
                self.state.download_bytes = _dir_size_bytes(self.settings.model_dir)
                if verify and not self.settings.skip_sha256_verify:
                    self.state.status = "verifying"
                    self._append_log("Verifying SHA256SUMS (cached)...")
                    summary = verify_sha256sums_cached(self.settings.model_dir, rev)
                    self.state.verified = True
                    self.state.verify_summary = summary
                    self._append_log(f"SHA256SUMS verified: {summary}")
                    return summary
                return {"skipped": True}

            try:
                summary = await asyncio.to_thread(_run_dl)
                self.state.status = "ready" if self._proc is not None and self._proc.poll() is None else "idle"
                return {"revision": rev, "verify": summary, "disk_gb": round(self.state.download_bytes / 1e9, 2)}
            except Exception as exc:
                self.state.status = "error"
                self.state.last_error = str(exc)
                self._append_log(f"Download/verify failed: {exc}")
                raise
            finally:
                stop_poll.set()
                poller.join(timeout=2.0)

    def _resolve_load_config(
        self,
        *,
        backend: str | None = None,
        max_model_len: int | None = None,
        prefill_chunk: int | None = None,
        dtype_mode: str | None = None,
        attn_mode: str | None = None,
        default_reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        hw = detect_hardware(self.settings.data_dir)
        preset = recommend_preset(hw)
        chosen_backend = (backend or self.settings.default_backend or "auto").lower()
        if chosen_backend == "auto":
            chosen_backend = preset.backend
        if chosen_backend == "vllm_bf16" and not hw.vllm_installed:
            raise RuntimeError(
                "Backend B (vllm_bf16) requires vLLM installed (Phase 2 Dockerfile.vllm). "
                "Use backend='packed_cuda' or 'auto'."
            )
        return {
            "backend": chosen_backend,
            "max_model_len": int(max_model_len or min(self.settings.max_model_len, preset.max_model_len)),
            "prefill_chunk": int(prefill_chunk or self.settings.prefill_chunk or preset.prefill_chunk),
            "dtype_mode": (dtype_mode or self.settings.dtype_mode or "auto").lower(),
            "attn_mode": (attn_mode or self.settings.attn_mode or "auto").lower(),
            "default_reasoning_effort": (
                default_reasoning_effort or self.settings.default_reasoning_effort
            ).lower(),
        }

    def _stream_logs(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            self._append_log(f"[worker] {line}")

    async def load_model(
        self,
        *,
        backend: str | None = None,
        max_model_len: int | None = None,
        prefill_chunk: int | None = None,
        dtype_mode: str | None = None,
        attn_mode: str | None = None,
        default_reasoning_effort: str | None = None,
        auto_download: bool = True,
    ) -> dict[str, Any]:
        if not self.is_downloaded():
            if not auto_download:
                raise RuntimeError("Model is not downloaded yet.")
            await self.download_model(verify=True)

        async with self._op_lock:
            if self._proc is not None and self._proc.poll() is None:
                await self._terminate_worker_locked()

            if not self.settings.skip_sha256_verify and not self.state.verified:
                self.state.status = "verifying"
                self._append_log("Verifying SHA256SUMS (cached) before worker launch...")
                try:
                    summary = await asyncio.to_thread(
                        verify_sha256sums_cached, self.settings.model_dir, self.state.revision
                    )
                    self.state.verified = True
                    self.state.verify_summary = summary
                    self._append_log(f"SHA256SUMS OK: {summary}")
                except Exception as exc:
                    self.state.status = "error"
                    self.state.last_error = str(exc)
                    raise

            cfg = self._resolve_load_config(
                backend=backend,
                max_model_len=max_model_len,
                prefill_chunk=prefill_chunk,
                dtype_mode=dtype_mode,
                attn_mode=attn_mode,
                default_reasoning_effort=default_reasoning_effort,
            )
            if cfg["backend"] != "packed_cuda":
                raise RuntimeError(f"Unsupported backend in Phase 1 MVP: {cfg['backend']}")

            self.settings.triton_cache_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update(
                {
                    "MODEL_DIR": str(self.settings.model_dir),
                    "SERVED_MODEL_NAME": self.settings.served_model_name,
                    "MAX_MODEL_LEN": str(cfg["max_model_len"]),
                    "PREFILL_CHUNK": str(cfg["prefill_chunk"]),
                    "DTYPE_MODE": cfg["dtype_mode"],
                    "ATTN_MODE": cfg["attn_mode"],
                    "DEFAULT_REASONING_EFFORT": cfg["default_reasoning_effort"],
                    "RECOVER_MODE": self.settings.recover_mode,
                    "ENABLE_LOGIT_SOFTCAP": "1" if self.settings.enable_logit_softcap else "0",
                    "TRITON_CACHE_DIR": str(self.settings.triton_cache_dir),
                    "WORKER_PORT": str(self.settings.internal_worker_port),
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
            )

            cmd = [sys.executable, "-m", "app.workers.packed_worker"]
            self.state.status = "loading"
            self.state.backend = cfg["backend"]
            self.state.max_model_len = cfg["max_model_len"]
            self.state.default_reasoning_effort = cfg["default_reasoning_effort"]
            self.state.last_error = None
            self.state.started_at = time.time()
            self.state.ready_at = None
            self._append_log(f"Spawning packed worker: {cfg}")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                start_new_session=True,
            )
            self._proc = proc
            self.state.worker_pid = proc.pid
            self.state.worker_url = self.worker_url
            self._log_thread = threading.Thread(target=self._stream_logs, args=(proc,), daemon=True)
            self._log_thread.start()

            # Wait for worker /internal/ready (up to 300s for first Triton JIT / load)
            deadline = time.time() + 300.0
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    while time.time() < deadline:
                        if proc.poll() is not None:
                            raise RuntimeError(
                                f"Worker exited with code {proc.returncode} while loading. "
                                f"Tail: {' | '.join(self.recent_logs(6))}"
                            )
                        try:
                            resp = await client.get(f"{self.worker_url}/internal/ready")
                            if resp.status_code == 200:
                                info = resp.json()
                                self.state.status = "ready"
                                self.state.ready_at = time.time()
                                self.state.worker_meta = info
                                self._last_worker_health = info
                                self._append_log(
                                    f"Worker ready in {self.state.ready_at - (self.state.started_at or self.state.ready_at):.1f}s"
                                )
                                return self.state.to_dict()
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(1.0)
                raise TimeoutError("Timed out waiting for worker /internal/ready after 300s")
            except Exception as exc:
                self.state.status = "error"
                self.state.last_error = str(exc)
                await self._terminate_worker_locked()
                raise

    async def _terminate_worker_locked(self) -> None:
        proc = self._proc
        if proc is None:
            self.state.worker_pid = None
            self.state.worker_url = None
            self._last_worker_health = {}
            return
        self._append_log(f"Stopping worker process group pid={proc.pid} to release 100% GPU VRAM...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(20):
            if proc.poll() is not None:
                break
            await asyncio.sleep(0.5)
        if proc.poll() is None:
            self._append_log("Worker did not exit on SIGTERM; sending SIGKILL.")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        self._proc = None
        self.state.worker_pid = None
        self.state.worker_url = None
        self.state.worker_meta = {}
        self._last_worker_health = {}

    async def stop_model(self) -> dict[str, Any]:
        """Kill worker subprocess completely so CUDA context and 100% VRAM are freed."""
        async with self._op_lock:
            self.state.status = "stopping"
            await self._terminate_worker_locked()
            self.state.status = "idle"
            self.state.backend = None
            self.state.ready_at = None
            self.state.last_error = None
            self._append_log("Model unloaded; worker exited cleanly.")
            return self.state.to_dict()

    async def delete_cache(self, *, target: str = "bf16") -> dict[str, Any]:
        if target not in {"bf16", "packed", "all"}:
            raise ValueError("target must be 'bf16', 'packed', or 'all'")
        async with self._op_lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Stop/unload the model before deleting cache files.")
            removed: list[str] = []
            if target in {"bf16", "all"} and self.settings.unpack_dir.exists():
                shutil.rmtree(self.settings.unpack_dir)
                removed.append(str(self.settings.unpack_dir))
            if target in {"packed", "all"} and self.settings.model_dir.exists():
                shutil.rmtree(self.settings.model_dir)
                removed.append(str(self.settings.model_dir))
                self.state.verified = False
                self.state.verify_summary = {}
                self.state.download_bytes = 0
            return {"removed": removed}
