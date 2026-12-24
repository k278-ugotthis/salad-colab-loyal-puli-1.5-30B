"""FastAPI Control Plane, OpenAI-compatible API gateway, and Web UI for Loyal-Puli-1.5-30B."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import (
    ATTRIBUTION_HEADER,
    ATTRIBUTION_SHORT,
    ATTRIBUTION_TEXT,
    ATTRIBUTION_URL,
    Settings,
    VALID_BACKENDS,
    VALID_REASONING_EFFORTS,
)
from app.model_manager import ModelManager

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "puli_setup_session"


def _session_token(setup_password: str) -> str:
    return hashlib.sha256(f"puli-session-v1:{setup_password}".encode("utf-8")).hexdigest()


def _extract_bearer(req: Request) -> str:
    auth = req.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


class LoginPayload(BaseModel):
    password: str


class DownloadPayload(BaseModel):
    revision: str | None = None
    verify: bool = True


class LoadPayload(BaseModel):
    backend: str | None = Field(default=None, description=f"One of {VALID_BACKENDS}")
    max_model_len: int | None = Field(default=None, ge=512, le=1_048_576)
    prefill_chunk: int | None = Field(default=None, ge=64, le=8192)
    dtype_mode: str | None = None
    attn_mode: str | None = None
    default_reasoning_effort: str | None = None
    auto_download: bool = True


class DeleteCachePayload(BaseModel):
    target: str = "bf16"


def create_app(settings: Settings | None = None, manager: ModelManager | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("puli_gateway")
    mgr = manager or ModelManager(cfg)
    active_requests = 0
    req_count_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if cfg.api_key_generated:
            log.warning("API_KEY was not set; generated ephemeral API_KEY=%s", cfg.api_key)
        if cfg.setup_password_generated:
            log.warning("SETUP_PASSWORD was not set; generated ephemeral SETUP_PASSWORD=%s", cfg.setup_password)
        if cfg.allow_unauthenticated:
            log.warning("ALLOW_UNAUTHENTICATED=1 — auth checks disabled (local debugging only!)")
        log.info(
            "%s (%s) | repo=%s@%s | auto_load=%s | default_effort=%s",
            ATTRIBUTION_TEXT,
            ATTRIBUTION_URL,
            cfg.hf_repo_id,
            cfg.hf_revision,
            cfg.auto_load,
            cfg.default_reasoning_effort,
        )
        auto_task: asyncio.Task[Any] | None = None
        if cfg.auto_load:
            async def _auto_boot() -> None:
                try:
                    await mgr.load_model(auto_download=True)
                except Exception as exc:
                    log.error("AUTO_LOAD failed: %s", exc)

            auto_task = asyncio.create_task(_auto_boot())
        try:
            yield
        finally:
            if auto_task and not auto_task.done():
                auto_task.cancel()
            await mgr.stop_model()

    app = FastAPI(
        title="Loyal Puli 1.5-30B Serving Gateway",
        description=(
            f"{ATTRIBUTION_TEXT} ({ATTRIBUTION_URL}). "
            "OpenAI-compatible Dual-Backend API + Web UI. "
            "Subject to LICENSE-NAL.txt (Section 10 attribution & Section 11 Anthropic restrictions)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.manager = mgr

    @app.middleware("http")
    async def attribution_middleware(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path.startswith(("/v1/", "/admin/", "/health")):
            response.headers["X-Model-Attribution"] = ATTRIBUTION_HEADER
        return response

    def require_api_key(request: Request) -> None:
        if cfg.allow_unauthenticated:
            return
        token = _extract_bearer(request) or request.headers.get("x-api-key", "").strip()
        if not token or not hmac.compare_digest(token, cfg.api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def require_setup_auth(request: Request) -> None:
        if cfg.allow_unauthenticated:
            return
        cand = (
            _extract_bearer(request)
            or request.headers.get("x-setup-password", "").strip()
        )
        if cand and hmac.compare_digest(cand, cfg.setup_password):
            return
        cookie = request.cookies.get(SESSION_COOKIE, "")
        expected_cookie = _session_token(cfg.setup_password)
        if cookie and hmac.compare_digest(cookie, expected_cookie):
            return
        raise HTTPException(status_code=401, detail="Invalid or missing setup password")

    # ---- Health & Probe Endpoints (SaladCloud / Kubernetes compatible) ----
    @app.get("/live")
    async def live() -> dict[str, Any]:
        return {"status": "alive", "attribution": ATTRIBUTION_SHORT}

    @app.get("/ready")
    async def ready() -> Response:
        if mgr.is_ready():
            return JSONResponse({"status": "ready", "backend": mgr.state.backend, "model": cfg.served_model_name})
        return JSONResponse(
            {"status": mgr.state.status, "ready": False},
            status_code=503,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        await mgr.refresh_worker_health()
        hw, _ = mgr.hardware_snapshot()
        gpu0 = hw.gpus[0] if hw.gpus else None
        return {
            "status": mgr.state.status,
            "ready": mgr.is_ready(),
            "model": cfg.served_model_name,
            "backend": mgr.state.backend,
            "attribution": ATTRIBUTION_TEXT,
            "attribution_url": ATTRIBUTION_URL,
            "gpu": (
                {
                    "name": gpu0.name,
                    "vram_total_mb": gpu0.vram_total_mb,
                    "vram_used_mb": gpu0.vram_used_mb,
                    "compute_cap": gpu0.compute_cap,
                }
                if gpu0
                else None
            ),
            "active_requests": active_requests,
        }

    # ---- Web UI ----
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ---- Admin / Lifecycle API (protected by SETUP_PASSWORD) ----
    @app.post("/admin/login")
    async def admin_login(payload: LoginPayload, response: Response) -> dict[str, Any]:
        if not cfg.allow_unauthenticated and not hmac.compare_digest(payload.password, cfg.setup_password):
            raise HTTPException(status_code=401, detail="Wrong setup password")
        if not cfg.allow_unauthenticated:
            response.set_cookie(
                key=SESSION_COOKIE,
                value=_session_token(cfg.setup_password),
                httponly=True,
                samesite="lax",
            )
        return {"ok": True, "attribution": ATTRIBUTION_TEXT}

    @app.post("/admin/logout")
    async def admin_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(SESSION_COOKIE)
        return {"ok": True}

    @app.get("/admin/status", dependencies=[Depends(require_setup_auth)])
    async def admin_status() -> dict[str, Any]:
        await mgr.refresh_worker_health()
        data = mgr.status_dict(include_logs=True)
        data["config"] = {
            "hf_repo_id": cfg.hf_repo_id,
            "hf_revision": cfg.hf_revision,
            "served_model_name": cfg.served_model_name,
            "default_reasoning_effort": cfg.default_reasoning_effort,
            "max_model_len": cfg.max_model_len,
            "auto_load": cfg.auto_load,
            "api_key_masked": ("*" * 8 + cfg.api_key[-4:]) if len(cfg.api_key) >= 4 else "(disabled)",
            "attribution": ATTRIBUTION_TEXT,
            "attribution_url": ATTRIBUTION_URL,
        }
        return data

    @app.get("/admin/hardware", dependencies=[Depends(require_setup_auth)])
    async def admin_hardware() -> dict[str, Any]:
        hw, preset = mgr.hardware_snapshot()
        return {"hardware": hw.to_dict(), "recommended_preset": preset}

    @app.post("/admin/download", dependencies=[Depends(require_setup_auth)])
    async def admin_download(payload: DownloadPayload) -> dict[str, Any]:
        if mgr.state.status in {"downloading", "verifying"}:
            return {"started": False, "status": mgr.state.status}

        async def _bg() -> None:
            try:
                await mgr.download_model(revision=payload.revision, verify=payload.verify)
            except Exception as exc:
                log.error("Download failed: %s", exc)

        asyncio.create_task(_bg())
        return {"started": True, "revision": payload.revision or cfg.hf_revision}

    @app.post("/admin/load", dependencies=[Depends(require_setup_auth)])
    async def admin_load(payload: LoadPayload) -> dict[str, Any]:
        if payload.backend and payload.backend.lower() not in VALID_BACKENDS:
            raise HTTPException(status_code=400, detail=f"Invalid backend; expected {VALID_BACKENDS}")
        if payload.default_reasoning_effort and payload.default_reasoning_effort.lower() not in VALID_REASONING_EFFORTS:
            raise HTTPException(
                status_code=400, detail=f"Invalid default_reasoning_effort; expected {VALID_REASONING_EFFORTS}"
            )
        if mgr.state.status in {"downloading", "verifying", "loading"}:
            return {"started": False, "status": mgr.state.status}

        async def _bg() -> None:
            try:
                await mgr.load_model(
                    backend=payload.backend,
                    max_model_len=payload.max_model_len,
                    prefill_chunk=payload.prefill_chunk,
                    dtype_mode=payload.dtype_mode,
                    attn_mode=payload.attn_mode,
                    default_reasoning_effort=payload.default_reasoning_effort,
                    auto_download=payload.auto_download,
                )
            except Exception as exc:
                log.error("Load failed: %s", exc)

        asyncio.create_task(_bg())
        return {"started": True, "status": "starting"}

    @app.post("/admin/stop", dependencies=[Depends(require_setup_auth)])
    async def admin_stop() -> dict[str, Any]:
        return await mgr.stop_model()

    @app.post("/admin/cache/delete", dependencies=[Depends(require_setup_auth)])
    async def admin_cache_delete(payload: DeleteCachePayload) -> dict[str, Any]:
        try:
            return await mgr.delete_cache(target=payload.target)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Admin-only test chat shortcut so the Web UI works without putting API_KEY in browser localStorage
    @app.post("/admin/test-chat", dependencies=[Depends(require_setup_auth)])
    async def admin_test_chat(request: Request) -> Response:
        body = await request.json()
        return await _forward_chat(body, request)

    # ---- OpenAI-compatible API (protected by API_KEY) ----
    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.served_model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "loyal-ai",
                    "root": f"{cfg.hf_repo_id}@{cfg.hf_revision}",
                    "metadata": {
                        "ready": mgr.is_ready(),
                        "backend": mgr.state.backend,
                        "max_model_len": mgr.state.max_model_len or cfg.max_model_len,
                        "attribution": ATTRIBUTION_TEXT,
                        "attribution_url": ATTRIBUTION_URL,
                    },
                }
            ],
        }

    async def _forward_chat(body: dict[str, Any], request: Request) -> Response:
        nonlocal active_requests
        if not mgr.is_ready():
            raise HTTPException(
                status_code=503,
                detail=f"Model not ready (status={mgr.state.status}). Load it via Web UI or /admin/load.",
            )
        async with req_count_lock:
            if active_requests >= cfg.max_queue_size:
                raise HTTPException(status_code=429, detail="Server queue is full; try again shortly.")
            active_requests += 1

        target_url = f"{mgr.worker_url}/internal/chat/completions"
        is_stream = bool(body.get("stream", False))

        if not is_stream:
            try:
                async with httpx.AsyncClient(timeout=cfg.request_timeout_seconds) as client:
                    r = await client.post(target_url, json=body)
                return Response(
                    content=r.content,
                    status_code=r.status_code,
                    media_type="application/json",
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Worker error: {exc}") from exc
            finally:
                async with req_count_lock:
                    active_requests = max(0, active_requests - 1)

        # Streaming SSE proxy with periodic keep-alive comments for Cloudflare/Salad idle timeouts
        async def _sse_proxy() -> AsyncIterator[bytes]:
            nonlocal active_requests
            client = httpx.AsyncClient(timeout=None)
            try:
                async with client.stream("POST", target_url, json=body) as resp:
                    if resp.status_code != 200:
                        err = await resp.aread()
                        yield f"data: {err.decode('utf-8', errors='replace')}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                        return
                    aiter = resp.aiter_bytes()
                    next_task: asyncio.Task[bytes] | None = None
                    try:
                        while True:
                            if await request.is_disconnected():
                                break
                            if next_task is None:
                                next_task = asyncio.create_task(aiter.__anext__())
                            done, _ = await asyncio.wait({next_task}, timeout=cfg.sse_keepalive_seconds)
                            if not done:
                                # Keep proxies (Cloudflare/Salad) from killing long prefill/reasoning connections
                                yield b": keep-alive\n\n"
                                continue
                            try:
                                chunk = next_task.result()
                            except StopAsyncIteration:
                                break
                            next_task = None
                            yield chunk
                    finally:
                        if next_task is not None and not next_task.done():
                            next_task.cancel()
            finally:
                await client.aclose()
                async with req_count_lock:
                    active_requests = max(0, active_requests - 1)

        return StreamingResponse(
            _sse_proxy(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Model-Attribution": ATTRIBUTION_HEADER,
            },
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def chat_completions(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        return await _forward_chat(body, request)

    return app


app = create_app() if os.environ.get("PULI_SKIP_DEFAULT_APP") != "1" else None

def _create_dual_stack_socket(host: str, port: int) -> socket.socket:
    """Bind an AF_INET6 socket with IPV6_V6ONLY=0 so both IPv4 and IPv6 work on one port."""
    if host == "::":
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            sock.bind(("::", port))
            sock.listen(2048)
            sock.set_inheritable(True)
            return sock
        except OSError:
            host = "0.0.0.0"
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(2048)
    sock.set_inheritable(True)
    return sock


if __name__ == "__main__":
    cfg = Settings.from_env()
    listen_sock = _create_dual_stack_socket(cfg.host, cfg.port)
    uv_config = uvicorn.Config(
        create_app(cfg),
        fd=listen_sock.fileno(),
        log_level=cfg.log_level.lower(),
    )
    server = uvicorn.Server(uv_config)
    try:
        server.run(sockets=[listen_sock])
    finally:
        listen_sock.close()
