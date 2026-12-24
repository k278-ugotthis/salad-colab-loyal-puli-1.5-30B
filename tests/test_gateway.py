"""Gateway integration tests for auth, probes, NAL v1.0 attribution, Web UI, and subprocess cleanup."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import httpx

os.environ["PULI_SKIP_DEFAULT_APP"] = "1"

from app.config import ATTRIBUTION_HEADER, ATTRIBUTION_TEXT, Settings
from app.main import create_app
from app.model_manager import ModelManager


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        model_dir=tmp_path / "hf_packed",
        unpack_dir=tmp_path / "bf16",
        triton_cache_dir=tmp_path / "triton_cache",
        api_key="test-api-key",
        setup_password="test-setup-password",
        auto_load=False,
    )


def test_probes_auth_attribution_and_ui(tmp_path: Path):
    async def _run() -> None:
        app = create_app(_make_settings(tmp_path))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # /live always 200; /ready is 503 before model loads
            r_live = await client.get("/live")
            assert r_live.status_code == 200
            r_ready = await client.get("/ready")
            assert r_ready.status_code == 503

            # Web UI contains NAL v1.0 Section 10 & 11 notices
            r_ui = await client.get("/")
            assert r_ui.status_code == 200
            assert ATTRIBUTION_TEXT in r_ui.text
            assert "LICENSE-NAL.txt" in r_ui.text

            # /health includes attribution header & body
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.headers["X-Model-Attribution"] == ATTRIBUTION_HEADER
            assert r_health.json()["attribution"] == ATTRIBUTION_TEXT

            # /v1/models requires API_KEY
            assert (await client.get("/v1/models")).status_code == 401
            assert (
                await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
            ).status_code == 401
            r_models = await client.get("/v1/models", headers={"Authorization": "Bearer test-api-key"})
            assert r_models.status_code == 200
            assert r_models.headers["X-Model-Attribution"] == ATTRIBUTION_HEADER
            assert r_models.json()["data"][0]["metadata"]["attribution"] == ATTRIBUTION_TEXT

            # /v1/chat/completions returns 503 cleanly when model not loaded
            r_chat = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-api-key"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_chat.status_code == 503

            # /admin/status requires SETUP_PASSWORD (via header or cookie)
            assert (await client.get("/admin/status")).status_code == 401
            assert (await client.post("/admin/login", json={"password": "wrong"})).status_code == 401
            r_login = await client.post("/admin/login", json={"password": "test-setup-password"})
            assert r_login.status_code == 200
            r_status = await client.get("/admin/status")
            assert r_status.status_code == 200
            assert r_status.headers["X-Model-Attribution"] == ATTRIBUTION_HEADER

    asyncio.run(_run())


def test_stop_model_kills_worker_subprocess(tmp_path: Path):
    async def _run() -> None:
        mgr = ModelManager(_make_settings(tmp_path))
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        mgr._proc = proc
        mgr.state.status = "ready"
        mgr.state.worker_pid = proc.pid

        state = await mgr.stop_model()
        assert state["status"] == "idle"
        assert state["worker_pid"] is None
        assert proc.poll() is not None  # Subprocess terminated cleanly

    asyncio.run(_run())
