#!/usr/bin/env python3
"""Pre-flight validator and SaladCloud Container Group REST API deployer.

Usage:
  python3 scripts/deploy_salad.py --dry-run
  SALAD_API_KEY=... SALAD_ORG=... SALAD_GPU_CLASS_IDS=uuid1,uuid2 python3 scripts/deploy_salad.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

MAX_STORAGE_BYTES = 268_435_456_000  # 250 GiB (250 * 1024^3) verified from docs.salad.com
MAX_STARTUP_FAILURE_THRESHOLD = 20
VALID_PRIORITIES = ("high", "medium", "low", "batch")
GIB = 1_073_741_824


def build_container_group_payload(
    *,
    name: str,
    image: str,
    gpu_class_ids: list[str],
    cpu: int = 4,
    memory_mb: int = 24_576,
    storage_gb: int = 25,
    priority: str = "low",
    port: int = 8080,
    auto_load: bool = False,
    api_key: str = "",
    setup_password: str = "",
    hf_revision: str = "a3a0fa4d2e87904e685058327d790f532a07efcf",
    hf_token: str = "",
    default_reasoning_effort: str = "low",
    max_model_len: int = 131_072,
    startup_failure_threshold: int = 20,
    startup_period_seconds: int = 15,
    ghcr_username: str = "",
    ghcr_token: str = "",
    gateway_auth: bool = False,
) -> dict[str, Any]:
    if not (1 <= storage_gb <= 250):
        raise ValueError(f"storage_gb must be between 1 and 250 GiB, got {storage_gb}")
    storage_amount = storage_gb * GIB
    if storage_amount > MAX_STORAGE_BYTES:
        raise ValueError(f"storage_amount {storage_amount} exceeds SaladCloud max {MAX_STORAGE_BYTES}")
    if priority not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {priority!r}")
    if not (1 <= startup_failure_threshold <= MAX_STARTUP_FAILURE_THRESHOLD):
        raise ValueError(
            f"startup_probe.failure_threshold must be 1..{MAX_STARTUP_FAILURE_THRESHOLD}, got {startup_failure_threshold}"
        )
    if not gpu_class_ids:
        raise ValueError("At least one SALAD_GPU_CLASS_IDS UUID is required")

    env_vars: dict[str, str] = {
        "HOST": "::",
        "PORT": str(port),
        "AUTO_LOAD": "true" if auto_load else "false",
        "HF_REVISION": hf_revision,
        "DEFAULT_REASONING_EFFORT": default_reasoning_effort,
        "MAX_MODEL_LEN": str(max_model_len),
        "API_KEY": api_key,
        "SETUP_PASSWORD": setup_password,
    }
    if hf_token:
        env_vars["HF_TOKEN"] = hf_token

    container: dict[str, Any] = {
        "image": image,
        "resources": {
            "cpu": cpu,
            "memory": memory_mb,
            "gpu_classes": gpu_class_ids,
            "storage_amount": storage_amount,
        },
        "environment_variables": env_vars,
        "priority": priority,
    }
    if ghcr_username and ghcr_token:
        container["registry_authentication"] = {
            "basic": {
                "username": ghcr_username,
                "password": ghcr_token,
            }
        }

    # With AUTO_LOAD=false (default Web UI setup flow), readiness uses /live so the UI stays reachable.
    # With AUTO_LOAD=true (headless API), readiness uses /ready so traffic waits until the model loads.
    readiness_path = "/ready" if auto_load else "/live"

    def _http_probe(path: str, initial: int, period: int, timeout: int, fail: int, succ: int = 1) -> dict[str, Any]:
        return {
            "http": {"path": path, "port": port, "scheme": "http", "headers": []},
            "initial_delay_seconds": initial,
            "period_seconds": period,
            "timeout_seconds": timeout,
            "success_threshold": succ,
            "failure_threshold": fail,
        }

    return {
        "name": name,
        "display_name": name,
        "container": container,
        "autostart_policy": True,
        "restart_policy": "always",
        "replicas": 1,  # SaladCloud supports 1 GPU per container; scale horizontally via replicas
        "networking": {
            "protocol": "http",
            "port": port,
            "auth": gateway_auth,
            "load_balancer": "least_number_of_connections",
            "single_connection_limit": False,
        },
        "startup_probe": _http_probe("/live", 5, startup_period_seconds, 5, startup_failure_threshold),
        "liveness_probe": _http_probe("/live", 30, 30, 5, 3),
        "readiness_probe": _http_probe(readiness_path, 5, 10, 5, 3),
    }


def _salad_request(method: str, url: str, api_key: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Salad-Api-Key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Salad API HTTP {exc.code}: {err_body}") from exc


def _redact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    redacted = json.loads(json.dumps(payload))
    env = redacted.get("container", {}).get("environment_variables", {})
    for k in ("API_KEY", "SETUP_PASSWORD", "HF_TOKEN"):
        if env.get(k):
            env[k] = "***REDACTED***"
    auth = redacted.get("container", {}).get("registry_authentication", {}).get("basic")
    if auth and auth.get("password"):
        auth["password"] = "***REDACTED***"
    return redacted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Print validated JSON payload without deploying")
    ap.add_argument("--list-gpus", action="store_true", help="List available SaladCloud GPU class IDs")
    ap.add_argument("--auto-load", action="store_true", help="Set AUTO_LOAD=true and gate readiness on /ready")
    ap.add_argument("--storage-gb", type=int, default=int(os.environ.get("SALAD_STORAGE_GB", "25")))
    ap.add_argument("--priority", default=os.environ.get("SALAD_PRIORITY", "low"), choices=VALID_PRIORITIES)
    ap.add_argument("--cpu", type=int, default=int(os.environ.get("SALAD_CPU", "4")))
    ap.add_argument("--memory-mb", type=int, default=int(os.environ.get("SALAD_MEMORY_MB", "24576")))
    ap.add_argument("--gateway-auth", action="store_true")
    args = ap.parse_args()

    salad_key = os.environ.get("SALAD_API_KEY", "").strip()
    org = os.environ.get("SALAD_ORG", "").strip()
    project = os.environ.get("SALAD_PROJECT", "default").strip()
    name = os.environ.get("SALAD_CONTAINER_GROUP", "loyal-puli-15-30b").strip()
    image = os.environ.get(
        "SALAD_IMAGE",
        "ghcr.io/k278-ugotthis/salad-colab-loyal-puli-1.5-30b:packed-cu130",
    ).strip()
    gpu_ids = [x.strip() for x in os.environ.get("SALAD_GPU_CLASS_IDS", "").split(",") if x.strip()]

    if args.list_gpus:
        if not (salad_key and org):
            print("Set SALAD_API_KEY and SALAD_ORG to list GPU classes.", file=sys.stderr)
            return 2
        res = _salad_request("GET", f"https://api.salad.com/api/public/organizations/{org}/gpu-classes", salad_key)
        for item in res.get("items", []):
            print(f"{item.get('id')}  {item.get('name')}  min_ram={item.get('min_ram')}MB")
        return 0

    if args.dry_run and not gpu_ids:
        gpu_ids = ["00000000-0000-0000-0000-000000000000"]

    payload = build_container_group_payload(
        name=name,
        image=image,
        gpu_class_ids=gpu_ids,
        cpu=args.cpu,
        memory_mb=args.memory_mb,
        storage_gb=args.storage_gb,
        priority=args.priority,
        auto_load=args.auto_load or os.environ.get("AUTO_LOAD", "false").lower() in {"1", "true", "yes"},
        api_key=os.environ.get("API_KEY", "").strip(),
        setup_password=os.environ.get("SETUP_PASSWORD", "").strip(),
        hf_revision=os.environ.get("HF_REVISION", "a3a0fa4d2e87904e685058327d790f532a07efcf").strip(),
        hf_token=os.environ.get("HF_TOKEN", "").strip(),
        default_reasoning_effort=os.environ.get("DEFAULT_REASONING_EFFORT", "low").strip(),
        max_model_len=int(os.environ.get("MAX_MODEL_LEN", "131072")),
        ghcr_username=os.environ.get("GHCR_USERNAME", "").strip(),
        ghcr_token=os.environ.get("GHCR_TOKEN", "").strip(),
        gateway_auth=args.gateway_auth,
    )

    if args.dry_run:
        print(json.dumps(_redact_payload(payload), indent=2))
        return 0

    if not (salad_key and org):
        print("SALAD_API_KEY and SALAD_ORG are required for deployment.", file=sys.stderr)
        return 2

    url = f"https://api.salad.com/api/public/organizations/{org}/projects/{project}/containers"
    res = _salad_request("POST", url, salad_key, payload)
    print(f"Created container group: {res.get('name')} | state={res.get('current_state', {}).get('status')}")
    dns = (res.get("networking") or {}).get("dns")
    if dns:
        print(f"Access URL: https://{dns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
