"""Configuration, pinned model metadata, and NAL v1.0 attribution constants."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

# Pinned HF repository verified 2026-12-24
DEFAULT_HF_REPO_ID = "LoyalAI/Loyal-Puli-1.5-30B"
DEFAULT_HF_REVISION = "a3a0fa4d2e87904e685058327d790f532a07efcf"
DEFAULT_SERVED_MODEL_NAME = "puli1.5"

# Exact sizes verified from HF API and unpack.py
TOTAL_PACKED_BYTES = 6_984_170_318
UNPACKED_BF16_BYTES = 55_709_561_856
MIN_DISK_PACKED_BYTES = 10_000_000_000
MIN_DISK_UNPACK_BYTES = 65_000_000_000

# Model defaults (README claims 131K even though inherited config.json says 1M)
VALIDATED_MAX_MODEL_LEN = 131_072
VALID_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
VALID_RECOVER_MODES = ("auto", "off", "strict")
VALID_BACKENDS = ("auto", "packed_cuda", "vllm_bf16")

# Generation defaults from generation_config.json
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 64

# Logit scaling parameters from config.json / modeling_muse_glimmer.py
DEFAULT_OUTPUT_MULTIPLIER = 0.19611613513818404
DEFAULT_FINAL_LOGIT_SOFTCAPPING = 20.0

# Special token IDs verified from tokenizer.json
BOS_TOKEN_ID = 200000
EOS_TOKEN_ID = 200001
EOM_TOKEN_ID = 200007
EOT_TOKEN_ID = 200008
PAD_TOKEN_ID = 200018
START_TOKEN_ID = 200022
MESSAGE_TOKEN_ID = 200023
STOP_TOKEN_IDS = (EOS_TOKEN_ID, EOT_TOKEN_ID)

# No Anthropic License v1.0 (Section 10 attribution)
ATTRIBUTION_TEXT = "Powered by Loyal Puli 1.5 by Loyal"
ATTRIBUTION_URL = "https://loyal.ai"
ATTRIBUTION_HEADER = f"{ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})"
ATTRIBUTION_SHORT = "powered_by_loyal_puli_1_5"


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_opt_int(val: str | None) -> int | None:
    if val is None or val.strip() == "":
        return None
    return int(val.strip())


@dataclass
class Settings:
    host: str = "::"
    port: int = 8080
    internal_worker_port: int = 8001

    api_key: str = ""
    setup_password: str = ""
    allow_unauthenticated: bool = False
    api_key_generated: bool = False
    setup_password_generated: bool = False

    hf_repo_id: str = DEFAULT_HF_REPO_ID
    hf_revision: str = DEFAULT_HF_REVISION
    hf_token: str | None = None
    served_model_name: str = DEFAULT_SERVED_MODEL_NAME

    data_dir: Path = field(default_factory=lambda: Path("/data"))
    model_dir: Path = field(default_factory=lambda: Path("/data/hf_packed"))
    unpack_dir: Path = field(default_factory=lambda: Path("/data/bf16"))
    triton_cache_dir: Path = field(default_factory=lambda: Path("/data/triton_cache"))

    auto_load: bool = False
    default_backend: str = "auto"
    default_reasoning_effort: str = "low"
    max_model_len: int = VALIDATED_MAX_MODEL_LEN
    prefill_chunk: int | None = None
    recover_mode: str = "auto"
    max_queue_size: int = 8
    request_timeout_seconds: float = 600.0
    sse_keepalive_seconds: float = 15.0
    log_level: str = "INFO"

    attn_mode: str = "auto"
    dtype_mode: str = "auto"
    skip_sha256_verify: bool = False
    enable_logit_softcap: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        data_dir = Path(env.get("DATA_DIR", "/data"))
        model_dir = Path(env.get("MODEL_DIR", str(data_dir / "hf_packed")))
        unpack_dir = Path(env.get("UNPACK_DIR", str(data_dir / "bf16")))
        triton_cache_dir = Path(env.get("TRITON_CACHE_DIR", str(data_dir / "triton_cache")))

        allow_unauth = _parse_bool(env.get("ALLOW_UNAUTHENTICATED"), False)
        api_key = env.get("API_KEY", "").strip()
        setup_password = env.get("SETUP_PASSWORD", "").strip()
        api_key_generated = False
        setup_password_generated = False
        if not allow_unauth:
            if not api_key:
                api_key = "puli-" + secrets.token_urlsafe(24)
                api_key_generated = True
            if not setup_password:
                setup_password = secrets.token_urlsafe(18)
                setup_password_generated = True

        effort = env.get("DEFAULT_REASONING_EFFORT", "low").strip().lower()
        if effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid DEFAULT_REASONING_EFFORT={effort!r}; expected one of {VALID_REASONING_EFFORTS}"
            )

        backend = env.get("DEFAULT_BACKEND", "auto").strip().lower()
        if backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid DEFAULT_BACKEND={backend!r}; expected one of {VALID_BACKENDS}"
            )

        recover_mode = env.get("RECOVER_MODE", "auto").strip().lower()
        if recover_mode not in VALID_RECOVER_MODES:
            raise ValueError(
                f"Invalid RECOVER_MODE={recover_mode!r}; expected one of {VALID_RECOVER_MODES}"
            )

        max_model_len = int(env.get("MAX_MODEL_LEN", str(VALIDATED_MAX_MODEL_LEN)))
        if max_model_len < 512:
            raise ValueError("MAX_MODEL_LEN must be >= 512")

        return cls(
            host=env.get("HOST", "::"),
            port=int(env.get("PORT", "8080")),
            internal_worker_port=int(env.get("INTERNAL_WORKER_PORT", "8001")),
            api_key=api_key,
            setup_password=setup_password,
            allow_unauthenticated=allow_unauth,
            api_key_generated=api_key_generated,
            setup_password_generated=setup_password_generated,
            hf_repo_id=env.get("HF_REPO_ID", DEFAULT_HF_REPO_ID).strip(),
            hf_revision=env.get("HF_REVISION", DEFAULT_HF_REVISION).strip(),
            hf_token=env.get("HF_TOKEN", "").strip() or None,
            served_model_name=env.get("SERVED_MODEL_NAME", DEFAULT_SERVED_MODEL_NAME).strip(),
            data_dir=data_dir,
            model_dir=model_dir,
            unpack_dir=unpack_dir,
            triton_cache_dir=triton_cache_dir,
            auto_load=_parse_bool(env.get("AUTO_LOAD"), False),
            default_backend=backend,
            default_reasoning_effort=effort,
            max_model_len=max_model_len,
            prefill_chunk=_parse_opt_int(env.get("PREFILL_CHUNK")),
            recover_mode=recover_mode,
            max_queue_size=max(1, int(env.get("MAX_QUEUE_SIZE", "8"))),
            request_timeout_seconds=float(env.get("REQUEST_TIMEOUT_SECONDS", "600")),
            sse_keepalive_seconds=max(1.0, float(env.get("SSE_KEEPALIVE_SECONDS", "15"))),
            log_level=env.get("LOG_LEVEL", "INFO").upper(),
            attn_mode=env.get("ATTN_MODE", "auto").strip().lower(),
            dtype_mode=env.get("DTYPE_MODE", "auto").strip().lower(),
            skip_sha256_verify=_parse_bool(env.get("SKIP_SHA256_VERIFY"), False),
            enable_logit_softcap=_parse_bool(env.get("ENABLE_LOGIT_SOFTCAP"), True),
        )
