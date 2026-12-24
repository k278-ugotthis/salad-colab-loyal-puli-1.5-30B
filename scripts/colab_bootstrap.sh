#!/usr/bin/env bash
set -euo pipefail

# Bootstrap Loyal Puli 1.5-30B Packed CUDA server on Google Colab (T4 / L4 / A100 / G4).
# Attribution: Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export DATA_DIR="${DATA_DIR:-/content/puli_data}"
export MODEL_DIR="${MODEL_DIR:-${DATA_DIR}/hf_packed}"
export UNPACK_DIR="${UNPACK_DIR:-${DATA_DIR}/bf16}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${DATA_DIR}/triton_cache}"
export DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-low}"
export AUTO_LOAD="${AUTO_LOAD:-false}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
export HF_REVISION="${HF_REVISION:-a3a0fa4d2e87904e685058327d790f532a07efcf}"

mkdir -p "${MODEL_DIR}" "${UNPACK_DIR}" "${TRITON_CACHE_DIR}"

echo "=== Detecting GPU / Driver / RAM / Disk ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: No NVIDIA GPU found. In Colab select Runtime -> Change runtime type -> GPU." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
free -h || true
df -h "${DATA_DIR}" || true

DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1 | tr -dc '0-9')"
SM_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')"
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -dc '0-9')"
RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"

# Select CUDA wheel matching PyTorch 2.14 support matrix
if [[ "${SM_RAW}" -lt 75 || "${DRIVER_MAJOR}" -lt 580 ]]; then
  CUDA_FLAVOR="cu126"
else
  CUDA_FLAVOR="cu130"
fi
echo "Selected CUDA_FLAVOR=${CUDA_FLAVOR} (sm_${SM_RAW}, driver=${DRIVER_MAJOR}, vram=${VRAM_MB}MiB, ram=${RAM_GB}GiB)"

if [[ -z "${MAX_MODEL_LEN}" ]]; then
  if [[ "${VRAM_MB}" -lt 20000 ]]; then
    if [[ "${RAM_GB}" -lt 20 ]]; then
      export MAX_MODEL_LEN=16384
    else
      export MAX_MODEL_LEN=32768
    fi
  else
    export MAX_MODEL_LEN=131072
  fi
fi
echo "Using MAX_MODEL_LEN=${MAX_MODEL_LEN} | DEFAULT_REASONING_EFFORT=${DEFAULT_REASONING_EFFORT}"

echo "=== Installing Python dependencies ==="
if [[ "${SKIP_PIP_INSTALL:-0}" != "1" ]]; then
  pip install -q --index-url "https://download.pytorch.org/whl/${CUDA_FLAVOR}" "torch==2.14.1"
  pip install -q -r requirements-gateway.txt -r requirements-packed.txt
fi

# Pick port 8080, fallback to first free port in 8081..8099
PORT="$(python3 - <<'PY'
import socket
for p in range(8080, 8100):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0", p))
            print(p)
            break
        except OSError:
            continue
PY
)"
if [[ -z "${PORT}" ]]; then
  echo "ERROR: No free port found in 8080..8099" >&2
  exit 1
fi
export PORT
export HOST="0.0.0.0"

# Generate strong ephemeral credentials if caller didn't set them
if [[ -z "${API_KEY:-}" ]]; then
  export API_KEY="puli-$(python3 -c 'import secrets; print(secrets.token_urlsafe(20))')"
fi
if [[ -z "${SETUP_PASSWORD:-}" ]]; then
  export SETUP_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_urlsafe(14))')"
fi

# Install cloudflared if missing
if ! command -v cloudflared >/dev/null 2>&1; then
  echo "=== Installing cloudflared ==="
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

SERVER_LOG="${DATA_DIR}/server.log"
CF_LOG="${DATA_DIR}/cloudflared.log"

cleanup() {
  echo "Shutting down server and tunnel..."
  kill "${CF_PID:-}" "${SRV_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=== Starting Gateway on port ${PORT} ==="
python3 -m app.main >"${SERVER_LOG}" 2>&1 &
SRV_PID=$!

for i in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}/live" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "=== Starting Cloudflare Quick Tunnel ==="
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >"${CF_LOG}" 2>&1 &
CF_PID=$!

TUNNEL_URL=""
for i in $(seq 1 40); do
  TUNNEL_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "${CF_LOG}" | head -n1 || true)"
  if [[ -n "${TUNNEL_URL}" ]]; then
    break
  fi
  sleep 1
done

if [[ -z "${TUNNEL_URL}" ]]; then
  echo "ERROR: Could not extract trycloudflare URL. Tail of ${CF_LOG}:" >&2
  tail -n 30 "${CF_LOG}" >&2
  exit 1
fi

echo "=== Waiting for DNS propagation & /live check (${TUNNEL_URL}) ==="
TUNNEL_HOST="${TUNNEL_URL#https://}"
python3 - "${TUNNEL_HOST}" "${TUNNEL_URL}" <<'PY'
import socket, sys, time, urllib.request
host, url = sys.argv[1], sys.argv[2]
for attempt in range(1, 31):
    try:
        socket.getaddrinfo(host, 443)
        with urllib.request.urlopen(url + "/live", timeout=5) as r:
            if r.status == 200:
                print(f"Tunnel LIVE on attempt {attempt}: {url}")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
print(f"WARNING: DNS/HTTPS check timed out; tunnel may still propagate shortly: {url}")
PY

echo "================================================================"
echo "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)"
echo "Web UI & API Base : ${TUNNEL_URL}"
echo "OpenAI Endpoint   : ${TUNNEL_URL}/v1/chat/completions"
echo "API_KEY           : ${API_KEY}"
echo "SETUP_PASSWORD    : ${SETUP_PASSWORD}"
echo "Logs              : ${SERVER_LOG} | ${CF_LOG}"
echo "NOTE: Colab sessions disconnect after idle timeout or ~12h max."
echo "================================================================"

# Lightweight keep-alive heartbeat loop (zero GPU compute)
if [[ "${RUN_KEEPALIVE:-1}" == "1" ]]; then
  while kill -0 "${SRV_PID}" 2>/dev/null && kill -0 "${CF_PID}" 2>/dev/null; do
    VRAM="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | head -n1 || echo '?')"
    echo "[keep-alive $(date +%H:%M:%S)] VRAM=${VRAM} | url=${TUNNEL_URL}"
    sleep 60
  done
fi
