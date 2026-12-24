# Loyal Puli 1.5-30B — Dual-Backend Server (SaladCloud & Google Colab)

> **Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai)**  
> **Lưu ý giấy phép (`LICENSE-NAL.txt`):** Trọng số mô hình [`LoyalAI/Loyal-Puli-1.5-30B`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) (pin SHA `a3a0fa4d2e87904e685058327d790f532a07efcf`) áp dụng **No Anthropic License v1.0**:
> - **Section 10 (Attribution):** Bắt buộc giữ credit `Powered by Loyal Puli 1.5 by Loyal` trên UI, API response header (`X-Model-Attribution`), metadata và log.
> - **Section 11 (Anthropic restrictions):** Không được tích hợp tự động mô hình với các sản phẩm Anthropic (Claude, Claude Code), không cung cấp weights/outputs cho Anthropic để huấn luyện/đánh giá/cải thiện sản phẩm của họ.
> - Base model `meta-models/Muse-Glimmer-1.5-30B` của Meta giữ Apache 2.0 và `USAGE_POLICY.md`. Mã nguồn wrapper trong repo này theo [MIT License](LICENSE).

## Tính năng Phase 1 (MVP)
- **Backend A — Packed CUDA Subprocess (`glimmer-ternary-v1`, `6.98 GB`):**
  - Tự chọn `FP16 + FP32 RMSNorm + chunked SDPA` trên **T4 (`sm_75`) / V100 (`sm_70`)** và `BF16 + FlashAttention auto fallback` trên **L4 / 3090 / 4090 / 5090 / A100 / H100**.
  - **Sửa lỗi sampling gốc của `streaming.py`:** khôi phục `output_multiplier` (`0.196116`) và `final_logit_softcapping` (`20.0`) theo upstream `MuseGlimmerForCausalLM`.
  - **OpenAI-compatible API:** `/v1/chat/completions` (streaming SSE có keep-alive + non-streaming), `/v1/models`, `/live`, `/ready`, `/health`.
  - **Stateful Muse Channel & `<atem:function_calls>` parser:** tách `to=self` → `reasoning_content`, `to=commentary`/`to=user` → `content`, `<atem:invoke>` → `tool_calls` (ép kiểu theo JSON Schema, tránh lỗi mất kiểu chuỗi kiểu `vllm#76568`), decoder an toàn UTF-8 cho tiếng Việt.
  - **Caching `SHA256SUMS`** theo `(size, mtime_ns)` và **Stop / Unload kill worker subprocess** giải phóng **100% GPU VRAM**.
- **Bảo mật:** `API_KEY` cho `/v1/*`, `SETUP_PASSWORD` cho `/admin/*` & Web UI (tự sinh ngẫu nhiên nếu bỏ trống).
- **Mặc định an toàn:** `CUDA_FLAVOR=cu130`, `DEFAULT_REASONING_EFFORT=low`, `AUTO_LOAD=false`, `MAX_MODEL_LEN=131072`.

## Chạy nhanh trên Google Colab (T4 / L4 / A100)
Mở [`notebooks/loyal_puli_colab.ipynb`](notebooks/loyal_puli_colab.ipynb) trên Colab, chọn GPU runtime và chạy 2 cell. Script [`scripts/colab_bootstrap.sh`](scripts/colab_bootstrap.sh) sẽ tự:
- Chọn wheel PyTorch `cu130` (driver ≥ R580 & `sm_75+`) hoặc `cu126` (cũ hơn).
- Chọn port `8080` (fallback `8081..8099`), mở Cloudflare Tunnel, kiểm tra DNS propagation và in `API_KEY` + `SETUP_PASSWORD`.
- Giữ vòng lặp keep-alive nhẹ (không tốn GPU).

## Build Docker & triển khai SaladCloud
```bash
# Mặc định: sm_75 (T4) -> sm_120 (RTX 5090), yêu cầu host driver R580+
docker build -f docker/Dockerfile.packed -t ghcr.io/<owner>/salad-colab-loyal-puli-1.5-30b:packed-cu130 .

# Tùy chọn legacy cho V100 (sm_70) hoặc node driver < R580 (không hỗ trợ native sm_120)
docker build -f docker/Dockerfile.packed --build-arg CUDA_FLAVOR=cu126 -t ghcr.io/<owner>/salad-colab-loyal-puli-1.5-30b:packed-cu126 .

# Kiểm tra payload SaladCloud (không gọi API thật)
python3 scripts/deploy_salad.py --dry-run

# Liệt kê GPU class IDs và deploy thật
SALAD_API_KEY=... SALAD_ORG=... python3 scripts/deploy_salad.py --list-gpus
SALAD_API_KEY=... SALAD_ORG=... SALAD_GPU_CLASS_IDS=<uuid> API_KEY=... SETUP_PASSWORD=... python3 scripts/deploy_salad.py
```

**Lưu ý SaladCloud:**
- `storage_amount` giới hạn tối đa `250 GiB` (`268435456000` bytes); mặc định script đặt `25 GiB` cho Packed (`80 GiB` cho vLLM BF16 Phase 2).
- `startup_probe.failure_threshold ≤ 20`.
- SaladCloud hỗ trợ tối đa `1 GPU / container` (`replicas=1`).
- Mặc định `AUTO_LOAD=false` để Web UI luôn truy cập được ngay khi container chạy; dùng `--auto-load` nếu cần readiness probe gate theo `/ready`.

## Kiểm thử & Benchmark
```bash
# Unit tests (không cần GPU)
PULI_SKIP_DEFAULT_APP=1 python3 -m pytest -q

# Benchmark thực tế ở 4K..131K contexts (temp=0 vs 1.0)
python3 scripts/bench.py --base-url http://127.0.0.1:8080 --api-key "$API_KEY"
```

## Lộ trình tiếp theo
- **Phase 2:** Hoàn thiện `vllm_worker.py` (Backend B — `unpack.py --device cuda` + `vllm serve` cho A100 80G / H100 / G4 96G), chạy benchmark thực trên T4/L4/4090/5090/A100, tối ưu Triton kernel `_mv` & Fast Walsh-Hadamard Transform.
- **Phase 3 (Tùy chọn):** Pipeline offline unpack → `GPTQ/AWQ W4A16` / `NVFP4` cho continuous batching trên GPU 24–32 GB.
