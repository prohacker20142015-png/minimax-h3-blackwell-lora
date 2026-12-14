#!/usr/bin/env bash
# ==============================================================================
# 1-Command Cloud / Colab Blackwell Restore & Continual Training Script (V3 -> V4)
# Tự động khôi phục toàn bộ Dataset V2+V3, Kho Mẫu Giọng Thật (<Audio 1>),
# Kho Ảnh Gốc Nhân Vật (<Picture 1>) và Trọng số V3 DoRA từ GitHub Releases!
# ==============================================================================
set -euo pipefail

REPO_RELEASE_BASE="https://github.com/prohacker20142015-png/minimax-h3-blackwell-lora/releases/download/v3.0.0-voice-lipsync"
V3_LORA="minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors"
BUNDLE_TAR="minimax_h3_marvel_dc_full_training_bundle_v2_v3.tar.gz"

COMFY_DIR="${COMFY_DIR:-/content/ComfyUI}"
WORK_ROOT="${WORK_ROOT:-/content/work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "${COMFY_DIR}/models/loras" "${WORK_ROOT}"

echo "=== [1/4] Tải trọng số V3 Native Voice & Lip-Sync DoRA (600.95 MiB) từ GitHub Releases ==="
if [ ! -f "${COMFY_DIR}/models/loras/${V3_LORA}" ]; then
  curl -fL "${REPO_RELEASE_BASE}/${V3_LORA}" -o "${COMFY_DIR}/models/loras/${V3_LORA}"
fi
ls -lh "${COMFY_DIR}/models/loras/${V3_LORA}"

echo "=== [2/4] Tải & giải nén trọn bộ Dataset V2+V3 + Kho Giọng Thật + Kho Ảnh Nhân Vật ==="
if [ ! -f "${WORK_ROOT}/${BUNDLE_TAR}" ]; then
  curl -fL "${REPO_RELEASE_BASE}/${BUNDLE_TAR}" -o "${WORK_ROOT}/${BUNDLE_TAR}"
fi
tar -xzf "${WORK_ROOT}/${BUNDLE_TAR}" -C /
echo "[OK] Đã khôi phục đầy đủ /content/work/marvel_dc_v3_voice/dataset, /content/work/marvel_dc_ultra/dataset, voice_refs & canon_refs!"

echo "=== [3/4] Tiền mã hóa Latent đa phương thức (<Picture 1> + <Audio 1> + Video/Audio VAE) ==="
python3 -u "${REPO_DIR}/scripts/cache_latents.py" \
  --comfy-dir "${COMFY_DIR}" \
  --manifest "${WORK_ROOT}/marvel_dc_v3_voice/dataset/manifest.jsonl" \
  --cache-dir "${WORK_ROOT}/marvel_dc_v3_voice/cache"

echo "=== [4/4] Huấn luyện nối tiếp V3 -> V4 (--resume-from V3 DoRA) ==="
python3 -u "${REPO_DIR}/scripts/train_lora.py" \
  --config "${REPO_DIR}/configs/marvel_dc_v4_continual_resume_r64.yaml"
