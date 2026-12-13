#!/usr/bin/env bash
# ==============================================================================
# Chạy trọn gói 4 bước huấn luyện Custom LoRA MiniMax H3 33B trên GPU 97.9 GB Blackwell
# ==============================================================================
set -euo pipefail

RAW_VIDEOS="${1:-/content/work/raw_youtube_clips}"
WORK_DIR="${2:-/content/work/lora_run}"
TRIGGER="${3:-yt_imax_65mm}"
STEPS="${4:-400}"
LORA_NAME="${5:-minimax_h3_youtube_custom_r32_bf16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/4] Chuẩn hóa video YouTube theo lưới 17k+5 frames @ 24fps + Stereo 32kHz ==="
python3 -u "${SCRIPT_DIR}/prepare_youtube_dataset.py" \
  --input-dir "${RAW_VIDEOS}" \
  --output-dir "${WORK_DIR}/dataset" \
  --trigger-word "${TRIGGER}" \
  --width 832 --height 480 --max-frames 73 \
  --mode fl2va --auto-scene-split

echo "=== [2/4] Tiền mã hóa Qwen3-VL-32B BF16 + Video VAE + Audio VAE & xả VRAM ==="
python3 -u "${SCRIPT_DIR}/cache_latents.py" \
  --comfy-dir /content/ComfyUI \
  --manifest "${WORK_DIR}/dataset/manifest.jsonl" \
  --cache-dir "${WORK_DIR}/cache"

echo "=== [3/4] Huấn luyện Custom LoRA BF16 trên khối 33B DiT (RTX PRO 6000 Blackwell) ==="
python3 -u "${SCRIPT_DIR}/train_lora.py" \
  --comfy-dir /content/ComfyUI \
  --unet-name minimax_h3_fl2va_pruned_bf16.safetensors \
  --cache-dir "${WORK_DIR}/cache" \
  --output-dir "${WORK_DIR}/outputs" \
  --output-name "${LORA_NAME}" \
  --trigger-word "${TRIGGER}" \
  --rank 32 --alpha 32 \
  --lr 1e-4 --max-steps "${STEPS}" --grad-accum-steps 2

echo "=== [4/4] Kiểm định 624 keys & nạp thử trực tiếp vào ComfyUI LoraLoaderModelOnly ==="
python3 -u "${SCRIPT_DIR}/verify_comfyui_lora.py" \
  --comfy-dir /content/ComfyUI \
  --lora-path "${WORK_DIR}/outputs/${LORA_NAME}.safetensors"
