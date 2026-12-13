# MiniMax H3 33B — Custom LoRA / DoRA Training Toolkit (98GB Blackwell Edition)

Bộ công cụ huấn luyện **Custom LoRA / DoRA (BF16 gốc)** chuyên biệt cho mô hình tạo Video + Âm thanh đồng bộ **MiniMax H3 33B AV-DiT** (`FL2VA` & `Ref2VA`), được thiết kế tối ưu cho **1× GPU NVIDIA RTX PRO 6000 Blackwell (97.9 GB VRAM)** (hoặc H100/H200/A100 80GB–96GB) và tương thích **100% chuẩn `LoraLoaderModelOnly` (`624` keys) của ComfyUI**.

---

## Điểm nổi bật kỹ thuật

1. **Tương thích 100% ComfyUI Native (`624` Safetensors Keys):**
   - Huấn luyện trực tiếp toàn bộ **208 lớp Linear** (`50` khối `DiTBlock` chính + `2` khối `TokenRefiner` × `4` phép chiếu `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`), xuất file `.safetensors` BF16 nạp thẳng vào node `LoraLoaderModelOnly` cho cả `minimax_h3_fl2va_pruned_bf16` lẫn `minimax_h3_ref2va_pruned_bf16`.
2. **Kiến trúc 2 Giai đoạn — Chạy mượt Full BF16 33B trên 1 GPU 97.9 GB:**
   - **Giai đoạn 1 (`cache_latents.py`):** Tiền mã hóa ngữ nghĩa đa phương thức từ **`Qwen3-VL-32B BF16`** + **`MiniMaxH3VideoVAE` (24 kênh)** + **`MiniMaxH3AudioVAE` (32 kênh Stereo 32kHz)** ra đĩa (`.pt`), sau đó **xả trắng hoàn toàn VRAM**.
   - **Giai đoạn 2 (`train_lora.py`):** Chỉ nạp khối **33B DiT BF16 (`~63.2 GB`)** + **LoRA FP32 Master Weights (`155.06M` tham số cho Rank 32)** + **Non-reentrant Block Gradient Checkpointing** qua toàn bộ 50 lớp DiT -> tổng VRAM đỉnh nằm gọn trong ngưỡng **~70–76 GB / 97.9 GB**, không cần cắt giảm lượng tử hóa làm mờ nét.
3. **Toán học Shifted Joint Audio-Video Rectified Flow chuẩn gốc:**
   - Huấn luyện đồng thời cả luồng hình ảnh (`shift_video = 12.0`) và luồng âm thanh Stereo (`shift_audio = 3.0`) với phân phối thời gian `Logit-Normal`, khớp chính xác hàm `CONST.calculate_denoised` của MiniMax H3.
4. **Autograd-Safe Patching & Tự động Xả VRAM `< 1 GB`:**
   - Tự động chuyển toàn bộ phép toán in-place (`_mod_scale_shift`, `_mod_gate`, `SwiGLU`, và `rms_rope_split_half` khả vi thuần PyTorch) sang đồ thị khả vi an toàn cho `torch.utils.checkpoint`, và **tự động dọn sạch VRAM về `< 1 GB` (`~569 MiB`)** ngay khi kết thúc huấn luyện.

---

## Thông số Benchmark Thực tế trên NVIDIA RTX PRO 6000 Blackwell (97.9 GB)

Đã kiểm thử huấn luyện thực tế & nạp kiểm chứng `208/208` lớp trên ComfyUI:

| Hạng mục đo kiểm | Kết quả thực tế trên RTX PRO 6000 Blackwell (97.9 GB) |
| :--- | :--- |
| **Base Model** | `minimax_h3_fl2va_pruned_bf16` / `minimax_h3_ref2va_pruned_bf16` (Native BF16) |
| **Số lớp tiêm LoRA** | **208 lớp Linear** (`50 DiTBlocks` + `2 TokenRefiner`) → **`624` safetensors keys** |
| **Số tham số huấn luyện (Rank 32)** | **155.06 triệu tham số** (FP32 Master Weights → xuất **295.82 MiB** BF16) |
| **VRAM đỉnh (`640×384 × 39f`, Rank 32)** | **42.26 GB / 97.9 GB** (còn dư >55 GB cho clip dài `1280×720` / `1344×768` `124f` hoặc Rank 64–128) |
| **Tốc độ huấn luyện** | **~1.91 giây / step** (~13–15 phút cho 400 steps) |
| **Kiểm định `LoraLoaderModelOnly`** | **Patched `208/208` lớp thành công 100%**, tự xả VRAM về **`569 MiB`** khi xong |

---

## Cấu trúc thư mục

```text
minimax-h3-blackwell-lora/
├── configs/
│   ├── youtube_character_ref2va.yaml   # Preset train Nhân vật & Trang phục cố định (Ref2VA + <Picture 1>)
│   └── youtube_cinematic_fl2va.yaml    # Preset train Phong cách điện ảnh / Chuyển động IMAX 65mm (FL2VA)
├── minimax_h3_lora/
│   ├── __init__.py
│   ├── autograd_patch.py               # Out-of-place residual/AdaLN + PyTorch differentiable RMS-RoPE + Block Checkpointing
│   ├── flow_loss.py                    # Shifted Audio-Video Rectified Flow loss (shift_video=12.0, shift_audio=3.0)
│   └── lora_network.py                 # Bộ tiêm LoRA / DoRA 208 lớp Linear & xuất chuẩn ComfyUI safetensors
├── scripts/
│   ├── prepare_youtube_dataset.py      # Tự động cắt cảnh từ video YouTube (.mp4) theo lưới 17k+5 frames @ 24fps + 32kHz Stereo
│   ├── cache_latents.py                # Tiền mã hóa Qwen3-VL-32B + Video VAE + Audio VAE ra ổ cứng
│   ├── train_lora.py                   # Vòng lặp huấn luyện BF16 + Cosine Warmup + Auto-flush VRAM < 1GB
│   ├── verify_comfyui_lora.py          # Kiểm định 624 keys & nạp kiểm chứng qua ComfyUI LoraLoaderModelOnly
│   └── colab_blackwell_quickstart.sh   # Chạy trọn gói 4 bước bằng 1 lệnh duy nhất
└── requirements.txt
```

---

## Hướng dẫn sử dụng nhanh trên GPU 97.9 GB Blackwell (Colab / Linux Server)

### Cách 1: Chạy trọn gói 1 dòng lệnh

```bash
bash scripts/colab_blackwell_quickstart.sh \
  /content/work/raw_youtube_clips \
  /content/work/my_channel_lora \
  yt_imax_65mm \
  400 \
  minimax_h3_my_channel_r32_bf16
```

### Cách 2: Chạy chi tiết từng bước (Khuyên dùng cho Nhân vật cố định kênh YouTube)

#### Bước 1 — Chuẩn bị dữ liệu video mẫu (`20–50` clip, `2–5 giây/clip`)
Bỏ các video `.mp4` (kèm file `.txt` mô tả cùng tên nếu có, và ảnh chân dung nhân vật chuẩn nếu train `ref2va`) vào một thư mục:

```bash
python3 scripts/prepare_youtube_dataset.py \
  --input-dir /content/work/raw_character_clips \
  --output-dir /content/work/lora_run/dataset \
  --trigger-word "mytharion_hero" \
  --mode ref2va \
  --ref-images /content/work/refs/hero_face.jpg /content/work/refs/hero_fullbody.jpg \
  --width 832 --height 480 --max-frames 73 \
  --auto-scene-split
```

> **Lưu ý chuẩn lưới khung hình MiniMax H3:** Ở tốc độ `24 fps`, số frame hợp lệ luôn tuân theo công thức `17k + 5` (`22, 39, 56, 73, 90, 107, 124` frames). Script `prepare_youtube_dataset.py` tự động căn chuẩn hoàn toàn cho bạn.

#### Bước 2 — Tiền mã hóa Latents (`Qwen3-VL-32B` + `Video VAE` + `Audio VAE`)

```bash
python3 scripts/cache_latents.py \
  --comfy-dir /content/ComfyUI \
  --manifest /content/work/lora_run/dataset/manifest.jsonl \
  --cache-dir /content/work/lora_run/cache
```

#### Bước 3 — Huấn luyện Custom LoRA (hoặc DoRA) trên 33B DiT

```bash
python3 scripts/train_lora.py \
  --config configs/youtube_character_ref2va.yaml \
  --cache-dir /content/work/lora_run/cache \
  --output-dir /content/work/lora_run/outputs \
  --output-name minimax_h3_mytharion_hero_r32_bf16 \
  --max-steps 500
```

(Để bật **DoRA — Weight-Decomposed LoRA**, thêm cờ `--use-dora`).

#### Bước 4 — Kiểm định & Nạp vào ComfyUI

```bash
python3 scripts/verify_comfyui_lora.py \
  --comfy-dir /content/ComfyUI \
  --lora-path /content/work/lora_run/outputs/minimax_h3_mytharion_hero_r32_bf16.safetensors
```

File `.safetensors` sau khi huấn luyện được tự động chép vào `/content/ComfyUI/models/loras/`. Khi tạo video trên ComfyUI hoặc Web Studio:
1. Gắn node **`LoraLoaderModelOnly`** với `strength_model = 0.75 – 0.90` (có thể xếp chồng nối tiếp cùng `Singularity V2 LoRA` ở mức `0.65`).
2. Thêm từ khóa kích hoạt (`trigger_word`, ví dụ `mytharion_hero` hoặc `yt_imax_65mm`) ở đầu Prompt.

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
