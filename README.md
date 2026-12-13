# MiniMax H3 33B — V2 Ultra Custom DoRA / rsLoRA Training Suite (98GB Blackwell Edition)

Bộ công cụ huấn luyện **V2 Ultra Custom DoRA / rsLoRA (BF16 gốc + FP32 EMA)** chuyên biệt cho mô hình tạo Video + Âm thanh đồng bộ **MiniMax H3 33B AV-DiT** (`T2VA`, `FL2VA` & `Ref2VA`), được thiết kế tối ưu hết công suất cho **1× GPU NVIDIA RTX PRO 6000 Blackwell (97.9 GB VRAM)** và tương thích **100% chuẩn `LoraLoaderModelOnly` của ComfyUI**.

Đi kèm bản trọng số huấn luyện chuyên sâu **`minimax_h3_marvel_dc_ultra_dora_r64_bf16.safetensors` (Rank-64 DoRA)** cho hệ thống **tất cả nhân vật điện ảnh Live-Action Marvel & DC** (Iron Man, Doctor Doom, Spider-Man, Wolverine, Deadpool, Doctor Strange, Scarlet Witch, Captain America, Winter Soldier, Thor, Hulk, Black Panther, Thanos, Superman, Batman, Wonder Woman, The Joker, Aquaman, The Flash, Black Adam, Supergirl, General Zod...) phát hành trực tiếp tại mục **GitHub Releases**.

---

## Điểm nâng cấp cốt lõi bản V2 Ultra

1. **Rank-64 Weight-Decomposed LoRA (`DoRA`) + Rank-Stabilized Scaling (`rsLoRA`):**
   - Huấn luyện toàn bộ **208 lớp Linear** (`50` khối `DiTBlock` + `2` khối `TokenRefiner` × `4` phép chiếu `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` → **`832` khóa `.safetensors`** bao gồm `lora_down`, `lora_up`, `alpha`, `dora_scale`, tương đương **~310.3 triệu tham số FP32**).
   - Tách riêng độ lớn vector (`dora_scale`) và hướng cập nhật kết hợp chuẩn tỷ lệ `alpha / sqrt(rank)` (`rsLoRA`), giúp mở khóa Rank 64–128 mà không bị suy biến gradient hay bệt chi tiết.
2. **Hàm Mất Mát 4 Thành Phần (4-Term Cinema Flow + Motion + High-Freq Detail + Stereo Audio Loss):**
   - **Mid-Trajectory Cosine-Weighted Pseudo-Huber Flow Loss:** Tập trung năng lượng học vào vùng cấu trúc trang phục & chuyển động (`u ∈ [0.2, 0.8]`), kháng nhiễu điểm sáng VFX.
   - **Temporal Motion-Coherence Loss (`λ = 0.15`):** Ràng buộc đạo hàm vận tốc theo trục thời gian `Δ_t v`, giúp chuyển động chiến đấu siêu anh hùng, áo choàng bay, tia sét Speed Force / phép thuật mượt mà, triệt tiêu giật cục hoặc đứng hình.
   - **Spatial High-Frequency Detail Loss (`λ = 0.10`):** Giữ sắc nét từng đường gân tơ nhện Spider-Man, vết xước kim loại trên mặt nạ thép Doctor Doom / giáp Iron Man / Batsuit và lỗ chân lông diễn viên thật 65mm.
   - **Joint Stereo Audio Flow Loss (`shift_video = 12.0`, `shift_audio = 3.0`):** Đồng bộ âm trường cháy nổ, sấm sét và khí quyển điện ảnh IMAX.
3. **Huấn luyện Kép Đa Chế Độ (`Dual-Mode T2VA + FL2VA/Ref2VA`) & Trọng số Mượt `FP32 EMA` (`decay = 0.996`):**
   - Tự động lưu song song cả ngữ cảnh đa phương thức có ảnh mỏ neo lẫn ngữ cảnh thuần văn bản (`fl2va_keyframe_dropout_prob = 0.25`), giúp **1 file DoRA duy nhất phát huy 100% sức mạnh ở cả 3 chế độ:** Tạo video từ chữ (`T2VA`), Khóa khung đầu/cuối (`FL2VA`), và Đồng bộ nhiều ảnh nhân vật (`Ref2VA`).
   - Xuất trọng số trung bình trượt mũ **FP32 EMA** giúp suy luận 28-Step Master sạch nhiễu tuyệt đối.
4. **Bộ Thu Thập & Chấm Lọc Cảnh Quay Tự Động bằng `Qwen2.5-VL-7B` (`curate_marvel_dc_dataset.py`):**
   - Tự động phát hiện và cắt bỏ viền đen điện ảnh `2.39:1` (`cropdetect`), tách cảnh liên tục không cắt cúp (`scdet`), và dùng AI thị giác `Qwen2.5-VL-7B` loại bỏ logo/chữ trailer, nhận diện chính xác từng nhân vật Marvel & DC và tự viết mô tả kỹ thuật chuẩn đạo diễn hình ảnh (DoP).
5. **Tự động Xả Trắng VRAM `< 1 GB` (`~569 MiB`):**
   - Ngay khi kết thúc tiền mã hóa hoặc kết thúc huấn luyện, toàn bộ bộ nhớ GPU tự động được giải phóng sạch sẽ về mức chờ `< 1 GB`.

---

## Thông số Huấn luyện Thực tế Bản `Marvel & DC Ultra DoRA (Rank-64)` trên RTX PRO 6000 Blackwell

| Hạng mục đo kiểm | Kết quả thực tế trên NVIDIA RTX PRO 6000 Blackwell (97.9 GB) |
| :--- | :--- |
| **Tập dữ liệu** | **46 cảnh Live-Action IMAX chuẩn (`832×480` full-bleed)** — `25 Marvel` + `21 DC` (24 nhân vật biểu tượng) |
| **Kiến trúc Adapter** | **Rank-64 `DoRA` + `rsLoRA` + `FP32 EMA (0.996)`** trên **208 lớp Linear** → **`832` safetensors keys** |
| **Dung lượng file trọng số** | **`597.64 MiB` (`626,671,152` bytes)** · `SHA-256: d7e15a0f5cde0c68...` |
| **Số bước huấn luyện** | **360 steps × `grad_accum = 2`** (`720` lượt cập nhật clip ≈ **15.65 epochs**) |
| **VRAM đỉnh thực tế** | **`49.74 GB / 97.9 GB`** (Full BF16 33B DiT + FP32 DoRA Master Weights + 52-Block Checkpointing) |
| **Kiểm chứng `LoraLoaderModelOnly`** | **Patched `208/208` lớp thành công 100%** trên CUDA (`delta_L2 = 1.738397`), tự xả VRAM về **`569 MiB`** |

---

## Cấu trúc thư mục

```text
minimax-h3-blackwell-lora/
├── configs/
│   ├── marvel_dc_cinema_ultra_r64.yaml # Preset V2 Ultra Rank-64 DoRA cho Vũ trụ Điện ảnh Marvel & DC
│   ├── youtube_character_ref2va.yaml   # Preset train Nhân vật & Trang phục cố định (Ref2VA + <Picture 1>)
│   └── youtube_cinematic_fl2va.yaml    # Preset train Phong cách điện ảnh / Chuyển động IMAX 65mm (FL2VA)
├── minimax_h3_lora/
│   ├── __init__.py
│   ├── autograd_patch.py               # Out-of-place AdaLN + PyTorch differentiable RMS-RoPE + 52-Block Checkpointing
│   ├── flow_loss.py                    # 4-Term Shifted Flow + Temporal Motion + Spatial Detail + Stereo Audio Loss
│   └── lora_network.py                 # Bộ tiêm LoRA / DoRA + rsLoRA + FP32 EMA (208 lớp Linear -> 624/832 keys)
├── scripts/
│   ├── curate_marvel_dc_dataset.py     # Tải trailer 1080p, cắt viền đen & dùng Qwen2.5-VL tự chấm lọc cảnh Marvel/DC
│   ├── prepare_youtube_dataset.py      # Cắt cảnh từ thư mục video YouTube (.mp4) bất kỳ theo lưới 17k+5 @ 24fps
│   ├── cache_latents.py                # Tiền mã hóa kép (Multimodal + Text-Only) bằng Qwen3-VL-32B + Video/Audio VAE
│   ├── train_lora.py                   # Vòng lặp huấn luyện V2 Ultra BF16 + EMA + Auto-flush VRAM < 1GB
│   ├── verify_comfyui_lora.py          # Kiểm định 624/832 keys & tính thử ma trận DoRA qua ComfyUI LoraLoaderModelOnly
│   └── colab_blackwell_quickstart.sh   # Chạy trọn gói 4 bước bằng 1 lệnh duy nhất
└── requirements.txt
```

---

## Cách dùng Bản Trọng Số `Marvel & DC Ultra DoRA (Rank-64)` trong ComfyUI / Web Studio

1. Tải file **`minimax_h3_marvel_dc_ultra_dora_r64_bf16.safetensors`** từ mục **Releases** của repo này và đặt vào `/content/ComfyUI/models/loras/`.
2. Gắn node **`LoraLoaderModelOnly`** nối vào model `minimax_h3_fl2va_pruned_bf16` hoặc `minimax_h3_ref2va_pruned_bf16` với `strength_model = 0.70 – 0.85` (có thể xếp chồng cùng `Singularity V2 LoRA`).
3. Thêm từ khóa kích hoạt **`marvel_dc_imax`** (kèm `marvel_cinema` hoặc `dc_cinema` và tên tiếng Anh chuẩn của nhân vật như `Iron Man`, `Doctor Doom`, `Spider-Man`, `Wolverine`, `Deadpool`, `Doctor Strange`, `Scarlet Witch`, `Thor`, `Captain America`, `Hulk`, `Black Panther`, `Thanos`, `Superman`, `Batman`, `Wonder Woman`, `The Joker`, `Aquaman`, `The Flash`, `Black Adam`) vào Prompt.

---

## Tự Huấn Luyện Lại hoặc Mở Rộng Thêm Nhân Vật Mới trên GPU 97.9 GB Blackwell

```bash
# 1. Tự động gom & dùng Qwen2.5-VL lọc cảnh quay thật Marvel & DC
python3 scripts/curate_marvel_dc_dataset.py \
  --work-dir /content/work/marvel_dc_ultra \
  --trigger-word marvel_dc_imax --width 832 --height 480

# 2. Tiền mã hóa Qwen3-VL-32B BF16 + Video VAE + Audio VAE & xả VRAM
python3 scripts/cache_latents.py \
  --comfy-dir /content/ComfyUI \
  --manifest /content/work/marvel_dc_ultra/dataset/manifest.jsonl \
  --cache-dir /content/work/marvel_dc_ultra/cache

# 3. Huấn luyện V2 Ultra DoRA Rank-64 + rsLoRA + Motion/Detail Loss + EMA
python3 scripts/train_lora.py \
  --config configs/marvel_dc_cinema_ultra_r64.yaml

# 4. Kiểm định nạp thực tế trên ComfyUI LoraLoaderModelOnly
python3 scripts/verify_comfyui_lora.py \
  --comfy-dir /content/ComfyUI \
  --lora-path /content/work/marvel_dc_ultra/outputs/minimax_h3_marvel_dc_ultra_dora_r64_bf16.safetensors
```

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
