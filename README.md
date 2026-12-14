# MiniMax H3 33B — V3 Native Voice & Lip-Sync Ultra DoRA Training Suite (98GB Blackwell Edition)

Bộ công cụ huấn luyện **V3 Native Voice & Lip-Sync Ultra DoRA / rsLoRA (BF16 gốc + FP32 EMA)** chuyên biệt cho mô hình tạo Video + Tiếng nói + Khẩu hình đồng bộ **MiniMax H3 33B AV-DiT** (`T2VA`, `FL2VA` & `Ref2VA`), được thiết kế tối ưu hết công suất (`--highvram`) cho **1× GPU NVIDIA RTX PRO 6000 Blackwell (97.9 GB VRAM)** và tương thích **100% chuẩn `LoraLoaderModelOnly` của ComfyUI**.

Đi kèm trọn bộ trọng số & gói sao lưu dữ liệu gốc phát hành trực tiếp tại mục **GitHub Releases (`v3.0.0-voice-lipsync` & `v2.0.0-marvel-dc-ultra`)**:
- **V3.0.0 (`minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors` — `600.95 MiB`, `852` keys):** Huấn luyện nhân vật **Live-Action Marvel & DC tự nói đúng giọng diễn viên thật + tự nhép môi khớp từng chữ (native Lip-Sync)** ngay bên trong MiniMax H3 qua cặp tham chiếu `<Picture 1> + <Audio 1>` + câu thoại `"..."`, đồng thời giữ nguyên 100% khả năng khóa cứng trang phục/hành động.
- **Full Training Bundle (`minimax_h3_marvel_dc_full_training_bundle_v2_v3.tar.gz`):** Gói sao lưu toàn bộ dự án dữ liệu gốc gồm tập dữ liệu thoại + nhép môi V3 (đã lọc `Demucs` + transcript `Whisper`), tập dữ liệu 46 cảnh hành động Marvel & DC V2, kho mẫu giọng thật `<Audio 1>` (`voice_refs` & `surgical`) và kho ảnh gốc nhân vật `<Picture 1>` (`canon_refs` & `keyframes`) để khôi phục và huấn luyện nối tiếp (`--resume-from`) lên V4 bất cứ lúc nào.
- **V2.0.0 (`minimax_h3_marvel_dc_ultra_dora_r64_bf16.safetensors` — `597.64 MiB`, `832` keys):** Bản chuyên hành động & tạo hình điện ảnh Live-Action Marvel & DC (`208` lớp Linear).

---

## Điểm nâng cấp đột phá ở Bản V3 Native Voice & Lip-Sync

1. **Mở Khóa Toàn Diện 213 Lớp Linear (`852` Khóa DoRA `.safetensors` — `315.02M` Tham số FP32):**
   - Không chỉ huấn luyện `50` khối `DiTBlock` + `2` khối `TokenRefiner` (`208` lớp), bản V3 mở khóa thêm **5 đầu chiếu Đa Phương Thức & Âm Thanh gốc**:
     - `condition_proj` (`5120 → 5376`): Liên kết trực tiếp văn bản lời thoại `"..."` từ `Qwen3-VL-32B` vào không gian DiT.
     - `audio_patch_proj` (`32 → 5376`, Full-Rank 32): Nạp đặc trưng màu giọng tham chiếu `<Audio 1>` và luồng tiếng nói Stereo `32kHz`.
     - `video_patch_proj` (`96 → 5376`): Tăng độ nét vùng cơ mặt, môi, răng và biểu cảm khi phát âm.
     - `final_layer.audio_out` (`5376 → 32`, Full-Rank 32) & `final_layer.video_out` (`5376 → 96`): Giải mã sóng tiếng nói diễn viên thật trong trẻo, không lẩm bẩm.
   - Tích hợp công thức **Bias-Exact DoRA** khớp tuyệt đối 1:1 với `comfy.lora.calculate_weight` cho cả các lớp có `bias=True`.
2. **Cơ Chế Học Kép `<Picture 1> + <Audio 1>` (`cond_audio_latents` + `voice_ref_dropout_prob = 0.18`):**
   - Truyền đồng thời ảnh nhân vật `<Picture 1>` và mẫu giọng sạch không trùng câu thoại `<Audio 1>` (`ref_audios`) để mô hình học **tách biệt màu giọng từ `<Audio 1>` và nội dung phát âm + cử động môi từ câu thoại `"..."`** (tránh hiện tượng học vẹt copy-paste âm thanh).
   - Tự động ẩn ngẫu nhiên `18%` `<Audio 1>` trong lúc train để ngay cả khi người dùng chỉ đưa ảnh `<Picture 1>` của nhân vật quen thuộc (RDJ, Hugh Jackman, Deadpool, Spider-Man, Superman, Batman, Joker...), mô hình vẫn nhớ đúng chất giọng đặc trưng.
3. **Hàm Mất Mát 5 Thành Phần (5-Term Video + Lip-Motion + Spatial Detail + Stereo Speech + 40Hz Phoneme Articulation Loss):**
   - Bổ sung thành phần thứ 5 **`audio_temporal_weight = 0.35`** ràng buộc đạo hàm vận tốc âm thanh theo trục thời gian `40Hz` (`Δ_t v_audio`), kết hợp `audio_loss_weight = 0.95`, giúp phát âm rõ phụ âm bật (`p, t, k, b, d`) và khớp chính xác thời điểm mở/khép môi.
4. **Bộ Thu Thập Hội Thoại Cận Cảnh Tự Động (`Demucs` + `Whisper Large-v3-Turbo` + `Qwen2.5-VL-7B`):**
   - `scripts/curate_v3_voice_lipsync_dataset.py` tự động tách sạch nhạc nền giữ lại `93%` giọng thoại diễn viên thật bằng `Demucs`, chép lời thoại nguyên văn theo mốc thời gian từng từ bằng `Whisper Large-v3-Turbo`, dùng `Qwen2.5-VL-7B` kiểm duyệt nhân vật đang trực tiếp mở miệng nói trên khung hình (loại bỏ cảnh cắt góc và phụ đề cứng), đồng thời trộn `~45%` cảnh hành động V2 để không quên kỹ năng chiến đấu.

---

## Thông số Huấn luyện Thực tế Bản V3 trên RTX PRO 6000 Blackwell (97.9 GB)

| Hạng mục đo kiểm | Kết quả thực tế Bản V3 Voice & Lip-Sync |
| :--- | :--- |
| **Tập dữ liệu đa phương thức** | **31 gói AV sạch 100%** (`17` cảnh thoại cận cảnh gắn `<Picture 1> + <Audio 1>` nhân đôi tần suất lấy mẫu + `14` cảnh hành động Marvel & DC) |
| **Kiến trúc Adapter** | **Rank-64 `DoRA` + `rsLoRA` + `FP32 EMA (0.996)`** trên **213 lớp Linear** → **`852` safetensors keys** (`315.02M` FP32 params) |
| **Dung lượng & Mã băm SHA-256** | **`600.95 MiB` (`630,142,458` bytes)** · `SHA-256: ea17de6739cc286b3d22b110f314fcd33597a89e780ae9967fc156dcf5533d47` |
| **Số bước & Độ hội tụ âm thanh** | **420 steps × `grad_accum = 2` (`840` lượt cập nhật)** · `loss_audio` giảm **~79%** (từ `0.5053` xuống `0.1056 – 0.1795`) |
| **VRAM đỉnh thực tế** | **`55.10 GB / 97.9 GB`** (Full BF16 33B AV-DiT + 73-frame Speech + `<Audio 1>` Reference Latents) |
| **Kiểm chứng `LoraLoaderModelOnly`** | **Patched `213/213` lớp thành công 100%** trên CUDA (`qkv_proj ΔL2=1.9145`, `audio_patch_proj ΔL2=0.3122`, `audio_out ΔL2=0.0714`), tự xả VRAM về **`691 MiB`** |

---

## Cách dùng Bản Trọng Số `V3 Native Voice & Lip-Sync DoRA` trong ComfyUI

1. Tải **`minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors`** từ mục **Releases (`v3.0.0-voice-lipsync`)** vào `/content/ComfyUI/models/loras/`.
2. Gắn **`LoraLoaderModelOnly`** nối vào `minimax_h3_ref2va_pruned_bf16.safetensors` với `strength_model = 0.80 – 0.90`.
3. Trên node **`MiniMaxH3ReferenceToVideo`**:
   - Nối ảnh nhân vật vào `ref_images.ref_image_0` (`<Picture 1>`).
   - Nối file mẫu giọng sạch `4–6 giây` của diễn viên (qua node `LoadAudio`) vào `ref_audios.ref_audio_0` (`<Audio 1>`).
   - Viết câu thoại cần nhân vật nói vào trong dấu ngoặc kép kèm từ khóa kích hoạt:
     ```text
     marvel_dc_imax, marvel_voice_sync, Photorealistic 65mm IMAX live-action close-up of Tony Stark / Victor Von Doom (Robert Downey Jr.) from <Picture 1> speaking directly on camera in the authentic voice of <Audio 1> with natural synchronized lip articulation, saying: "This world belongs to Doom now, Logan."
     ```

---

## Cấu trúc thư mục

```text
minimax-h3-blackwell-lora/
├── configs/
│   ├── marvel_dc_v3_voice_lipsync_r64.yaml # Preset V3 Native Voice & Lip-Sync DoRA (213 layers / 852 keys)
│   ├── marvel_dc_cinema_ultra_r64.yaml     # Preset V2 Ultra Rank-64 DoRA hành động Marvel & DC
│   ├── youtube_character_ref2va.yaml       # Preset train Nhân vật & Trang phục cố định (Ref2VA)
│   └── youtube_cinematic_fl2va.yaml        # Preset train Phong cách điện ảnh IMAX 65mm (FL2VA)
├── minimax_h3_lora/
│   ├── __init__.py
│   ├── autograd_patch.py                   # Out-of-place AdaLN + PyTorch differentiable RMS-RoPE + 52-Block Checkpointing
│   ├── flow_loss.py                        # V3 5-Term Joint AV + Lip-Motion + Spatial + 40Hz Phoneme Articulation Loss
│   └── lora_network.py                     # V3 Bias-Exact DoRA + rsLoRA + FP32 EMA (213 lớp Linear -> 852 keys)
├── scripts/
│   ├── curate_v3_voice_lipsync_dataset.py  # Tách giọng Demucs + Chép thoại Whisper Large-v3-Turbo + Lọc khẩu hình Qwen2.5-VL
│   ├── curate_marvel_dc_dataset.py         # Tải trailer 1080p, cắt viền đen & lọc cảnh hành động Marvel/DC
│   ├── prepare_youtube_dataset.py          # Cắt cảnh từ thư mục video YouTube (.mp4) bất kỳ theo lưới 17k+5 @ 24fps
│   ├── cache_latents.py                    # Tiền mã hóa đa phương thức (<Picture 1> + <Audio 1> + Video/Audio VAE)
│   ├── train_lora.py                       # Vòng lặp huấn luyện V3 BF16 + Speech Oversampling + EMA + Auto-flush VRAM
│   ├── verify_comfyui_lora.py              # Kiểm định 852 keys & tính thử ma trận DoRA trên cả khối hình ảnh & âm thanh
│   └── colab_blackwell_quickstart.sh       # Chạy trọn gói bằng 1 lệnh duy nhất
└── requirements.txt
```

---

## Khôi Phục Toàn Bộ Dự Án & Huấn Luyện Nối Tiếp (`V3 -> V4`) Chỉ Bằng 1 Lệnh

Toàn bộ dữ liệu gốc (Dataset V2 + Dataset V3 + Kho Giọng Thật `<Audio 1>` + Kho Ảnh Nhân Vật `<Picture 1>`), trọng số V3 (`852` keys), lịch sử log (`training_logs/`) và runner sản xuất (`studio_runner/colab_remote_runner.py`) đều đã được sao lưu trọn vẹn trên GitHub & GitHub Releases. Trên bất kỳ máy chủ / Colab GPU 98GB mới nào sau này, chỉ cần chạy:

```bash
git clone https://github.com/prohacker20142015-png/minimax-h3-blackwell-lora.git
cd minimax-h3-blackwell-lora
bash scripts/restore_and_continue_training.sh
```

Hoặc truyền cờ `--resume-from` trực tiếp khi thêm nhân vật / giọng mới:

```bash
python3 scripts/train_lora.py \
  --config configs/marvel_dc_v4_continual_resume_r64.yaml \
  --resume-from /content/ComfyUI/models/loras/minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors
```

---

## Tự Huấn Luyện Lại Từ Đầu trên GPU 97.9 GB Blackwell

```bash
# 1. Tách giọng sạch Demucs + Chép lời thoại Whisper Large-v3-Turbo + Lọc khẩu hình Qwen2.5-VL
python3 scripts/curate_v3_voice_lipsync_dataset.py \
  --out-dir /content/work/marvel_dc_v3_voice/dataset

# 2. Tiền mã hóa Qwen3-VL-32B + Video VAE + Stereo 32kHz Audio VAE + Mẫu giọng <Audio 1>
python3 scripts/cache_latents.py \
  --comfy-dir /content/ComfyUI \
  --manifest /content/work/marvel_dc_v3_voice/dataset/manifest.jsonl \
  --cache-dir /content/work/marvel_dc_v3_voice/cache --overwrite

# 3. Huấn luyện V3 Native Voice & Lip-Sync DoRA (213 lớp Linear -> 852 keys)
python3 scripts/train_lora.py \
  --config configs/marvel_dc_v3_voice_lipsync_r64.yaml

# 4. Kiểm định nạp thực tế 213/213 lớp trên ComfyUI LoraLoaderModelOnly
python3 scripts/verify_comfyui_lora.py \
  --comfy-dir /content/ComfyUI \
  --unet-name minimax_h3_ref2va_pruned_bf16.safetensors \
  --lora-path /content/work/marvel_dc_v3_voice/outputs/minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors
```

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
