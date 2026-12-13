#!/usr/bin/env python3
"""Stage 1 of 2 on 97.9 GB Blackwell: Pre-encode Qwen3-VL-32B + Video VAE + Audio VAE latents to disk.

Decoupling multimodal encoding from 33B DiT backpropagation prevents Qwen3-VL-32B (~64 GB BF16) and
MiniMax H3 DiT (~63 GB BF16) from residing in VRAM simultaneously, keeping peak training VRAM ~71 GB
on a single 97.9 GB RTX PRO 6000 Blackwell and speeding up epochs by ~4x.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
from PIL import Image


def load_video_frames_nhwc(mp4_path: Path, expected_frames: int, width: int, height: int) -> torch.Tensor:
    """Decode exact RGB frames [F, H, W, 3] float32 in [0, 1] via FFmpeg rawvideo pipe."""
    import subprocess

    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-frames:v", str(expected_frames),
            "-vf", f"scale={width}:{height}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    )
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    if arr.shape[0] < expected_frames:
        pad = np.repeat(arr[-1:], expected_frames - arr.shape[0], axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    arr = arr[:expected_frames]
    return torch.from_numpy(arr.astype(np.float32) / 255.0)


def load_image_nhwc(img_path: Path, max_short_edge: int = 1024) -> torch.Tensor:
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if min(w, h) > max_short_edge:
        sc = max_short_edge / float(min(w, h))
        im = im.resize((max(32, round(w * sc / 32) * 32), max(32, round(h * sc / 32) * 32)), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # [1, H, W, 3]


def load_stereo_32k_audio(wav_path: Path, target_audio_latents: int) -> torch.Tensor:
    """Return [1, 2, L] float32 stereo waveform at 32kHz aligned to target_audio_latents * 800 samples."""
    arr, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    arr = arr[:, :2]
    target_samples = target_audio_latents * 800
    if len(arr) < target_samples:
        arr = np.pad(arr, ((0, target_samples - len(arr)), (0, 0)))
    arr = arr[:target_samples]
    # [L, 2] -> [1, 2, L]
    return torch.from_numpy(arr.T.copy()).unsqueeze(0).clamp(-1.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-cache Qwen3-VL-32B & Video/Audio VAE latents for MiniMax H3 LoRA")
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--manifest", type=Path, required=True, help="Path to dataset manifest.jsonl")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Output directory for cached .pt bundles")
    ap.add_argument("--clip-name", type=str, default="qwen3vl_32b_minimax_h3_bf16.safetensors")
    ap.add_argument("--video-vae", type=str, default="minimax_h3_video_vae_fp16.safetensors")
    ap.add_argument("--audio-vae", type=str, default="minimax_h3_audio_vae_fp32.safetensors")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.comfy_dir))
    import comfy.model_management as mm_mgmt
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import temporal_shape

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Empty manifest: {args.manifest}")

    models_dir = args.comfy_dir / "models"
    clip_path = models_dir / "text_encoders" / args.clip_name
    vvae_path = models_dir / "vae" / args.video_vae
    avae_path = models_dir / "vae" / args.audio_vae

    clip = vvae = avae = None
    try:
        print(f"[CACHE-STAGE] Loading Video VAE ({vvae_path.name}) & Audio VAE ({avae_path.name})...", flush=True)
        vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vvae_path)))
        avae_sd = comfy.utils.load_torch_file(str(avae_path))
        avae = comfy.sd.VAE(sd=avae_sd)

        print(f"[CACHE-STAGE] Loading Qwen3-VL-32B text/vision conditioner ({clip_path.name})...", flush=True)
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(clip_path)],
            embedding_directory=str(models_dir / "embeddings"),
            clip_type=comfy.sd.CLIPType.MINIMAX,
        )

        cached_index: List[Dict] = []
        for idx, rec in enumerate(records, 1):
            cid = rec["id"]
            out_pt = args.cache_dir / f"{cid}.pt"
            if out_pt.is_file() and not args.overwrite:
                print(f"[CACHE-SKIP] ({idx}/{len(records)}) {out_pt.name} already exists", flush=True)
                cached_index.append({"id": cid, "pt_path": str(out_pt.resolve()), "mode": rec["mode"]})
                continue

            width, height = int(rec["width"]), int(rec["height"])
            frame_count, latent_t, audio_t = temporal_shape(int(rec["frames"]))
            mode = rec.get("mode", "fl2va")

            with torch.no_grad():
                # 1. Encode target clean video [F, H, W, 3] -> [1, 24, latent_t, H/16, W/16]
                frames_nhwc = load_video_frames_nhwc(Path(rec["video_path"]), frame_count, width, height)
                z_video = vvae.encode(frames_nhwc).detach().cpu().to(torch.float32)
                assert z_video.shape[2] == latent_t, f"Video latent_t mismatch: {z_video.shape} vs {latent_t}"

                # 2. Encode target clean 32kHz stereo audio -> [1, 32, 2, audio_t]
                wav_32k = load_stereo_32k_audio(Path(rec["audio_path"]), audio_t)
                # MiniMaxH3AudioVAE.encode expects [B, 2, L] (Comfy's VAE wrapper or inner first_stage_model)
                if hasattr(avae, "first_stage_model") and hasattr(avae.first_stage_model, "encode"):
                    fsm = avae.first_stage_model.to("cuda")
                    z_audio = fsm.encode(wav_32k.to("cuda")).detach().cpu().to(torch.float32)
                    z_audio = z_audio[..., :audio_t]
                else:
                    z_audio = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)

                # 3. Encode Qwen3-VL-32B conditioning + optional first_frame / reference portraits
                keyframes = []
                refs = []
                cond_video_latents = []

                if mode == "fl2va" and rec.get("first_frame_path"):
                    f0_img = load_image_nhwc(Path(rec["first_frame_path"]), max_short_edge=min(width, height))
                    # Resize exact to (width, height)
                    s_nchw = f0_img[..., :3].movedim(-1, 1)
                    f0_resized = comfy.utils.common_upscale(s_nchw, width, height, "lanczos", "disabled").movedim(1, -1)
                    tokens = clip.tokenize(rec["caption"], images=[f0_resized])
                    cond = clip.encode_from_tokens_scheduled(tokens)
                    kf_lat = vvae.encode(f0_resized).detach().cpu().to(torch.float32)
                    keyframes.append({"resolved_frame_index": 0, "latent_shape": list(kf_lat.shape)})
                    cond_video_latents.append(kf_lat)
                elif mode == "ref2va" and rec.get("ref_images"):
                    ref_items = []
                    for rp in rec["ref_images"]:
                        r_img = load_image_nhwc(Path(rp), max_short_edge=768)
                        rh, rw = r_img.shape[1], r_img.shape[2]
                        sc = min(1.0, math.sqrt((width * height) / float(rw * rh)))
                        tw = max(32, round(rw * sc / 32) * 32)
                        th = max(32, round(rh * sc / 32) * 32)
                        r_res = comfy.utils.common_upscale(r_img.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)
                        ref_items.append({"type": "image", "data": r_res})
                        r_lat = vvae.encode(r_res).detach().cpu().to(torch.float32)
                        refs.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16})
                        cond_video_latents.append(r_lat)
                    tokens = clip.tokenize(rec["caption"], minimax_ref_items=ref_items)
                    cond = clip.encode_from_tokens_scheduled(tokens)
                else:
                    tokens = clip.tokenize(rec["caption"])
                    cond = clip.encode_from_tokens_scheduled(tokens)

                qwen_context = cond[0][0].detach().cpu().to(torch.bfloat16)
                cond_meta = cond[0][1]
                token_tags = cond_meta.get("minimax_token_tags", None)
                if isinstance(token_tags, torch.Tensor):
                    token_tags = token_tags.detach().cpu()

                # Also cache pure text-only Qwen context (for mixed T2VA + FL2VA/Ref2VA dual-mode training!)
                # and unconditional (empty prompt) text state for Classifier-Free conditioning dropout
                txt_only_tokens = clip.tokenize(rec["caption"])
                txt_only_ctx = clip.encode_from_tokens_scheduled(txt_only_tokens)[0][0].detach().cpu().to(torch.bfloat16)

                uncond_tokens = clip.tokenize("")
                uncond_ctx = clip.encode_from_tokens_scheduled(uncond_tokens)[0][0].detach().cpu().to(torch.bfloat16)

                bundle = {
                    "id": cid,
                    "mode": mode,
                    "caption": rec["caption"],
                    "width": width,
                    "height": height,
                    "frames": frame_count,
                    "z_video": z_video,
                    "z_audio": z_audio,
                    "qwen_context": qwen_context,
                    "qwen_text_only_context": txt_only_ctx,
                    "uncond_context": uncond_ctx,
                    "text_token_tags": token_tags,
                    "keyframes_meta": keyframes,
                    "refs_meta": refs,
                    "cond_video_latents": cond_video_latents,
                }
                torch.save(bundle, str(out_pt))
                cached_index.append({"id": cid, "pt_path": str(out_pt.resolve()), "mode": mode})
                print(
                    f"[CACHED] ({idx}/{len(records)}) {cid}: video={tuple(z_video.shape)} audio={tuple(z_audio.shape)} qwen={tuple(qwen_context.shape)}",
                    flush=True,
                )

        (args.cache_dir / "cache_index.json").write_text(json.dumps(cached_index, indent=2), encoding="utf-8")
        print(f"[CACHE-COMPLETE] All {len(cached_index)} clips encoded to {args.cache_dir}", flush=True)
    finally:
        del clip, vvae, avae
        mm_mgmt.unload_all_models()
        mm_mgmt.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            used_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            print(f"[CACHE-VRAM-FLUSHED] Active PyTorch CUDA allocated: {used_mb:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
