#!/usr/bin/env python3
"""Stage 1 of 2 on 97.9 GB Blackwell (V3 Native Voice & Lip-Sync):
Pre-encode Qwen3-VL-32B + Video VAE + Stereo Audio VAE + <Picture i> + <Audio j> reference voice latents to disk.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
from PIL import Image


def load_video_frames_nhwc(mp4_path: Path, expected_frames: int, width: int, height: int) -> torch.Tensor:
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
    return torch.from_numpy(arr).unsqueeze(0)


def load_stereo_32k_waveform(wav_path: Path, target_samples: Optional[int] = None, max_seconds: float = 8.0) -> torch.Tensor:
    """Decode any audio file via FFmpeg at exact 32kHz Stereo float32 -> [1, 2, L]."""
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(wav_path),
            "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
    if target_samples is not None:
        if len(arr) < target_samples:
            arr = np.pad(arr, ((0, target_samples - len(arr)), (0, 0)))
        arr = arr[:target_samples]
    else:
        max_len = int(max_seconds * 32000)
        arr = arr[:max_len]
        # Align to 800-sample (40Hz @ 32kHz) latent stride
        rem = len(arr) % 800
        if rem != 0:
            arr = np.pad(arr, ((0, 800 - rem), (0, 0)))
        if len(arr) < 800:
            arr = np.zeros((800, 2), dtype=np.float32)
    return torch.from_numpy(arr.T.copy()).unsqueeze(0).clamp(-1.0, 1.0)


def encode_audio_latent(avae, wav_1_2_L: torch.Tensor, max_t: Optional[int] = None) -> torch.Tensor:
    """Encode [1, 2, L] 32kHz stereo waveform into [1, 32, 2, T_a] float32 latent matching nodes_minimax_h3._encode_ref_audio."""
    try:
        # ComfyUI Audio VAE wrapper expects [B, L, C] (`waveform.movedim(1, -1)`)
        z = avae.encode(wav_1_2_L.movedim(1, -1)).detach().cpu().to(torch.float32)
    except Exception:
        fsm = avae.first_stage_model.to("cuda")
        z = fsm.encode(wav_1_2_L.to("cuda")).detach().cpu().to(torch.float32)
    if max_t is not None:
        if z.shape[-1] < max_t:
            z = torch.nn.functional.pad(z, (0, max_t - z.shape[-1]))
        z = z[..., :max_t]
    return z


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-cache V3 Qwen3-VL-32B & Video/Audio/<Audio 1> latents for MiniMax H3 DoRA")
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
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
        print(f"[CACHE-V3] Loading Video VAE ({vvae_path.name}) & Audio VAE ({avae_path.name})...", flush=True)
        vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vvae_path)))
        avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(avae_path)))

        print(f"[CACHE-V3] Loading Qwen3-VL-32B multimodal conditioner ({clip_path.name})...", flush=True)
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(clip_path)],
            embedding_directory=str(models_dir / "embeddings"),
            clip_type=comfy.sd.CLIPType.MINIMAX,
        )

        uncond_tokens = clip.tokenize("")
        uncond_ctx = clip.encode_from_tokens_scheduled(uncond_tokens)[0][0].detach().cpu().to(torch.bfloat16)

        cached_index: List[Dict] = []
        for idx, rec in enumerate(records, 1):
            cid = rec["id"]
            out_pt = args.cache_dir / f"{cid}.pt"
            if out_pt.is_file() and not args.overwrite:
                print(f"[CACHE-SKIP] ({idx}/{len(records)}) {out_pt.name} already exists", flush=True)
                cached_index.append({"id": cid, "pt_path": str(out_pt.resolve()), "mode": rec.get("mode", "ref2va")})
                continue

            width, height = int(rec["width"]), int(rec["height"])
            frame_count, latent_t, audio_t = temporal_shape(int(rec["frames"]))
            mode = rec.get("mode", "ref2va")

            with torch.no_grad():
                # 1. Target clean video [1, 24, latent_t, H/16, W/16]
                frames_nhwc = load_video_frames_nhwc(Path(rec["video_path"]), frame_count, width, height)
                z_video = vvae.encode(frames_nhwc).detach().cpu().to(torch.float32)
                assert z_video.shape[2] == latent_t, f"Video latent_t mismatch: {z_video.shape} vs {latent_t}"

                # 2. Target clean 32kHz stereo speech/SFX audio [1, 32, 2, audio_t]
                wav_target = load_stereo_32k_waveform(Path(rec["audio_path"]), target_samples=audio_t * 800)
                z_audio = encode_audio_latent(avae, wav_target, max_t=audio_t)

                keyframes = []
                refs = []
                kf_video_latents = []
                ref_video_latents = []
                cond_audio_latents = []

                # Optional Frame-0 Keyframe guide (supports both FL2VA and Triple-Locked Ref2VA + AddGuide!)
                if rec.get("first_frame_path") and Path(rec["first_frame_path"]).is_file() and (mode == "fl2va" or rec.get("use_frame0_guide", False)):
                    f0_img = load_image_nhwc(Path(rec["first_frame_path"]), max_short_edge=min(width, height))
                    f0_res = comfy.utils.common_upscale(f0_img[..., :3].movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
                    kf_lat = vvae.encode(f0_res).detach().cpu().to(torch.float32)
                    keyframes.append({"resolved_frame_index": 0, "latent_shape": list(kf_lat.shape)})
                    kf_video_latents.append(kf_lat)

                if mode == "ref2va":
                    ref_items = []
                    # Fixed MiniMaxH3ReferenceToVideo order: images (<Picture i>) first, then standalone audios (<Audio j>)
                    for rp in rec.get("ref_images", []):
                        r_img = load_image_nhwc(Path(rp), max_short_edge=768)
                        rh, rw = r_img.shape[1], r_img.shape[2]
                        sc = min(1.0, math.sqrt((width * height) / float(rw * rh)))
                        tw = max(32, round(rw * sc / 32) * 32)
                        th = max(32, round(rh * sc / 32) * 32)
                        r_res = comfy.utils.common_upscale(r_img.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)
                        ref_items.append({"type": "image", "data": r_res})
                        r_lat = vvae.encode(r_res).detach().cpu().to(torch.float32)
                        refs.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16})
                        ref_video_latents.append(r_lat)

                    # Also encode image-only Qwen context (for voice_ref_dropout so character face alone also recalls voice!)
                    img_only_ctx = None
                    img_only_tags = None
                    if ref_items and rec.get("ref_audios"):
                        caption_no_audio_tag = rec.get("caption_no_audio_ref") or rec["caption"].replace(" in the authentic voice of <Audio 1>", "")
                        tok_img_only = clip.tokenize(caption_no_audio_tag, minimax_ref_items=list(ref_items))
                        c_img = clip.encode_from_tokens_scheduled(tok_img_only)
                        img_only_ctx = c_img[0][0].detach().cpu().to(torch.bfloat16)
                        img_only_tags = c_img[0][1].get("minimax_token_tags")
                        if isinstance(img_only_tags, torch.Tensor):
                            img_only_tags = img_only_tags.detach().cpu()

                    for ap_str in rec.get("ref_audios", []):
                        ap_p = Path(ap_str)
                        if ap_p.is_file():
                            ref_items.append({"type": "audio"})
                            ref_wav = load_stereo_32k_waveform(ap_p, target_samples=None, max_seconds=5.5)
                            z_ref_a = encode_audio_latent(avae, ref_wav, max_t=None)
                            refs.append({"kind": "audio", "ref_audio_t": int(z_ref_a.shape[-1])})
                            cond_audio_latents.append(z_ref_a)

                    tokens = clip.tokenize(rec["caption"], minimax_ref_items=ref_items if ref_items else None)
                    cond = clip.encode_from_tokens_scheduled(tokens)
                elif mode == "fl2va" and kf_video_latents:
                    f0_img = load_image_nhwc(Path(rec["first_frame_path"]), max_short_edge=min(width, height))
                    f0_res = comfy.utils.common_upscale(f0_img[..., :3].movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
                    tokens = clip.tokenize(rec["caption"], images=[f0_res])
                    cond = clip.encode_from_tokens_scheduled(tokens)
                    img_only_ctx = None
                    img_only_tags = None
                else:
                    tokens = clip.tokenize(rec["caption"])
                    cond = clip.encode_from_tokens_scheduled(tokens)
                    img_only_ctx = None
                    img_only_tags = None

                qwen_context = cond[0][0].detach().cpu().to(torch.bfloat16)
                token_tags = cond[0][1].get("minimax_token_tags", None)
                if isinstance(token_tags, torch.Tensor):
                    token_tags = token_tags.detach().cpu()

                txt_caption = rec.get("caption_text_only") or rec["caption"]
                txt_only_tokens = clip.tokenize(txt_caption)
                txt_only_ctx = clip.encode_from_tokens_scheduled(txt_only_tokens)[0][0].detach().cpu().to(torch.bfloat16)

                # PackedLayout order matching comfy/model_base.py _cond_latents: keyframes first, then ref images!
                cond_video_latents = kf_video_latents + ref_video_latents

                bundle = {
                    "id": cid,
                    "mode": mode,
                    "has_speech": bool(rec.get("has_speech", False)),
                    "transcript": rec.get("transcript", ""),
                    "caption": rec["caption"],
                    "width": width,
                    "height": height,
                    "frames": frame_count,
                    "z_video": z_video,
                    "z_audio": z_audio,
                    "qwen_context": qwen_context,
                    "qwen_img_only_context": img_only_ctx,
                    "qwen_img_only_tags": img_only_tags,
                    "qwen_text_only_context": txt_only_ctx,
                    "uncond_context": uncond_ctx,
                    "text_token_tags": token_tags,
                    "keyframes_meta": keyframes,
                    "refs_meta": refs,
                    "cond_video_latents": cond_video_latents,
                    "cond_audio_latents": cond_audio_latents,
                }
                torch.save(bundle, str(out_pt))
                cached_index.append({"id": cid, "pt_path": str(out_pt.resolve()), "mode": mode, "has_speech": bool(rec.get("has_speech", False))})
                print(
                    f"[CACHED-V3] ({idx}/{len(records)}) {cid} [{mode}|speech={rec.get('has_speech', False)}]: "
                    f"vid={tuple(z_video.shape)} aud={tuple(z_audio.shape)} ref_aud={len(cond_audio_latents)}",
                    flush=True,
                )

        (args.cache_dir / "cache_index.json").write_text(json.dumps(cached_index, indent=2), encoding="utf-8")
        print(f"[CACHE-V3-COMPLETE] All {len(cached_index)} multimodal AV bundles encoded to {args.cache_dir}", flush=True)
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
