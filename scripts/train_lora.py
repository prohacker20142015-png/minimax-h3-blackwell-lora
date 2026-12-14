#!/usr/bin/env python3
"""Stage 2 of 2 on 97.9 GB Blackwell: Train V3 Native Voice & Lip-Sync BF16 DoRA / rsLoRA + EMA on MiniMax H3 33B AV-DiT.

V3 Native Voice & Lip-Sync Capabilities:
  - 213 Injected Linear Layers (852 safetensors DoRA keys) including `condition_proj`, `audio_patch_proj`,
    `video_patch_proj`, `final_layer.audio_out`, `final_layer.video_out`, `token_refiner`, and all 50 DiT blocks
  - Multimodal `<Picture 1> + <Audio 1>` Reference-Voice & Verbatim Transcript Conditioning (`cond_audio_latents`)
  - Dual-Mode Voice Dropout (`voice_ref_dropout_prob=0.18`): learns BOTH `<Audio 1>` zero-shot voice cloning
    AND `<Picture 1>` character-memorized voice timbre + lip synchronization
  - 5-Term Shifted Rectified Flow + 40Hz Stereo Speech-Articulation + Lip-Motion + Spatial Detail Loss
  - Automatic VRAM flush back to < 1 GB upon exit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from minimax_h3_lora import (
    LoRAEMA,
    MiniMaxH3LoRANetwork,
    compute_joint_av_flow_loss,
    enable_autograd_and_checkpointing,
    export_comfyui_lora_safetensors,
)


def build_payload_from_bundle(
    bundle: Dict,
    device: torch.device,
    drop_cond: bool = False,
    drop_audio_ref: bool = False,
) -> Tuple[torch.Tensor, Dict]:
    if drop_cond:
        return bundle["uncond_context"], {}

    if drop_audio_ref and bundle.get("qwen_img_only_context") is not None:
        ctx = bundle["qwen_img_only_context"]
        tags = bundle.get("qwen_img_only_tags")
        refs_meta = [r for r in bundle.get("refs_meta", []) if r.get("kind") != "audio"]
        cond_a = []
    else:
        ctx = bundle["qwen_context"]
        tags = bundle.get("text_token_tags")
        refs_meta = list(bundle.get("refs_meta", []))
        cond_a = [z.to(device=device, dtype=torch.float32) for z in bundle.get("cond_audio_latents", [])]

    payload: Dict = {}
    if tags is not None:
        payload["text_token_tags"] = tags

    cond_v = [z.to(device=device, dtype=torch.float32) for z in bundle.get("cond_video_latents", [])]
    if cond_v:
        payload["cond_video_latents"] = cond_v
    if cond_a:
        payload["cond_audio_latents"] = cond_a

    if bundle.get("keyframes_meta"):
        kfs = []
        for kf, lat in zip(bundle["keyframes_meta"], cond_v[: len(bundle["keyframes_meta"])]):
            kfs.append({"resolved_frame_index": int(kf["resolved_frame_index"]), "latent": lat})
        payload["keyframes"] = kfs
    if refs_meta:
        payload["refs"] = refs_meta
    return ctx, payload


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.12) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return base_lr
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def load_config_with_overrides(args: argparse.Namespace) -> Dict:
    cfg = {
        "comfy_dir": "/content/ComfyUI",
        "unet_name": "minimax_h3_ref2va_pruned_bf16.safetensors",
        "cache_dir": "",
        "output_dir": "./outputs/marvel_dc_v3_voice",
        "output_name": "minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16",
        "trigger_word": "marvel_dc_imax",
        "rank": 64,
        "alpha": 32.0,
        "dropout": 0.02,
        "use_dora": True,
        "use_rslora": True,
        "ema_decay": 0.996,
        "include_token_refiner": True,
        "include_io_heads": True,
        "lr": 8.5e-5,
        "weight_decay": 0.01,
        "max_steps": 420,
        "warmup_steps": 28,
        "grad_accum_steps": 2,
        "max_grad_norm": 1.0,
        "caption_dropout_prob": 0.05,
        "fl2va_keyframe_dropout_prob": 0.15,
        "voice_ref_dropout_prob": 0.18,
        "audio_loss_weight": 0.95,
        "audio_temporal_weight": 0.35,
        "temporal_motion_weight": 0.18,
        "spatial_detail_weight": 0.10,
        "use_timestep_weighting": True,
        "huber_delta": 0.5,
        "shift_video": 12.0,
        "shift_audio": 3.0,
        "logit_mean": 0.0,
        "logit_std": 1.0,
        "save_every": 140,
        "seed": 42,
        "resume_from": "",
        "install_to_comfy": True,
    }
    if args.config and args.config.is_file():
        loaded = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        cfg.update(loaded)
    for k, v in vars(args).items():
        if k != "config" and v is not None:
            cfg[k] = v
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Train V3 Native Voice & Lip-Sync DoRA on MiniMax H3 33B DiT (97.9 GB Blackwell)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--comfy-dir", type=str, default=None)
    ap.add_argument("--unet-name", type=str, default=None)
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--output-name", type=str, default=None)
    ap.add_argument("--trigger-word", type=str, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--use-dora", dest="use_dora", action="store_true", default=None)
    ap.add_argument("--no-dora", dest="use_dora", action="store_false")
    ap.add_argument("--use-rslora", dest="use_rslora", action="store_true", default=None)
    ap.add_argument("--no-rslora", dest="use_rslora", action="store_false")
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--fixed-u", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume-from", dest="resume_from", type=str, default=None, help="Path to existing V2/V3 .safetensors DoRA/LoRA to continue training from")
    args = ap.parse_args()

    cfg = load_config_with_overrides(args)
    comfy_dir = Path(cfg["comfy_dir"])
    cache_dir = Path(cfg["cache_dir"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(comfy_dir))
    import comfy.model_management as mm_mgmt
    import comfy.sd

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    index_p = cache_dir / "cache_index.json"
    if index_p.is_file():
        pt_files = [Path(item["pt_path"]) for item in json.loads(index_p.read_text(encoding="utf-8"))]
    else:
        pt_files = sorted(cache_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No cached .pt latent files found in {cache_dir}. Run cache_latents.py first.")

    bundles = [torch.load(str(p), map_location="cpu", weights_only=False) for p in pt_files]
    n_speech = sum(1 for b in bundles if b.get("has_speech") or b.get("cond_audio_latents"))
    print(f"[TRAIN-V3-INIT] Loaded {len(bundles)} cached AV bundles ({n_speech} direct speech/lip-sync bundles) from {cache_dir}", flush=True)

    unet_path = comfy_dir / "models" / "diffusion_models" / cfg["unet_name"]
    assert unet_path.is_file(), f"UNET checkpoint not found: {unet_path}"

    model_patcher = diffusion_model = lora_net = ema = optimizer = None
    t_start = time.time()
    try:
        try:
            import urllib.request

            urllib.request.urlopen(
                urllib.request.Request(
                    "http://127.0.0.1:8188/free",
                    data=b'{"unload_models": true, "free_memory": true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ),
                timeout=5,
            ).read()
            time.sleep(1.0)
        except Exception:
            pass

        device = torch.device("cuda:0")
        print(f"[TRAIN-V3-LOAD] Pinning full 33B AV-DiT ({unet_path.name}) in BF16 onto 97.9 GB {device}...", flush=True)
        model_patcher = comfy.sd.load_diffusion_model(str(unet_path), model_options={"dtype": torch.bfloat16})
        diffusion_model = model_patcher.model.diffusion_model.to(device)
        diffusion_model.eval()

        enable_autograd_and_checkpointing(diffusion_model, gradient_checkpointing=True)

        lora_net = MiniMaxH3LoRANetwork(
            diffusion_model=diffusion_model,
            rank=int(cfg["rank"]),
            alpha=float(cfg["alpha"]),
            dropout=float(cfg["dropout"]),
            use_dora=bool(cfg["use_dora"]),
            use_rslora=bool(cfg["use_rslora"]),
            include_token_refiner=bool(cfg["include_token_refiner"]),
            include_io_heads=bool(cfg.get("include_io_heads", True)),
            device=device,
        )
        trainable_params = lora_net.trainable_parameters()
        n_params = lora_net.num_trainable_params()
        keys_per_layer = 4 if cfg["use_dora"] else 3
        print(
            f"[V3-VOICE-INJECTED] {len(lora_net.adapters)} Linear layers ({len(lora_net.adapters)*keys_per_layer} safetensors keys) | "
            f"Rank={cfg['rank']} Alpha={cfg['alpha']} DoRA={cfg['use_dora']} rsLoRA={cfg['use_rslora']} IO_Heads={cfg.get('include_io_heads', True)} | "
            f"Trainable={n_params/1e6:.2f}M FP32 params",
            flush=True,
        )

        resume_from = str(cfg.get("resume_from") or "").strip()
        if resume_from:
            rp = Path(resume_from)
            assert rp.is_file(), f"--resume-from checkpoint not found: {rp}"
            n_loaded, n_tot = lora_net.load_from_comfyui_safetensors(str(rp))
            print(f"[RESUME-LOADED] Restored {n_loaded}/{n_tot} DoRA/LoRA layers from {rp} for continual fine-tuning!", flush=True)

        ema_decay = float(cfg.get("ema_decay", 0.0))
        if ema_decay > 0.0:
            ema = LoRAEMA(lora_net, decay=ema_decay)
            print(f"[EMA-ENABLED] Shadow FP32 EMA initialized (decay={ema_decay})", flush=True)

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(cfg["lr"]),
            betas=(0.9, 0.99),
            weight_decay=float(cfg["weight_decay"]),
            fused=torch.cuda.is_available(),
        )

        max_steps = int(cfg["max_steps"])
        grad_accum = max(1, int(cfg["grad_accum_steps"]))
        warmup_steps = int(cfg["warmup_steps"])
        base_lr = float(cfg["lr"])
        save_every = int(cfg["save_every"])
        fixed_u: Optional[float] = cfg.get("fixed_u", None)
        kf_drop_prob = float(cfg.get("fl2va_keyframe_dropout_prob", 0.15))
        vref_drop_prob = float(cfg.get("voice_ref_dropout_prob", 0.18))

        det_gen = torch.Generator(device=device)
        if fixed_u is not None:
            det_gen.manual_seed(seed)

        # Oversample direct speech/lip-sync clips 2x relative to pure action replay clips for rapid voice mastery!
        weighted_indices = []
        for idx_b, b in enumerate(bundles):
            weighted_indices.append(idx_b)
            if b.get("has_speech") or b.get("cond_audio_latents"):
                weighted_indices.append(idx_b)
        order = list(weighted_indices)
        cursor = 0

        log_path = out_dir / "training_log.jsonl"
        optimizer.zero_grad(set_to_none=True)

        for step in range(1, max_steps + 1):
            t_step = time.time()
            cur_lr = cosine_lr(step - 1, max_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            accum_loss = 0.0
            accum_v = 0.0
            accum_mot = 0.0
            accum_spa = 0.0
            accum_a = 0.0
            accum_at = 0.0

            for micro in range(grad_accum):
                if cursor >= len(order):
                    if fixed_u is None:
                        random.shuffle(order)
                    cursor = 0
                bundle = bundles[order[cursor]]
                cursor += 1

                drop_c = (fixed_u is None) and (random.random() < float(cfg["caption_dropout_prob"]))
                drop_kf = (fixed_u is None) and (not drop_c) and (random.random() < kf_drop_prob)
                drop_vref = (fixed_u is None) and (not drop_c) and (not drop_kf) and (random.random() < vref_drop_prob)

                if drop_c:
                    ctx, payload = bundle["uncond_context"], {}
                elif drop_kf and bundle.get("qwen_text_only_context") is not None:
                    ctx, payload = bundle["qwen_text_only_context"], {}
                else:
                    ctx, payload = build_payload_from_bundle(bundle, device=device, drop_cond=False, drop_audio_ref=drop_vref)

                if fixed_u is not None:
                    det_gen.manual_seed(seed + micro)
                    gen_arg = det_gen
                else:
                    gen_arg = None

                loss, metrics = compute_joint_av_flow_loss(
                    diffusion_model=diffusion_model,
                    z_video_clean=bundle["z_video"],
                    z_audio_clean=bundle["z_audio"],
                    qwen_context=ctx,
                    minimax_payload=payload,
                    shift_video=float(cfg["shift_video"]),
                    shift_audio=float(cfg["shift_audio"]),
                    audio_loss_weight=float(cfg["audio_loss_weight"]),
                    audio_temporal_weight=float(cfg.get("audio_temporal_weight", 0.35)),
                    temporal_motion_weight=float(cfg["temporal_motion_weight"]),
                    spatial_detail_weight=float(cfg["spatial_detail_weight"]),
                    use_timestep_weighting=bool(cfg["use_timestep_weighting"]),
                    huber_delta=float(cfg["huber_delta"]),
                    logit_mean=float(cfg["logit_mean"]),
                    logit_std=float(cfg["logit_std"]),
                    fixed_u=fixed_u,
                    noise_generator=gen_arg,
                )
                (loss / float(grad_accum)).backward()
                accum_loss += metrics["loss"] / float(grad_accum)
                accum_v += metrics["loss_video"] / float(grad_accum)
                accum_mot += metrics["loss_motion"] / float(grad_accum)
                accum_spa += metrics["loss_spatial"] / float(grad_accum)
                accum_a += metrics["loss_audio"] / float(grad_accum)
                accum_at += metrics["loss_audio_temporal"] / float(grad_accum)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg["max_grad_norm"])).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(lora_net)

            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            dt = time.time() - t_step
            rec_log = {
                "step": step,
                "max_steps": max_steps,
                "loss": round(accum_loss, 6),
                "loss_video": round(accum_v, 6),
                "loss_motion": round(accum_mot, 6),
                "loss_spatial": round(accum_spa, 6),
                "loss_audio": round(accum_a, 6),
                "loss_audio_temporal": round(accum_at, 6),
                "grad_norm": round(grad_norm, 5),
                "lr": round(cur_lr, 8),
                "peak_vram_gb": round(peak_gb, 2),
                "step_sec": round(dt, 2),
            }
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec_log) + "\n")

            if step == 1 or step % 5 == 0 or step == max_steps:
                print(
                    f"[STEP {step:04d}/{max_steps:04d}] loss={accum_loss:.4f} (vid={accum_v:.4f} mot={accum_mot:.4f} "
                    f"aud={accum_a:.4f} aud_dt={accum_at:.4f}) grad={grad_norm:.3f} lr={cur_lr:.2e} "
                    f"VRAM={peak_gb:.2f}GB ({dt:.2f}s)",
                    flush=True,
                )

            if save_every > 0 and step % save_every == 0 and step < max_steps:
                ckpt_p = out_dir / f"{cfg['output_name']}_step{step:04d}.safetensors"
                export_comfyui_lora_safetensors(
                    lora_net,
                    str(ckpt_p),
                    metadata={"step": str(step), "trigger_word": str(cfg["trigger_word"]), "version": "V3-Voice-LipSync"},
                )
                print(f"  [CKPT-SAVED] {ckpt_p}", flush=True)

        final_p = out_dir / f"{cfg['output_name']}.safetensors"
        backup_raw = None
        if ema is not None:
            backup_raw = ema.copy_to(lora_net)
        n_keys = export_comfyui_lora_safetensors(
            lora_net,
            str(final_p),
            metadata={
                "step": str(max_steps),
                "trigger_word": str(cfg["trigger_word"]),
                "ema_exported": str(ema is not None),
                "version": "V3.0.0-Marvel-DC-Voice-LipSync-Ultra-DoRA",
            },
        )
        if ema is not None and backup_raw is not None:
            ema.restore(lora_net, backup_raw)

        sz_mb = final_p.stat().st_size / (1024 * 1024)
        print(
            f"[TRAIN-V3-COMPLETE] Exported {final_p} ({sz_mb:.2f} MiB, {n_keys} keys) in {(time.time()-t_start)/60.0:.2f} min!",
            flush=True,
        )

        if bool(cfg.get("install_to_comfy", True)):
            loras_dir = comfy_dir / "models" / "loras"
            loras_dir.mkdir(parents=True, exist_ok=True)
            dst_p = loras_dir / final_p.name
            shutil.copy2(final_p, dst_p)
            print(f"[INSTALLED-TO-COMFYUI] {dst_p}", flush=True)
    finally:
        del optimizer, ema, lora_net, diffusion_model, model_patcher
        mm_mgmt.unload_all_models()
        mm_mgmt.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            vram_s = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], text=True
            ).strip()
            print(f"[TRAIN-VRAM-FLUSHED] {vram_s}", flush=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
