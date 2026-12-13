#!/usr/bin/env python3
"""Stage 2 of 2 on 97.9 GB Blackwell: Train Custom BF16 LoRA / DoRA on MiniMax H3 33B AV-DiT.

Memory Profile on NVIDIA RTX PRO 6000 Blackwell (97.9 GB VRAM):
  - Frozen MiniMax H3 33B DiT base weights (BF16):     ~63.2 GB
  - Trainable Rank-32 LoRA across all 208 Linear layers (~188M params FP32 + AdamW states): ~2.9 GB
  - Block-checkpointed BF16 activations (50 DiTBlocks): ~4.5 - 8.5 GB
  - Total Peak VRAM:                                   ~71 - 75 GB / 97.9 GB (100% single-GPU native BF16!)
  - Automatic VRAM flush back to < 1 GB upon exit.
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
from typing import Dict, List, Optional

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from minimax_h3_lora import (
    MiniMaxH3LoRANetwork,
    compute_joint_av_flow_loss,
    enable_autograd_and_checkpointing,
    export_comfyui_lora_safetensors,
)


def build_payload_from_bundle(bundle: Dict, device: torch.device, drop_cond: bool = False) -> Dict:
    if drop_cond:
        return {}
    payload: Dict = {}
    if bundle.get("text_token_tags") is not None:
        payload["text_token_tags"] = bundle["text_token_tags"]
    cond_v = [z.to(device=device, dtype=torch.float32) for z in bundle.get("cond_video_latents", [])]
    if cond_v:
        payload["cond_video_latents"] = cond_v
    if bundle.get("keyframes_meta"):
        kfs = []
        for kf, lat in zip(bundle["keyframes_meta"], cond_v):
            kfs.append({"resolved_frame_index": int(kf["resolved_frame_index"]), "latent": lat})
        payload["keyframes"] = kfs
    if bundle.get("refs_meta"):
        payload["refs"] = list(bundle["refs_meta"])
    return payload


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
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
        "unet_name": "minimax_h3_fl2va_pruned_bf16.safetensors",
        "cache_dir": "",
        "output_dir": "./outputs/my_youtube_lora",
        "output_name": "minimax_h3_youtube_custom_lora_bf16",
        "trigger_word": "yt_cinema_style",
        "rank": 32,
        "alpha": 32.0,
        "dropout": 0.0,
        "use_dora": False,
        "include_token_refiner": True,
        "lr": 1.0e-4,
        "weight_decay": 0.01,
        "max_steps": 400,
        "warmup_steps": 25,
        "grad_accum_steps": 2,
        "max_grad_norm": 1.0,
        "caption_dropout_prob": 0.05,
        "audio_loss_weight": 0.25,
        "shift_video": 12.0,
        "shift_audio": 3.0,
        "logit_mean": 0.0,
        "logit_std": 1.0,
        "save_every": 100,
        "seed": 42,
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
    ap = argparse.ArgumentParser(description="Train Custom LoRA/DoRA on MiniMax H3 33B DiT (97.9 GB Blackwell)")
    ap.add_argument("--config", type=Path, default=None, help="YAML training config path")
    ap.add_argument("--comfy-dir", type=str, default=None)
    ap.add_argument("--unet-name", type=str, default=None, help="minimax_h3_fl2va_pruned_bf16.safetensors or minimax_h3_ref2va_pruned_bf16.safetensors")
    ap.add_argument("--cache-dir", type=str, default=None, help="Directory with pre-cached .pt latent bundles")
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--output-name", type=str, default=None)
    ap.add_argument("--trigger-word", type=str, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--use-dora", action="store_true", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--fixed-u", type=float, default=None, help="Optional fixed flow time u in (0,1) for deterministic convergence smoke test")
    ap.add_argument("--seed", type=int, default=None)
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
    print(f"[TRAIN-INIT] Loaded {len(bundles)} cached AV+Qwen3VL bundles from {cache_dir}", flush=True)

    unet_path = comfy_dir / "models" / "diffusion_models" / cfg["unet_name"]
    assert unet_path.is_file(), f"UNET checkpoint not found: {unet_path}"

    model_patcher = diffusion_model = lora_net = optimizer = None
    t_start = time.time()
    try:
        # If a background ComfyUI server is holding VRAM, free its resident caches first
        try:
            import urllib.request

            req = urllib.request.Request(
                "http://127.0.0.1:8188/free",
                data=b'{"unload_models": true, "free_memory": true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5).read()
            time.sleep(1.0)
        except Exception:
            pass

        device = torch.device("cuda:0")
        print(f"[TRAIN-LOAD] Loading 33B DiT ({unet_path.name}) in BF16 onto {device}...", flush=True)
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
            include_token_refiner=bool(cfg["include_token_refiner"]),
            device=device,
        )
        trainable_params = lora_net.trainable_parameters()
        n_params = lora_net.num_trainable_params()
        print(
            f"[LORA-INJECTED] {len(lora_net.adapters)} Linear layers ({len(lora_net.adapters)*3} safetensors keys) | "
            f"Rank={cfg['rank']} Alpha={cfg['alpha']} DoRA={cfg['use_dora']} | Trainable={n_params/1e6:.2f}M params",
            flush=True,
        )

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

        det_gen = torch.Generator(device=device)
        if fixed_u is not None:
            det_gen.manual_seed(seed)

        log_path = out_dir / "training_log.jsonl"
        optimizer.zero_grad(set_to_none=True)

        for step in range(1, max_steps + 1):
            t_step = time.time()
            cur_lr = cosine_lr(step - 1, max_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            accum_loss = 0.0
            accum_v = 0.0
            accum_a = 0.0

            for micro in range(grad_accum):
                bundle = bundles[(step * grad_accum + micro) % len(bundles)]
                drop_c = (fixed_u is None) and (random.random() < float(cfg["caption_dropout_prob"]))
                ctx = bundle["uncond_context"] if drop_c else bundle["qwen_context"]
                payload = build_payload_from_bundle(bundle, device=device, drop_cond=drop_c)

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
                    logit_mean=float(cfg["logit_mean"]),
                    logit_std=float(cfg["logit_std"]),
                    fixed_u=fixed_u,
                    noise_generator=gen_arg,
                )
                (loss / float(grad_accum)).backward()
                accum_loss += metrics["loss"] / float(grad_accum)
                accum_v += metrics["loss_video"] / float(grad_accum)
                accum_a += metrics["loss_audio"] / float(grad_accum)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg["max_grad_norm"])).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            dt = time.time() - t_step
            rec_log = {
                "step": step,
                "max_steps": max_steps,
                "loss": round(accum_loss, 6),
                "loss_video": round(accum_v, 6),
                "loss_audio": round(accum_a, 6),
                "grad_norm": round(grad_norm, 6),
                "lr": round(cur_lr, 8),
                "peak_vram_gb": round(peak_gb, 2),
                "step_sec": round(dt, 2),
            }
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec_log) + "\n")

            print(
                f"[STEP {step:04d}/{max_steps:04d}] loss={accum_loss:.5f} (vid={accum_v:.5f}, aud={accum_a:.5f}) | "
                f"grad={grad_norm:.4f} | lr={cur_lr:.2e} | VRAM={peak_gb:.2f} GB | {dt:.2f}s",
                flush=True,
            )

            if save_every > 0 and step % save_every == 0 and step < max_steps:
                ckpt_p = out_dir / f"{cfg['output_name']}_step{step:04d}.safetensors"
                export_comfyui_lora_safetensors(
                    lora_net,
                    str(ckpt_p),
                    metadata={
                        "trigger_word": str(cfg["trigger_word"]),
                        "step": str(step),
                        "base_model": str(cfg["unet_name"]),
                    },
                )
                print(f"[CKPT-SAVED] {ckpt_p}", flush=True)

        final_lora_p = out_dir / f"{cfg['output_name']}.safetensors"
        n_keys = export_comfyui_lora_safetensors(
            lora_net,
            str(final_lora_p),
            metadata={
                "trigger_word": str(cfg["trigger_word"]),
                "steps": str(max_steps),
                "base_model": str(cfg["unet_name"]),
                "ss_training_comment": f"Trained on RTX PRO 6000 Blackwell 97.9GB | trigger={cfg['trigger_word']}",
            },
        )
        sz_mb = final_lora_p.stat().st_size / (1024 * 1024)
        print(f"[TRAIN-COMPLETE] Saved {final_lora_p} ({sz_mb:.2f} MiB, {n_keys} keys) in {(time.time()-t_start)/60.0:.2f} min!", flush=True)

        if cfg.get("install_to_comfy"):
            comfy_loras = comfy_dir / "models" / "loras"
            if comfy_loras.is_dir():
                dst_p = comfy_loras / final_lora_p.name
                shutil.copy2(final_lora_p, dst_p)
                print(f"[COMFY-INSTALLED] Installed directly to {dst_p}", flush=True)
    finally:
        try:
            if lora_net is not None:
                lora_net.adapters.clear()
                lora_net.adapter_modules.clear()
            if diffusion_model is not None:
                diffusion_model.to("cpu")
        except Exception:
            pass
        bundles.clear()
        del optimizer, lora_net, diffusion_model, model_patcher
        mm_mgmt.in_training = False
        mm_mgmt.unload_all_models()
        mm_mgmt.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        try:
            vram_str = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"[VRAM-AUTO-FLUSH] {vram_str}", flush=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
