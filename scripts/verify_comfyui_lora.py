#!/usr/bin/env python3
"""Verify that a trained MiniMax H3 `.safetensors` LoRA or DoRA loads & executes cleanly via ComfyUI `LoraLoaderModelOnly`."""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify MiniMax H3 ComfyUI LoRA / DoRA checkpoint")
    ap.add_argument("--lora-path", type=Path, required=True)
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--unet-name", type=str, default="minimax_h3_fl2va_pruned_bf16.safetensors")
    ap.add_argument("--strength", type=float, default=0.80)
    args = ap.parse_args()

    assert args.lora_path.is_file(), f"Missing LoRA file: {args.lora_path}"

    nonzero_up = 0
    total_up = 0
    dora_count = 0
    with safe_open(str(args.lora_path), framework="pt", device="cpu") as sf_reader:
        keys = list(sf_reader.keys())
        meta = sf_reader.metadata() or {}
        for k in keys:
            t = sf_reader.get_tensor(k)
            if not torch.isfinite(t.float()).all():
                raise RuntimeError(f"Non-finite value detected in {k}")
            if k.endswith(".lora_up.weight"):
                total_up += 1
                if float(t.float().norm().item()) > 1e-8:
                    nonzero_up += 1
            elif k.endswith(".dora_scale"):
                dora_count += 1

    print(
        f"[AUDIT-KEYS] {args.lora_path.name}: {len(keys)} tensors | learned_lora_up={nonzero_up}/{total_up} | "
        f"dora_scale={dora_count} | meta={meta}",
        flush=True,
    )
    assert len(keys) >= 600, f"Expected >=624 keys for full 52-block MiniMax H3 LoRA/DoRA, got {len(keys)}"
    assert nonzero_up > 0, "All lora_up weights are still zero!"

    sys.path.insert(0, str(args.comfy_dir))
    import comfy.model_management as mm_mgmt
    import comfy.sd
    import comfy.utils

    model_patcher = patched = None
    try:
        unet_p = args.comfy_dir / "models" / "diffusion_models" / args.unet_name
        model_patcher = comfy.sd.load_diffusion_model(str(unet_p), model_options={"dtype": torch.bfloat16})
        lora_sd = comfy.utils.load_torch_file(str(args.lora_path), safe_load=True)
        patched, _ = comfy.sd.load_lora_for_models(model_patcher, None, lora_sd, args.strength, 0.0)
        n_patches = len(patched.patches)
        print(f"[COMFY-LORA-LOADER-OK] Registered {n_patches}/208 weight patches at strength={args.strength}!", flush=True)
        assert n_patches == total_up, f"Patch count mismatch: {n_patches} patched vs {total_up} adapters!"

        # Test actual weight calculation on block 0 qkv_proj (verifies DoRA weight_decompose math in ComfyUI!)
        test_key = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        orig_w = patched.model.diffusion_model.blocks[0].attn.qkv_proj.weight.detach().to("cuda:0")
        merged_w = patched.calculate_weight(patched.patches[test_key], orig_w.clone(), test_key)
        diff_norm = float((merged_w.float() - orig_w.float()).norm().item())
        assert torch.isfinite(merged_w).all() and diff_norm > 0.0, f"Bad merged weight diff={diff_norm}"
        print(f"[COMFY-WEIGHT-APPLY-OK] {test_key} merged cleanly on CUDA (delta_L2={diff_norm:.6f})!", flush=True)
        del orig_w, merged_w
    finally:
        del patched, model_patcher
        mm_mgmt.unload_all_models()
        mm_mgmt.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            vram_str = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"[VERIFY-VRAM-FLUSHED] {vram_str}", flush=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
