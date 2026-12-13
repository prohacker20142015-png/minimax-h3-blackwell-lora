"""ComfyUI-compatible LoRA / DoRA network injector & exporter for MiniMax H3 33B DiT.

Targets the exact 208 Linear layers (50 main `blocks` + 2 `token_refiner.blocks` x 4 projections
`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` = 624 safetensors keys) consumed natively by
ComfyUI's `LoraLoaderModelOnly` node across both `minimax_h3_fl2va` and `minimax_h3_ref2va`.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

DEFAULT_TARGET_SUFFIXES: Tuple[str, ...] = (
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)


class LoRALinearAdapter(nn.Module):
    """Wraps a frozen ComfyUI `operations.Linear` layer with FP32-master-weight LoRA (or DoRA) adapters."""

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.use_dora = bool(use_dora)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Keep trainable LoRA weights in FP32 for crisp gradient accumulation even under tiny LRs;
        # cast on-the-fly to activation dtype (BF16) in forward() and export as BF16 in safetensors.
        self.lora_down = nn.Linear(in_features, self.rank, bias=False, device=device, dtype=torch.float32)
        self.lora_up = nn.Linear(self.rank, out_features, bias=False, device=device, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        if self.use_dora:
            with torch.no_grad():
                base_norm = base_layer.weight.detach().to(device=device, dtype=torch.float32).norm(p=2, dim=1)
            self.dora_mag = nn.Parameter(base_norm)
        else:
            self.register_parameter("dora_mag", None)

    @property
    def weight(self) -> torch.Tensor:
        # ComfyUI's `comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")` accesses `layer.weight` directly!
        # Expose the dynamic effective weight `W_base + scale * (lora_up @ lora_down)` so fused SwiGLU ops
        # backpropagate cleanly through `lora_up` and `lora_down`!
        base_w = self.base_layer.weight
        delta_w = (self.lora_up.weight @ self.lora_down.weight) * self.scale
        if not self.use_dora:
            return base_w.to(delta_w.device) + delta_w.to(base_w.dtype)
        merged = base_w.to(device=delta_w.device, dtype=torch.float32) + delta_w
        col_norm = merged.norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        scaled = merged * (self.dora_mag.unsqueeze(1) / col_norm)
        return scaled.to(base_w.dtype)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base_layer, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.use_dora:
            dx = self.drop(x)
            down_w = self.lora_down.weight.to(dtype=x.dtype, device=x.device)
            up_w = self.lora_up.weight.to(dtype=x.dtype, device=x.device)
            lora_out = F.linear(F.linear(dx, down_w), up_w) * self.scale
            return base_out + lora_out
        eff_w = self.weight.to(dtype=x.dtype, device=x.device)
        b = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, eff_w, b)


class MiniMaxH3LoRANetwork(nn.Module):
    """Manages all injected LoRA adapters across MiniMaxH3Model."""

    def __init__(
        self,
        diffusion_model: nn.Module,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        include_token_refiner: bool = True,
        target_blocks: Optional[Iterable[int]] = None,
        target_suffixes: Tuple[str, ...] = DEFAULT_TARGET_SUFFIXES,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.use_dora = bool(use_dora)
        self.adapters: Dict[str, LoRALinearAdapter] = {}

        allowed_blocks = set(target_blocks) if target_blocks is not None else None

        # 1. Inject into the 50 main DiT blocks (`blocks.0` .. `blocks.49`)
        for idx, blk in enumerate(diffusion_model.blocks):
            if allowed_blocks is not None and idx not in allowed_blocks:
                continue
            self._inject_into_block(blk, f"blocks.{idx}", target_suffixes, rank, alpha, dropout, use_dora, device)

        # 2. Inject into the 2 TokenRefiner blocks (`token_refiner.blocks.0..1`)
        if include_token_refiner and hasattr(diffusion_model, "token_refiner"):
            for idx, rblk in enumerate(diffusion_model.token_refiner.blocks):
                self._inject_into_block(
                    rblk, f"token_refiner.blocks.{idx}", target_suffixes, rank, alpha, dropout, use_dora, device
                )

        self.adapter_modules = nn.ModuleDict({k.replace(".", "__"): v for k, v in self.adapters.items()})

    def _inject_into_block(
        self,
        block: nn.Module,
        prefix: str,
        suffixes: Tuple[str, ...],
        rank: int,
        alpha: float,
        dropout: float,
        use_dora: bool,
        device: Optional[torch.device],
    ) -> None:
        for suf in suffixes:
            parent_name, attr_name = suf.split(".")
            parent_mod = getattr(block, parent_name, None)
            if parent_mod is None or not hasattr(parent_mod, attr_name):
                continue
            base_lin = getattr(parent_mod, attr_name)
            if isinstance(base_lin, LoRALinearAdapter):
                continue
            out_f, in_f = base_lin.weight.shape
            dev = device if device is not None else base_lin.weight.device
            adapter = LoRALinearAdapter(
                base_layer=base_lin,
                in_features=in_f,
                out_features=out_f,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                use_dora=use_dora,
                device=dev,
            )
            # Notice: ComfyUI's `MLP.forward` calls `comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")`.
            # Checking how `comfy.ops.linear_input_act` invokes `fc2`: if `fc2` is not a `CastWeightBiasOp`,
            # let's make sure `MLP.forward` calls `self.fc2(F.silu(a) * b)` directly so standard PyTorch modules work!
            setattr(parent_mod, attr_name, adapter)
            self.adapters[f"{prefix}.{suf}"] = adapter

            if parent_name == "mlp":
                self._patch_mlp_swiglu(parent_mod)

    @staticmethod
    def _patch_mlp_swiglu(mlp_mod: nn.Module) -> None:
        import types

        def _clean_mlp_forward(self_mlp, x: torch.Tensor) -> torch.Tensor:
            gate_and_up = self_mlp.fc1(x)
            a, b = gate_and_up.chunk(2, dim=-1)
            return self_mlp.fc2(F.silu(a) * b)

        mlp_mod.forward = types.MethodType(_clean_mlp_forward, mlp_mod)

    def trainable_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for ad in self.adapters.values():
            params.append(ad.lora_down.weight)
            params.append(ad.lora_up.weight)
            if ad.dora_mag is not None:
                params.append(ad.dora_mag)
        return params

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


def export_comfyui_lora_safetensors(
    lora_net: MiniMaxH3LoRANetwork,
    out_path: str,
    save_dtype: torch.dtype = torch.bfloat16,
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Export trained adapters in 100% native ComfyUI `LoraLoaderModelOnly` format (`diffusion_model.*`)."""
    tensors: Dict[str, torch.Tensor] = {}
    for layer_key, ad in lora_net.adapters.items():
        comfy_prefix = f"diffusion_model.{layer_key}"
        tensors[f"{comfy_prefix}.lora_down.weight"] = ad.lora_down.weight.detach().to(dtype=save_dtype, device="cpu").contiguous()
        tensors[f"{comfy_prefix}.lora_up.weight"] = ad.lora_up.weight.detach().to(dtype=save_dtype, device="cpu").contiguous()
        tensors[f"{comfy_prefix}.alpha"] = torch.tensor(ad.alpha, dtype=save_dtype, device="cpu")
        if ad.dora_mag is not None:
            tensors[f"{comfy_prefix}.dora_scale"] = ad.dora_mag.detach().to(dtype=save_dtype, device="cpu").contiguous()

    meta = {
        "ss_network_module": "networks.lora_minimax_h3",
        "ss_network_dim": str(lora_net.rank),
        "ss_network_alpha": str(lora_net.alpha),
        "architecture": "MiniMax-H3-33B-AV-DiT",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    save_file(tensors, str(out_path), metadata=meta)
    return len(tensors)
