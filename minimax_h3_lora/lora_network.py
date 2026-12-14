"""ComfyUI-compatible LoRA / DoRA + rsLoRA + EMA network injector & exporter for MiniMax H3 33B AV-DiT.

V3 Native Voice & Lip-Sync Ultra Upgrades:
  1. Rank-Stabilized LoRA (`rsLoRA`: scale = alpha / sqrt(rank)) with automatic full-rank clamping
     `eff_rank = min(rank, in_features, out_features)` so 32-channel audio projection/output heads
     (`audio_patch_proj` [5376, 32] & `final_layer.audio_out` [32, 5376]) train cleanly alongside Rank-64 DiT blocks.
  2. Bias-exact Weight-Decomposed LoRA (`DoRA`) matching ComfyUI `calculate_weight` 1:1 on both bias-free
     Transformer blocks and biased multimodal input/output heads (`condition_proj`, `audio_patch_proj`,
     `video_patch_proj`, `final_layer.audio_out`, `final_layer.video_out` -> 213 Linear layers / 852 keys).
  3. Exponential Moving Average (`LoRAEMA`) shadow weights in FP32 for artifact-free inference.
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
    """Wraps a frozen ComfyUI `operations.Linear` layer with FP32-master-weight LoRA/DoRA + rsLoRA scaling."""

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        rank: int = 64,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_dora: bool = True,
        use_rslora: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        eff_rank = max(1, min(int(rank), self.in_features, self.out_features))
        eff_alpha = float(alpha) * (float(eff_rank) / float(max(1, int(rank))))
        self.rank = eff_rank
        self.alpha = eff_alpha
        self.use_rslora = bool(use_rslora)
        # ComfyUI LoraLoader multiplies by (exported_alpha / rank); exporting alpha * sqrt(rank) realizes rsLoRA identically.
        self.scale = (self.alpha / math.sqrt(self.rank)) if self.use_rslora else (self.alpha / float(self.rank))
        self.exported_alpha = (self.alpha * math.sqrt(self.rank)) if self.use_rslora else self.alpha

        self.use_dora = bool(use_dora)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_down = nn.Linear(self.in_features, self.rank, bias=False, device=device, dtype=torch.float32)
        self.lora_up = nn.Linear(self.rank, self.out_features, bias=False, device=device, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        if self.use_dora:
            with torch.no_grad():
                base_norm = base_layer.weight.detach().to(device=device, dtype=torch.float32).norm(p=2, dim=1, keepdim=True)
            self.dora_mag = nn.Parameter(base_norm)
        else:
            self.register_parameter("dora_mag", None)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        dx = self.drop(x)
        down_w = self.lora_down.weight.to(dtype=x.dtype, device=x.device)
        up_w = self.lora_up.weight.to(dtype=x.dtype, device=x.device)
        lora_out = F.linear(F.linear(dx, down_w), up_w).to(dtype=base_out.dtype) * self.scale

        if not self.use_dora:
            return base_out + lora_out

        base_w = self.base_layer.weight
        row_norms = []
        mid = max(1, self.out_features // 2)
        for r0, r1 in ((0, mid), (mid, self.out_features)):
            if r0 >= r1:
                continue
            w_sub = base_w[r0:r1].to(dtype=torch.float32, device=x.device)
            dw_sub = (self.lora_up.weight[r0:r1] @ self.lora_down.weight) * self.scale
            rn = (w_sub + dw_sub).norm(p=2, dim=1).clamp(min=1e-6)
            row_norms.append(rn)
        col_norm = torch.cat(row_norms, dim=0)
        mag_scale = (self.dora_mag.squeeze(1) / col_norm).to(dtype=base_out.dtype)

        bias = getattr(self.base_layer, "bias", None)
        if bias is not None:
            b_cast = bias.to(dtype=base_out.dtype, device=base_out.device)
            return ((base_out - b_cast) + lora_out) * mag_scale + b_cast
        return (base_out + lora_out) * mag_scale


class LoRAEMA:
    """FP32 Exponential Moving Average tracker for all trainable LoRA/DoRA parameters."""

    def __init__(self, lora_net: "MiniMaxH3LoRANetwork", decay: float = 0.996):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in lora_net.named_trainable_dict().items():
            self.shadow[name] = param.detach().clone().to(dtype=torch.float32, device="cpu")

    @torch.no_grad()
    def update(self, lora_net: "MiniMaxH3LoRANetwork") -> None:
        d = self.decay
        one_minus_d = 1.0 - d
        for name, param in lora_net.named_trainable_dict().items():
            cur = param.detach().to(dtype=torch.float32, device="cpu")
            self.shadow[name].mul_(d).add_(cur, alpha=one_minus_d)

    @torch.no_grad()
    def copy_to(self, lora_net: "MiniMaxH3LoRANetwork") -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        for name, param in lora_net.named_trainable_dict().items():
            backup[name] = param.detach().clone().cpu()
            param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore(self, lora_net: "MiniMaxH3LoRANetwork", backup: Dict[str, torch.Tensor]) -> None:
        for name, param in lora_net.named_trainable_dict().items():
            param.copy_(backup[name].to(device=param.device, dtype=param.dtype))


class MiniMaxH3LoRANetwork(nn.Module):
    """Manages up to 213 injected LoRA/DoRA adapters (852 safetensors keys) across MiniMaxH3Model."""

    def __init__(
        self,
        diffusion_model: nn.Module,
        rank: int = 64,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_dora: bool = True,
        use_rslora: bool = True,
        include_token_refiner: bool = True,
        include_io_heads: bool = True,
        target_blocks: Optional[Iterable[int]] = None,
        target_suffixes: Tuple[str, ...] = DEFAULT_TARGET_SUFFIXES,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.use_dora = bool(use_dora)
        self.use_rslora = bool(use_rslora)
        self.adapters: Dict[str, LoRALinearAdapter] = {}

        allowed_blocks = set(target_blocks) if target_blocks is not None else None

        if include_io_heads:
            for root_attr in ("condition_proj", "audio_patch_proj", "video_patch_proj"):
                self._wrap_attr(diffusion_model, root_attr, root_attr, rank, alpha, dropout, use_dora, use_rslora, device)

        for idx, blk in enumerate(diffusion_model.blocks):
            if allowed_blocks is not None and idx not in allowed_blocks:
                continue
            self._inject_into_block(
                blk, f"blocks.{idx}", target_suffixes, rank, alpha, dropout, use_dora, use_rslora, device
            )

        if include_token_refiner and hasattr(diffusion_model, "token_refiner"):
            for idx, rblk in enumerate(diffusion_model.token_refiner.blocks):
                self._inject_into_block(
                    rblk,
                    f"token_refiner.blocks.{idx}",
                    target_suffixes,
                    rank,
                    alpha,
                    dropout,
                    use_dora,
                    use_rslora,
                    device,
                )

        if include_io_heads and hasattr(diffusion_model, "final_layer"):
            fl = diffusion_model.final_layer
            for out_attr in ("audio_out", "video_out"):
                self._wrap_attr(fl, out_attr, f"final_layer.{out_attr}", rank, alpha, dropout, use_dora, use_rslora, device)

        self.adapter_modules = nn.ModuleDict({k.replace(".", "__"): v for k, v in self.adapters.items()})

    def _wrap_attr(
        self,
        parent_mod: nn.Module,
        attr_name: str,
        key_name: str,
        rank: int,
        alpha: float,
        dropout: float,
        use_dora: bool,
        use_rslora: bool,
        device: Optional[torch.device],
    ) -> None:
        base_lin = getattr(parent_mod, attr_name, None)
        if base_lin is None or isinstance(base_lin, LoRALinearAdapter) or not hasattr(base_lin, "weight"):
            return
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
            use_rslora=use_rslora,
            device=dev,
        )
        setattr(parent_mod, attr_name, adapter)
        self.adapters[key_name] = adapter

    def _inject_into_block(
        self,
        block: nn.Module,
        prefix: str,
        suffixes: Tuple[str, ...],
        rank: int,
        alpha: float,
        dropout: float,
        use_dora: bool,
        use_rslora: bool,
        device: Optional[torch.device],
    ) -> None:
        for suf in suffixes:
            parent_name, attr_name = suf.split(".")
            parent_mod = getattr(block, parent_name, None)
            if parent_mod is None or not hasattr(parent_mod, attr_name):
                continue
            self._wrap_attr(parent_mod, attr_name, f"{prefix}.{suf}", rank, alpha, dropout, use_dora, use_rslora, device)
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

    def named_trainable_dict(self) -> Dict[str, nn.Parameter]:
        out: Dict[str, nn.Parameter] = {}
        for k, ad in self.adapters.items():
            out[f"{k}.lora_down"] = ad.lora_down.weight
            out[f"{k}.lora_up"] = ad.lora_up.weight
            if ad.dora_mag is not None:
                out[f"{k}.dora_mag"] = ad.dora_mag
        return out

    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.named_trainable_dict().values())

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    @torch.no_grad()
    def load_from_comfyui_safetensors(self, ckpt_path: str) -> Tuple[int, int]:
        """Load trained ComfyUI LoRA/DoRA weights (`lora_down`, `lora_up`, `dora_scale`) for continual V3 -> V4 training.

        Returns `(loaded_layers, total_network_layers)`. Unmatched new layers keep zero-initialized `lora_up` identity.
        """
        from safetensors import safe_open

        loaded = 0
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf_reader:
            keys = set(sf_reader.keys())
            for layer_key, ad in self.adapters.items():
                pref = f"diffusion_model.{layer_key}"
                k_down = f"{pref}.lora_down.weight"
                k_up = f"{pref}.lora_up.weight"
                k_alpha = f"{pref}.alpha"
                k_dora = f"{pref}.dora_scale"
                if k_down not in keys or k_up not in keys:
                    continue
                w_down = sf_reader.get_tensor(k_down).to(dtype=torch.float32)
                w_up = sf_reader.get_tensor(k_up).to(dtype=torch.float32)
                if w_down.shape != ad.lora_down.weight.shape or w_up.shape != ad.lora_up.weight.shape:
                    continue
                scale_ratio = 1.0
                if k_alpha in keys:
                    ckpt_exported_alpha = float(sf_reader.get_tensor(k_alpha).float().item())
                    ckpt_scale = ckpt_exported_alpha / float(ad.rank)
                    if ad.scale > 1e-12:
                        scale_ratio = ckpt_scale / ad.scale
                ad.lora_down.weight.copy_(w_down.to(device=ad.lora_down.weight.device))
                ad.lora_up.weight.copy_((w_up * scale_ratio).to(device=ad.lora_up.weight.device))
                if ad.dora_mag is not None and k_dora in keys:
                    w_dora = sf_reader.get_tensor(k_dora).to(dtype=torch.float32).view(-1, 1)
                    if w_dora.shape == ad.dora_mag.shape:
                        ad.dora_mag.copy_(w_dora.to(device=ad.dora_mag.device))
                loaded += 1
        return loaded, len(self.adapters)


def export_comfyui_lora_safetensors(
    lora_net: MiniMaxH3LoRANetwork,
    out_path: str,
    save_dtype: torch.dtype = torch.bfloat16,
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Export trained LoRA/DoRA adapters in 100% native ComfyUI `LoraLoaderModelOnly` format."""
    tensors: Dict[str, torch.Tensor] = {}
    for layer_key, ad in lora_net.adapters.items():
        comfy_prefix = f"diffusion_model.{layer_key}"
        tensors[f"{comfy_prefix}.lora_down.weight"] = (
            ad.lora_down.weight.detach().to(dtype=save_dtype, device="cpu").contiguous()
        )
        tensors[f"{comfy_prefix}.lora_up.weight"] = (
            ad.lora_up.weight.detach().to(dtype=save_dtype, device="cpu").contiguous()
        )
        tensors[f"{comfy_prefix}.alpha"] = torch.tensor(ad.exported_alpha, dtype=save_dtype, device="cpu")
        if ad.dora_mag is not None:
            tensors[f"{comfy_prefix}.dora_scale"] = (
                ad.dora_mag.detach().view(-1, 1).to(dtype=save_dtype, device="cpu").contiguous()
            )

    meta = {
        "ss_network_module": "networks.dora_minimax_h3_v3_voice_lipsync" if lora_net.use_dora else "networks.lora_minimax_h3_v3",
        "ss_network_dim": str(lora_net.rank),
        "ss_network_alpha": str(round(lora_net.alpha, 4)),
        "rslora": str(lora_net.use_rslora),
        "dora": str(lora_net.use_dora),
        "architecture": "MiniMax-H3-33B-AV-DiT-V3-Voice-LipSync",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    save_file(tensors, str(out_path), metadata=meta)
    return len(tensors)
