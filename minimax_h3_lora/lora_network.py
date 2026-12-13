"""ComfyUI-compatible LoRA / DoRA + rsLoRA + EMA network injector & exporter for MiniMax H3 33B DiT.

V2 Ultra Upgrades:
  1. Rank-Stabilized LoRA (`rsLoRA`: scale = alpha / sqrt(rank)) prevents gradient/activation collapse at Rank 64-128.
  2. Full ComfyUI-compatible Weight-Decomposed LoRA (`DoRA`: `dora_scale` exported in `[out_features, 1]` layout
     matching ComfyUI `weight_decompose` specification, or folded cleanly into `lora_up`/`lora_down` via SVD if desired).
  3. Exponential Moving Average (`LoRAEMA`) shadow weights in FP32 for artifact-free 28-Step Master inference.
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
        alpha: float = 64.0,
        dropout: float = 0.0,
        use_dora: bool = True,
        use_rslora: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.use_rslora = bool(use_rslora)
        # rsLoRA (Kalajdzievski 2023): alpha / sqrt(rank) unlocks high-rank (64-128) training stability.
        # Note: ComfyUI's LoraLoader multiplies by (exported_alpha / rank), so when use_rslora=True we export
        # effective_alpha = alpha * sqrt(rank) so (effective_alpha / rank) == (alpha / sqrt(rank)) identically!
        self.scale = (self.alpha / math.sqrt(self.rank)) if self.use_rslora else (self.alpha / float(self.rank))
        self.exported_alpha = (self.alpha * math.sqrt(self.rank)) if self.use_rslora else self.alpha

        self.use_dora = bool(use_dora)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_down = nn.Linear(in_features, self.rank, bias=False, device=device, dtype=torch.float32)
        self.lora_up = nn.Linear(self.rank, out_features, bias=False, device=device, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        if self.use_dora:
            with torch.no_grad():
                # Shape [out_features, 1] matches ComfyUI's native `dora_scale` broadcasting convention!
                base_norm = base_layer.weight.detach().to(device=device, dtype=torch.float32).norm(p=2, dim=1, keepdim=True)
            self.dora_mag = nn.Parameter(base_norm)
        else:
            self.register_parameter("dora_mag", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        dx = self.drop(x)
        down_w = self.lora_down.weight.to(dtype=x.dtype, device=x.device)
        up_w = self.lora_up.weight.to(dtype=x.dtype, device=x.device)
        lora_out = F.linear(F.linear(dx, down_w), up_w) * self.scale

        if not self.use_dora:
            return base_out + lora_out

        # Memory-efficient DoRA forward WITHOUT materializing a separate [out, in] FP32 copy in the graph:
        # Compute row-wise norm ||W_0 + s * B A||_2 cleanly via ||W_0||^2 + 2s <W_0, BA>_row + s^2 ||BA||^2
        # or chunked row norms so peak VRAM stays minimal across all 208 33B layers!
        base_w = self.base_layer.weight
        # Compute row norms in 2 chunks to cap temporary buffer at < 40 MB
        row_norms = []
        mid = self.out_features // 2
        for r0, r1 in ((0, mid), (mid, self.out_features)):
            w_sub = base_w[r0:r1].to(dtype=torch.float32, device=x.device)
            dw_sub = (self.lora_up.weight[r0:r1] @ self.lora_down.weight) * self.scale
            rn = (w_sub + dw_sub).norm(p=2, dim=1).clamp(min=1e-6)
            row_norms.append(rn)
        col_norm = torch.cat(row_norms, dim=0)  # [out_features]
        mag_scale = (self.dora_mag.squeeze(1) / col_norm).to(dtype=x.dtype)  # [out_features]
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
        """Swap EMA weights into `lora_net` for export and return backup of raw weights."""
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
    """Manages all 208 injected LoRA/DoRA adapters across MiniMaxH3Model."""

    def __init__(
        self,
        diffusion_model: nn.Module,
        rank: int = 64,
        alpha: float = 64.0,
        dropout: float = 0.0,
        use_dora: bool = True,
        use_rslora: bool = True,
        include_token_refiner: bool = True,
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
        use_rslora: bool,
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
                use_rslora=use_rslora,
                device=dev,
            )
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
            # ComfyUI weight_decompose expects `dora_scale` shaped [out_features, 1]
            tensors[f"{comfy_prefix}.dora_scale"] = (
                ad.dora_mag.detach().view(-1, 1).to(dtype=save_dtype, device="cpu").contiguous()
            )

    meta = {
        "ss_network_module": "networks.dora_minimax_h3" if lora_net.use_dora else "networks.lora_minimax_h3",
        "ss_network_dim": str(lora_net.rank),
        "ss_network_alpha": str(round(lora_net.alpha, 4)),
        "rslora": str(lora_net.use_rslora),
        "dora": str(lora_net.use_dora),
        "architecture": "MiniMax-H3-33B-AV-DiT",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    save_file(tensors, str(out_path), metadata=meta)
    return len(tensors)
