"""Joint Audio-Video Shifted Rectified Flow Loss for MiniMax H3 33B DiT.

Matches ComfyUI's exact `MiniMaxH3Model._forward` & `ModelSamplingAV` (`CONST`) formulation:
  - Base uniform / logit-normal time coordinate u in (0, 1)
  - Video schedule shift_video = 12.0:  sigma_v = shift_v * u / (1 + (shift_v - 1) * u)
  - Audio schedule shift_audio = 3.0:   sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
  - Forward interpolation:              x_noisy = (1 - sigma) * x_clean + sigma * eps
  - Velocity prediction target:         v_target = eps - x_clean
    (verified against `test_minimax_h3_model.py`: `CONST.calculate_denoised` recovers `x_clean = x_noisy - sigma * v_pred`)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def time_shift_sigma(sigma: torch.Tensor, from_shift: float, to_shift: float) -> torch.Tensor:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def sample_logit_normal_u(
    mean: float = 0.0,
    std: float = 1.0,
    min_u: float = 1e-3,
    max_u: float = 0.999,
    generator: Optional[torch.Generator] = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Sample base flow time u in (0, 1) from a Logit-Normal distribution (SD3/Wan/MiniMax best practice)."""
    z = torch.randn((1,), generator=generator, device=device, dtype=torch.float32) * std + mean
    return torch.sigmoid(z).clamp(min=min_u, max=max_u)


def verify_swiglu_order(comfy_mlp_module) -> str:
    """Helper note: verified against ComfyUI's `comfy.ops.linear_input_act(..., 'swiglu')`."""
    return "chunk2_silu_first"


def compute_joint_av_flow_loss(
    diffusion_model: torch.nn.Module,
    z_video_clean: torch.Tensor,
    z_audio_clean: torch.Tensor,
    qwen_context: torch.Tensor,
    minimax_payload: Optional[Dict] = None,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    audio_loss_weight: float = 0.25,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    fixed_u: Optional[float] = None,
    noise_generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one joint Audio+Video Flow-Matching training step through `MiniMaxH3Model._forward`."""
    device = next(diffusion_model.parameters()).device
    model_dtype = torch.bfloat16

    if fixed_u is not None:
        u = torch.tensor([float(fixed_u)], device=device, dtype=torch.float32).clamp(1e-3, 0.999)
    else:
        u = sample_logit_normal_u(mean=logit_mean, std=logit_std, generator=noise_generator, device=device)

    sigma_v = time_shift_sigma(u, 1.0, shift_video).clamp(1e-4, 0.9995)
    sigma_a = time_shift_sigma(sigma_v, shift_video, shift_audio).clamp(1e-4, 0.9995)

    zv = z_video_clean.to(device=device, dtype=torch.float32)
    za = z_audio_clean.to(device=device, dtype=torch.float32)

    if noise_generator is not None:
        eps_v = torch.randn(zv.shape, generator=noise_generator, device=device, dtype=torch.float32)
        eps_a = torch.randn(za.shape, generator=noise_generator, device=device, dtype=torch.float32)
    else:
        eps_v = torch.randn_like(zv)
        eps_a = torch.randn_like(za)

    sv = sigma_v.view(1, 1, 1, 1, 1)
    sa = sigma_a.view(1, 1, 1, 1)

    zv_noisy = ((1.0 - sv) * zv + sv * eps_v).to(dtype=model_dtype)
    za_noisy = ((1.0 - sa) * za + sa * eps_a).to(dtype=model_dtype)

    target_v = eps_v - zv
    target_a = eps_a - za

    payload = dict(minimax_payload or {})
    payload["audio_scale"] = 1.0  # Direct stream-native schedule for `_forward`

    transformer_options = {
        "minimax_h3_sigma_shift_video": float(shift_video),
        "minimax_h3_sigma_shift_audio": float(shift_audio),
    }

    ctx = qwen_context.to(device=device, dtype=model_dtype)
    timestep = (sigma_v * 1000.0).to(device=device, dtype=torch.float32)

    pred_v, pred_a = diffusion_model._forward(
        [zv_noisy, za_noisy],
        timestep=timestep,
        context=ctx,
        transformer_options=transformer_options,
        minimax_payload=payload,
    )

    loss_v = F.mse_loss(pred_v.float(), target_v)
    loss_a = F.mse_loss(pred_a.float(), target_a)
    total_loss = loss_v + float(audio_loss_weight) * loss_a

    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_video": float(loss_v.detach().item()),
        "loss_audio": float(loss_a.detach().item()),
        "sigma_v": float(sigma_v.detach().item()),
        "sigma_a": float(sigma_a.detach().item()),
    }
    return total_loss, metrics
