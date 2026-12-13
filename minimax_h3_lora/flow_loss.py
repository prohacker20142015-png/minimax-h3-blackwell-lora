"""V2 Ultra Joint Audio-Video Shifted Rectified Flow Loss for MiniMax H3 33B DiT.

Combines 4 complementary supervision signals for cinema-grade superhero motion & costume fidelity:
  1. Mid-Trajectory Cosine-Weighted Flow Velocity Loss (prevents u->0 / u->1 boundary noise from dominating).
  2. Pseudo-Huber / Charbonnier Velocity Loss (robust against extreme VFX highlight outliers while sharp near 0).
  3. Temporal Motion-Coherence Loss (`d/dt pred_v` vs `d/dt target_v` across latent frames): enforces fluid
     superhero combat, cape physics, lightning/magic beams, and smooth IMAX camera movement.
  4. High-Frequency Spatial Gradient Loss (`dx, dy` on video latents): locks in razor-sharp costume textures,
     Spider-Man webbing, Batman/Iron Man/Doom armor edges, and real actor facial pores.
"""

from __future__ import annotations

import math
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
    z = torch.randn((1,), generator=generator, device=device, dtype=torch.float32) * std + mean
    return torch.sigmoid(z).clamp(min=min_u, max=max_u)


def compute_joint_av_flow_loss(
    diffusion_model: torch.nn.Module,
    z_video_clean: torch.Tensor,
    z_audio_clean: torch.Tensor,
    qwen_context: torch.Tensor,
    minimax_payload: Optional[Dict] = None,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    audio_loss_weight: float = 0.20,
    temporal_motion_weight: float = 0.15,
    spatial_detail_weight: float = 0.10,
    use_timestep_weighting: bool = True,
    huber_delta: float = 0.5,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    fixed_u: Optional[float] = None,
    noise_generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one V2 Ultra joint Audio+Video Flow-Matching training step through `MiniMaxH3Model._forward`."""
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
    payload["audio_scale"] = 1.0

    transformer_options = {
        "minimax_h3_sigma_shift_video": float(shift_video),
        "minimax_h3_sigma_shift_audio": float(shift_audio),
    }

    ctx = qwen_context.to(device=device, dtype=model_dtype)
    timestep = (sigma_v * 1000.0).to(device=device, dtype=torch.float32)

    pred_v_raw, pred_a_raw = diffusion_model._forward(
        [zv_noisy, za_noisy],
        timestep=timestep,
        context=ctx,
        transformer_options=transformer_options,
        minimax_payload=payload,
    )

    pv = pred_v_raw.float()
    pa = pred_a_raw.float()

    # 1. Core Flow Velocity Loss (Smooth L1 / Huber scaled to match L2 near 0 while taming high-energy spikes)
    if huber_delta > 0.0:
        loss_v_base = F.huber_loss(pv, target_v, delta=huber_delta) * (2.0 / max(huber_delta, 1.0))
    else:
        loss_v_base = F.mse_loss(pv, target_v)
    loss_a = F.mse_loss(pa, target_a)

    # 2. Temporal Motion-Coherence Loss across video latent time dimension T (shape [B, 24, T, H, W])
    if temporal_motion_weight > 0.0 and pv.shape[2] > 1:
        dt_pv = pv[:, :, 1:] - pv[:, :, :-1]
        dt_tv = target_v[:, :, 1:] - target_v[:, :, :-1]
        loss_motion = F.huber_loss(dt_pv, dt_tv, delta=0.5) * 2.0
    else:
        loss_motion = pv.new_zeros(())

    # 3. High-Frequency Spatial Detail Loss across latent (H, W)
    if spatial_detail_weight > 0.0 and pv.shape[3] > 2 and pv.shape[4] > 2:
        dy_pv = pv[:, :, :, 1:, :] - pv[:, :, :, :-1, :]
        dy_tv = target_v[:, :, :, 1:, :] - target_v[:, :, :, :-1, :]
        dx_pv = pv[:, :, :, :, 1:] - pv[:, :, :, :, :-1]
        dx_tv = target_v[:, :, :, :, 1:] - target_v[:, :, :, :, :-1]
        loss_spatial = (F.huber_loss(dy_pv, dy_tv, delta=0.5) + F.huber_loss(dx_pv, dx_tv, delta=0.5))
    else:
        loss_spatial = pv.new_zeros(())

    # 4. Mid-trajectory cosine timestep emphasis w(u) in [0.55 .. 1.35], normalized mean ~ 1.0
    if use_timestep_weighting:
        t_weight = 0.55 + 0.80 * torch.sin(math.pi * u.clamp(0.01, 0.99))
    else:
        t_weight = u.new_ones((1,))

    video_combined = loss_v_base + float(temporal_motion_weight) * loss_motion + float(spatial_detail_weight) * loss_spatial
    total_loss = (t_weight.squeeze() * video_combined) + float(audio_loss_weight) * loss_a

    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_video": float(loss_v_base.detach().item()),
        "loss_motion": float(loss_motion.detach().item()),
        "loss_spatial": float(loss_spatial.detach().item()),
        "loss_audio": float(loss_a.detach().item()),
        "sigma_v": float(sigma_v.detach().item()),
        "sigma_a": float(sigma_a.detach().item()),
    }
    return total_loss, metrics
