"""V3 Native Voice & Lip-Sync Joint Audio-Video Shifted Rectified Flow Loss for MiniMax H3 33B DiT.

Combines 5 complementary supervision signals for cinema-grade superhero motion, costume lock,
real-actor voice timbre, crisp phoneme articulation, and lip synchronization:
  1. Mid-Trajectory Cosine-Weighted Flow Velocity Loss on both Video (24fps) & Stereo Audio (32kHz / 40Hz latent).
  2. Pseudo-Huber / Charbonnier Velocity Loss (robust against extreme VFX & audio transient outliers).
  3. Video Temporal Motion-Coherence Loss (`d/dt pred_v` vs `d/dt target_v`): enforces fluid lip movement & combat physics.
  4. Video High-Frequency Spatial Gradient Loss (`dx, dy`): locks razor-sharp facial/mouth detail & superhero armor.
  5. Stereo Audio Temporal Speech-Articulation Loss (`d/dt pred_a` vs `d/dt target_a` across 40Hz audio frames):
     enforces crisp consonant plosives, clear syllable boundaries, and zero muffled speech babble.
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
    audio_loss_weight: float = 0.95,
    audio_temporal_weight: float = 0.35,
    temporal_motion_weight: float = 0.18,
    spatial_detail_weight: float = 0.10,
    use_timestep_weighting: bool = True,
    huber_delta: float = 0.5,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    fixed_u: Optional[float] = None,
    noise_generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one V3 Joint Audio+Video+Speech Flow-Matching training step through `MiniMaxH3Model._forward`."""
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

    # 1. Core Video & Stereo Audio Flow Velocity Losses
    if huber_delta > 0.0:
        scale_h = 2.0 / max(huber_delta, 1.0)
        loss_v_base = F.huber_loss(pv, target_v, delta=huber_delta) * scale_h
        loss_a_base = F.huber_loss(pa, target_a, delta=huber_delta) * scale_h
    else:
        loss_v_base = F.mse_loss(pv, target_v)
        loss_a_base = F.mse_loss(pa, target_a)

    # 2. Video Temporal Motion & Lip-Movement Coherence Loss across T_v ([B, 24, T_v, H, W])
    if temporal_motion_weight > 0.0 and pv.shape[2] > 1:
        dt_pv = pv[:, :, 1:] - pv[:, :, :-1]
        dt_tv = target_v[:, :, 1:] - target_v[:, :, :-1]
        loss_motion = F.huber_loss(dt_pv, dt_tv, delta=0.5) * 2.0
    else:
        loss_motion = pv.new_zeros(())

    # 3. Video High-Frequency Spatial Detail Loss across (H, W)
    if spatial_detail_weight > 0.0 and pv.shape[3] > 2 and pv.shape[4] > 2:
        dy_pv = pv[:, :, :, 1:, :] - pv[:, :, :, :-1, :]
        dy_tv = target_v[:, :, :, 1:, :] - target_v[:, :, :, :-1, :]
        dx_pv = pv[:, :, :, :, 1:] - pv[:, :, :, :, :-1]
        dx_tv = target_v[:, :, :, :, 1:] - target_v[:, :, :, :, :-1]
        loss_spatial = F.huber_loss(dy_pv, dy_tv, delta=0.5) + F.huber_loss(dx_pv, dx_tv, delta=0.5)
    else:
        loss_spatial = pv.new_zeros(())

    # 4. V3 Stereo Audio 40Hz Temporal Speech-Articulation Loss ([B, 32, 2, T_a])
    if audio_temporal_weight > 0.0 and pa.shape[-1] > 1:
        dt_pa = pa[..., 1:] - pa[..., :-1]
        dt_ta = target_a[..., 1:] - target_a[..., :-1]
        loss_a_temp = F.huber_loss(dt_pa, dt_ta, delta=0.5) * 2.0
    else:
        loss_a_temp = pa.new_zeros(())

    # 5. Mid-trajectory cosine timestep emphasis w(u) in [0.55 .. 1.35]
    if use_timestep_weighting:
        t_weight = (0.55 + 0.80 * torch.sin(math.pi * u.clamp(0.01, 0.99))).squeeze()
    else:
        t_weight = u.new_ones(()).squeeze()

    video_combined = loss_v_base + float(temporal_motion_weight) * loss_motion + float(spatial_detail_weight) * loss_spatial
    audio_combined = loss_a_base + float(audio_temporal_weight) * loss_a_temp
    total_loss = t_weight * (video_combined + float(audio_loss_weight) * audio_combined)

    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_video": float(loss_v_base.detach().item()),
        "loss_motion": float(loss_motion.detach().item()),
        "loss_spatial": float(loss_spatial.detach().item()),
        "loss_audio": float(loss_a_base.detach().item()),
        "loss_audio_temporal": float(loss_a_temp.detach().item()),
        "sigma_v": float(sigma_v.detach().item()),
        "sigma_a": float(sigma_a.detach().item()),
    }
    return total_loss, metrics
