"""Autograd-safe out-of-place patching & block-level gradient checkpointing for ComfyUI MiniMaxH3Model.

ComfyUI's stock inference implementation uses in-place slice mutations (`mul_`, `add_`, `addcmul_`)
inside `_mod_scale_shift`, `_mod_gate`, and `RefinerBlock.forward` to save memory when `torch.no_grad()`
is active. During LoRA backpropagation with `torch.utils.checkpoint`, in-place mutations corrupt saved
tensors or recomputed block inputs.

This module cleanly patches those residual/modulation helpers into pure out-of-place functional ops
and wraps all 50 `DiTBlock`s + 2 `RefinerBlock`s in non-reentrant activation checkpointing so the full
33B BF16 transformer trains comfortably within ~70-76 GB VRAM on a single 97.9 GB RTX PRO 6000 Blackwell.
"""

from __future__ import annotations

import types
import torch
import torch.utils.checkpoint as ckpt


def _safe_mod_row(vecs: torch.Tensor, row, dtype: torch.dtype) -> torch.Tensor:
    return vecs[row].to(dtype)


def _safe_mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, segments) -> torch.Tensor:
    parts = []
    cursor = 0
    for a, b, row in segments:
        if a > cursor:
            parts.append(h[cursor:a])
        sc = _safe_mod_row(scale, row, h.dtype)
        sh = _safe_mod_row(shift, row, h.dtype)
        parts.append(h[a:b] * (1.0 + sc) + sh)
        cursor = b
    if cursor < h.shape[0]:
        parts.append(h[cursor:])
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def _safe_mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, segments) -> torch.Tensor:
    parts = []
    cursor = 0
    for a, b, row in segments:
        if a > cursor:
            parts.append(x[cursor:a])
        gt = _safe_mod_row(gate, row, x.dtype)
        parts.append(x[a:b] + other[a:b] * gt)
        cursor = b
    if cursor < x.shape[0]:
        parts.append(x[cursor:])
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def _autograd_apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    t = x.to(freqs_cis.dtype) if torch.promote_types(x.dtype, freqs_cis.dtype) != freqs_cis.dtype else x
    if freqs_cis.ndim == 2:
        freqs_cis = freqs_cis.unsqueeze(0)
    half = t.shape[-1] // 2
    t0 = t[..., :half]
    t1 = t[..., half:]
    out0 = t0 * freqs_cis[..., 0, 0] + t1 * freqs_cis[..., 0, 1]
    out1 = t1 * freqs_cis[..., 1, 1] + t0 * freqs_cis[..., 1, 0]
    return torch.cat((out0, out1), dim=-1).type_as(x)


def _autograd_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    epsilon: float = 1e-5,
    rot_dim: int = 0,
):
    out_list = []
    for x, sc in ((q, q_scale), (k, k_scale)):
        x_norm = torch.nn.functional.rms_norm(
            x, (x.shape[-1],), weight=sc.to(dtype=x.dtype, device=x.device), eps=epsilon
        )
        if rot_dim and rot_dim != x.shape[-1]:
            rotated = _autograd_apply_rope_split_half1(x_norm[..., :rot_dim], freqs_cis)
            out_list.append(torch.cat((rotated, x_norm[..., rot_dim:]), dim=-1))
        else:
            out_list.append(_autograd_apply_rope_split_half1(x_norm, freqs_cis))
    return out_list[0], out_list[1]


def enable_autograd_and_checkpointing(diffusion_model: torch.nn.Module, gradient_checkpointing: bool = True) -> None:
    """Freeze base weights, enable ComfyUI training flags, patch in-place ops, and activate block checkpointing."""
    import comfy.ldm.minimax.model as mm_mod
    import comfy.model_management as mm_mgmt
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    # 1. Enable ComfyUI training mode
    mm_mgmt.in_training = True

    # 2. Freeze all base parameters on the 33B DiT
    for p in diffusion_model.parameters():
        p.requires_grad_(False)

    # 3. Patch module-level in-place modulation helpers with autograd-safe out-of-place equivalents
    mm_mod._mod_scale_shift = _safe_mod_scale_shift
    mm_mod._mod_gate = _safe_mod_gate

    # 4. Patch Attention.forward across all blocks so RMSNorm + Split-Half RoPE uses pure PyTorch autograd
    # (ComfyUI's `comfy_kitchen.rms_rope_split_half` C++ op has no backward formula registered).
    def _patch_attn(attn_mod: torch.nn.Module) -> None:
        def _attn_fwd(self_a, x: torch.Tensor, rope_freqs=None, transformer_options={}):
            s = x.shape[0]
            q, k, v = self_a.qkv_proj(x).split(self_a.heads * self_a.head_dim, dim=-1)
            v = v.view(s, self_a.heads, self_a.head_dim)
            if rope_freqs is not None:
                q4 = q.view(1, s, self_a.heads, self_a.head_dim)
                k4 = k.view(1, s, self_a.heads, self_a.head_dim)
                rot = rope_freqs.shape[-3] * 2
                q4, k4 = _autograd_rms_rope_split_half(
                    q4, k4, rope_freqs, self_a.q_norm.weight, self_a.k_norm.weight, epsilon=self_a.q_norm.eps, rot_dim=rot
                )
                q = q4[0]
                k = k4[0]
            else:
                q = torch.nn.functional.rms_norm(
                    q.view(s, self_a.heads, self_a.head_dim),
                    (self_a.head_dim,),
                    weight=self_a.q_norm.weight.to(dtype=x.dtype, device=x.device),
                    eps=self_a.q_norm.eps,
                )
                k = torch.nn.functional.rms_norm(
                    k.view(s, self_a.heads, self_a.head_dim),
                    (self_a.head_dim,),
                    weight=self_a.k_norm.weight.to(dtype=x.dtype, device=x.device),
                    eps=self_a.k_norm.eps,
                )
            qc = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
            kc = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
            vc = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
            out = optimized_attention(
                qc, kc, vc, self_a.heads, preferred_attention=self_a.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options
            )
            return self_a.out_proj(out.squeeze(0))

        attn_mod.forward = types.MethodType(_attn_fwd, attn_mod)

    for rblk in diffusion_model.token_refiner.blocks:
        _patch_attn(rblk.attn)
    for dblk in diffusion_model.blocks:
        _patch_attn(dblk.attn)

    # 4. Patch RefinerBlock.forward to avoid `.add_(x)` in-place residual accumulation
    for rblk in diffusion_model.token_refiner.blocks:

        def _refiner_fwd(self_blk, x, transformer_options={}):
            x = x + self_blk.attn(self_blk.norm1(x), transformer_options=transformer_options)
            x = x + self_blk.mlp(self_blk.norm2(x))
            return x

        rblk.forward = types.MethodType(_refiner_fwd, rblk)

    # 5. Patch DiTBlock.forward to avoid in-place `hs.copy_(self.mlp(hs))` when seq_len > MLP_CHUNK_TOKENS
    mlp_chunk = getattr(mm_mod, "MLP_CHUNK_TOKENS", 8192)
    for dblk in diffusion_model.blocks:

        def _dit_fwd(self_blk, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            attn_fn = self_blk.attn if attention is None else attention
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self_blk.adaln_proj(t_emb)
            h1 = _safe_mod_scale_shift(self_blk.norm1(x), shift_msa, scale_msa, mod_segments)
            attn_out = attn_fn(h1, rope_freqs=rope_freqs, transformer_options=transformer_options)
            x = _safe_mod_gate(x, gate_msa, attn_out, mod_segments)
            h2 = _safe_mod_scale_shift(self_blk.norm2(x), shift_mlp, scale_mlp, mod_segments)
            if h2.shape[0] <= mlp_chunk:
                mlp_out = self_blk.mlp(h2)
            else:
                mlp_out = torch.cat([self_blk.mlp(chunk) for chunk in h2.tensor_split(2)], dim=0)
            return _safe_mod_gate(x, gate_mlp, mlp_out, mod_segments)

        dblk.forward = types.MethodType(_dit_fwd, dblk)

    if not gradient_checkpointing:
        return

    # 6. Wrap TokenRefiner and the 50 DiTBlocks with non-reentrant gradient checkpointing
    def _ckpt_refiner_forward(self_tr, x, transformer_options={}):
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        for blk in self_tr.blocks:
            x = ckpt.checkpoint(blk, x, transformer_options, use_reentrant=False)
        return self_tr.final_norm(x)

    diffusion_model.token_refiner.forward = types.MethodType(_ckpt_refiner_forward, diffusion_model.token_refiner)

    def _ckpt_run_blocks(self_m, h, t_emb, mod_segments, layout, transformer_options):
        device = h.device
        rope_freqs = mm_mod.rope_rotation_table(self_m.rope_freqs(layout.position_ids, device), h.dtype)
        if not h.requires_grad:
            h = h.detach().requires_grad_(True)
        for i, block in enumerate(self_m.blocks):
            opts = dict(transformer_options)
            opts["block_index"] = i
            h = ckpt.checkpoint(block, h, t_emb, mod_segments, rope_freqs, opts, use_reentrant=False)
        return h

    diffusion_model._run_blocks = types.MethodType(_ckpt_run_blocks, diffusion_model)
