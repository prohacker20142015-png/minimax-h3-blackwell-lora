"""MiniMax H3 33B Audio-Video DiT Custom LoRA/DoRA Training Toolkit for 98GB Blackwell GPUs."""

from .autograd_patch import enable_autograd_and_checkpointing
from .flow_loss import compute_joint_av_flow_loss, sample_logit_normal_u, time_shift_sigma
from .lora_network import LoRAEMA, MiniMaxH3LoRANetwork, export_comfyui_lora_safetensors

__all__ = [
    "LoRAEMA",
    "MiniMaxH3LoRANetwork",
    "export_comfyui_lora_safetensors",
    "enable_autograd_and_checkpointing",
    "compute_joint_av_flow_loss",
    "sample_logit_normal_u",
    "time_shift_sigma",
]
