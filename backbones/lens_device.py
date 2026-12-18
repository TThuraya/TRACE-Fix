"""Device, dtype and attention backend for LENS on CUDA, Apple Silicon (MPS) or CPU.

On CUDA the settings are those of the LENS repository (cuda, flash_attention_2, nccl).
"""
import torch

if torch.cuda.is_available():
    DEVICE, ATTN_IMPL, DTYPE, DIST_BACKEND = "cuda", "flash_attention_2", torch.bfloat16, "nccl"
elif torch.backends.mps.is_available():
    DEVICE, ATTN_IMPL, DTYPE, DIST_BACKEND = "mps", "sdpa", torch.bfloat16, "gloo"
else:
    DEVICE, ATTN_IMPL, DTYPE, DIST_BACKEND = "cpu", "sdpa", torch.float32, "gloo"


def set_device(rank):
    """torch.cuda.set_device(rank) on CUDA; a no-op elsewhere."""
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
