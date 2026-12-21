"""Device and dtype resolution helpers for GTX 1650 BF16 execution (ADR-005)."""

import torch

from meeting_mind.domain.exceptions import EmbeddingError

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_device_and_dtype(device: str, dtype_name: str) -> tuple[str, torch.dtype]:
    """
    Validate CUDA availability loudly when requested and map dtype string to torch.dtype.
    Never silently degrades to CPU if CUDA is explicitly requested ([LOW-3]).
    """
    clean_device = device.strip().lower()
    if clean_device == "cuda" and not torch.cuda.is_available():
        raise EmbeddingError(
            "CUDA device requested but torch.cuda.is_available() is False. "
            "Verify NVIDIA drivers and install CUDA-enabled PyTorch (cu130)."
        )

    clean_dtype_name = dtype_name.strip().lower()
    if clean_dtype_name not in _DTYPE_MAP:
        raise ValueError(f"Unsupported torch dtype '{dtype_name}'. Choose from {list(_DTYPE_MAP)}.")

    dtype = _DTYPE_MAP[clean_dtype_name]
    if clean_device == "cpu" and dtype in (torch.float16, torch.bfloat16):
        # CPU PyTorch execution expects float32 for stable inference
        dtype = torch.float32

    return clean_device, dtype
