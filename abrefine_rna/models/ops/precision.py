"""FP32-or-higher precision helpers for equivariant geometry and graph reductions."""

from __future__ import annotations

import torch


def reduction_dtype(src: torch.Tensor) -> torch.dtype:
    if not src.is_floating_point():
        raise TypeError("precision reductions require floating-point tensors")
    return torch.float32 if src.dtype in (torch.float16, torch.bfloat16) else src.dtype


def grouped_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: int | None = None,
) -> torch.Tensor:
    """Mean over indexed groups in at least FP32."""
    dim = dim % src.ndim
    index = index.to(device=src.device, dtype=torch.long)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() else 0
    with torch.autocast(device_type=src.device.type, enabled=False):
        values = src.to(reduction_dtype(src)).movedim(dim, 0)
        total = values.new_zeros((dim_size, *values.shape[1:]))
        total.index_add_(0, index, values)
        counts = torch.bincount(index, minlength=dim_size).clamp_min(1)
        denom = counts.to(values.dtype).reshape(dim_size, *([1] * (values.ndim - 1)))
        return (total / denom).movedim(0, dim)


def center_by_graph(
    src: torch.Tensor,
    batch: torch.Tensor | None = None,
    dim: int = 0,
) -> torch.Tensor:
    """Subtract each graph's centroid in at least FP32."""
    with torch.autocast(device_type=src.device.type, enabled=False):
        values = src.to(reduction_dtype(src))
        if batch is None:
            return values - values.mean(dim=dim, keepdim=True)
        batch = batch.to(device=src.device, dtype=torch.long)
        means = grouped_mean(values, batch, dim=dim)
        return values - means.index_select(dim, batch)
