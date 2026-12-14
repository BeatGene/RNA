"""Fully vectorized FP32 batched Kabsch alignment and local rigid-frame primitives.

Zero Python loops: single batched `torch.linalg.svd` over `[B, 3, 3]` with:
  - Forced FP32 (autocast disabled) to prevent BF16/FP16 SVD instability
  - Proper SO(3) reflection correction (det(R) = +1)
  - Gradient-safe RMSD: sqrt(mse + eps) so gradients remain finite at 0 RMSD
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def batched_kabsch_align(
    mobile: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute optimal rigid-body transformation aligning `mobile` onto `target`.

    Args:
        mobile: `[B, K, 3]` coordinates to be rotated/translated (typically predicted coordinates).
        target: `[B, K, 3]` reference template coordinates (typically ideal rigid template).
        mask: Optional `[B, K]` boolean or `{0, 1}` float mask of valid atoms.
        eps: Small numerical stabilizer.

    Returns:
        rot: `[B, 3, 3]` proper rotation matrices (`det(rot) == +1`).
        trans: `[B, 1, 3]` translations such that `aligned = mobile @ rot.transpose(-1, -2) + trans`.
        aligned: `[B, K, 3]` aligned `mobile` coordinates in `target` frame.
    """
    if mobile.shape != target.shape or mobile.ndim != 3 or mobile.shape[-1] != 3:
        raise ValueError(f"Expected [B, K, 3] tensors, got {mobile.shape} and {target.shape}")

    with torch.autocast(device_type=mobile.device.type, enabled=False):
        p = mobile.float()
        q = target.float()
        bsz = p.shape[0]
        if mask is None:
            w = torch.ones(p.shape[:2], dtype=torch.float32, device=p.device)
        else:
            w = mask.to(dtype=torch.float32, device=p.device)

        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
        w_exp = w.unsqueeze(-1)  # [B, K, 1]

        p_mean = (p * w_exp).sum(dim=1, keepdim=True) / w_sum.unsqueeze(-1)  # [B, 1, 3]
        q_mean = (q * w_exp).sum(dim=1, keepdim=True) / w_sum.unsqueeze(-1)  # [B, 1, 3]

        p_c = (p - p_mean) * w_exp
        q_c = (q - q_mean) * w_exp

        # Covariance H = P_c^T Q_c -> compute SVD in FP64 with distinct symmetry-breaking diagonal jitter
        # to guarantee distinct singular values (prevents 1/(s_i^2 - s_j^2) NaN in SVD backward!).
        cov = torch.bmm(p_c.transpose(1, 2), q_c).double()
        jitter = torch.diag(torch.tensor([1e-5, 2e-5, 3e-5], dtype=torch.float64, device=p.device)).unsqueeze(0)
        cov_reg = cov + jitter

        u, _, vh = torch.linalg.svd(cov_reg)
        v = vh.transpose(1, 2)
        ut = u.transpose(1, 2)

        # Ensure right-handed rotation (det(R) = +1)
        det = torch.linalg.det(torch.bmm(v, ut))
        sign = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
        diag = torch.ones((bsz, 3), dtype=torch.float64, device=p.device)
        diag[:, 2] = sign
        # R = V diag(1, 1, sign) U^T  so that (p_c @ R^T) ~ q_c
        rot = torch.bmm(v * diag.unsqueeze(1), ut).float()

        aligned = torch.bmm(p - p_mean, rot.transpose(1, 2)) + q_mean
        trans = q_mean - torch.bmm(p_mean, rot.transpose(1, 2))
        return rot, trans, aligned


def batched_kabsch_rmsd(
    mobile: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    min_atoms: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable batched FP32 Kabsch RMSD over `[B, K, 3]` rigid units.

    Returns:
        rmsd: `[B]` per-unit RMSD (0.0 for units with `< min_atoms` valid atoms).
        valid_unit: `[B]` boolean mask indicating units with `>= min_atoms` valid atoms.
    """
    with torch.autocast(device_type=mobile.device.type, enabled=False):
        p = mobile.float()
        q = target.float()
        if mask is None:
            w = torch.ones(p.shape[:2], dtype=torch.float32, device=p.device)
        else:
            w = mask.to(dtype=torch.float32, device=p.device)

        counts = w.sum(dim=1)  # [B]
        valid_unit = counts >= float(min_atoms)

        if not valid_unit.any():
            return torch.zeros(p.shape[0], dtype=torch.float32, device=p.device), valid_unit

        _, _, aligned = batched_kabsch_align(p, q, mask=w, eps=eps)
        sq_err = ((aligned - q) ** 2).sum(dim=-1) * w  # [B, K]
        mse = sq_err.sum(dim=1) / counts.clamp_min(1.0)
        # Gradient-safe sqrt: shift by eps inside sqrt and subtract sqrt(eps) so exact 0 gives ~0
        rmsd = torch.sqrt(mse + eps) - (eps ** 0.5)
        rmsd = torch.where(valid_unit, rmsd.clamp_min(0.0), torch.zeros_like(rmsd))
        return rmsd, valid_unit


def build_local_frame(
    origin: torch.Tensor,
    x_point: torch.Tensor,
    xy_point: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct right-handed orthonormal local frames `(R, origin)` from 3 anchor points.

    Args:
        origin: `[..., 3]` frame origin (e.g. C1' or N9/N1).
        x_point: `[..., 3]` defines +x axis `normalize(x_point - origin)`.
        xy_point: `[..., 3]` defines xy-plane; +y is Gram-Schmidt orthogonalized component.

    Returns:
        rot: `[..., 3, 3]` orthonormal rotation matrix whose columns are `(e_x, e_y, e_z)`.
        origin: `[..., 3]` float32 origin.
    """
    with torch.autocast(device_type=origin.device.type, enabled=False):
        o = origin.float()
        v1 = x_point.float() - o
        v2 = xy_point.float() - o

        e_x = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(eps)
        proj = (v2 * e_x).sum(dim=-1, keepdim=True) * e_x
        u_y = v2 - proj
        e_y = u_y / u_y.norm(dim=-1, keepdim=True).clamp_min(eps)
        e_z = torch.cross(e_x, e_y, dim=-1)
        e_z = e_z / e_z.norm(dim=-1, keepdim=True).clamp_min(eps)

        rot = torch.stack([e_x, e_y, e_z], dim=-1)  # [..., 3, 3]
        return rot, o


def reconstruct_rigid_group_from_frame(
    init_group_coords: torch.Tensor,
    init_anchors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    refined_anchors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Rigidly transport an entire atom group (e.g. a nucleotide base) using refined local frame.

    Preserves 100% of internal bond lengths, bond angles, planarity, and initial chi-angle
    orientation relative to the `(C4', C1', N9/N1)` anchor triad!

    Args:
        init_group_coords: `[B, M, 3]` initial (ideal/Protenix) coordinates of the rigid group.
        init_anchors: `(origin, x_point, xy_point)` each `[B, 3]` in initial structure.
        refined_anchors: `(origin, x_point, xy_point)` each `[B, 3]` in refined structure.

    Returns:
        refined_group_coords: `[B, M, 3]` rigidly transformed coordinates (zero internal distortion).
    """
    with torch.autocast(device_type=init_group_coords.device.type, enabled=False):
        r_init, o_init = build_local_frame(*init_anchors)
        r_ref, o_ref = build_local_frame(*refined_anchors)
        # Transform to local coords: local = (x - o_init) @ R_init
        local = torch.bmm(init_group_coords.float() - o_init.unsqueeze(1), r_init)
        # Transform back to global coords in refined frame: global = local @ R_ref^T + o_ref
        return torch.bmm(local, r_ref.transpose(1, 2)) + o_ref.unsqueeze(1)
