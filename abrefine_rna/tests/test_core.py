"""Core unit tests for ABRefine-RNA:
1. Batched FP32 Kabsch exactness, reflection handling, mask support, and gradient backprop.
2. Rigid-frame base reconstruction exact zero-distortion & SE(3) equivariance.
3. ABRefineRNAModel SE(3) rotation + translation equivariance.
4. FP32 numerical stability under BF16 autocast and extreme / near-coincident inputs.
5. EMA update, swap, and exact training weight restoration.
"""

from __future__ import annotations

import torch

from abrefine_rna.geometry.kabsch import (
    batched_kabsch_align,
    batched_kabsch_rmsd,
    reconstruct_rigid_group_from_frame,
)
from abrefine_rna.models.ema import ExponentialMovingAverage
from abrefine_rna.models.equiformer import ABRefineRNAModel


def random_rotation_matrix(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d.unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 2] = -q[:, 2]
    return q.float()


def test_batched_kabsch_exact_and_reflection() -> None:
    torch.manual_seed(42)
    bsz, k = 16, 10
    target = torch.randn(bsz, k, 3) * 3.0
    # Apply random proper rotations and translations to construct mobile
    rots = torch.stack([random_rotation_matrix(i + 1) for i in range(bsz)], dim=0)
    trans = torch.randn(bsz, 1, 3) * 10.0
    mobile = torch.bmm(target, rots.transpose(1, 2)) + trans

    rot_est, _, aligned = batched_kabsch_align(mobile, target)
    dets = torch.linalg.det(rot_est)
    assert torch.allclose(dets, torch.ones_like(dets), atol=1e-5)
    assert torch.allclose(aligned, target, atol=1e-4)

    rmsd, valid = batched_kabsch_rmsd(mobile, target)
    assert valid.all()
    assert (rmsd < 1e-4).all()

    # Reflected structure must still produce det(R) = +1 and positive RMSD
    reflected = target.clone()
    reflected[:, :, 0] *= -1.0
    rot_ref, _, _ = batched_kabsch_align(reflected, target)
    assert torch.allclose(torch.linalg.det(rot_ref), torch.ones(bsz), atol=1e-5)
    rmsd_ref, _ = batched_kabsch_rmsd(reflected, target)
    assert (rmsd_ref > 0.1).all()


def test_batched_kabsch_gradients_and_mask() -> None:
    torch.manual_seed(7)
    target = torch.randn(8, 10, 3) * 2.0
    # Include exact match, slightly perturbed, and masked-out units
    mobile = target.clone()
    mobile[1:] += 0.25 * torch.randn(7, 10, 3)
    mobile.requires_grad_(True)

    mask = torch.ones(8, 10, dtype=torch.bool)
    mask[0, 5:] = False  # 5 valid atoms
    mask[7, 2:] = False  # only 2 valid atoms -> invalid unit (min_atoms=3)

    rmsd, valid = batched_kabsch_rmsd(mobile, target, mask=mask)
    assert valid[:7].all() and not valid[7]
    assert rmsd[7].item() == 0.0

    loss = rmsd.sum()
    loss.backward()
    assert mobile.grad is not None
    assert torch.isfinite(mobile.grad).all()
    # Gradient should be non-zero on perturbed valid atoms and zero on masked-out atoms
    assert mobile.grad[1, :5].abs().sum().item() > 1e-3
    assert torch.allclose(mobile.grad[7], torch.zeros_like(mobile.grad[7]))


def test_rigid_frame_reconstruction_zero_distortion() -> None:
    torch.manual_seed(123)
    bsz, m = 12, 9
    init_group = torch.randn(bsz, m, 3) * 2.0
    o0 = torch.randn(bsz, 3)
    x0 = o0 + torch.tensor([1.45, 0.0, 0.0]) + 0.1 * torch.randn(bsz, 3)
    xy0 = o0 + torch.tensor([0.3, 1.4, 0.2]) + 0.1 * torch.randn(bsz, 3)

    rot = random_rotation_matrix(99)
    shift = torch.tensor([4.2, -3.1, 7.8])
    o1 = o0 @ rot.T + shift
    x1 = x0 @ rot.T + shift
    xy1 = xy0 @ rot.T + shift

    rec = reconstruct_rigid_group_from_frame(init_group, (o0, x0, xy0), (o1, x1, xy1))
    expected = init_group @ rot.T + shift
    assert torch.allclose(rec, expected, atol=1e-4)

    # Even under non-rigid perturbation of anchors, internal pairwise distances of reconstructed group are 100% preserved!
    x1_pert = x1 + 0.2 * torch.randn_like(x1)
    xy1_pert = xy1 + 0.2 * torch.randn_like(xy1)
    rec_pert = reconstruct_rigid_group_from_frame(init_group, (o0, x0, xy0), (o1, x1_pert, xy1_pert))
    d_init = torch.cdist(init_group, init_group)
    d_rec = torch.cdist(rec_pert, rec_pert)
    assert torch.allclose(d_init, d_rec, atol=1e-5)


def _make_toy_graph(n: int = 24, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=g) * 4.0
    z = torch.randint(6, 16, (n,), generator=g)
    atom_name_id = torch.randint(1, 29, (n,), generator=g)
    res_type = torch.randint(0, 4, (n,), generator=g)
    batch = torch.zeros(n, dtype=torch.long)
    # Build complete k-NN edges within cutoff
    dist = torch.cdist(pos, pos)
    mask = (dist > 1e-3) & (dist < 9.0)
    edge_index = mask.nonzero(as_tuple=False).t().contiguous()
    return pos, z, atom_name_id, res_type, edge_index, batch


def test_equiformer_se3_equivariance() -> None:
    torch.manual_seed(0)
    model = ABRefineRNAModel(
        num_layers=2,
        sphere_channels=24,
        attn_hidden_channels=16,
        num_heads=2,
        attn_alpha_channels=8,
        attn_value_channels=8,
        ffn_hidden_channels=24,
        edge_channels=16,
        lmax=2,
        mmax=2,
        grid_resolution=10,
        max_radius=9.0,
        num_distance_basis=32,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
    ).eval()

    pos, z, atom_name_id, res_type, edge_index, batch = _make_toy_graph(24, seed=11)
    with torch.no_grad():
        out = model(pos, z, atom_name_id, res_type, edge_index, batch)
        rot = random_rotation_matrix(2026)
        shift = torch.tensor([12.5, -8.3, 3.7])
        pos_rot = pos @ rot.T + shift
        out_rot = model(pos_rot, z, atom_name_id, res_type, edge_index, batch)
        expected = out @ rot.T

    max_err = (out_rot - expected).abs().max().item()
    assert max_err < 1e-4, f"SE(3) equivariance error too large: {max_err}"


def test_fp32_stability_under_bf16_autocast() -> None:
    torch.manual_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ABRefineRNAModel(
        num_layers=2,
        sphere_channels=24,
        attn_hidden_channels=16,
        num_heads=2,
        attn_alpha_channels=8,
        attn_value_channels=8,
        ffn_hidden_channels=24,
        edge_channels=16,
        lmax=2,
        mmax=2,
        grid_resolution=10,
        max_radius=9.0,
        num_distance_basis=32,
        extra_node_dim=16,
        alpha_drop=0.0,
        drop_path_rate=0.0,
    ).to(device)

    pos, z, atom_name_id, res_type, edge_index, batch = _make_toy_graph(20, seed=5)
    # Include a near-coincident atom pair to stress-test edge filtering and frames
    pos[1] = pos[0] + 1e-7
    pos, z, atom_name_id, res_type, edge_index, batch = (
        t.to(device) for t in (pos, z, atom_name_id, res_type, edge_index, batch)
    )
    extra = torch.randn(20, 16, device=device)

    autocast_dtype = torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=autocast_dtype):
        out = model(pos, z, atom_name_id, res_type, edge_index, batch, extra_node_feat=extra)
        loss = (out ** 2).mean()
    loss.backward()

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_ema_swap_and_restore() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3)
    w0 = lin.weight.detach().clone()
    ema = ExponentialMovingAverage(lin, decay=0.9)

    with torch.no_grad():
        lin.weight.add_(2.0)
    ema.update(lin)
    w_train = lin.weight.detach().clone()
    assert not torch.allclose(w_train, w0)

    with ema.average_parameters(lin):
        w_ema = lin.weight.detach().clone()
        assert not torch.allclose(w_ema, w_train)
        assert not torch.allclose(w_ema, w0)

    assert torch.allclose(lin.weight.detach(), w_train)


if __name__ == "__main__":
    tests = [
        test_batched_kabsch_exact_and_reflection,
        test_batched_kabsch_gradients_and_mask,
        test_rigid_frame_reconstruction_zero_distortion,
        test_equiformer_se3_equivariance,
        test_fp32_stability_under_bf16_autocast,
        test_ema_swap_and_restore,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} CORE UNIT TESTS PASSED!", flush=True)

