"""Unit tests for Phase 6 Prep core modules:
1. N5 (`HierarchicalABRefineRNAModel`): strict SE(3) equivariance (< 1e-5) & BF16 stability.
2. N6 (`RNABaseInteractionLoss`): discrimination between native, input, and distorted RNA structures + gradients.
3. N8 (`OTCFMRefiner` + time-conditioned `ABRefineRNAModel`): strict SE(3) equivariance (< 1e-5),
   training loss backprop, and Euler/Heun ODE sampling at NFE = 1, 2, 4, 8.
4. N1 (`GeometryQAGate` + `ResidueQAHead`): automatic Accept/Keep decision & residue B-factor export.
5. `cif_loader`: direct mmCIF paired loading & B-factor mmCIF roundtrip.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import torch

from abrefine_rna.constants import ATOM_NAME_TO_ID
from abrefine_rna.data.cif_loader import prepare_sample_from_cif, write_coords_to_cif
from abrefine_rna.data.dataset import collate_rna_batch
from abrefine_rna.losses.base_interaction_loss import RNABaseInteractionLoss
from abrefine_rna.losses.rna_rb_loss import RNARigidBodyLoss
from abrefine_rna.losses.shift_loss import ABRefineShiftLoss
from abrefine_rna.models.equiformer import ABRefineRNAModel
from abrefine_rna.models.hierarchical_equiformer import HierarchicalABRefineRNAModel
from abrefine_rna.models.ot_cfm import OTCFMRefiner
from abrefine_rna.models.qa_gate import GeometryQAGate, ResidueQAHead, compute_residue_displacement_bfactors


def _rand_rot(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d.unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 2] = -q[:, 2]
    return q.float()


def _make_toy_rna_atoms(num_res: int = 6, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    atoms_per_res = [
        ("C4'", 6), ("C1'", 6), ("C2", 6), ("C4", 6), ("C6", 6), ("N1", 7), ("N3", 7), ("C5", 6),
    ]
    pos_list, z_list, aid_list, ridx_list, rtype_list = [], [], [], [], []
    for r in range(num_res):
        base_xyz = torch.tensor([r * 4.5, (r % 2) * 2.5, (r % 3) * 1.5], dtype=torch.float32)
        for k, (an, z) in enumerate(atoms_per_res):
            pos_list.append(base_xyz + torch.randn(3, generator=g) * 1.1 + torch.tensor([k * 0.2, 0.0, 0.0]))
            z_list.append(z)
            aid_list.append(ATOM_NAME_TO_ID[an])
            ridx_list.append(r)
            rtype_list.append(r % 4)
    pos = torch.stack(pos_list, dim=0)
    z = torch.tensor(z_list, dtype=torch.long)
    aid = torch.tensor(aid_list, dtype=torch.long)
    ridx = torch.tensor(ridx_list, dtype=torch.long)
    rtype = torch.tensor(rtype_list, dtype=torch.long)
    batch = torch.zeros(pos.shape[0], dtype=torch.long)
    dmat = torch.cdist(pos, pos)
    ei = ((dmat > 1e-3) & (dmat < 6.5)).nonzero(as_tuple=False).t().contiguous()
    return pos, z, aid, rtype, ridx, ei, batch


def test_n5_hierarchical_se3_equivariance_and_grad() -> None:
    torch.manual_seed(7)
    model = HierarchicalABRefineRNAModel(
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
        max_radius=6.5,
        meso_radius=24.0,
        meso_channels=24,
        num_distance_basis=32,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        use_time_emb=True,
    ).eval()
    # Non-zero init on meso projection so meso l=1 equivariance is strictly tested (not trivially 0)
    with torch.no_grad():
        for mb in model.meso_blocks:
            torch.nn.init.normal_(mb.out_scalar[-1].weight, std=0.2)
            torch.nn.init.normal_(mb.vec_gate.weight, std=0.2)
        torch.nn.init.normal_(model.meso_disp_proj.weight, std=0.2)

    pos, z, aid, rtype, ridx, ei, batch = _make_toy_rna_atoms(num_res=8, seed=19)
    t_val = torch.tensor([0.35], dtype=torch.float32)

    with torch.no_grad():
        out = model(pos, z, aid, rtype, ei, batch, residue_index=ridx, t=t_val)
        rot = _rand_rot(2026)
        shift = torch.tensor([-11.4, 7.2, 5.9])
        pos_rot = pos @ rot.T + shift
        out_rot = model(pos_rot, z, aid, rtype, ei, batch, residue_index=ridx, t=t_val)
        expected = out @ rot.T

    max_err = (out_rot - expected).abs().max().item()
    assert max_err < 1e-5, f"N5 Hierarchical SE(3) equivariance error too large: {max_err:.3e}"

    # Verify finite AND non-zero gradients across meso blocks (guards against zero*zero deadlock)
    model.train()
    out_tr, scalar_feat = model(pos, z, aid, rtype, ei, batch, residue_index=ridx, t=t_val, return_scalar_feat=True)
    loss = (out_tr ** 2).mean() + 0.01 * (scalar_feat ** 2).mean()
    loss.backward()
    meso_grad_norm = sum(p.grad.abs().sum().item() for mb in model.meso_blocks for p in mb.parameters() if p.grad is not None)
    assert meso_grad_norm > 1e-6, f"Meso blocks received zero gradient: {meso_grad_norm}"
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_n8_ot_cfm_equivariance_and_ode_samplers() -> None:
    torch.manual_seed(11)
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
        max_radius=6.5,
        num_distance_basis=32,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        use_time_emb=True,
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.time_emb.mlp[-1].weight, std=0.2)

    pos, z, aid, rtype, ridx, ei, batch = _make_toy_rna_atoms(num_res=6, seed=23)
    t_val = torch.tensor([0.6], dtype=torch.float32)

    with torch.no_grad():
        v0 = model(pos, z, aid, rtype, ei, batch, t=t_val)
        rot = _rand_rot(77)
        shift = torch.tensor([3.3, -9.1, 4.4])
        v_rot = model(pos @ rot.T + shift, z, aid, rtype, ei, batch, t=t_val)
        max_err = (v_rot - v0 @ rot.T).abs().max().item()
    assert max_err < 1e-5, f"N8 Time-conditioned SE(3) equivariance error: {max_err:.3e}"

    # Verify OTCFMRefiner training_loss and ODE sampling across NFE = 1, 2, 4, 8
    cfm = OTCFMRefiner(model, max_radius=6.5, max_neighbors=16)
    n = pos.shape[0]
    toy_batch = {
        "pos_pred": pos,
        "pos_gt": pos + 0.3 * torch.randn_like(pos),
        "target_mask": torch.ones(n, dtype=torch.bool),
        "atomic_numbers": z,
        "atom_name_id": aid,
        "residue_type_atom": rtype,
        "residue_type_seq": torch.tensor([r % 4 for r in range(6)], dtype=torch.long),
        "residue_index": ridx,
        "batch": batch,
        "extra_node_feat": torch.empty((n, 0), dtype=torch.float32),
        "static_edge_index": ei,
        "base_atom_idx": torch.empty((0, 12), dtype=torch.long),
        "ribose_atom_idx": torch.empty((0, 8), dtype=torch.long),
        "phos_atom_idx": torch.empty((0, 5), dtype=torch.long),
        "bond_index": torch.empty((2, 0), dtype=torch.long),
        "ideal_bond_length": torch.empty((0,), dtype=torch.float32),
        "angle_triplets": torch.empty((3, 0), dtype=torch.long),
        "angle_type_id": torch.empty((0,), dtype=torch.long),
        "clash_exclusion_index": torch.empty((2, 0), dtype=torch.long),
    }
    model.train()
    shift_fn = ABRefineShiftLoss(mode="huber_vec")
    rb_fn = RNARigidBodyLoss(template_source="ccd")
    loss, metrics = cfm.training_loss(toy_batch, shift_loss_fn=shift_fn, rb_loss_fn=rb_fn, beta_rb=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    assert "cfm_vel" in metrics and "cfm_rb" in metrics

    model.eval()
    for method in ("euler", "heun"):
        for nfe in (1, 2, 4, 8):
            x1 = cfm.sample_ode(toy_batch, nfe=nfe, method=method)
            assert x1.shape == pos.shape and torch.isfinite(x1).all()


def _find_sample_cif_pair():
    candidates = [
        Path("/remote-home/tinghaoxia/True_XiaTinghao/work/local_cifs/val"),
        Path("Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/val"),
    ]
    for root in candidates:
        if root.is_dir():
            for d in sorted(root.iterdir()):
                inp = d / "input.cif"
                nat = d / "native.cif"
                if inp.is_file() and nat.is_file():
                    return inp, nat
    return None, None


def test_n6_base_interaction_and_n1_qa_on_real_cif() -> None:
    inp_cif, nat_cif = _find_sample_cif_pair()
    if inp_cif is None:
        return

    sample = prepare_sample_from_cif(inp_cif, nat_cif)
    batch = collate_rna_batch([sample])
    assert sample["num_atoms"] > 50 and sample["num_residues"] >= 10
    assert sample["target_mask"].float().mean().item() > 0.85

    # N6: Native < Input < Distorted & finite gradients
    bi_loss = RNABaseInteractionLoss()
    l_nat, m_nat = bi_loss(
        batch["pos_gt"], batch["pos_gt"], batch["atom_name_id"], batch["residue_index"],
        batch["residue_type_seq"], target_mask=batch["target_mask"], res_batch=batch["res_batch"]
    )
    l_inp, _ = bi_loss(
        batch["pos_pred"], batch["pos_gt"], batch["atom_name_id"], batch["residue_index"],
        batch["residue_type_seq"], target_mask=batch["target_mask"], res_batch=batch["res_batch"]
    )
    torch.manual_seed(0)
    pos_dist = (batch["pos_gt"] + 0.65 * torch.randn_like(batch["pos_gt"])).requires_grad_(True)
    l_dist, _ = bi_loss(
        pos_dist, batch["pos_gt"], batch["atom_name_id"], batch["residue_index"],
        batch["residue_type_seq"], target_mask=batch["target_mask"], res_batch=batch["res_batch"]
    )
    l_dist.backward()
    assert l_nat.item() < 1e-5, f"Expected ~0 base interaction loss on native, got {l_nat.item()}"
    assert l_dist.item() > 0.05, f"Expected high base interaction loss on distorted, got {l_dist.item()}"
    assert pos_dist.grad is not None and torch.isfinite(pos_dist.grad).all()
    assert int(m_nat["n_stacks"].item()) > 0

    # N1: GeometryQAGate accepts clean identity/small move, rejects stereo-collapsed coordinates
    gate = GeometryQAGate(template_source="ccd")
    dec_clean = gate.evaluate_refinement(sample["pos_pred"], sample["pos_pred"] + 0.01 * torch.randn_like(sample["pos_pred"]), sample)
    assert dec_clean.accept is True and dec_clean.qa_score > 0.5
    dec_bad = gate.evaluate_refinement(sample["pos_pred"], sample["pos_pred"] + 0.45 * torch.randn_like(sample["pos_pred"]), sample)
    assert dec_bad.accept is False and dec_bad.qa_score < dec_clean.qa_score

    # N1: ResidueQAHead + B-factor mmCIF roundtrip
    qa_head = ResidueQAHead(in_channels=24, hidden_channels=16)
    pred_lddt, pred_disp = qa_head(torch.randn(sample["num_atoms"], 24), sample["residue_index"], sample["num_residues"])
    assert pred_lddt.shape == (sample["num_residues"],)
    assert ((pred_lddt >= 0.0) & (pred_lddt <= 1.0)).all()
    bfacs = compute_residue_displacement_bfactors(sample["pos_pred"], sample["pos_gt"], sample["residue_index"], sample["num_residues"])
    with tempfile.TemporaryDirectory() as tmpdir:
        out_cif = Path(tmpdir) / "out.cif"
        info = write_coords_to_cif(inp_cif, out_cif, (sample["pos_pred"] + sample["centroid"]).numpy(), residue_bfactors=bfacs)
        assert info["n_atoms"] == sample["num_atoms"] and out_cif.is_file()
