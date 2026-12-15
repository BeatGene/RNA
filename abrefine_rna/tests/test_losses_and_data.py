"""Unit tests for Phase 1 Shift Loss, RNA-RB Loss, Data_PT_V2 R1/R2 loading, and R2 reconstruction."""

from __future__ import annotations

from pathlib import Path
import torch

from abrefine_rna.data.dataset import build_dynamic_edges_gpu, collate_rna_batch, prepare_sample_from_pt
from abrefine_rna.data.r2_reconstruct import reconstruct_r2_to_all_atom
from abrefine_rna.losses.rna_rb_loss import RNARigidBodyLoss
from abrefine_rna.losses.shift_loss import ABRefineShiftLoss, compute_flexibility_weights


def test_shift_loss_asymmetry_and_zero_gate() -> None:
    loss_fn = ABRefineShiftLoss(mode="shift", huber_delta=0.5, quantile_tau=0.8, angle_weight=5.0)
    batch = torch.zeros(4, dtype=torch.long)
    mask = torch.ones(4, dtype=torch.bool)

    # Exact zero error -> near-zero loss and finite grad
    gt = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 0.01], [1.0, 1.0, 0.0]])
    pred = gt.clone().requires_grad_(True)
    val, metrics = loss_fn(pred, gt, mask, batch)
    val.backward()
    assert val.item() < 1e-4
    assert torch.isfinite(pred.grad).all()

    # Under-prediction vs over-prediction asymmetry (tau=0.8 penalizes under-prediction more)
    gt_u = torch.tensor([[3.0, 0.0, 0.0]])
    b1 = torch.zeros(1, dtype=torch.long)
    m1 = torch.ones(1, dtype=torch.bool)
    pred_under = torch.tensor([[2.0, 0.0, 0.0]])
    pred_over = torch.tensor([[4.0, 0.0, 0.0]])
    l_under, _ = loss_fn(pred_under, gt_u, m1, b1)
    l_over, _ = loss_fn(pred_over, gt_u, m1, b1)
    assert l_under.item() > l_over.item(), f"Expected under-pred {l_under.item()} > over-pred {l_over.item()}"

    # Flexibility weight normalization per graph
    plddt = torch.tensor([0.9, 0.3, 0.8, 0.2])
    w = compute_flexibility_weights(batch, mode="plddt", atom_plddt=plddt)
    assert abs(w.mean().item() - 1.0) < 1e-5
    assert w[3].item() > w[0].item()


def test_real_pt_r1_r2_rb_loss_and_reconstruction() -> None:
    # Run on a real server Data_PT_V2 sample if present
    val_root = Path.home() / "Data_PT_V2/val"
    if not val_root.is_dir():
        print("SKIP real PT test (Data_PT_V2 not present locally)")
        return
    pt_path = next(val_root.rglob("*.pt"))
    rb_loss_fn = RNARigidBodyLoss()

    # R1 test: native coordinates should have very low RB loss; distorted coordinates much higher
    s_r1 = prepare_sample_from_pt(pt_path, representation="r1")
    b_r1 = collate_rna_batch([s_r1])
    pos_nat = b_r1["pos_gt"].clone().requires_grad_(True)
    pos_dist = (b_r1["pos_gt"] + 0.35 * torch.randn_like(b_r1["pos_gt"])).requires_grad_(True)

    l_nat, m_nat = rb_loss_fn(
        pos_nat,
        res_type_id=b_r1["residue_type_seq"],
        base_atom_idx=b_r1["base_atom_idx"],
        ribose_atom_idx=b_r1["ribose_atom_idx"],
        phos_atom_idx=b_r1["phos_atom_idx"],
        r2_mode=False,
        bond_index=b_r1["bond_index"],
        ideal_bond_length=b_r1["ideal_bond_length"],
        angle_triplets=b_r1["angle_triplets"],
        angle_type_id=b_r1["angle_type_id"],
        edge_index=b_r1["static_edge_index"],
        clash_exclusion_index=b_r1["clash_exclusion_index"],
    )
    l_dist, m_dist = rb_loss_fn(
        pos_dist,
        res_type_id=b_r1["residue_type_seq"],
        base_atom_idx=b_r1["base_atom_idx"],
        ribose_atom_idx=b_r1["ribose_atom_idx"],
        phos_atom_idx=b_r1["phos_atom_idx"],
        r2_mode=False,
        bond_index=b_r1["bond_index"],
        ideal_bond_length=b_r1["ideal_bond_length"],
        angle_triplets=b_r1["angle_triplets"],
        angle_type_id=b_r1["angle_type_id"],
        edge_index=b_r1["static_edge_index"],
        clash_exclusion_index=b_r1["clash_exclusion_index"],
    )
    l_dist.backward()
    assert torch.isfinite(pos_dist.grad).all()
    assert l_dist.item() > l_nat.item() * 3.0, f"Expected distorted RB {l_dist.item():.4f} >> native {l_nat.item():.4f}"
    print(f"  R1 RB native={l_nat.item():.4f} (base={m_nat['rb_base']:.4f}, rib={m_nat['rb_ribose']:.4f}, phos={m_nat['rb_phos']:.4f}) vs distorted={l_dist.item():.4f}")

    # R2 test: identity reconstruction must exactly reproduce initial all-atom coordinates
    s_r2 = prepare_sample_from_pt(pt_path, representation="r2")
    raw = torch.load(pt_path, map_location="cpu", weights_only=True)
    init_all = raw["pos_pred"].float()
    rec_id = reconstruct_r2_to_all_atom(
        init_all_pos=init_all,
        refined_r2_pos=init_all[s_r2["r2_to_all_idx"]],
        r2_to_all_idx=s_r2["r2_to_all_idx"],
        atom_name_id=raw["atom_name_id"].long(),
        residue_index=raw["residue_index"].long(),
        residue_type_id=raw["residue_type_id"].long(),
    )
    max_id_err = (rec_id - init_all).abs().max().item()
    assert max_id_err < 1e-4, f"R2 identity reconstruction error: {max_id_err}"
    print(f"  R2 nodes={s_r2['num_atoms']} vs R1 nodes={s_r1['num_atoms']} ({s_r1['num_atoms']/s_r2['num_atoms']:.2f}x reduction), identity_err={max_id_err:.2e}")


def test_ccd_and_empirical_template_switching() -> None:
    """Verify Step 6.1 (N4): seamless switching between standard CCD and empirical templates with finite smooth grads."""
    rb_ccd = RNARigidBodyLoss(template_source="ccd")
    rb_emp = RNARigidBodyLoss(template_source="empirical")
    assert rb_ccd.base_templates.shape == rb_emp.base_templates.shape == (5, 12, 3)
    assert rb_ccd.ribose_templates.shape == rb_emp.ribose_templates.shape == (2, 8, 3)
    assert rb_ccd.phos_template.shape == rb_emp.phos_template.shape == (5, 3)

    # Synthetic 1-base + 1-ribose + 1-phosphate unit perturbed from CCD template -> smooth finite gradients
    base_a = rb_ccd.base_templates[0, :11].clone()
    rib_c3 = rb_ccd.ribose_templates[0].clone() + torch.tensor([10.0, 0.0, 0.0])
    phos = rb_ccd.phos_template.clone() + torch.tensor([20.0, 0.0, 0.0])
    pos0 = torch.cat([base_a, rib_c3, phos], dim=0)
    torch.manual_seed(123)
    pos_pert = (pos0 + 0.20 * torch.randn_like(pos0)).requires_grad_(True)

    base_idx = torch.full((1, 12), -1, dtype=torch.long)
    base_idx[0, :11] = torch.arange(0, 11)
    rib_idx = torch.arange(11, 19).unsqueeze(0)
    phos_idx = torch.arange(19, 24).unsqueeze(0)
    rtype = torch.tensor([0], dtype=torch.long)

    for loss_fn in (rb_ccd, rb_emp):
        p0 = pos0.clone().requires_grad_(True)
        l0, _ = loss_fn(p0, res_type_id=rtype, base_atom_idx=base_idx, ribose_atom_idx=rib_idx, phos_atom_idx=phos_idx)
        assert l0.item() < 1e-2, f"Expected near-zero flat-bottom RB loss on ideal template, got {l0.item()}"
        pp = pos_pert.detach().clone().requires_grad_(True)
        lp, _ = loss_fn(pp, res_type_id=rtype, base_atom_idx=base_idx, ribose_atom_idx=rib_idx, phos_atom_idx=phos_idx)
        lp.backward()
        assert lp.item() > 0.05
        assert pp.grad is not None and torch.isfinite(pp.grad).all()
        assert pp.grad.abs().sum().item() > 1e-3


if __name__ == "__main__":
    test_shift_loss_asymmetry_and_zero_gate()
    print("PASS test_shift_loss_asymmetry_and_zero_gate")
    test_ccd_and_empirical_template_switching()
    print("PASS test_ccd_and_empirical_template_switching")
    test_real_pt_r1_r2_rb_loss_and_reconstruction()
    print("PASS test_real_pt_r1_r2_rb_loss_and_reconstruction")
    print("ALL PHASE 1 LOSS & DATA UNIT TESTS PASSED!")
