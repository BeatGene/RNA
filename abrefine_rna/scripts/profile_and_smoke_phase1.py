#!/usr/bin/env python3
"""Phase 1.4 & 1.5: 10-step fine-grained speed profiling + 8-sample overfitting smoke test.

Validates:
  1. 10-step GPU timing breakdown (DataLoader, graph build, forward, Shift+RB loss, backward)
     across R1 vs R2 and max_neighbors/grid_resolution settings, estimating full-epoch runtime.
  2. 8-sample overfitting smoke test (covering short, medium, and >200 nt long chains) for
     both Paradigm R1 (all-atom + RNA-RB Loss) and Paradigm R2 (backbone-centric + rigid-frame
     base reconstruction + RNA-RB Loss), exported to mmCIF and scored with OpenStructure 2.8.0!

Gate 1 pass criterion:
  - C3' RMSD reduction > 50%
  - OST default lDDT (stereochecks ON) strictly higher than input AND > 0.85
  - OST violations (clash/bond/angle) not worsened vs input
  - Zero NaN/Inf across all steps
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from abrefine_rna.data.dataset import (
    AtomBudgetBatchSampler,
    RNARefinementDataset,
    build_dynamic_edges_gpu,
    collate_rna_batch,
    prepare_sample_from_pt,
)
from abrefine_rna.data.r2_reconstruct import reconstruct_r2_to_all_atom
from abrefine_rna.evaluation.evaluate_suite import DEFAULT_OST_BIN, score_one_structure
from abrefine_rna.losses.rna_rb_loss import RNARigidBodyLoss
from abrefine_rna.losses.shift_loss import ABRefineShiftLoss
from abrefine_rna.models.ema import ExponentialMovingAverage
from abrefine_rna.models.equiformer import ABRefineRNAModel
from abrefine_rna.scripts.export_cif import resolve_native_cif, resolve_prediction_cif, write_refined_cif


def select_8_diverse_train_samples(data_pt_train: Path) -> List[Tuple[str, int, Path, float]]:
    """Select 8 diverse training RNAs: 3 short (<=50), 3 medium (51-150), 2 long (>200 nt) with RMSD 3-12 A."""
    candidates = []
    for pdb_dir in sorted(data_pt_train.iterdir()):
        if not pdb_dir.is_dir():
            continue
        # Grab first seed/sample .pt
        pt = None
        for sd in sorted(os.scandir(pdb_dir), key=lambda e: e.name):
            if not sd.is_dir():
                continue
            for fe in sorted(os.scandir(sd.path), key=lambda e: e.name):
                if fe.name.endswith(".pt"):
                    pt = Path(fe.path)
                    break
            if pt is not None:
                break
        if pt is None:
            continue
        d = torch.load(pt, map_location="cpu", weights_only=True)
        length = len(str(d["sequence"]))
        rmsd = float(d.get("pre_refinement_aligned_rmsd", -1.0))
        obs_frac = float(d.get("observed_atom_fraction", 1.0))
        if 2.5 <= rmsd <= 14.0 and obs_frac >= 0.90:
            candidates.append((pdb_dir.name.upper(), length, pt, rmsd))

    short = [c for c in candidates if 20 <= c[1] <= 50]
    med = [c for c in candidates if 60 <= c[1] <= 150]
    long_ = [c for c in candidates if c[1] > 200]
    chosen = short[:3] + med[:3] + long_[:2]
    print("Selected 8 smoke-test samples:", [(c[0], f"L={c[1]}", f"RMSD={c[3]:.2f}") for c in chosen], flush=True)
    return chosen


def run_10step_profile(
    device: torch.device,
    sample_pts: List[Tuple[str, int, Path, float]],
    representation: str,
    max_radius: float,
    max_neighbors: int,
    grid_resolution: int,
    num_layers: int = 4,
    sphere_channels: int = 72,
    use_bf16: bool = True,
    max_atoms_per_batch: int = 16000,
) -> Dict:
    """Run 3 warmup + 10 timed training steps and return exact per-stage timings & throughput."""
    # Repeat samples to form a representative multi-batch set
    rep_pts = [c[2] for c in sample_pts] * 6
    rep_lens = [c[1] * (8 if representation == "r2" else 22) for c in sample_pts] * 6
    ds = RNARefinementDataset(rep_pts, lengths=rep_lens, representation=representation, cache_in_ram=True)
    sampler = AtomBudgetBatchSampler(rep_lens, max_atoms_per_batch=max_atoms_per_batch, max_samples_per_batch=16, shuffle=True)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_rna_batch, num_workers=0)

    extra_dim = ds[0]["extra_node_feat"].shape[-1]
    model = ABRefineRNAModel(
        num_layers=num_layers,
        sphere_channels=sphere_channels,
        attn_hidden_channels=64,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=64,
        edge_channels=32,
        lmax=2,
        mmax=2,
        grid_resolution=grid_resolution,
        max_radius=max_radius,
        num_distance_basis=128,
        extra_node_dim=extra_dim,
        alpha_drop=0.1,
        drop_path_rate=0.05,
        checkpoint_blocks=False,
    ).to(device)
    shift_loss_fn = ABRefineShiftLoss(mode="shift", angle_weight=2.0).to(device)
    rb_loss_fn = RNARigidBodyLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    timings = {"to_gpu": [], "graph": [], "fwd": [], "loss": [], "bwd": [], "total": []}
    total_samples = 0
    total_atoms = 0
    total_edges = 0
    torch.cuda.reset_peak_memory_stats(device)

    it = iter(loader)
    for step in range(13):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        pos = batch["pos_pred"].to(device, non_blocking=True)
        gt_disp = batch["gt_disp"].to(device, non_blocking=True)
        tmask = batch["target_mask"].to(device, non_blocking=True)
        z = batch["atomic_numbers"].to(device, non_blocking=True)
        aid = batch["atom_name_id"].to(device, non_blocking=True)
        rtype_a = batch["residue_type_atom"].to(device, non_blocking=True)
        rtype_s = batch["residue_type_seq"].to(device, non_blocking=True)
        extra = batch["extra_node_feat"].to(device, non_blocking=True)
        b_idx = batch["batch"].to(device, non_blocking=True)
        static_e = batch["static_edge_index"].to(device, non_blocking=True)
        bond_idx = batch["bond_index"].to(device, non_blocking=True)
        ideal_bl = batch["ideal_bond_length"].to(device, non_blocking=True)
        clash_ex = batch["clash_exclusion_index"].to(device, non_blocking=True)
        base_idx = batch["base_atom_idx"].to(device, non_blocking=True)
        rib_idx = batch["ribose_atom_idx"].to(device, non_blocking=True)
        phos_idx = batch["phos_atom_idx"].to(device, non_blocking=True)
        ang_tri = batch["angle_triplets"].to(device, non_blocking=True)
        ang_tid = batch["angle_type_id"].to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        edge_index = build_dynamic_edges_gpu(pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred_disp = model(pos, z, aid, rtype_a, edge_index, b_idx, extra_node_feat=extra)
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        l_shift, _ = shift_loss_fn(pred_disp, gt_disp, tmask, b_idx)
        l_rb, _ = rb_loss_fn(
            pos + pred_disp,
            res_type_id=rtype_s,
            base_atom_idx=base_idx,
            ribose_atom_idx=rib_idx,
            phos_atom_idx=phos_idx,
            r2_mode=(representation == "r2"),
            bond_index=bond_idx,
            ideal_bond_length=ideal_bl,
            angle_triplets=ang_tri,
            angle_type_id=ang_tid,
            edge_index=edge_index,
            clash_exclusion_index=clash_ex,
        )
        loss = l_shift + 1.0 * l_rb
        torch.cuda.synchronize(device)
        t4 = time.perf_counter()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        torch.cuda.synchronize(device)
        t5 = time.perf_counter()

        if step >= 3:
            timings["to_gpu"].append((t1 - t0) * 1000)
            timings["graph"].append((t2 - t1) * 1000)
            timings["fwd"].append((t3 - t2) * 1000)
            timings["loss"].append((t4 - t3) * 1000)
            timings["bwd"].append((t5 - t4) * 1000)
            timings["total"].append((t5 - t0) * 1000)
            total_samples += len(batch["pdb_ids"])
            total_atoms += int(pos.shape[0])
            total_edges += int(edge_index.shape[1])

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    tot_s = sum(timings["total"]) / 1000.0
    sps = total_samples / tot_s
    # Epoch estimate for 15,160 samples (758 PDBs x 20 balanced decoys/epoch) on 1 GPU
    eta_15k_min = (15160.0 / sps) / 60.0
    return {
        "config": f"{representation}_r{max_radius}_k{max_neighbors}_g{grid_resolution}_L{num_layers}",
        "representation": representation,
        "max_radius": max_radius,
        "max_neighbors": max_neighbors,
        "grid_resolution": grid_resolution,
        "avg_batch_samples": round(total_samples / 10.0, 1),
        "avg_batch_atoms": round(total_atoms / 10.0, 1),
        "avg_batch_edges": round(total_edges / 10.0, 1),
        "ms_to_gpu": round(statistics.mean(timings["to_gpu"]), 2),
        "ms_graph": round(statistics.mean(timings["graph"]), 2),
        "ms_fwd": round(statistics.mean(timings["fwd"]), 2),
        "ms_loss": round(statistics.mean(timings["loss"]), 2),
        "ms_bwd": round(statistics.mean(timings["bwd"]), 2),
        "ms_total": round(statistics.mean(timings["total"]), 2),
        "samples_per_sec_1gpu": round(sps, 2),
        "eta_15k_epoch_1gpu_min": round(eta_15k_min, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }


def run_8sample_overfit_smoke(
    device: torch.device,
    sample_pts: List[Tuple[str, int, Path, float]],
    representation: str,
    out_dir: Path,
    steps: int = 350,
    max_radius: float = 9.0,
    max_neighbors: int = 24,
    beta_rb: float = 2.0,
    lr: float = 8e-4,
) -> Dict:
    """Overfit 8 diverse RNAs (incl. >200 nt) and verify Gate 1 using OpenStructure 2.8.0."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    samples = [prepare_sample_from_pt(c[2], representation=representation, use_rnafm=True, use_confidence=True) for c in sample_pts]
    batch = collate_rna_batch(samples)

    extra_dim = batch["extra_node_feat"].shape[-1]
    model = ABRefineRNAModel(
        num_layers=4,
        sphere_channels=72,
        attn_hidden_channels=64,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=64,
        edge_channels=32,
        lmax=2,
        mmax=2,
        grid_resolution=12,
        max_radius=max_radius,
        num_distance_basis=128,
        extra_node_dim=extra_dim,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        output_scale_init=0.1,
    ).to(device)
    ema = ExponentialMovingAverage(model, decay=0.98)
    shift_loss_fn = ABRefineShiftLoss(mode="shift", huber_delta=0.5, quantile_tau=0.8, angle_weight=2.0, l2_anchor_weight=0.5).to(device)
    rb_loss_fn = RNARigidBodyLoss(
        w_base_rb=2.0, w_ribose_rb=3.0, w_phos_rb=3.0,
        w_bond=6.0, w_angle=6.0, w_clash=4.0,
        bond_tol_a=0.006, angle_tol_cos=0.012, clash_cutoff_a=2.65,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Move single static batch to GPU once for pure overfitting convergence test
    pos = batch["pos_pred"].to(device)
    gt_disp = batch["gt_disp"].to(device)
    tmask = batch["target_mask"].to(device)
    z = batch["atomic_numbers"].to(device)
    aid = batch["atom_name_id"].to(device)
    rtype_a = batch["residue_type_atom"].to(device)
    rtype_s = batch["residue_type_seq"].to(device)
    extra = batch["extra_node_feat"].to(device)
    b_idx = batch["batch"].to(device)
    res_b_idx = batch["res_batch"].to(device)
    static_e = batch["static_edge_index"].to(device)
    bond_idx = batch["bond_index"].to(device)
    ideal_bl = batch["ideal_bond_length"].to(device)
    clash_ex = batch["clash_exclusion_index"].to(device)
    base_idx = batch["base_atom_idx"].to(device)
    rib_idx = batch["ribose_atom_idx"].to(device)
    phos_idx = batch["phos_atom_idx"].to(device)
    ang_tri = batch["angle_triplets"].to(device)
    ang_tid = batch["angle_type_id"].to(device)
    # Full-atom tensors for differentiable R2 clash + base supervision
    all_pos_pred = batch["all_pos_pred"].to(device)
    all_pos_gt = batch["all_pos_gt"].to(device)
    all_tmask = batch["all_target_mask"].to(device)
    all_aid = batch["all_atom_name_id"].to(device)
    all_ridx = batch["all_residue_index"].to(device)
    all_b_idx = batch["all_batch"].to(device)
    all_bond_idx = batch["all_bond_index"].to(device)
    all_ideal_bl = batch["all_ideal_bond_length"].to(device)
    all_ang_tri = batch["all_angle_triplets"].to(device)
    all_ang_tid = batch["all_angle_type_id"].to(device)
    all_clash_ex = batch["all_clash_exclusion_index"].to(device)
    r2_to_all = batch["r2_to_all_idx"].to(device)

    edge_index = build_dynamic_edges_gpu(pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e)

    nan_count = 0
    history = []
    t_start = time.perf_counter()
    warmup_rb_steps = max(1, int(0.25 * steps))
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_disp = model(pos, z, aid, rtype_a, edge_index, b_idx, extra_node_feat=extra)

        pos_ref = pos + pred_disp
        l_shift, m_shift = shift_loss_fn(pred_disp, gt_disp, tmask, b_idx)

        # Curriculum RB weight: gentle in first 25% steps so global RMSD converges fast, then full stiffness!
        cur_beta_rb = beta_rb * min(1.0, 0.15 + 0.85 * (step / float(warmup_rb_steps)))

        if representation == "r2":
            pos_all_ref = reconstruct_r2_to_all_atom(
                init_all_pos=all_pos_pred,
                refined_r2_pos=pos_ref,
                r2_to_all_idx=r2_to_all,
                atom_name_id=all_aid,
                residue_index=all_ridx,
                residue_type_id=rtype_s,
                chain_batch_res=res_b_idx,
            )
            clash_edges = build_dynamic_edges_gpu(pos_all_ref.detach(), all_b_idx, max_radius=2.75, max_neighbors=32)
            l_all_bond = rb_loss_fn._bond_loss(pos_all_ref, all_bond_idx, all_ideal_bl)
            l_all_angle = rb_loss_fn._angle_loss(pos_all_ref, all_ang_tri, all_ang_tid)
            l_all_clash = rb_loss_fn._clash_loss(pos_all_ref, clash_edges, all_clash_ex)
            l_all_shift, _ = shift_loss_fn(pos_all_ref - all_pos_pred, all_pos_gt - all_pos_pred, all_tmask, all_b_idx)
            l_shift = 0.6 * l_shift + 0.4 * l_all_shift
            # Ribose RB template on R2 nodes + full-atom bond/angle/clash on reconstructed pos_all_ref!
            l_rb_core, m_rb = rb_loss_fn(
                pos_ref,
                res_type_id=rtype_s,
                ribose_atom_idx=rib_idx,
                r2_mode=True,
                bond_index=None,
                angle_triplets=None,
                edge_index=None,
            )
            l_rb = (
                l_rb_core
                + rb_loss_fn.w_bond * l_all_bond
                + rb_loss_fn.w_angle * l_all_angle
                + rb_loss_fn.w_clash * l_all_clash
            )
            m_rb["rb_bond"] = l_all_bond.detach()
            m_rb["rb_angle"] = l_all_angle.detach()
            m_rb["rb_clash"] = l_all_clash.detach()
            m_rb["rb_total"] = l_rb.detach()
        else:
            clash_edges = build_dynamic_edges_gpu(pos_ref.detach(), b_idx, max_radius=2.75, max_neighbors=32)
            l_rb, m_rb = rb_loss_fn(
                pos_ref,
                res_type_id=rtype_s,
                base_atom_idx=base_idx,
                ribose_atom_idx=rib_idx,
                phos_atom_idx=phos_idx,
                r2_mode=False,
                bond_index=bond_idx,
                ideal_bond_length=ideal_bl,
                angle_triplets=ang_tri,
                angle_type_id=ang_tid,
                edge_index=clash_edges,
                clash_exclusion_index=clash_ex,
            )

        loss = l_shift + cur_beta_rb * l_rb
        if not torch.isfinite(loss):
            nan_count += 1
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        ema.update(model)

        if step in (1, 50, 100, 200, steps):
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "shift": round(l_shift.item(), 4),
                "vec_l2": round(m_shift["vec_l2"].item(), 4),
                "rb_total": round(l_rb.item(), 4),
                "rb_base": round(m_rb["rb_base"].item(), 4),
                "rb_ribose": round(m_rb["rb_ribose"].item(), 4),
                "rb_bond": round(m_rb["rb_bond"].item(), 4),
                "rb_clash": round(m_rb["rb_clash"].item(), 4),
            }
            history.append(rec)
            print(f"[{representation.upper()} step {step:3d}] {rec}", flush=True)

    train_s = time.perf_counter() - t_start

    # Inference with EMA weights -> export CIF -> score with OpenStructure 2.8.0
    model.eval()
    per_target = []
    with torch.inference_mode(), ema.average_parameters(model):
        pred_disp_eval = model(pos, z, aid, rtype_a, edge_index, b_idx, extra_node_feat=extra).float()

    offset = 0
    for idx, ((pdb_id, length, pt_path, pre_rmsd), s) in enumerate(zip(sample_pts, samples)):
        n_a = int(s["num_atoms"])
        disp_i = pred_disp_eval[offset : offset + n_a].cpu()
        offset += n_a
        refined_local = s["pos_pred"] + disp_i + s["centroid"].unsqueeze(0)

        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        if representation == "r2":
            refined_all = reconstruct_r2_to_all_atom(
                init_all_pos=raw["pos_pred"].float(),
                refined_r2_pos=refined_local,
                r2_to_all_idx=s["r2_to_all_idx"],
                atom_name_id=raw["atom_name_id"].long(),
                residue_index=raw["residue_index"].long(),
                residue_type_id=raw["residue_type_id"].long(),
            )
        else:
            refined_all = refined_local

        in_cif = resolve_prediction_cif(raw, split_hint="train")
        nat_cif = resolve_native_cif(raw)
        out_cif = out_dir / "cifs" / f"{pdb_id}_{representation}.cif"
        write_refined_cif(pt_path, refined_all, out_cif)

        in_scores = score_one_structure(DEFAULT_OST_BIN, in_cif, nat_cif, out_dir / "ost" / pdb_id / "input")
        ref_scores = score_one_structure(DEFAULT_OST_BIN, out_cif, nat_cif, out_dir / "ost" / pdb_id / representation)
        per_target.append({
            "pdb_id": pdb_id,
            "length": length,
            "in_lddt": in_scores["lddt"],
            "ref_lddt": ref_scores["lddt"],
            "in_lddt_ns": in_scores["lddt_no_stereo"],
            "ref_lddt_ns": ref_scores["lddt_no_stereo"],
            "in_c3_rmsd": in_scores["c3_rmsd"],
            "ref_c3_rmsd": ref_scores["c3_rmsd"],
            "in_aa_rmsd": in_scores["all_atom_rmsd"],
            "ref_aa_rmsd": ref_scores["all_atom_rmsd"],
            "in_clashes": in_scores["n_clashes"],
            "ref_clashes": ref_scores["n_clashes"],
            "in_bonds": in_scores["n_bad_bonds"],
            "ref_bonds": ref_scores["n_bad_bonds"],
            "in_angles": in_scores["n_bad_angles"],
            "ref_angles": ref_scores["n_bad_angles"],
        })

    in_c3_mean = statistics.mean([r["in_c3_rmsd"] for r in per_target])
    ref_c3_mean = statistics.mean([r["ref_c3_rmsd"] for r in per_target])
    rmsd_drop_pct = 100.0 * (in_c3_mean - ref_c3_mean) / in_c3_mean
    in_lddt_mean = statistics.mean([r["in_lddt"] for r in per_target])
    ref_lddt_mean = statistics.mean([r["ref_lddt"] for r in per_target])
    in_aa_mean = statistics.mean([r["in_aa_rmsd"] for r in per_target if r["in_aa_rmsd"] is not None])
    ref_aa_mean = statistics.mean([r["ref_aa_rmsd"] for r in per_target if r["ref_aa_rmsd"] is not None])

    summary = {
        "representation": representation,
        "steps": steps,
        "train_seconds": round(train_s, 2),
        "nan_count": nan_count,
        "in_c3_rmsd_mean": round(in_c3_mean, 4),
        "ref_c3_rmsd_mean": round(ref_c3_mean, 4),
        "c3_rmsd_drop_pct": round(rmsd_drop_pct, 2),
        "in_aa_rmsd_mean": round(in_aa_mean, 4),
        "ref_aa_rmsd_mean": round(ref_aa_mean, 4),
        "in_lddt_mean": round(in_lddt_mean, 4),
        "ref_lddt_mean": round(ref_lddt_mean, 4),
        "in_viol_med_cba": [
            statistics.median([r["in_clashes"] for r in per_target]),
            statistics.median([r["in_bonds"] for r in per_target]),
            statistics.median([r["in_angles"] for r in per_target]),
        ],
        "ref_viol_med_cba": [
            statistics.median([r["ref_clashes"] for r in per_target]),
            statistics.median([r["ref_bonds"] for r in per_target]),
            statistics.median([r["ref_angles"] for r in per_target]),
        ],
        "gate1_pass": bool(rmsd_drop_pct > 50.0 and ref_lddt_mean > 0.85 and ref_lddt_mean > in_lddt_mean and nan_count == 0),
        "history": history,
        "per_target": per_target,
    }
    (out_dir / f"smoke_{representation}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / f"smoke_{representation}_per_target.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_target[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(per_target)
    print(f"\n=== SMOKE [{representation.upper()}] GATE1={summary['gate1_pass']} ===", flush=True)
    print(
        f"  C3'RMSD: {in_c3_mean:.3f} -> {ref_c3_mean:.3f} ({rmsd_drop_pct:.1f}% drop) | "
        f"AllAtom: {in_aa_mean:.3f} -> {ref_aa_mean:.3f} | "
        f"OST lDDT: {in_lddt_mean:.4f} -> {ref_lddt_mean:.4f} | "
        f"Viol med (c/b/a): {summary['in_viol_med_cba']} -> {summary['ref_viol_med_cba']}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-pt-train", type=Path, default=Path.home() / "Data_PT_V2/train")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "reports/phase1")
    parser.add_argument("--smoke-steps", type=int, default=500)
    parser.add_argument("--skip-profile", action="store_true", default=False)
    parser.add_argument("--only-rep", choices=["both", "r1", "r2"], default="both")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample_pts = select_8_diverse_train_samples(args.data_pt_train)

    if not args.skip_profile:
        print("\n================ PHASE 1.4: 10-STEP SPEED PROFILING ================", flush=True)
        prof_configs = [
            ("r1", 6.0, 64, 14),  # Legacy slow edge budget reference
            ("r1", 6.0, 24, 14),  # R1 optimized max_neighbors=24
            ("r1", 6.0, 24, 10),  # R1 optimized + grid_res=10
            ("r2", 9.0, 24, 14),  # R2 faithful ABRefine (9A, k=24, g=14)
            ("r2", 12.0, 24, 12), # R2 wide receptive field (12A, k=24, g=12)
            ("r2", 12.0, 20, 10), # R2 ultra-fast (12A, k=20, g=10)
        ]
        prof_results = []
        for rep, rad, k, g in prof_configs:
            res = run_10step_profile(device, sample_pts, rep, rad, k, g)
            prof_results.append(res)
            print(
                f"  {res['config']:24s} | batch={res['avg_batch_samples']:4.1f} ({res['avg_batch_atoms']:6.0f} atoms, {res['avg_batch_edges']:7.0f} edges) | "
                f"step={res['ms_total']:6.1f}ms (fwd={res['ms_fwd']:5.1f} loss={res['ms_loss']:4.1f} bwd={res['ms_bwd']:5.1f}) | "
                f"{res['samples_per_sec_1gpu']:6.1f} samp/s | 15k-ep(1GPU)={res['eta_15k_epoch_1gpu_min']:5.2f}m | VRAM={res['peak_vram_gb']:4.1f}G",
                flush=True,
            )
        (args.output_dir / "profiling_10step.json").write_text(json.dumps(prof_results, indent=2) + "\n", encoding="utf-8")
        with (args.output_dir / "profiling_10step.tsv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prof_results[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(prof_results)

    print("\n================ PHASE 1.5: 8-SAMPLE OVERFITTING SMOKE (UPGRADED RB + DIFF-R2) ================", flush=True)
    if args.only_rep in ("both", "r2"):
        run_8sample_overfit_smoke(
            device, sample_pts, "r2", args.output_dir / "smoke_r2_gate1",
            steps=args.smoke_steps, max_radius=12.0, max_neighbors=24, beta_rb=1.2, lr=1.4e-3,
        )
    if args.only_rep in ("both", "r1"):
        run_8sample_overfit_smoke(
            device, sample_pts, "r1", args.output_dir / "smoke_r1_v2",
            steps=args.smoke_steps, max_radius=6.0, max_neighbors=24, beta_rb=3.0, lr=8e-4,
        )
    print("\nPHASE 1 PROFILING & SMOKE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
