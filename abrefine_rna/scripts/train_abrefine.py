#!/usr/bin/env python3
"""Clean, high-throughput, crash-safe training & validation engine for ABRefine-RNA.

Supports:
  - Paradigm R1 (all-atom + RNA-RB Loss) & Paradigm R2 (backbone-centric + rigid-frame reconstruction)
  - ABRefine Shift Loss (Modulus Asym-Huber + Quantile + gated Angle) & L2 ablation
  - Flexible region weighting (uniform / plddt / stem_loop / hybrid)
  - Feature ablations (use_rnafm, use_confidence, near_native_prob, confidence_dropout_prob)
  - Atom-budget length-bucketed batching & balanced per-PDB decoy sampling (with optional long-chain upsampling)
  - EMA (decay=0.9999) with safe swap/restore during validation
  - Automatic OpenStructure 2.8.0 evaluation on frozen `val_clean` (69 PDBs) via `evaluate_suite.py`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import yaml
except ImportError:
    yaml = None

from abrefine_rna.data.dataset import (
    AtomBudgetBatchSampler,
    RNARefinementDataset,
    build_dynamic_edges_gpu,
    collate_rna_batch,
    prepare_sample_from_pt,
)
from abrefine_rna.data.r2_reconstruct import reconstruct_r2_to_all_atom
from abrefine_rna.losses.base_interaction_loss import RNABaseInteractionLoss
from abrefine_rna.losses.local_dist_loss import RNALocalDistanceLoss
from abrefine_rna.losses.rna_rb_loss import RNARigidBodyLoss
from abrefine_rna.losses.shift_loss import ABRefineShiftLoss, compute_flexibility_weights
from abrefine_rna.models.ema import ExponentialMovingAverage
from abrefine_rna.models.equiformer import ABRefineRNAModel
from abrefine_rna.models.hierarchical_equiformer import HierarchicalABRefineRNAModel
from abrefine_rna.models.ot_cfm import OTCFMRefiner
from abrefine_rna.models.torchmd_equivariant import TorchMDNetRNAModel
from abrefine_rna.scripts.export_cif import write_refined_cif


def load_val_clean_pts(val_manifest: Path, data_pt_val: Path) -> List[Tuple[str, int, Path]]:
    items: List[Tuple[str, int, Path]] = []
    with val_manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pdb_id = row["pdb_id"].upper()
            length = int(row["length"])
            seed = int(row["protenix_seed"])
            sample = int(row["protenix_sample"])
            cand1 = data_pt_val / pdb_id.lower() / f"seed_{seed}" / f"sample_{sample}.pt"
            cand2 = data_pt_val / pdb_id / f"seed_{seed}" / f"sample_{sample}.pt"
            pt = cand1 if cand1.is_file() else cand2
            if not pt.is_file():
                raise FileNotFoundError(f"Missing val_clean PT for {pdb_id}: {cand1}")
            items.append((pdb_id, length, pt))
    return items


def sample_epoch_train_pts(
    train_index: Dict,
    representation: str,
    decoys_per_pdb: int,
    long_chain_mult: float,
    epoch: int,
    seed: int = 42,
) -> Tuple[List[Path], List[int]]:
    """Sample a PDB-balanced list of training decoys for one epoch (with optional >100nt upsampling)."""
    rng = random.Random(seed + epoch * 1009)
    pts: List[Path] = []
    est_atoms: List[int] = []
    atom_key = "n_atoms_r2" if representation == "r2" else "n_atoms_r1"

    for rec in train_index["pdbs"]:
        pool = rec["pts"]
        length = int(rec["length"])
        k = decoys_per_pdb
        if long_chain_mult > 1.0 and length > 100:
            k = int(round(k * long_chain_mult))
        if len(pool) >= k:
            chosen = rng.sample(pool, k)
        else:
            chosen = [rng.choice(pool) for _ in range(k)]
        n_a = int(rec[atom_key])
        for p in chosen:
            pts.append(Path(p))
            est_atoms.append(n_a)
    return pts, est_atoms


def kabsch_rmsd_torch(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    p = pred[mask].double()
    q = target[mask].double()
    if p.shape[0] < 3:
        return float("nan")
    p_c = p - p.mean(dim=0, keepdim=True)
    q_c = q - q.mean(dim=0, keepdim=True)
    u, _, vh = torch.linalg.svd(p_c.T @ q_c)
    v = vh.T
    d = torch.linalg.det(v @ u.T)
    diag = torch.diag(torch.tensor([1.0, 1.0, -1.0 if d < 0 else 1.0], dtype=torch.float64, device=p.device))
    rot = v @ diag @ u.T
    aligned = p_c @ rot.T
    return float(torch.sqrt(((aligned - q_c) ** 2).sum(dim=-1).mean()).item())


@torch.inference_mode()
def evaluate_fast_val(
    model: ABRefineRNAModel,
    ema: Optional[ExponentialMovingAverage],
    val_samples: List[Dict],
    device: torch.device,
    representation: str,
    max_radius: float,
    max_neighbors: int,
    shift_loss_fn: ABRefineShiftLoss,
    rb_loss_fn: RNARigidBodyLoss,
    dist_loss_fn: Optional[RNALocalDistanceLoss] = None,
    conf_gate_strength: float = 0.0,
    export_dir: Optional[Path] = None,
    ot_cfm_wrapper: Optional[OTCFMRefiner] = None,
) -> Dict:
    """Fast GPU validation on all 69 val_clean targets (optionally exporting refined mmCIFs for OST)."""
    model.eval()
    ctx = ema.average_parameters(model) if ema is not None else _nullcontext()

    shift_vals, rb_vals, dist_vals, in_rmsds, out_rmsds = [], [], [], [], []
    pred_norms, cos_vals, lt2_deltas, b25_deltas = [], [], [], []
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    with ctx:
        for s in val_samples:
            b = collate_rna_batch([s])
            pos = b["pos_pred"].to(device)
            pos_gt = b["pos_gt"].to(device)
            gt_disp = b["gt_disp"].to(device)
            tmask = b["target_mask"].to(device)
            z = b["atomic_numbers"].to(device)
            aid = b["atom_name_id"].to(device)
            rtype_a = b["residue_type_atom"].to(device)
            rtype_s = b["residue_type_seq"].to(device)
            extra = b["extra_node_feat"].to(device)
            b_idx = b["batch"].to(device)
            static_e = b["static_edge_index"].to(device)
            edge_index = build_dynamic_edges_gpu(
                pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e
            )

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if ot_cfm_wrapper is not None:
                    b_dev = {
                        "pos_pred": pos,
                        "atomic_numbers": z,
                        "atom_name_id": aid,
                        "residue_type_atom": rtype_a,
                        "extra_node_feat": extra,
                        "batch": b_idx,
                        "static_edge_index": static_e,
                        "residue_index": b["residue_index"].to(device),
                        "res_batch": b["res_batch"].to(device),
                    }
                    pos_out = ot_cfm_wrapper.sample_ode(b_dev, nfe=4, method="euler", step_scale=1.0)
                    pred_disp = pos_out - pos
                elif hasattr(model, "meso_blocks"):
                    pred_disp = model(
                        pos, z, aid, rtype_a, edge_index, b_idx,
                        extra_node_feat=extra,
                        residue_index=b["residue_index"].to(device),
                        res_batch=b["res_batch"].to(device),
                    )
                else:
                    pred_disp = model(pos, z, aid, rtype_a, edge_index, b_idx, extra_node_feat=extra)
            pred_disp = pred_disp.float()
            if conf_gate_strength > 0.0:
                pl = b["atom_plddt"].to(device)
                hc = b["has_confidence"].to(device)[b_idx]
                gate = 1.0 - float(conf_gate_strength) * torch.relu((pl - 0.85) / 0.15).clamp(0.0, 1.0)
                gate = torch.where(hc > 0.5, gate, torch.ones_like(gate))
                pred_disp = pred_disp * gate.unsqueeze(-1)

            l_sh, _ = shift_loss_fn(pred_disp, gt_disp, tmask, b_idx)
            l_rb, _ = rb_loss_fn(
                pos + pred_disp,
                res_type_id=rtype_s,
                base_atom_idx=b["base_atom_idx"].to(device),
                ribose_atom_idx=b["ribose_atom_idx"].to(device),
                phos_atom_idx=b["phos_atom_idx"].to(device),
                r2_mode=(representation == "r2"),
                bond_index=b["bond_index"].to(device),
                ideal_bond_length=b["ideal_bond_length"].to(device),
                angle_triplets=b["angle_triplets"].to(device),
                angle_type_id=b["angle_type_id"].to(device),
                edge_index=edge_index,
                clash_exclusion_index=b["clash_exclusion_index"].to(device),
            )
            shift_vals.append(float(l_sh.item()))
            rb_vals.append(float(l_rb.item()))
            if dist_loss_fn is not None:
                l_d, _ = dist_loss_fn(
                    pos + pred_disp, pos_gt, tmask, b["residue_index"].to(device), b_idx, pos_init=pos
                )
                dist_vals.append(float(l_d.item()))

            pn = pred_disp[tmask].norm(dim=-1)
            gn = gt_disp[tmask].norm(dim=-1)
            cs = (pred_disp[tmask] * gt_disp[tmask]).sum(dim=-1) / (pn.clamp_min(1e-6) * gn.clamp_min(1e-6))
            pred_norms.append(float(pn.mean().item()))
            cos_vals.append(float(cs.mean().item()))

            r_in = kabsch_rmsd_torch(pos, pos_gt, tmask)
            r_out = kabsch_rmsd_torch(pos + pred_disp, pos_gt, tmask)
            in_rmsds.append(r_in)
            out_rmsds.append(r_out)
            if r_in < 2.0:
                lt2_deltas.append(r_out - r_in)
            elif r_in < 5.0:
                b25_deltas.append(r_out - r_in)

            if export_dir is not None:
                refined_local = s["pos_pred"] + pred_disp.cpu() + s["centroid"].unsqueeze(0)
                pt_path = Path(s["pt_path"])
                if representation == "r2":
                    raw = torch.load(pt_path, map_location="cpu", weights_only=True)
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
                write_refined_cif(pt_path, refined_all, export_dir / f"{s['pdb_id']}.cif")

    model.train()
    res = {
        "val_shift": round(statistics.mean(shift_vals), 4),
        "val_rb": round(statistics.mean(rb_vals), 4),
        "val_pred_norm": round(statistics.mean(pred_norms), 4),
        "val_cos": round(statistics.mean(cos_vals), 4),
        "val_in_rmsd": round(statistics.mean(in_rmsds), 4),
        "val_out_rmsd": round(statistics.mean(out_rmsds), 4),
        "val_delta_rmsd": round(statistics.mean(in_rmsds) - statistics.mean(out_rmsds), 4),
        "val_lt2A_d": round(statistics.mean(lt2_deltas), 4) if lt2_deltas else 0.0,
        "val_2_5A_d": round(statistics.mean(b25_deltas), 4) if b25_deltas else 0.0,
    }
    if dist_vals:
        res["val_dist"] = round(statistics.mean(dist_vals), 4)
    return res


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False


def run_ost_val_clean(
    model_name: str,
    pred_cif_dir: Path,
    out_eval_dir: Path,
    val_manifest: Path,
    structures_val_dir: Path,
    reuse_ost_val_dir: Path,
    reuse_ns_val_dir: Path,
    workers: int = 16,
    val_pt_index: Optional[Path] = None,
    native_dir: Optional[Path] = None,
) -> Dict:
    """Invoke audited PT-numbering OST 2.8.0 evaluator (or legacy evaluate_suite fallback)."""
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    if val_pt_index is not None and val_pt_index.is_file() and native_dir is not None:
        ost_py = Path(os.environ.get("OST_PYTHON", "/usr/local/bin/ost-python"))
        out_tsv = out_eval_dir / f"{model_name}_pt_scores.tsv"
        cmd = [
            str(ost_py),
            str(Path(__file__).resolve().parents[1] / "evaluation" / "pt_rescore.py"),
            "score-pt",
            "--pt-index-json", str(val_pt_index),
            "--native-dir", str(native_dir),
            "--pred-dir", str(pred_cif_dir),
            "--method-name", model_name,
            "--output-tsv", str(out_tsv),
            "--workers", str(workers),
        ]
        subprocess.run(cmd, check=True)
        s = json.loads(out_tsv.with_suffix(".summary.json").read_text(encoding="utf-8"))
        # Audited val_clean(69) input baseline (from 2026-12-18 .pt rescore)
        val_in_lddt = 0.614410
        val_in_c3 = 11.222286
        lddt = s.get("lddt_mean")
        c3 = s.get("c3_rmsd_mean")
        return {
            "ost_lddt": lddt,
            "ost_lddt_imp": round(lddt - val_in_lddt, 6) if lddt is not None else None,
            "ost_lddt_ns": s.get("lddt_no_stereo_mean"),
            "ost_tm": s.get("tm_score_mean"),
            "ost_gdt": s.get("gdt_ts_mean"),
            "ost_c3_rmsd": c3,
            "ost_c3_imp": round(val_in_c3 - c3, 6) if c3 is not None else None,
            "ost_aa_rmsd": s.get("all_atom_rmsd_mean"),
            "ost_viol_any_targets": s.get("viol_any_targets"),
            "ost_viol_nz": [
                s.get("viol_clashes_nz_targets"),
                s.get("viol_bad_bonds_nz_targets"),
                s.get("viol_bad_angles_nz_targets"),
            ],
            "ost_viol_med": [
                s.get("viol_clashes_median"),
                s.get("viol_bad_bonds_median"),
                s.get("viol_bad_angles_median"),
            ],
        }
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "evaluation" / "evaluate_suite.py"),
        "--structures-dir", str(structures_val_dir),
        "--extra-model-dir", f"{model_name}={pred_cif_dir}",
        "--manifest", str(val_manifest),
        "--reuse-ost-root", str(reuse_ost_val_dir),
        "--reuse-no-stereo-root", str(reuse_ns_val_dir),
        "--output-dir", str(out_eval_dir),
        "--workers", str(workers),
    ]
    subprocess.run(cmd, check=True)
    summary = json.loads((out_eval_dir / "summary.json").read_text(encoding="utf-8"))
    ov = {r["metric"]: r for r in summary["overall"] if r["model"] == model_name}
    hq = summary.get("high_quality_lt2A", {}).get(model_name, {})
    return {
        "ost_lddt": ov.get("lddt", {}).get("after_mean"),
        "ost_lddt_imp": ov.get("lddt", {}).get("mean_improvement"),
        "ost_lddt_ns": ov.get("lddt_no_stereo", {}).get("after_mean"),
        "ost_tm": ov.get("tm_score", {}).get("after_mean"),
        "ost_gdt": ov.get("gdt_ts", {}).get("after_mean"),
        "ost_c3_rmsd": ov.get("c3_rmsd", {}).get("after_mean"),
        "ost_c3_imp": ov.get("c3_rmsd", {}).get("mean_improvement"),
        "ost_aa_rmsd": ov.get("all_atom_rmsd", {}).get("after_mean"),
        "ost_viol_med": [
            ov.get("lddt", {}).get("clashes_med"),
            ov.get("lddt", {}).get("bonds_med"),
            ov.get("lddt", {}).get("angles_med"),
        ],
        "ost_hq_lt2A_dC3": hq.get("mean_delta_c3_rmsd"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ABRefine-RNA model.")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-index", type=Path, default=Path.home() / "data_manifests/train_pt_index.json")
    parser.add_argument("--val-manifest", type=Path, default=Path.home() / "data_manifests/val_clean.tsv")
    parser.add_argument("--data-pt-val", type=Path, default=Path.home() / "Data_PT_V2/val")
    parser.add_argument("--structures-val-dir", type=Path,
                        default=Path.home() / "Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/val")
    parser.add_argument("--reuse-ost-val-dir", type=Path,
                        default=Path.home() / "Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/ost/val")
    parser.add_argument("--reuse-ns-val-dir", type=Path,
                        default=Path.home() / "Code_Flow_matching/evaluation/phase0_stereo_diagnosis/ost_no_stereo/val")

    # Architecture & Representation
    parser.add_argument("--backbone", choices=["equiformer_v2", "torchmd_net", "hierarchical_equiformer"], default="equiformer_v2")
    parser.add_argument("--meso-radius", type=float, default=24.0)
    parser.add_argument("--meso-channels", type=int, default=64)
    parser.add_argument("--use-ot-cfm", action="store_true", default=False,
                        help="Enable N8 explicit Optimal-Transport Conditional Flow Matching training")
    parser.add_argument("--representation", choices=["r1", "r2"], default="r2")
    parser.add_argument("--conf-gate-strength", type=float, default=0.0,
                        help="Smooth pLDDT-based displacement damping above pLDDT=0.85 for <2A protection")
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--sphere-channels", type=int, default=72)
    parser.add_argument("--attn-hidden-channels", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-hidden-channels", type=int, default=64)
    parser.add_argument("--grid-resolution", type=int, default=12)
    parser.add_argument("--max-radius", type=float, default=12.0)
    parser.add_argument("--max-neighbors", type=int, default=24)
    parser.add_argument("--use-rnafm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-confidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-blocks", action="store_true", default=False)

    # Losses & Weighting
    parser.add_argument("--loss-mode", choices=["shift", "l2", "huber_vec"], default="huber_vec")
    parser.add_argument("--angle-weight", type=float, default=2.0)
    parser.add_argument("--huber-delta", type=float, default=0.5)
    parser.add_argument("--vec-huber-delta", type=float, default=2.0)
    parser.add_argument("--quantile-tau", type=float, default=0.8)
    parser.add_argument("--l2-anchor-weight", type=float, default=0.5)
    parser.add_argument("--w-dist", type=float, default=0.0)
    parser.add_argument("--w-base-inter", type=float, default=0.0,
                        help="Weight for N6 explicit base-pairing & pi-pi stacking geometric prior loss")
    parser.add_argument("--dist-cutoff", type=float, default=15.0)
    parser.add_argument("--beta-rb", type=float, default=1.0)
    parser.add_argument("--rb-bond-tol", type=float, default=0.025)
    parser.add_argument("--rb-angle-tol", type=float, default=0.05)
    parser.add_argument("--rb-unit-tol", type=float, default=0.05)
    parser.add_argument("--rb-clash-cutoff", type=float, default=2.40)
    parser.add_argument("--rb-smooth-guardrail", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--template-source", choices=["ccd", "empirical"], default="ccd",
                        help="Rigid-body geometry template source: international standard 'ccd' or legacy 'empirical'")
    parser.add_argument("--rb-warmup-epochs", type=int, default=0)
    parser.add_argument("--flex-weight-mode", choices=["uniform", "plddt", "stem_loop", "hybrid"], default="uniform")
    parser.add_argument("--output-scale-init", type=float, default=0.02)

    # Data & Training
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--decoys-per-pdb", type=int, default=16)
    parser.add_argument("--long-chain-mult", type=float, default=1.5)
    parser.add_argument("--max-atoms-per-batch", type=int, default=18000)
    parser.add_argument("--max-samples-per-batch", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--cuda-mem-fraction", type=float, default=0.0,
                        help="If > 0, enforce hard VRAM cap via torch.cuda.set_per_process_memory_fraction")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--near-native-prob", type=float, default=0.0)
    parser.add_argument("--confidence-dropout-prob", type=float, default=0.0)
    parser.add_argument("--val-pt-index", type=Path, default=None,
                        help="Audited PT-numbering JSON index for val_clean OST 2.8.0 scoring")
    parser.add_argument("--native-dir", type=Path, default=None,
                        help="Native experimental mmCIF directory for audited PT-numbering scoring")
    parser.add_argument("--ost-eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.cuda_mem_fraction > 0.0:
        torch.cuda.set_per_process_memory_fraction(float(args.cuda_mem_fraction), device=device)
        print(f"[{args.exp_name}] Enforced hard CUDA memory fraction = {args.cuda_mem_fraction:.2f}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    train_index = json.loads(args.train_index.read_text(encoding="utf-8"))
    val_items = load_val_clean_pts(args.val_manifest, args.data_pt_val)
    print(f"[{args.exp_name}] Preloading {len(val_items)} val_clean samples ({args.representation})...", flush=True)
    val_samples = [
        prepare_sample_from_pt(pt, representation=args.representation, use_rnafm=args.use_rnafm, use_confidence=args.use_confidence, is_train=False)
        for _, _, pt in val_items
    ]
    extra_dim = int(val_samples[0]["extra_node_feat"].shape[-1])

    if args.backbone == "torchmd_net":
        model = TorchMDNetRNAModel(
            num_layers=5,
            hidden_channels=160,
            num_heads=8,
            max_radius=args.max_radius,
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            output_scale_init=args.output_scale_init,
        ).to(device)
    elif args.backbone == "hierarchical_equiformer":
        model = HierarchicalABRefineRNAModel(
            num_layers=args.num_layers,
            sphere_channels=args.sphere_channels,
            attn_hidden_channels=args.attn_hidden_channels,
            num_heads=args.num_heads,
            attn_alpha_channels=32,
            attn_value_channels=16,
            ffn_hidden_channels=args.ffn_hidden_channels,
            edge_channels=32,
            lmax=2,
            mmax=2,
            grid_resolution=args.grid_resolution,
            max_radius=args.max_radius,
            meso_radius=args.meso_radius,
            meso_channels=args.meso_channels,
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            alpha_drop=0.1,
            drop_path_rate=0.05,
            proj_drop=0.0,
            checkpoint_blocks=args.checkpoint_blocks,
            output_scale_init=args.output_scale_init,
            use_time_emb=args.use_ot_cfm,
        ).to(device)
    else:
        model = ABRefineRNAModel(
            num_layers=args.num_layers,
            sphere_channels=args.sphere_channels,
            attn_hidden_channels=args.attn_hidden_channels,
            num_heads=args.num_heads,
            attn_alpha_channels=32,
            attn_value_channels=16,
            ffn_hidden_channels=args.ffn_hidden_channels,
            edge_channels=32,
            lmax=2,
            mmax=2,
            grid_resolution=args.grid_resolution,
            max_radius=args.max_radius,
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            alpha_drop=0.1,
            drop_path_rate=0.05,
            proj_drop=0.0,
            checkpoint_blocks=args.checkpoint_blocks,
            output_scale_init=args.output_scale_init,
            use_time_emb=args.use_ot_cfm,
        ).to(device)
    ot_cfm_wrapper = OTCFMRefiner(model, max_radius=args.max_radius, max_neighbors=args.max_neighbors) if args.use_ot_cfm else None
    base_inter_loss_fn = RNABaseInteractionLoss().to(device) if args.w_base_inter > 0.0 else None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.exp_name}] Backbone={args.backbone} | Model params: {n_params/1e6:.2f}M | extra_dim={extra_dim}", flush=True)

    ema = ExponentialMovingAverage(model, decay=args.ema_decay) if args.use_ema else None
    shift_loss_fn = ABRefineShiftLoss(
        mode=args.loss_mode,
        huber_delta=args.huber_delta,
        vec_huber_delta=args.vec_huber_delta,
        quantile_tau=args.quantile_tau,
        angle_weight=args.angle_weight,
        l2_anchor_weight=args.l2_anchor_weight,
    ).to(device)
    dist_loss_fn = (
        RNALocalDistanceLoss(
            cutoff=args.dist_cutoff,
            init_cutoff=min(12.0, args.dist_cutoff),
            max_neighbors_gt=48 if args.representation == "r2" else 24,
            max_neighbors_init=24 if args.representation == "r2" else 16,
        ).to(device)
        if args.w_dist > 0.0
        else None
    )
    rb_loss_fn = RNARigidBodyLoss(
        template_source=args.template_source,
        w_base_rb=2.0, w_ribose_rb=3.0, w_phos_rb=3.0,
        w_bond=6.0, w_angle=6.0, w_clash=4.0,
        bond_tol_a=args.rb_bond_tol,
        angle_tol_cos=args.rb_angle_tol,
        rb_tol_a=args.rb_unit_tol,
        clash_cutoff_a=args.rb_clash_cutoff,
        smooth_guardrail=args.rb_smooth_guardrail,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 1
    best_score = -1e9
    history: List[Dict] = []

    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1e9))
        history = ckpt.get("history", [])
        print(f"[{args.exp_name}] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    # Build cosine schedule over total estimated steps
    est_batches_per_ep = max(1, (len(train_index["pdbs"]) * args.decoys_per_pdb) // max(1, args.max_samples_per_batch // 2))
    total_steps = args.epochs * est_batches_per_ep
    warmup_steps = max(50, int(0.05 * total_steps))
    global_step = (start_epoch - 1) * est_batches_per_ep

    def lr_for_step(step_i: int) -> float:
        if step_i < warmup_steps:
            return args.lr * float(step_i + 1) / float(warmup_steps)
        prog = min(1.0, float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        ep_pts, ep_atoms = sample_epoch_train_pts(
            train_index, args.representation, args.decoys_per_pdb, args.long_chain_mult, epoch, args.seed
        )
        ds = RNARefinementDataset(
            ep_pts,
            lengths=ep_atoms,
            representation=args.representation,
            use_rnafm=args.use_rnafm,
            use_confidence=args.use_confidence,
            near_native_prob=args.near_native_prob,
            confidence_dropout_prob=args.confidence_dropout_prob,
            is_train=True,
            cache_in_ram=False,
        )
        sampler = AtomBudgetBatchSampler(
            ep_atoms,
            max_atoms_per_batch=args.max_atoms_per_batch,
            max_samples_per_batch=args.max_samples_per_batch,
            bucket_size=64,
            shuffle=True,
            seed=args.seed,
        )
        sampler.set_epoch(epoch)
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collate_rna_batch,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        # Optional RB curriculum warmup
        cur_beta_rb = args.beta_rb
        if args.rb_warmup_epochs > 0 and epoch <= args.rb_warmup_epochs:
            cur_beta_rb = args.beta_rb * (0.25 + 0.75 * (epoch / float(args.rb_warmup_epochs)))

        model.train()
        tr_loss_sum, tr_sh_sum, tr_rb_sum, tr_dist_sum, n_batches, n_samples_ep, skipped_steps = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
        accum_steps = max(1, int(args.grad_accum_steps))
        accum_counter = 0
        opt.zero_grad(set_to_none=True)

        for batch in loader:
            global_step += 1
            cur_lr = lr_for_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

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

            edge_index = build_dynamic_edges_gpu(
                pos, b_idx, max_radius=args.max_radius, max_neighbors=args.max_neighbors, static_edge_index=static_e
            )

            if ot_cfm_wrapper is not None:
                gpu_batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, cfm_m = ot_cfm_wrapper.training_loss(
                        gpu_batch, shift_loss_fn=shift_loss_fn, rb_loss_fn=rb_loss_fn, beta_rb=cur_beta_rb
                    )
                l_shift = cfm_m["cfm_vel"]
                l_rb = cfm_m["cfm_rb"]
                l_dist_val = 0.0
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if hasattr(model, "meso_blocks"):
                        pred_disp = model(
                            pos, z, aid, rtype_a, edge_index, b_idx,
                            extra_node_feat=extra,
                            residue_index=batch["residue_index"].to(device, non_blocking=True),
                            res_batch=batch["res_batch"].to(device, non_blocking=True),
                        )
                    else:
                        pred_disp = model(pos, z, aid, rtype_a, edge_index, b_idx, extra_node_feat=extra)
                if args.conf_gate_strength > 0.0:
                    pl_tr = batch["atom_plddt"].to(device, non_blocking=True)
                    hc_tr = batch["has_confidence"].to(device, non_blocking=True)[b_idx]
                    g_tr = 1.0 - float(args.conf_gate_strength) * torch.relu((pl_tr - 0.85) / 0.15).clamp(0.0, 1.0)
                    g_tr = torch.where(hc_tr > 0.5, g_tr, torch.ones_like(g_tr))
                    pred_disp = pred_disp * g_tr.unsqueeze(-1)

                pos_ref = pos + pred_disp
                flex_w = compute_flexibility_weights(
                    b_idx,
                    mode=args.flex_weight_mode,
                    atom_plddt=batch["atom_plddt"].to(device, non_blocking=True),
                    has_confidence=batch["has_confidence"].to(device, non_blocking=True),
                    unpaired_mask=batch["unpaired_atom"].to(device, non_blocking=True),
                )
                l_shift, _ = shift_loss_fn(pred_disp, gt_disp, tmask, b_idx, weights=flex_w)

                if args.representation == "r2":
                    all_pos_pred = batch["all_pos_pred"].to(device, non_blocking=True)
                    all_pos_gt = batch["all_pos_gt"].to(device, non_blocking=True)
                    all_tmask = batch["all_target_mask"].to(device, non_blocking=True)
                    all_b_idx = batch["all_batch"].to(device, non_blocking=True)
                    pos_all_ref = reconstruct_r2_to_all_atom(
                        init_all_pos=all_pos_pred,
                        refined_r2_pos=pos_ref,
                        r2_to_all_idx=batch["r2_to_all_idx"].to(device, non_blocking=True),
                        atom_name_id=batch["all_atom_name_id"].to(device, non_blocking=True),
                        residue_index=batch["all_residue_index"].to(device, non_blocking=True),
                        residue_type_id=rtype_s,
                        chain_batch_res=batch["res_batch"].to(device, non_blocking=True),
                    )
                    clash_edges = build_dynamic_edges_gpu(pos_all_ref.detach(), all_b_idx, max_radius=2.75, max_neighbors=32)
                    l_all_bond = rb_loss_fn._bond_loss(
                        pos_all_ref,
                        batch["all_bond_index"].to(device, non_blocking=True),
                        batch["all_ideal_bond_length"].to(device, non_blocking=True),
                    )
                    l_all_angle = rb_loss_fn._angle_loss(
                        pos_all_ref,
                        batch["all_angle_triplets"].to(device, non_blocking=True),
                        batch["all_angle_type_id"].to(device, non_blocking=True),
                    )
                    l_all_clash = rb_loss_fn._clash_loss(
                        pos_all_ref, clash_edges, batch["all_clash_exclusion_index"].to(device, non_blocking=True)
                    )
                    l_all_shift, _ = shift_loss_fn(pos_all_ref - all_pos_pred, all_pos_gt - all_pos_pred, all_tmask, all_b_idx)
                    l_shift = 0.6 * l_shift + 0.4 * l_all_shift
                    l_rb_core, _ = rb_loss_fn(
                        pos_ref,
                        res_type_id=rtype_s,
                        ribose_atom_idx=batch["ribose_atom_idx"].to(device, non_blocking=True),
                        r2_mode=True,
                    )
                    l_rb = (
                        l_rb_core
                        + rb_loss_fn.w_bond * l_all_bond
                        + rb_loss_fn.w_angle * l_all_angle
                        + rb_loss_fn.w_clash * l_all_clash
                    )
                else:
                    rb_edges = build_dynamic_edges_gpu(pos_ref.detach(), b_idx, max_radius=2.75, max_neighbors=32)
                    l_rb, _ = rb_loss_fn(
                        pos_ref,
                        res_type_id=rtype_s,
                        base_atom_idx=batch["base_atom_idx"].to(device, non_blocking=True),
                        ribose_atom_idx=batch["ribose_atom_idx"].to(device, non_blocking=True),
                        phos_atom_idx=batch["phos_atom_idx"].to(device, non_blocking=True),
                        r2_mode=False,
                        bond_index=batch["bond_index"].to(device, non_blocking=True),
                        ideal_bond_length=batch["ideal_bond_length"].to(device, non_blocking=True),
                        angle_triplets=batch["angle_triplets"].to(device, non_blocking=True),
                        angle_type_id=batch["angle_type_id"].to(device, non_blocking=True),
                        edge_index=rb_edges,
                        clash_exclusion_index=batch["clash_exclusion_index"].to(device, non_blocking=True),
                    )
                loss = l_shift + cur_beta_rb * l_rb
                l_dist_val = 0.0
                if dist_loss_fn is not None:
                    l_dist, _ = dist_loss_fn(
                        pos_ref,
                        batch["pos_gt"].to(device, non_blocking=True),
                        tmask,
                        batch["residue_index"].to(device, non_blocking=True),
                        b_idx,
                        pos_init=pos,
                    )
                    loss = loss + args.w_dist * l_dist
                    l_dist_val = float(l_dist.item())
                if base_inter_loss_fn is not None and args.representation == "r1":
                    l_bi, _ = base_inter_loss_fn(
                        pos_ref,
                        batch["pos_gt"].to(device, non_blocking=True),
                        aid,
                        batch["residue_index"].to(device, non_blocking=True),
                        rtype_s,
                        target_mask=tmask,
                        res_batch=batch["res_batch"].to(device, non_blocking=True),
                    )
                    loss = loss + args.w_base_inter * l_bi
            if not torch.isfinite(loss):
                skipped_steps += 1
                opt.zero_grad(set_to_none=True)
                accum_counter = 0
                if skipped_steps <= 5 or skipped_steps % 50 == 0:
                    print(f"[WARN] Non-finite loss at ep={epoch} step={global_step} pdbs={batch['pdb_ids']}, skipping", flush=True)
                continue

            (loss / float(accum_steps)).backward()
            accum_counter += 1
            if accum_counter >= accum_steps:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad_norm):
                    skipped_steps += 1
                    opt.zero_grad(set_to_none=True)
                    accum_counter = 0
                    if skipped_steps <= 5 or skipped_steps % 50 == 0:
                        print(f"[WARN] Non-finite grad_norm={grad_norm} at ep={epoch} step={global_step} pdbs={batch['pdb_ids']}, skipping", flush=True)
                    continue
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_counter = 0
                if ema is not None:
                    ema.update(model)

            tr_loss_sum += float(loss.item())
            tr_sh_sum += float(l_shift.item())
            tr_rb_sum += float(l_rb.item())
            tr_dist_sum += l_dist_val
            n_batches += 1
            n_samples_ep += len(batch["pdb_ids"])

        ep_sec = time.perf_counter() - t_ep
        do_ost = (epoch % args.ost_eval_every == 0) or (epoch == args.epochs)
        cif_dir = (args.output_dir / f"val_cifs_ep{epoch:02d}") if do_ost else None

        val_fast = evaluate_fast_val(
            model, ema, val_samples, device, args.representation,
            args.max_radius, args.max_neighbors, shift_loss_fn, rb_loss_fn,
            dist_loss_fn=dist_loss_fn, conf_gate_strength=args.conf_gate_strength, export_dir=cif_dir,
            ot_cfm_wrapper=ot_cfm_wrapper,
        )

        rec = {
            "epoch": epoch,
            "samples": n_samples_ep,
            "ep_sec": round(ep_sec, 1),
            "samp_per_sec": round(n_samples_ep / max(1e-3, ep_sec), 1),
            "lr": round(lr_for_step(global_step), 6),
            "tr_loss": round(tr_loss_sum / max(1, n_batches), 4),
            "tr_shift": round(tr_sh_sum / max(1, n_batches), 4),
            "tr_rb": round(tr_rb_sum / max(1, n_batches), 4),
            "tr_dist": round(tr_dist_sum / max(1, n_batches), 4),
            "skipped_steps": skipped_steps,
            **val_fast,
        }

        if do_ost and cif_dir is not None:
            ost_res = run_ost_val_clean(
                args.exp_name,
                cif_dir,
                args.output_dir / f"ost_eval_ep{epoch:02d}",
                args.val_manifest,
                args.structures_val_dir,
                args.reuse_ost_val_dir,
                args.reuse_ns_val_dir,
                val_pt_index=args.val_pt_index,
                native_dir=args.native_dir,
            )
            rec.update(ost_res)
            # Persist every evaluated epoch checkpoint so post-hoc audits never miss weights
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "ema": ema.state_dict() if ema else None, "metrics": rec, "args": vars(args)},
                args.output_dir / f"epoch_{epoch:02d}.pt",
            )
            # Composite score prioritizing positive lDDT + C3' RMSD improvement
            comp_score = (ost_res.get("ost_lddt") or 0.0) + 0.05 * (ost_res.get("ost_c3_imp") or 0.0)
            if comp_score > best_score:
                best_score = comp_score
                torch.save(
                    {"epoch": epoch, "model": model.state_dict(), "ema": ema.state_dict() if ema else None, "metrics": rec, "args": vars(args)},
                    args.output_dir / "best_ost.pt",
                )

        history.append(rec)
        (args.output_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "ema": ema.state_dict() if ema else None,
                "best_score": best_score,
                "history": history,
                "args": vars(args),
            },
            args.output_dir / "last.pt",
        )
        print(f"[{args.exp_name} EP {epoch:02d}/{args.epochs:02d}] {json.dumps(rec)}", flush=True)


if __name__ == "__main__":
    main()
