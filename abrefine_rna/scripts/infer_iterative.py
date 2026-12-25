#!/usr/bin/env python3
"""Iterative multi-step (1/2/3-step) refinement & universal inference engine for ABRefine-RNA.

Supports:
  - Loading any trained EquiformerV2 or TorchMD-Net checkpoint (EMA weights automatically restored)
  - 1-step, 2-step, or K-step iterative coordinate refinement with dynamic radius-graph rebuild at every step
  - Optional per-step damping schedule (e.g., --step-scales 1.0,0.5,0.25)
  - Exact per-target GPU runtime logging for Phase 4 & Phase 5 throughput reporting
  - Exporting refined mmCIFs directly for official OpenStructure 2.8.0 (`evaluate_suite.py`) & OpenMM R3 relaxation
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from abrefine_rna.data.dataset import build_dynamic_edges_gpu, collate_rna_batch, prepare_sample_from_pt
from abrefine_rna.data.r2_reconstruct import reconstruct_r2_to_all_atom
from abrefine_rna.models.ema import ExponentialMovingAverage
from abrefine_rna.models.equiformer import ABRefineRNAModel
from abrefine_rna.models.hierarchical_equiformer import HierarchicalABRefineRNAModel
from abrefine_rna.models.ot_cfm import OTCFMRefiner
from abrefine_rna.models.torchmd_equivariant import TorchMDNetRNAModel
from abrefine_rna.scripts.export_cif import write_refined_cif


def load_manifest_pts(manifest_tsv: Path, data_pt_dir: Path) -> List[Tuple[str, int, Path]]:
    items: List[Tuple[str, int, Path]] = []
    with manifest_tsv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pdb_id = row["pdb_id"].upper()
            length = int(row.get("length", 0))
            seed = int(row["protenix_seed"])
            sample = int(row["protenix_sample"])
            cand1 = data_pt_dir / pdb_id.lower() / f"seed_{seed}" / f"sample_{sample}.pt"
            cand2 = data_pt_dir / pdb_id / f"seed_{seed}" / f"sample_{sample}.pt"
            pt = cand1 if cand1.is_file() else cand2
            if not pt.is_file():
                # Fallback: try searching first matching .pt under lowercase or uppercase dir
                for d in (data_pt_dir / pdb_id.lower(), data_pt_dir / pdb_id):
                    if d.is_dir():
                        pts = sorted(d.rglob("*.pt"))
                        if pts:
                            pt = pts[0]
                            break
            if not pt.is_file():
                raise FileNotFoundError(f"Missing PT for {pdb_id} in {data_pt_dir}")
            items.append((pdb_id, length, pt))
    return items


def build_model_from_ckpt(ckpt: Dict, extra_dim: int, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    cfg = ckpt.get("args", {})
    backbone = cfg.get("backbone", "equiformer_v2")
    if backbone == "torchmd_net":
        model = TorchMDNetRNAModel(
            num_layers=5,
            hidden_channels=160,
            num_heads=8,
            max_radius=float(cfg.get("max_radius", 6.0)),
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            output_scale_init=float(cfg.get("output_scale_init", 0.05)),
        ).to(device)
    elif backbone == "hierarchical_equiformer":
        model = HierarchicalABRefineRNAModel(
            num_layers=int(cfg.get("num_layers", 4)),
            sphere_channels=int(cfg.get("sphere_channels", 72)),
            attn_hidden_channels=int(cfg.get("attn_hidden_channels", 64)),
            num_heads=int(cfg.get("num_heads", 4)),
            attn_alpha_channels=32,
            attn_value_channels=16,
            ffn_hidden_channels=int(cfg.get("ffn_hidden_channels", 64)),
            edge_channels=32,
            lmax=2,
            mmax=2,
            grid_resolution=int(cfg.get("grid_resolution", 10)),
            max_radius=float(cfg.get("max_radius", 6.0)),
            meso_radius=float(cfg.get("meso_radius", 24.0)),
            meso_channels=int(cfg.get("meso_channels", 64)),
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            alpha_drop=0.1,
            drop_path_rate=0.05,
            proj_drop=0.0,
            checkpoint_blocks=False,
            output_scale_init=float(cfg.get("output_scale_init", 0.05)),
            use_time_emb=bool(cfg.get("use_ot_cfm", False)),
        ).to(device)
    else:
        model = ABRefineRNAModel(
            num_layers=int(cfg.get("num_layers", 4)),
            sphere_channels=int(cfg.get("sphere_channels", 72)),
            attn_hidden_channels=int(cfg.get("attn_hidden_channels", 64)),
            num_heads=int(cfg.get("num_heads", 4)),
            attn_alpha_channels=32,
            attn_value_channels=16,
            ffn_hidden_channels=int(cfg.get("ffn_hidden_channels", 64)),
            edge_channels=32,
            lmax=2,
            mmax=2,
            grid_resolution=int(cfg.get("grid_resolution", 10)),
            max_radius=float(cfg.get("max_radius", 6.0)),
            num_distance_basis=128,
            extra_node_dim=extra_dim,
            alpha_drop=0.1,
            drop_path_rate=0.05,
            proj_drop=0.0,
            checkpoint_blocks=False,
            output_scale_init=float(cfg.get("output_scale_init", 0.05)),
            use_time_emb=bool(cfg.get("use_ot_cfm", False)),
        ).to(device)

    model.load_state_dict(ckpt["model"])
    if ckpt.get("ema") is not None:
        ema = ExponentialMovingAverage(model, decay=float(cfg.get("ema_decay", 0.995)))
        ema.load_state_dict(ckpt["ema"])
        # Copy EMA weights directly into model for clean inference
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.shadow:
                    p.copy_(ema.shadow[name].to(device=p.device, dtype=p.dtype))
    model.eval()
    return model, cfg


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative 1/2/K-step RNA structure refinement inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-pt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--step-scales", type=str, default="",
                        help="Comma-separated per-step multipliers, e.g. '1.0,0.5,0.25'")
    parser.add_argument("--ot-cfm-nfe", type=int, default=0,
                        help="If >0 (or auto for use_ot_cfm ckpts), run OT-CFM ODE sampler with this NFE (1/2/4/8)")
    parser.add_argument("--ot-cfm-solver", type=str, default="euler", choices=["euler", "heun"])
    parser.add_argument("--ot-cfm-step-scale", type=float, default=1.0)
    parser.add_argument("--cuda-mem-fraction", type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.cuda_mem_fraction > 0.0:
        torch.cuda.set_per_process_memory_fraction(float(args.cuda_mem_fraction), device=device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {})
    rep = cfg.get("representation", "r1")
    use_rnafm = bool(cfg.get("use_rnafm", True))
    use_conf = bool(cfg.get("use_confidence", True))
    max_radius = float(cfg.get("max_radius", 6.0))
    max_neighbors = int(cfg.get("max_neighbors", 24))
    is_ot_cfm = bool(cfg.get("use_ot_cfm", False))

    if args.step_scales.strip():
        scales = [float(x) for x in args.step_scales.split(",")]
    else:
        scales = [1.0] * int(args.num_steps)
    n_steps = len(scales)
    cfm_nfe = int(args.ot_cfm_nfe) if int(args.ot_cfm_nfe) > 0 else (n_steps if is_ot_cfm else 0)

    items = load_manifest_pts(args.manifest, args.data_pt_dir)
    first_sample = prepare_sample_from_pt(items[0][2], representation=rep, use_rnafm=use_rnafm, use_confidence=use_conf, is_train=False)
    extra_dim = int(first_sample["extra_node_feat"].shape[-1])
    model, _ = build_model_from_ckpt(ckpt, extra_dim, device)
    cfm_refiner = OTCFMRefiner(model, max_radius=max_radius, max_neighbors=max_neighbors) if is_ot_cfm else None
    is_hier = hasattr(model, "meso_blocks")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timings_gpu = []
    timings_e2e = []
    timings_prep = []
    timings_write = []
    disps = []
    per_target_rows = []

    for pdb_id, length, pt_path in items:
        t_e2e_start = time.perf_counter()
        s = prepare_sample_from_pt(pt_path, representation=rep, use_rnafm=use_rnafm, use_confidence=use_conf, is_train=False)
        b = collate_rna_batch([s])
        pos = b["pos_pred"].to(device)
        pos_orig = pos.clone()
        z = b["atomic_numbers"].to(device)
        aid = b["atom_name_id"].to(device)
        rtype_a = b["residue_type_atom"].to(device)
        extra = b["extra_node_feat"].to(device)
        b_idx = b["batch"].to(device)
        static_e = b["static_edge_index"].to(device)
        res_idx = b["residue_index"].to(device) if "residue_index" in b else None
        res_batch = b["res_batch"].to(device) if "res_batch" in b else None

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu_start = time.perf_counter()
        prep_sec = t_gpu_start - t_e2e_start

        if cfm_refiner is not None and cfm_nfe > 0:
            batch_dev = {
                "pos_pred": pos,
                "atomic_numbers": z,
                "atom_name_id": aid,
                "residue_type_atom": rtype_a,
                "extra_node_feat": extra,
                "batch": b_idx,
                "static_edge_index": static_e,
            }
            if res_idx is not None:
                batch_dev["residue_index"] = res_idx
            if res_batch is not None:
                batch_dev["res_batch"] = res_batch
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pos = cfm_refiner.sample_ode(
                    batch_dev,
                    nfe=cfm_nfe,
                    method=args.ot_cfm_solver,
                    step_scale=float(args.ot_cfm_step_scale),
                )
        else:
            for step_scale in scales:
                edge_index = build_dynamic_edges_gpu(
                    pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e
                )
                fwd_kw = {"extra_node_feat": extra}
                if is_hier and res_idx is not None:
                    fwd_kw["residue_index"] = res_idx
                    if res_batch is not None:
                        fwd_kw["res_batch"] = res_batch
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred_disp = model(pos, z, aid, rtype_a, edge_index, b_idx, **fwd_kw)
                pos = pos + float(step_scale) * pred_disp.float()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu_end = time.perf_counter()
        gpu_sec = t_gpu_end - t_gpu_start
        total_disp = float((pos - pos_orig).norm(dim=-1).mean().item())

        refined_local = pos.cpu() + s["centroid"].unsqueeze(0)
        if rep == "r2":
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
        out_cif = args.output_dir / f"{pdb_id}.cif"
        write_refined_cif(pt_path, refined_all, out_cif)
        t_e2e_end = time.perf_counter()
        write_sec = t_e2e_end - t_gpu_end
        e2e_sec = t_e2e_end - t_e2e_start

        timings_gpu.append(gpu_sec)
        timings_e2e.append(e2e_sec)
        timings_prep.append(prep_sec)
        timings_write.append(write_sec)
        disps.append(total_disp)
        per_target_rows.append({
            "pdb_id": pdb_id,
            "length": length,
            "prep_sec": round(prep_sec, 4),
            "gpu_sec": round(gpu_sec, 4),
            "write_sec": round(write_sec, 4),
            "e2e_sec": round(e2e_sec, 4),
            "mean_disp_a": round(total_disp, 5),
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        })

    with (args.output_dir / "infer_per_target.tsv").open("w", encoding="utf-8", newline="") as f:
        if per_target_rows:
            w = csv.DictWriter(f, fieldnames=list(per_target_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(per_target_rows)

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "n_targets": len(items),
        "num_steps": n_steps,
        "step_scales": scales,
        "mean_prep_sec_per_rna": round(sum(timings_prep) / max(1, len(timings_prep)), 4),
        "mean_gpu_sec_per_rna": round(sum(timings_gpu) / max(1, len(timings_gpu)), 4),
        "max_gpu_sec_per_rna": round(max(timings_gpu), 4) if timings_gpu else 0.0,
        "mean_write_sec_per_rna": round(sum(timings_write) / max(1, len(timings_write)), 4),
        "mean_e2e_sec_per_rna": round(sum(timings_e2e) / max(1, len(timings_e2e)), 4),
        "max_e2e_sec_per_rna": round(max(timings_e2e), 4) if timings_e2e else 0.0,
        "mean_total_disp_a": round(sum(disps) / max(1, len(disps)), 4),
    }
    (args.output_dir / "infer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("INFER DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
