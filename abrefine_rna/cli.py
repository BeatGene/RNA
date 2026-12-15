#!/usr/bin/env python3
"""Official CLI entrypoint for `abrefine-rna`.

Subcommands:
  - `refine`:        Refine a single RNA mmCIF or directory (`--mode fast|accurate`, optional N1 QA gate & B-factor export)
  - `eval-inf`:      Evaluate predicted vs. native RNA mmCIF(s) on INF_WC/NWC/STACK/all, pucker, MCQ, RMSD & stereo
  - `qa-check`:      Ground-truth-free stereochemical & rigid-body health audit (single CIF or before/after Accept-or-Keep)
  - `export-report`: Generate a clean Markdown + JSON structural health & refinement summary report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from abrefine_rna.data.cif_loader import prepare_sample_from_cif, write_coords_to_cif
from abrefine_rna.data.dataset import build_dynamic_edges_gpu
from abrefine_rna.evaluation.rna_interactions import evaluate_pair_cif
from abrefine_rna.models.equiformer import ABRefineRNAModel
from abrefine_rna.models.hierarchical_equiformer import HierarchicalABRefineRNAModel
from abrefine_rna.models.qa_gate import GeometryQAGate, compute_residue_displacement_bfactors


def _load_model_for_cli(checkpoint: Path, device: torch.device):
    """Load an ABRefine-RNA pure-geometry checkpoint (supports EquiformerV2 and HierarchicalEquiformerV2)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {})
    backbone = cfg.get("backbone", "equiformer_v2")
    common = dict(
        num_layers=int(cfg.get("num_layers", 4)),
        sphere_channels=int(cfg.get("sphere_channels", 72)),
        attn_hidden_channels=int(cfg.get("attn_hidden_channels", 64)),
        num_heads=int(cfg.get("num_heads", 4)),
        ffn_hidden_channels=int(cfg.get("ffn_hidden_channels", 64)),
        grid_resolution=int(cfg.get("grid_resolution", 12)),
        max_radius=float(cfg.get("max_radius", 6.0)),
        extra_node_dim=0,
        output_scale_init=float(cfg.get("output_scale_init", 0.02)),
        use_time_emb=bool(cfg.get("use_ot_cfm", False)),
    )
    if backbone == "hierarchical_equiformer":
        model = HierarchicalABRefineRNAModel(
            meso_radius=float(cfg.get("meso_radius", 24.0)),
            meso_channels=int(cfg.get("meso_channels", 64)),
            **common,
        )
    else:
        model = ABRefineRNAModel(**common)

    state = ckpt.get("ema_model") or ckpt.get("model") or ckpt
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    return model, cfg


def _resolve_cif_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        cifs = sorted(p for p in input_path.rglob("*.cif") if p.is_file())
        if not cifs:
            raise FileNotFoundError(f"No .cif files found under directory: {input_path}")
        return cifs
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


@torch.inference_mode()
def cmd_refine(args: argparse.Namespace) -> int:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    cifs = _resolve_cif_inputs(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    scales = [1.0] if args.mode == "fast" else [1.0, 0.5]
    if args.step_scales:
        scales = [float(x) for x in args.step_scales.split(",")]

    if args.checkpoint is not None:
        model, cfg = _load_model_for_cli(args.checkpoint, device)
        max_radius = float(cfg.get("max_radius", 6.0))
        max_neighbors = int(cfg.get("max_neighbors", 24))
    else:
        # Lightweight zero-checkpoint identity/smoke fallback if explicitly requested
        if not args.allow_untrained_smoke:
            raise ValueError("--checkpoint is required unless --allow-untrained-smoke is passed.")
        model = ABRefineRNAModel(
            num_layers=2, sphere_channels=24, attn_hidden_channels=16, num_heads=2,
            attn_alpha_channels=8, attn_value_channels=8, ffn_hidden_channels=24,
            edge_channels=16, grid_resolution=10, max_radius=6.0, num_distance_basis=32,
            output_scale_init=0.005,
        ).to(device).eval()
        max_radius, max_neighbors = 6.0, 24

    qa_gate = GeometryQAGate(template_source=args.template_source) if args.qa_gate else None
    records: List[Dict] = []

    for cif_path in cifs:
        sample = prepare_sample_from_cif(cif_path, None, pdb_id=cif_path.stem)
        pos_init = sample["pos_pred"].to(device)
        pos = pos_init.clone()
        z = sample["atomic_numbers"].to(device)
        aid = sample["atom_name_id"].to(device)
        rtype = sample["residue_type_atom"].to(device)
        ridx = sample["residue_index"].to(device)
        b_idx = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
        static_e = sample["static_edge_index"].to(device)
        extra = sample["extra_node_feat"].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for sc in scales:
            ei = build_dynamic_edges_gpu(pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if hasattr(model, "meso_blocks"):
                    disp = model(pos, z, aid, rtype, ei, b_idx, extra_node_feat=extra, residue_index=ridx)
                else:
                    disp = model(pos, z, aid, rtype, ei, b_idx, extra_node_feat=extra)
            pos = pos + float(sc) * disp.float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        decision = qa_gate.evaluate_refinement(pos_init, pos, sample) if qa_gate is not None else None
        accepted = True if decision is None else bool(decision.accept)
        final_pos = pos if accepted else pos_init

        bfacs = compute_residue_displacement_bfactors(
            pos_init, final_pos, sample["residue_index"], sample["num_residues"],
            scale_to_100=(args.bfactor_mode == "qa"),
        )
        out_name = f"{cif_path.stem}_refined.cif" if args.input.is_file() else cif_path.name
        out_cif = args.output / out_name
        final_world = (final_pos.cpu() + sample["centroid"]).numpy()
        write_coords_to_cif(cif_path, out_cif, final_world, residue_bfactors=bfacs)

        rec = {
            "input_cif": str(cif_path),
            "output_cif": str(out_cif),
            "pdb_id": sample["pdb_id"],
            "n_residues": sample["num_residues"],
            "n_atoms": sample["num_atoms"],
            "mode": args.mode,
            "step_scales": scales,
            "elapsed_sec": round(elapsed, 4),
            "qa_accepted": accepted,
            "qa_score": decision.qa_score if decision is not None else None,
            "qa_reasons": decision.reasons if decision is not None else [],
            "mean_disp_a": round(float((final_pos - pos_init).norm(dim=-1).mean().item()), 4),
            "bfactor_mode": args.bfactor_mode,
        }
        if decision is not None:
            rec["qa_before"] = decision.before
            rec["qa_after"] = decision.after
        records.append(rec)
        print(
            f"[refine] {cif_path.name} (L={sample['num_residues']}) -> {out_cif.name} "
            f"| {elapsed:.3f}s | disp={rec['mean_disp_a']:.3f} A | QA_accept={accepted}"
            + (f" (score={decision.qa_score:.3f})" if decision is not None else ""),
            flush=True,
        )

    summary_path = args.output / "refine_report.json"
    summary_path.write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote refinement report -> {summary_path}", flush=True)
    return 0


def cmd_eval_inf(args: argparse.Namespace) -> int:
    res = evaluate_pair_cif(args.pred, args.native)
    res["pred_cif"] = str(args.pred)
    res["native_cif"] = str(args.native)
    txt = json.dumps(res, indent=2)
    print(txt, flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    return 0


def cmd_qa_check(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    gate = GeometryQAGate(template_source=args.template_source)
    s_in = prepare_sample_from_cif(args.input, None)
    p_in = s_in["pos_pred"].to(device)

    if args.refined is not None:
        s_ref = prepare_sample_from_cif(args.refined, None)
        if s_ref["num_atoms"] != s_in["num_atoms"]:
            raise ValueError(f"Atom count mismatch: input={s_in['num_atoms']} vs refined={s_ref['num_atoms']}")
        p_ref = (s_ref["pos_pred"] + s_ref["centroid"] - s_in["centroid"]).to(device)
        out = gate.evaluate_refinement(p_in, p_ref, s_in).to_dict()
        out["mode"] = "before_after_gate"
    else:
        stats = gate.audit_structure(p_in, s_in)
        out = {"mode": "single_structure_audit", "input_cif": str(args.input), "stats": stats.to_dict()}

    txt = json.dumps(out, indent=2)
    print(txt, flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    return 0


def cmd_export_report(args: argparse.Namespace) -> int:
    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    lines = ["# ABRefine-RNA Structural Refinement & Health Report", ""]
    if "records" in data:
        recs = data["records"]
        n_acc = sum(1 for r in recs if r.get("qa_accepted", True))
        lines.append(f"- **Total RNA targets**: {len(recs)} (QA accepted: {n_acc}/{len(recs)})")
        lines.append(f"- **Mean runtime**: {np.mean([r['elapsed_sec'] for r in recs]):.4f} s/RNA")
        lines.append("")
        lines.append("| PDB / Target | Length (nt) | Runtime (s) | Mean Disp (Å) | QA Accept | QA Score | Bond Viol After (%) | Clash / 100 atoms |")
        lines.append("|---|---:|---:|---:|:---:|---:|---:|---:|")
        for r in recs:
            after = r.get("qa_after") or {}
            bv = f"{100.0 * after['bond_viol_rate']:.2f}" if "bond_viol_rate" in after else "—"
            cl = f"{after['clash_per_100_atoms']:.2f}" if "clash_per_100_atoms" in after else "—"
            qs = f"{r['qa_score']:.3f}" if r.get("qa_score") is not None else "—"
            lines.append(
                f"| `{r['pdb_id']}` | {r['n_residues']} | {r['elapsed_sec']:.3f} | {r['mean_disp_a']:.3f} "
                f"| {'PASS' if r.get('qa_accepted', True) else 'KEEP-IN'} | {qs} | {bv} | {cl} |"
            )
    elif "inf_all" in data:
        lines.append("## Interaction Network Fidelity (INF) & Conformation Metrics")
        lines.append("")
        for k, v in data.items():
            lines.append(f"- **{k}**: `{v}`")
    else:
        lines.append("## Ground-Truth-Free QA Summary")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(data, indent=2))
        lines.append("```")

    md = "\n".join(lines) + "\n"
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(f"Exported Markdown report -> {args.out_md}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abrefine-rna",
        description="ABRefine-RNA: SE(3)-Equivariant RNA 3D Structure Refinement, QA Gating & INF Toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ref = sub.add_parser("refine", help="Refine a single mmCIF or directory of RNA structures.")
    p_ref.add_argument("-i", "--input", type=Path, required=True, help="Input .cif file or directory")
    p_ref.add_argument("-o", "--output", type=Path, required=True, help="Output directory")
    p_ref.add_argument("-c", "--checkpoint", type=Path, default=None, help="Path to best_ost.pt checkpoint")
    p_ref.add_argument("--mode", choices=["fast", "accurate"], default="accurate",
                       help="fast = 1-step (scale 1.0); accurate = 2-step damped (scales 1.0, 0.5)")
    p_ref.add_argument("--step-scales", type=str, default=None, help="Custom comma-separated scales overriding --mode")
    p_ref.add_argument("--qa-gate", action=argparse.BooleanOptionalAction, default=True,
                       help="Run ground-truth-free N1 GeometryQAGate (falls back to input on stereo collapse)")
    p_ref.add_argument("--template-source", choices=["ccd", "empirical"], default="ccd")
    p_ref.add_argument("--bfactor-mode", choices=["disp", "qa"], default="disp",
                       help="Write residue mean displacement (A) or 0-100 QA score into output B-factor column")
    p_ref.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_ref.add_argument("--allow-untrained-smoke", action="store_true", default=False,
                       help="Allow running a tiny untrained smoke model when --checkpoint is omitted (testing only)")
    p_ref.set_defaults(func=cmd_refine)

    p_inf = sub.add_parser("eval-inf", help="Evaluate RNA INF (WC/NWC/STACK/all), pucker, MCQ & RMSD.")
    p_inf.add_argument("--pred", type=Path, required=True, help="Predicted/refined .cif")
    p_inf.add_argument("--native", type=Path, required=True, help="Reference native .cif")
    p_inf.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    p_inf.set_defaults(func=cmd_eval_inf)

    p_qa = sub.add_parser("qa-check", help="Ground-truth-free RNA stereochemical QA audit / Accept-or-Keep check.")
    p_qa.add_argument("-i", "--input", type=Path, required=True, help="Input .cif")
    p_qa.add_argument("-r", "--refined", type=Path, default=None, help="Optional refined .cif for before/after gate")
    p_qa.add_argument("--template-source", choices=["ccd", "empirical"], default="ccd")
    p_qa.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_qa.add_argument("--out-json", type=Path, default=None)
    p_qa.set_defaults(func=cmd_qa_check)

    p_rep = sub.add_parser("export-report", help="Export Markdown summary report from refine/eval-inf/qa-check JSON.")
    p_rep.add_argument("-i", "--input-json", type=Path, required=True)
    p_rep.add_argument("-o", "--out-md", type=Path, required=True)
    p_rep.set_defaults(func=cmd_export_report)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
