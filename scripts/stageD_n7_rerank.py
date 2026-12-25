#!/usr/bin/env python3
"""Stage D - N7: 200-Decoy Pool Batch Refinement + Zero-GT Reranking & 3-Way Decomposition.

Decomposes on val_clean (n=69) (and later locked test_frozen):
  1. Protenix rank-1 (raw)
  2. Protenix rank-1 + ABRefine (single-structure refinement)
  3. Top-K raw consensus reranking (without refinement)
  4. Top-K batch ABRefine + zero-GT reranking (Protenix pLDDT + conformational consensus + physical guardrail + self-consistency)
  5. Top-K Oracle upper bound (for honest headroom disclosure)

All final selected structures are evaluated with audited .pt-numbering OST 2.8.0 + exact Wilcoxon/Holm/Bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from abrefine_rna.data.dataset import build_dynamic_edges_gpu, collate_rna_batch, prepare_sample_from_pt
from abrefine_rna.evaluation.pt_rescore import apply_holm, summarize_paired_diffs
from abrefine_rna.scripts.export_cif import write_refined_cif
from abrefine_rna.scripts.infer_iterative import build_model_from_ckpt

RO = Path(os.environ.get("ABREFINE_RO_ROOT", "/data/ro"))
OST_PY = Path(os.environ.get("OST_PYTHON", str(RO / "miniconda3/envs/foldbench/bin/python")))
NATIVE_DIR = Path(os.environ.get("ABREFINE_NATIVE_DIR", str(RO / "pdb_data")))


def kabsch_rmsd_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    ac, bc = a - ca, b - cb
    u, _, vt = np.linalg.svd(ac.T @ bc)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    diff = ac @ r.T - bc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def extract_c3_coords(pos: np.ndarray, atom_name_id: np.ndarray) -> np.ndarray:
    # C3' is atom_name_id == 6 in abrefine_rna.constants (let's resolve dynamically!)
    from abrefine_rna.constants import ATOM_NAME_TO_ID
    c3_id = ATOM_NAME_TO_ID["C3'"]
    m = atom_name_id == c3_id
    if int(m.sum()) < 3:
        return pos[::10]
    return pos[m]


def zero_gt_phys_penalty(pos: np.ndarray, d: Dict) -> Tuple[float, float]:
    """Fast zero-GT bond violation rate & non-bonded clash per residue."""
    bi = d["geometry_bond_index"].long().numpy()
    ideal = d["ideal_bond_length"].float().numpy()
    bond_viol = float(np.mean(np.abs(np.linalg.norm(pos[bi[0]] - pos[bi[1]], axis=-1) - ideal) > 0.05)) if bi.shape[1] > 0 else 0.0
    t_pos = torch.from_numpy(pos).float()
    dmat = torch.cdist(t_pos, t_pos)
    n = len(pos)
    mask = torch.triu(torch.ones((n, n), dtype=torch.bool), diagonal=1)
    ii, jj = ((dmat < 2.15) & mask).nonzero(as_tuple=True)
    excl = d["clash_exclusion_index"].long().numpy()
    excl_set = set(zip(excl[0].tolist(), excl[1].tolist()))
    clashes = sum(1 for a, b in zip(ii.tolist(), jj.tolist()) if (a, b) not in excl_set and (b, a) not in excl_set)
    clash_per_res = float(clashes) / max(1.0, float(d["residue_type_id"].numel()))
    return bond_viol, clash_per_res


def discover_candidates(cand_root: Path, pid: str, rank1_seed: int, rank1_sample: int) -> List[Path]:
    pdir = cand_root / pid.lower()
    if not pdir.is_dir():
        pdir = cand_root / pid.upper()
    if not pdir.is_dir():
        return []
    pts = sorted(pdir.rglob("*.pt"))
    # Ensure rank1 is always included first if found
    r1 = pdir / f"seed_{rank1_seed}" / f"sample_{rank1_sample}.pt"
    if r1.is_file() and r1 in pts:
        pts.remove(r1)
        pts.insert(0, r1)
    return pts


def select_topk_by_protenix_conf(pts: List[Path], top_k: int) -> List[Tuple[Path, float, float]]:
    """Rank all ~200 candidates strictly by zero-GT Protenix confidence (mean pLDDT - 0.01*mean PAE)."""
    scored = []
    for i, pt in enumerate(pts):
        d = torch.load(pt, map_location="cpu", weights_only=True)
        plddt = float(d["atom_plddt"].float().mean().item()) if "atom_plddt" in d else 0.5
        pae = float(d["token_pair_pae"].float().mean().item()) if "token_pair_pae" in d else 15.0
        conf = plddt - 0.01 * pae
        scored.append((pt, plddt, pae, conf, i == 0))
    # Always keep index 0 (official rank-1) plus top-(K-1) highest confidence candidates
    rank1_item = [x for x in scored if x[4]]
    others = sorted([x for x in scored if not x[4]], key=lambda x: x[3], reverse=True)
    chosen = rank1_item + others[: max(0, top_k - len(rank1_item))]
    return [(x[0], x[1], x[2]) for x in chosen]


@torch.inference_mode()
def refine_one_pt(
    pt_path: Path,
    model: torch.nn.Module,
    cfg: Dict,
    scales: List[float],
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    rep = cfg.get("representation", "r1")
    use_rnafm = bool(cfg.get("use_rnafm", False))
    use_conf = bool(cfg.get("use_confidence", False))
    max_radius = float(cfg.get("max_radius", 6.0))
    max_neighbors = int(cfg.get("max_neighbors", 24))
    is_hier = hasattr(model, "meso_blocks")

    t0 = time.perf_counter()
    s = prepare_sample_from_pt(pt_path, representation=rep, use_rnafm=use_rnafm, use_confidence=use_conf, is_train=False)
    b = collate_rna_batch([s])
    pos = b["pos_pred"].to(device)
    pos0 = pos.clone()
    z = b["atomic_numbers"].to(device)
    aid = b["atom_name_id"].to(device)
    rtype_a = b["residue_type_atom"].to(device)
    extra = b["extra_node_feat"].to(device)
    b_idx = b["batch"].to(device)
    static_e = b["static_edge_index"].to(device)
    res_idx = b["residue_index"].to(device) if "residue_index" in b else None
    res_batch = b["res_batch"].to(device) if "res_batch" in b else None

    for sc in scales:
        ei = build_dynamic_edges_gpu(pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e)
        fwd_kw = {"extra_node_feat": extra}
        if is_hier and res_idx is not None:
            fwd_kw["residue_index"] = res_idx
            if res_batch is not None:
                fwd_kw["res_batch"] = res_batch
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            disp = model(pos, z, aid, rtype_a, ei, b_idx, **fwd_kw)
        pos = pos + float(sc) * disp.float()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    mean_disp = float((pos - pos0).norm(dim=-1).mean().item())
    refined_xyz = (pos.cpu() + s["centroid"].unsqueeze(0)).numpy().astype(np.float64)
    return refined_xyz, mean_disp, elapsed


def pairwise_consensus_scores(c3_list: List[np.ndarray]) -> np.ndarray:
    k = len(c3_list)
    if k <= 1:
        return np.zeros(k, dtype=np.float64)
    rmat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            r = kabsch_rmsd_np(c3_list[i], c3_list[j])
            rmat[i, j] = rmat[j, i] = r
    # Consensus similarity = mean exp(-rmsd / 5.0) across all other candidates
    sim = np.exp(-rmat / 5.0)
    np.fill_diagonal(sim, 0.0)
    return sim.sum(axis=1) / max(1, k - 1)


def zscore(arr: np.ndarray) -> np.ndarray:
    s = float(np.std(arr))
    if s < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / s


def run_ost_score(cif_dir: Path, pt_index_json: Path, out_tsv: Path, method_name: str, workers: int = 16) -> Dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/RNA"
    subprocess.run(
        [
            str(OST_PY),
            "/workspace/RNA/abrefine_rna/evaluation/pt_rescore.py",
            "score-pt",
            "--pt-index-json", str(pt_index_json),
            "--native-dir", str(NATIVE_DIR),
            "--pred-dir", str(cif_dir),
            "--method-name", method_name,
            "--output-tsv", str(out_tsv),
            "--workers", str(workers),
        ],
        check=True,
        env=env,
    )
    return json.loads(out_tsv.with_suffix(".summary.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage D N7 200-Decoy Batch Refinement + Reranking.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pt-index-json", type=Path, required=True)
    parser.add_argument("--cand-root", type=Path, required=True)
    parser.add_argument("--fallback-pt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--step-scales", type=str, default="1.0")
    parser.add_argument("--apply-openmm", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {})
    model, _ = build_model_from_ckpt(ckpt, extra_dim=0, device=device)
    scales = [float(x) for x in args.step_scales.split(",")]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    variants = ["rank1_raw", "rank1_ref", "topk_raw_consensus", "topk_ref_rerank", "topk_ref_oracle"]
    for v in variants:
        (args.out_dir / "cifs" / v).mkdir(parents=True, exist_ok=True)

    with args.manifest.open(encoding="utf-8", newline="") as f:
        mrows = list(csv.DictReader(f, delimiter="\t"))

    per_target_meta = []
    t_all0 = time.perf_counter()

    for row in mrows:
        pid = row["pdb_id"].upper()
        r1_seed = int(row["protenix_seed"])
        r1_samp = int(row["protenix_sample"])
        pts = discover_candidates(args.cand_root, pid, r1_seed, r1_samp)
        if not pts:
            fb = args.fallback_pt_dir / pid.lower() / f"seed_{r1_seed}" / f"sample_{r1_samp}.pt"
            if not fb.is_file():
                fb = args.fallback_pt_dir / pid / f"seed_{r1_seed}" / f"sample_{r1_samp}.pt"
            pts = [fb]

        chosen = select_topk_by_protenix_conf(pts, top_k=args.top_k)
        cand_records = []
        raw_c3s, ref_c3s = [], []

        for idx, (pt_p, plddt, pae) in enumerate(chosen):
            d = torch.load(pt_p, map_location="cpu", weights_only=True)
            pos_raw = d["pos_pred"].float().numpy().astype(np.float64)
            pos_gt = d["pos"].float().numpy().astype(np.float64)
            tmask = d["target_mask"].bool().numpy()
            aid = d["atom_name_id"].long().numpy()

            pos_ref, mean_disp, ref_sec = refine_one_pt(pt_p, model, cfg, scales, device)
            bv_ref, cl_ref = zero_gt_phys_penalty(pos_ref, d)
            bv_raw, cl_raw = zero_gt_phys_penalty(pos_raw, d)

            # Oracle RMSD (ONLY for topk_ref_oracle upper bound; NEVER used in reranking!)
            oracle_rmsd = kabsch_rmsd_np(pos_ref[tmask], pos_gt[tmask]) if int(tmask.sum()) >= 3 else 999.0

            raw_c3s.append(extract_c3_coords(pos_raw, aid))
            ref_c3s.append(extract_c3_coords(pos_ref, aid))
            cand_records.append({
                "idx": idx,
                "pt_path": pt_p,
                "plddt": plddt,
                "pae": pae,
                "mean_disp": mean_disp,
                "ref_sec": ref_sec,
                "bv_raw": bv_raw,
                "cl_raw": cl_raw,
                "bv_ref": bv_ref,
                "cl_ref": cl_ref,
                "oracle_rmsd": oracle_rmsd,
                "pos_raw": pos_raw,
                "pos_ref": pos_ref,
            })

        cons_raw = pairwise_consensus_scores(raw_c3s)
        cons_ref = pairwise_consensus_scores(ref_c3s)
        plddt_arr = np.array([c["plddt"] for c in cand_records])
        pae_arr = np.array([c["pae"] for c in cand_records])
        disp_arr = np.array([c["mean_disp"] for c in cand_records])
        phys_raw = np.array([-(c["cl_raw"] + 5.0 * c["bv_raw"]) for c in cand_records])
        phys_ref = np.array([-(c["cl_ref"] + 5.0 * c["bv_ref"]) for c in cand_records])

        # Pure zero-GT rerank scores (fixed transparent formula, zero test tuning!)
        score_raw_cons = 0.50 * zscore(plddt_arr) - 0.15 * zscore(pae_arr) + 0.35 * zscore(cons_raw)
        score_ref_rerank = (
            0.40 * zscore(plddt_arr)
            - 0.10 * zscore(pae_arr)
            + 0.30 * zscore(cons_ref)
            + 0.15 * zscore(phys_ref)
            - 0.05 * zscore(disp_arr)
        )

        best_raw_cons = int(np.argmax(score_raw_cons))
        best_ref_rerank = int(np.argmax(score_ref_rerank))
        best_oracle = int(np.argmin([c["oracle_rmsd"] for c in cand_records]))

        # Write CIFs for all 5 decomposed variants
        picks = {
            "rank1_raw": (cand_records[0]["pt_path"], cand_records[0]["pos_raw"]),
            "rank1_ref": (cand_records[0]["pt_path"], cand_records[0]["pos_ref"]),
            "topk_raw_consensus": (cand_records[best_raw_cons]["pt_path"], cand_records[best_raw_cons]["pos_raw"]),
            "topk_ref_rerank": (cand_records[best_ref_rerank]["pt_path"], cand_records[best_ref_rerank]["pos_ref"]),
            "topk_ref_oracle": (cand_records[best_oracle]["pt_path"], cand_records[best_oracle]["pos_ref"]),
        }
        for vname, (pt_p, xyz) in picks.items():
            write_refined_cif(pt_p, torch.from_numpy(xyz).float(), args.out_dir / "cifs" / vname / f"{pid}.cif")

        per_target_meta.append({
            "pdb_id": pid,
            "n_pool": len(pts),
            "n_topk": len(cand_records),
            "picked_raw_cons_idx": best_raw_cons,
            "picked_ref_rerank_idx": best_ref_rerank,
            "picked_oracle_idx": best_oracle,
            "switched_from_rank1": int(best_ref_rerank != 0),
            "batch_ref_sec": round(sum(c["ref_sec"] for c in cand_records), 4),
        })

    # Optional OpenMM v2 post-relaxation on rank1_ref and topk_ref_rerank
    eval_variants = list(variants)
    if args.apply_openmm:
        for base_v in ("rank1_ref", "topk_ref_rerank"):
            omm_v = f"{base_v}_omm"
            omm_dir = args.out_dir / "cifs" / omm_v
            env = os.environ.copy()
            env["PYTHONPATH"] = "/workspace/RNA"
            subprocess.run(
                [
                    "/usr/local/bin/openmm-python",
                    "/workspace/RNA/abrefine_rna/scripts/openmm_short_relax_v2.py",
                    "--input-dir", str(args.out_dir / "cifs" / base_v),
                    "--output-dir", str(omm_dir),
                    "--platform", "CUDA",
                    "--max-iterations", "80",
                    "--k-restraint", "500.0",
                ],
                check=True,
                env=env,
            )
            eval_variants.append(omm_v)

    # Audited OST 2.8.0 scoring for all variants
    summaries = {}
    per_scores = {}
    for v in eval_variants:
        sc_tsv = args.out_dir / "scores" / f"{v}_pt_scores.tsv"
        sc_tsv.parent.mkdir(parents=True, exist_ok=True)
        summaries[v] = run_ost_score(args.out_dir / "cifs" / v, args.pt_index_json, sc_tsv, v, workers=args.workers)
        per_scores[v] = {}
        with sc_tsv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                pid = (r.get("pdb_id") or r.get("pid") or "").upper()
                per_scores[v][pid] = r

    # Paired decomposition comparisons
    pairs = [
        ("rank1_ref", "rank1_raw"),
        ("topk_raw_consensus", "rank1_raw"),
        ("topk_ref_rerank", "rank1_raw"),
        ("topk_ref_rerank", "rank1_ref"),
        ("topk_ref_rerank", "topk_raw_consensus"),
        ("topk_ref_oracle", "rank1_ref"),
    ]
    if args.apply_openmm:
        pairs += [
            ("rank1_ref_omm", "rank1_raw"),
            ("topk_ref_rerank_omm", "rank1_raw"),
            ("topk_ref_rerank_omm", "rank1_ref_omm"),
        ]
    paired_rows = []
    for m, c in pairs:
        pids = sorted(set(per_scores[m].keys()) & set(per_scores[c].keys()))
        block = []
        for col, hb in (("lddt", True), ("lddt_no_stereo", True), ("tm_score", True), ("gdt_ts", True), ("c3_rmsd", False), ("all_atom_rmsd", False)):
            am = np.array([float(per_scores[m][p][col]) for p in pids], dtype=np.float64)
            ac = np.array([float(per_scores[c][p][col]) for p in pids], dtype=np.float64)
            diffs = (am - ac) if hb else (ac - am)
            st = summarize_paired_diffs(diffs, seed=42)
            block.append({"method": m, "control": c, "metric": col, "method_mean": round(float(am.mean()), 6), "control_mean": round(float(ac.mean()), 6), **st})
        apply_holm(block, p_key="p", out_key="holm")
        paired_rows.extend(block)

    with (args.out_dir / "n7_per_target_meta.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_target_meta[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(per_target_meta)
    with (args.out_dir / "n7_paired_decomposition.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)
    (args.out_dir / "n7_summary.json").write_text(
        json.dumps({
            "top_k": args.top_k,
            "total_wall_sec": round(time.perf_counter() - t_all0, 2),
            "mean_batch_ref_sec_per_target": round(float(np.mean([x["batch_ref_sec"] for x in per_target_meta])), 4),
            "switch_rate_vs_rank1": round(float(np.mean([x["switched_from_rank1"] for x in per_target_meta])), 4),
            "summaries": summaries,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Stage D N7 complete -> {args.out_dir}")


if __name__ == "__main__":
    main()
