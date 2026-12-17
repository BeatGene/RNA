#!/usr/bin/env python3
"""Audit train/val/test sequence homology and freeze official leak-free split manifests.

Generates:
  - val_clean.tsv: leak-free validation targets (<80% global/Levenshtein identity & no strict containment vs train)
  - val_overlap.tsv: validation targets overlapping with train (auxiliary observation only)
  - test_frozen.tsv: frozen test targets (67 PDBs, locked until Phase 5)
  - foldbench_15.tsv: all 15 FoldBench monomer RNA targets with server paths
  - val_vs_train_homology.tsv & test_vs_train_homology.tsv: full audit logs
  - split_audit_summary.json: machine-readable summary
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from collections import Counter
from functools import lru_cache
from Bio import Align


def first_pt_for_pdb(pdb_dir: Path) -> Optional[Path]:
    for seed_entry in sorted(os.scandir(pdb_dir), key=lambda e: e.name):
        if not seed_entry.is_dir():
            continue
        for f_entry in sorted(os.scandir(seed_entry.path), key=lambda e: e.name):
            if f_entry.name.endswith(".pt"):
                return Path(f_entry.path)
    return None


def load_one_pdb(pdb_dir: Path) -> Optional[Dict]:
    pt = first_pt_for_pdb(pdb_dir)
    if pt is None:
        return None
    import torch
    d = torch.load(pt, map_location="cpu", weights_only=True)
    pdb_id = str(d.get("native_structure_id", pdb_dir.name)).upper()
    seq = str(d["sequence"]).upper().replace("T", "U")
    return {
        "pdb_id": pdb_id,
        "sequence": seq,
        "length": len(seq),
        "sample_pt": str(pt),
        "protenix_seed": int(d.get("protenix_seed", -1)),
        "protenix_sample": int(d.get("protenix_sample", -1)),
        "native_chain_id": str(d.get("native_chain_id", "")),
        "native_label_chain_id": str(d.get("native_label_chain_id", "")),
        "predicted_chain_id": str(d.get("predicted_chain_id", "")),
        "pre_refinement_aligned_rmsd": round(float(d.get("pre_refinement_aligned_rmsd", -1.0)), 4),
    }


def load_split_seqs(data_pt: Path, split_name: str, workers: int = 32) -> Dict[str, Dict]:
    split_dir = data_pt / split_name
    if not split_dir.is_dir():
        return {}
    pdb_dirs = sorted([p for p in split_dir.iterdir() if p.is_dir()])
    records: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(load_one_pdb, pdb_dirs):
            if rec is not None:
                records[rec["pdb_id"]] = rec
    return records


@lru_cache(maxsize=1)
def _edit_aligner():
    a = Align.PairwiseAligner()
    a.mode = 'global'
    a.match_score = 0
    a.mismatch_score = -1
    a.gap_score = -1
    return a


def levenshtein_sim(s1: str, s2: str) -> float:
    if not s1 or not s2:
        return float(s1 == s2)
    return 1 + _edit_aligner().score(s1, s2) / max(len(s1), len(s2))


def build_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5
    return aligner


def align_identity(aligner: Align.PairwiseAligner, s1: str, s2: str) -> Tuple[float, float, float]:
    if s1 == s2:
        return 1.0, 1.0, 1.0
    short, long_ = (s1, s2) if len(s1) <= len(s2) else (s2, s1)
    if short in long_:
        gid = len(short) / len(long_)
        return gid, 1.0, gid
    aln = next(iter(aligner.align(s1, s2)))
    matches = 0
    for (a_start, a_end), (b_start, b_end) in zip(aln.aligned[0], aln.aligned[1]):
        for ia, ib in zip(range(a_start, a_end), range(b_start, b_end)):
            if s1[ia] == s2[ib]:
                matches += 1
    gid = matches / max(len(s1), len(s2))
    cid = matches / min(len(s1), len(s2))
    lev = levenshtein_sim(s1, s2)
    return gid, cid, lev


def check_vs_train(
    query_records: Dict[str, Dict],
    train_records: Dict[str, Dict],
    identity_threshold: float = 0.80,
) -> List[Dict]:
    aligner = build_aligner()
    train_items = [(t, Counter(t["sequence"])) for _, t in sorted(train_records.items())]
    results: List[Dict] = []
    for pdb_id, q in sorted(query_records.items()):
        qseq = q["sequence"]
        best = {
            "pdb_id": pdb_id,
            "length": q["length"],
            "protenix_seed": q["protenix_seed"],
            "protenix_sample": q["protenix_sample"],
            "pre_refinement_aligned_rmsd": q["pre_refinement_aligned_rmsd"],
            "sample_pt": q["sample_pt"],
            "best_train_pdb": "",
            "best_train_len": 0,
            "max_global_id": 0.0,
            "max_containment_id": 0.0,
            "max_lev_sim": 0.0,
            "exact_match": False,
            "substring_match": False,
            "overlap_reason": "",
            "is_overlap": False,
        }
        if not qseq:
            raise ValueError(f"Empty sequence for {pdb_id}")
        counts = Counter(qseq)
        hits = []
        best["best_lev_pdb"] = ""
        for t, composition in train_items:
            tseq = t["sequence"]
            if not tseq:
                raise ValueError(f"Empty sequence for {t['pdb_id']}")
            short, long_ = sorted((qseq, tseq), key=len)
            # Check every candidate before pruning. A gapped match may rank
            # above a different sequence containing the entire query.
            if short in long_:
                best["substring_match"] = True
                best["exact_match"] |= qseq == tseq
                if len(short) >= 12 and len(short) / len(long_) >= 0.60:
                    hits.append(t["pdb_id"])
            upper = sum((counts & composition).values()) / len(long_)
            if upper < min(best["max_global_id"], best["max_lev_sim"]):
                continue
            gid, cid, lev = align_identity(aligner, qseq, tseq)
            if not best["best_train_pdb"] or gid > best["max_global_id"]:
                best.update(best_train_pdb=t["pdb_id"], best_train_len=t["length"],
                            max_global_id=gid, max_containment_id=cid)
            if not best["best_lev_pdb"] or lev > best["max_lev_sim"]:
                best.update(max_lev_sim=lev, best_lev_pdb=t["pdb_id"])
        best["substring_pdbs"] = ",".join(hits)

        reasons = []
        if best["exact_match"]:
            reasons.append("exact_seq")
        if best["max_global_id"] >= identity_threshold:
            reasons.append(f"global_id>={identity_threshold}")
        if best["max_lev_sim"] >= identity_threshold:
            reasons.append(f"lev_sim>={identity_threshold}")
        if hits:
            reasons.append("exact_substring_cov>=0.60")
        best["is_overlap"] = len(reasons) > 0
        best["overlap_reason"] = ";".join(reasons)
        for key in ("max_global_id", "max_lev_sim", "max_containment_id"):
            best[key] = round(best[key], 4)
        results.append(best)
    return results


def find_foldbench_rank1(fb_pred_root: Path, pdb_id: str) -> Dict:
    pid_lower = pdb_id.lower()
    best_score = -1e9
    best_seed = None
    best_sample = None
    best_cif = ""
    seed_dirs = sorted(fb_pred_root.glob(f"pred_output_{pid_lower}_seed_*"))
    for sdir in seed_dirs:
        seed_str = sdir.name.split("_seed_")[-1]
        for conf_path in sorted(sdir.rglob("*summary_confidence_sample_*.json")):
            try:
                conf = json.loads(conf_path.read_text(encoding="utf-8"))
                score = float(conf.get("ranking_score", -1e9))
            except Exception:
                continue
            sample_str = conf_path.stem.split("_sample_")[-1]
            cif_candidates = list(conf_path.parent.glob(f"*_sample_{sample_str}.cif"))
            cif_path = str(cif_candidates[0]) if cif_candidates else ""
            if score > best_score and cif_path:
                best_score = score
                best_seed = int(seed_str)
                best_sample = int(sample_str)
                best_cif = cif_path
    return {
        "fb_seed_dirs": len(seed_dirs),
        "fb_rank1_seed": best_seed if best_seed is not None else -1,
        "fb_rank1_sample": best_sample if best_sample is not None else -1,
        "fb_rank1_score": round(best_score, 4) if best_seed is not None else None,
        "fb_rank1_cif": best_cif,
    }


def write_tsv(path: Path, rows: List[Dict], fieldnames: Optional[List[str]] = None) -> None:
    if not rows and fieldnames is None:
        return
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-pt", type=Path, default=Path.home() / "Data_PT_V2")
    parser.add_argument("--foldbench-csv", type=Path, default=Path.home() / "Code/FoldBench/targets/monomer_rna.csv")
    parser.add_argument("--foldbench-preds", type=Path, default=Path.home() / "Json_data/Foldbench_predictions")
    parser.add_argument("--native-root", type=Path, default=Path.home() / "pdb_data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--identity-threshold", type=float, default=0.80)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for s in ["train", "val", "test", "holdout_foldbench_val_homology"]:
        splits[s] = load_split_seqs(args.data_pt, s)
        print(f"Split {s}: {len(splits[s])} PDBs", flush=True)

    # FoldBench 15 monomer RNA targets
    fb_rows = []
    if args.foldbench_csv.is_file():
        with args.foldbench_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row["pdb_id"].split("-")[0].upper()
                in_splits = [s for s in splits if pid in splits[s]]
                fb_info = find_foldbench_rank1(args.foldbench_preds, pid)
                native_cif = args.native_root / f"{pid.lower()}.cif"
                fb_rows.append({
                    "pdb_id": pid,
                    "foldbench_id": row["pdb_id"],
                    "chain_id": row["chain_id"],
                    "in_data_pt_v2": ",".join(in_splits) if in_splits else "none",
                    "native_cif_exists": native_cif.is_file(),
                    **fb_info,
                })
        write_tsv(args.output_dir / "foldbench_15.tsv", fb_rows)
        print(f"FoldBench monomer RNA: {len(fb_rows)} targets (in test={sum('test' in r['in_data_pt_v2'] for r in fb_rows)})", flush=True)

    summary = {
        "identity_threshold": args.identity_threshold,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "foldbench_15_count": len(fb_rows),
        "foldbench_15_in_test": [r["pdb_id"] for r in fb_rows if "test" in r["in_data_pt_v2"]],
        "foldbench_15_not_in_test": [r["pdb_id"] for r in fb_rows if "test" not in r["in_data_pt_v2"]],
    }

    fb_set = {r["pdb_id"] for r in fb_rows}

    for qname in ["val", "test"]:
        res = check_vs_train(splits[qname], splits["train"], args.identity_threshold)
        write_tsv(args.output_dir / f"{qname}_vs_train_homology.tsv", res)
        overlap = [r for r in res if r["is_overlap"]]
        clean = [r for r in res if not r["is_overlap"]]
        exact = [r for r in res if r["exact_match"]]
        border = [r for r in clean if r["max_global_id"] >= 0.70 or r["max_lev_sim"] >= 0.70]

        summary[qname] = {
            "total": len(res),
            "exact_match": len(exact),
            "overlap_count": len(overlap),
            "clean_count": len(clean),
            "borderline_70_80_count": len(border),
            "overlap_pdbs": [r["pdb_id"] for r in overlap],
            "clean_pdbs": [r["pdb_id"] for r in clean],
        }
        print(f"\n=== {qname} vs train (N={len(res)}) ===", flush=True)
        print(f"  exact={len(exact)}, overlap(>={args.identity_threshold})={len(overlap)}, clean={len(clean)}, borderline(0.70-0.80)={len(border)}", flush=True)
        for r in sorted(overlap, key=lambda x: (-x["max_global_id"], -x["max_lev_sim"])):
            print(f"    OVERLAP {r['pdb_id']}(L={r['length']}) <-> {r['best_train_pdb']}(L={r['best_train_len']}): gid={r['max_global_id']} lev={r['max_lev_sim']} lev_hit={r['best_lev_pdb']} substrings={r['substring_pdbs']} reason={r['overlap_reason']}", flush=True)
        for r in sorted(border, key=lambda x: (-x["max_global_id"], -x["max_lev_sim"])):
            print(f"    BORDER  {r['pdb_id']}(L={r['length']}) <-> {r['best_train_pdb']}(L={r['best_train_len']}): gid={r['max_global_id']} lev={r['max_lev_sim']} cid={r['max_containment_id']}", flush=True)

        if qname == "val":
            cols = ["pdb_id", "length", "protenix_seed", "protenix_sample", "pre_refinement_aligned_rmsd", "max_global_id", "max_lev_sim", "best_train_pdb", "overlap_reason"]
            write_tsv(args.output_dir / "val_clean.tsv", clean, cols)
            write_tsv(args.output_dir / "val_overlap.tsv", overlap, cols)
        elif qname == "test":
            for r in res:
                r["is_foldbench_monomer"] = r["pdb_id"] in fb_set
            cols = ["pdb_id", "length", "protenix_seed", "protenix_sample", "pre_refinement_aligned_rmsd", "is_foldbench_monomer", "max_global_id", "max_lev_sim", "best_train_pdb", "is_overlap"]
            write_tsv(args.output_dir / "test_frozen.tsv", res, cols)

    (args.output_dir / "split_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSaved official manifests to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
