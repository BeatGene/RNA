#!/usr/bin/env python3
"""Build a fast cached JSON index of ~/Data_PT_V2/train (758 PDBs / ~151k decoys) in ~5 seconds."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import torch

from abrefine_rna.data.dataset import ID_N1, ID_N9, R2_COMMON_IDS


def index_one_pdb(pdb_dir: Path) -> Optional[Dict]:
    pts: List[str] = []
    for sd in sorted(os.scandir(pdb_dir), key=lambda e: e.name):
        if not sd.is_dir():
            continue
        for fe in sorted(os.scandir(sd.path), key=lambda e: e.name):
            if fe.name.endswith(".pt"):
                pts.append(fe.path)
    if not pts:
        return None
    d = torch.load(pts[0], map_location="cpu", weights_only=True)
    length = len(str(d["sequence"]))
    n_r1 = int(d["pos_pred"].shape[0])
    aid = d["atom_name_id"].long()
    rtype = d["residue_type_id"].long()[d["residue_index"].long()]
    is_common = torch.isin(aid, torch.tensor(R2_COMMON_IDS, dtype=torch.long))
    is_purine = (rtype == 0) | (rtype == 2)
    is_anchor = (is_purine & (aid == ID_N9)) | ((~is_purine) & (aid == ID_N1))
    n_r2 = int((is_common | is_anchor).sum().item())
    return {
        "pdb_id": str(d.get("native_structure_id", pdb_dir.name)).upper(),
        "length": length,
        "n_atoms_r1": n_r1,
        "n_atoms_r2": n_r2,
        "num_decoys": len(pts),
        "pts": pts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-pt-train", type=Path, default=Path.home() / "Data_PT_V2/train")
    parser.add_argument("--output", type=Path, default=Path.home() / "data_manifests/train_pt_index.json")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()

    pdb_dirs = sorted([p for p in args.data_pt_train.iterdir() if p.is_dir()])
    records: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(index_one_pdb, pdb_dirs):
            if rec is not None:
                records.append(rec)

    total_pts = sum(r["num_decoys"] for r in records)
    by_len = {
        "<=50": sum(1 for r in records if r["length"] <= 50),
        "51-100": sum(1 for r in records if 51 <= r["length"] <= 100),
        "101-200": sum(1 for r in records if 101 <= r["length"] <= 200),
        ">200": sum(1 for r in records if r["length"] > 200),
    }
    payload = {
        "num_pdbs": len(records),
        "total_decoys": total_pts,
        "length_distribution": by_len,
        "pdbs": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"Indexed {len(records)} train PDBs ({total_pts} total decoys), len_dist={by_len} -> {args.output}")


if __name__ == "__main__":
    main()
