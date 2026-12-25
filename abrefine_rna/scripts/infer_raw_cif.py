#!/usr/bin/env python3
"""Direct raw-mmCIF inference for pure-3D-geometry ABRefine-RNA (zero RNA-FM / zero pLDDT / zero .pt needed).

Reads any single-chain RNA mmCIF directly (e.g., FoldBench Protenix rank-1 predictions), builds
the exact heavy-atom graph (`atomic_numbers`, `atom_name_id`, `residue_type_id`, covalent edges),
runs 1-step or K-step iterative refinement with our locked pure-3D-geometry EquiformerV2 checkpoint,
and writes back a clean mmCIF preserving all original metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gemmi
import numpy as np
import torch

from abrefine_rna.constants import ATOM_NAME_TO_ID
from abrefine_rna.data.dataset import build_dynamic_edges_gpu
from abrefine_rna.scripts.infer_iterative import build_model_from_ckpt

RES_NAME_TO_ID = {
    "A": 0, "ADE": 0, "DA": 0, "RA": 0,
    "C": 1, "CYT": 1, "DC": 1, "RC": 1,
    "G": 2, "GUA": 2, "DG": 2, "RG": 2,
    "U": 3, "URA": 3, "RU": 3, "T": 3, "DT": 3,
}
EL_TO_Z = {"C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "F": 9, "CL": 17, "BR": 35, "I": 53}


def build_covalent_edges(pos: torch.Tensor, res_idx: torch.Tensor, atom_name_id: torch.Tensor) -> torch.Tensor:
    """Fast covalent edge detection via distance <= 1.85 A within same residue or adjacent O3'-P."""
    n = pos.shape[0]
    if n < 2:
        return torch.empty((2, 0), dtype=torch.long)
    dmat = torch.cdist(pos, pos)
    same_res = res_idx.unsqueeze(0) == res_idx.unsqueeze(1)
    adj_res = (res_idx.unsqueeze(0) - res_idx.unsqueeze(1)).abs() == 1
    is_bond = ((dmat > 0.4) & (dmat < 1.85) & (same_res | adj_res))
    src, dst = is_bond.nonzero(as_tuple=True)
    return torch.stack([src, dst], dim=0).long()


@torch.inference_mode()
def refine_cif(
    in_cif: Path,
    out_cif: Path,
    model: torch.nn.Module,
    max_radius: float,
    max_neighbors: int,
    scales: List[float],
    device: torch.device,
) -> Dict:
    st = gemmi.read_structure(str(in_cif))
    model0 = st[0]

    atom_refs = []
    coords, zs, aids, rtypes, ridxs = [], [], [], [], []
    res_counter = 0
    for chain in model0:
        for res in chain:
            rt = RES_NAME_TO_ID.get(res.name.strip().upper(), 4)
            any_heavy = False
            for atom in res:
                el = atom.element.name.strip().upper()
                if el in ("H", "D"):
                    continue
                aname = atom.name.strip().upper()
                aid = ATOM_NAME_TO_ID.get(aname, 28)
                z = EL_TO_Z.get(el, 6)
                atom_refs.append(atom)
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                zs.append(z)
                aids.append(aid)
                rtypes.append(rt)
                ridxs.append(res_counter)
                any_heavy = True
            if any_heavy:
                res_counter += 1

    pos_cpu = torch.tensor(coords, dtype=torch.float32)
    centroid = pos_cpu.mean(dim=0, keepdim=True)
    pos = (pos_cpu - centroid).to(device)
    pos_orig = pos.clone()
    z_t = torch.tensor(zs, dtype=torch.long, device=device)
    aid_t = torch.tensor(aids, dtype=torch.long, device=device)
    rt_t = torch.tensor(rtypes, dtype=torch.long, device=device)
    ri_t = torch.tensor(ridxs, dtype=torch.long)
    b_idx = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
    static_e = build_covalent_edges(pos_cpu, ri_t, torch.tensor(aids, dtype=torch.long)).to(device)
    extra = torch.empty((pos.shape[0], 0), dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for sc in scales:
        ei = build_dynamic_edges_gpu(pos, b_idx, max_radius=max_radius, max_neighbors=max_neighbors, static_edge_index=static_e)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            disp = model(pos, z_t, aid_t, rt_t, ei, b_idx, extra_node_feat=extra)
        pos = pos + float(sc) * disp.float()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    mean_disp = float((pos - pos_orig).norm(dim=-1).mean().item())

    final_xyz = (pos.cpu() + centroid).numpy()
    for atom, xyz in zip(atom_refs, final_xyz):
        atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_cif))
    return {"n_atoms": len(atom_refs), "n_res": res_counter, "elapsed_sec": round(elapsed, 4), "mean_disp_a": round(mean_disp, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct raw mmCIF inference for pure-geometry ABRefine-RNA.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--foldbench-manifest", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step-scales", type=str, default="1.0,0.5")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {})
    model, _ = build_model_from_ckpt(ckpt, extra_dim=0, device=device)
    scales = [float(x) for x in args.step_scales.split(",")]
    max_radius = float(cfg.get("max_radius", 6.0))
    max_neighbors = int(cfg.get("max_neighbors", 24))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mf = args.manifest or args.foldbench_manifest
    recs = []
    if mf is not None:
        rows = list(csv.DictReader(mf.open(encoding="utf-8"), delimiter="\t"))
        id_col = "target_id" if "target_id" in rows[0] else "pdb_id"
        for row in rows:
            pid = row[id_col].upper()
            if args.input_dir is not None:
                in_cif = args.input_dir / f"{pid}.cif"
                if not in_cif.is_file():
                    in_cif = args.input_dir / f"{pid.lower()}.cif"
            else:
                in_cif = Path(row["fb_rank1_cif"])
            t_e2e0 = time.perf_counter()
            res = refine_cif(in_cif, args.output_dir / f"{pid}.cif", model, max_radius, max_neighbors, scales, device)
            res["e2e_sec"] = round(time.perf_counter() - t_e2e0, 4)
            res["pdb_id"] = pid
            recs.append(res)
    elif args.input_dir is not None:
        for in_cif in sorted(args.input_dir.glob("*.cif")):
            pid = in_cif.stem.upper()
            t_e2e0 = time.perf_counter()
            res = refine_cif(in_cif, args.output_dir / f"{pid}.cif", model, max_radius, max_neighbors, scales, device)
            res["e2e_sec"] = round(time.perf_counter() - t_e2e0, 4)
            res["pdb_id"] = pid
            recs.append(res)
    else:
        raise ValueError("Specify --manifest or --input-dir")
    mean_gpu = float(np.mean([r["elapsed_sec"] for r in recs]))
    mean_e2e = float(np.mean([r["e2e_sec"] for r in recs]))
    print(f"RAW CIF INFER DONE ({len(recs)} targets, scales={scales}): mean_gpu={mean_gpu:.4f}s mean_e2e={mean_e2e:.4f}s", flush=True)
    (args.output_dir / "infer_summary.json").write_text(json.dumps({"mean_gpu_sec": mean_gpu, "mean_e2e_sec": mean_e2e, "targets": recs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
