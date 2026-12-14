#!/usr/bin/env python3
"""Phase 4.2 Data Coverage Expansion: generate physically valid OpenMM-relaxed & perturbed long-chain decoys.

Strictly operates ONLY on PDBs present in `train_pt_index.json` (zero validation/test leakage):
  - Selects long/hard training RNAs (length >= min_length, e.g., >= 100 nt).
  - For each selected PDB, takes its base Protenix decoy(s), exports temporary CIF, applies:
      (D1) OpenMM Amber OL3 short relaxation (`k=50`, 80 L-BFGS steps) -> clean physically valid decoy;
      (D2) Smooth low-frequency spatial perturbation (0.6-1.5 A smooth backbone wave) + OpenMM OL3
           short relaxation (`k=25`, 100 steps) -> realistic diverse long-chain decoy with clean stereochemistry.
  - Re-aligns `pos_pred` back onto `pos` (native) via FP64 Kabsch on `target_mask` so supervision stays exact,
    sets `atom_plddt` neutral (`0.5`) and saves as `.pt` compatible with `prepare_sample_from_pt`.
  - Writes an augmented train index JSON adding the new `.pt` paths strictly to their training PDB entries.

Must be run in `/storage9920/home/tinghao.xia/miniconda3/envs/openmm_rna_ol3/bin/python` (OpenMM + numpy + torch?
Note: if openmm_rna_ol3 lacks torch, we use a two-step CLI or subprocess bridge cleanly).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from abrefine_rna.scripts.export_cif import write_refined_cif


def _parse_cif_heavy_coords(cif_path: Path) -> Dict[tuple, np.ndarray]:
    """Parse mmCIF `_atom_site` heavy-atom coordinates keyed by (res_seq_int, atom_name)."""
    coords: Dict[tuple, np.ndarray] = {}
    cols: List[str] = []
    in_loop = False
    with cif_path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s == "loop_":
                in_loop = True
                cols = []
                continue
            if in_loop and s.startswith("_atom_site."):
                cols.append(s)
                continue
            if in_loop and cols and (s.startswith("ATOM") or s.startswith("HETATM")):
                parts = s.split()
                if len(parts) < len(cols):
                    continue
                row = dict(zip(cols, parts))
                el = row.get("_atom_site.type_symbol", "").upper()
                if el in ("H", "D"):
                    continue
                res_id = int(row.get("_atom_site.label_seq_id", row.get("_atom_site.auth_seq_id", "0")))
                aname = row.get("_atom_site.label_atom_id", row.get("_atom_site.auth_atom_id", "")).strip('"')
                xyz = np.array(
                    [float(row["_atom_site.Cartn_x"]), float(row["_atom_site.Cartn_y"]), float(row["_atom_site.Cartn_z"])],
                    dtype=np.float64,
                )
                coords[(res_id, aname)] = xyz
            elif in_loop and cols and (s == "#" or s.startswith("_")):
                in_loop = False
    return coords


def _kabsch_align_np(mobile: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mobile[mask].astype(np.float64)
    r = ref[mask].astype(np.float64)
    if m.shape[0] < 3:
        return mobile.copy()
    mc = m.mean(axis=0, keepdims=True)
    rc = r.mean(axis=0, keepdims=True)
    H = (m - mc).T @ (r - rc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    aligned = (mobile.astype(np.float64) - mc) @ R.T + rc
    return aligned.astype(np.float32)


def _smooth_long_chain_wave(pos: np.ndarray, res_idx: np.ndarray, amp_a: float, rng: np.random.Generator) -> np.ndarray:
    """Apply smooth low-frequency sinusoidal residue-level perturbation (preserves local covalent geometry)."""
    L = int(res_idx.max()) + 1
    t = np.linspace(0.0, 1.0, L, dtype=np.float64)
    shift_res = np.zeros((L, 3), dtype=np.float64)
    for axis in range(3):
        freq = rng.uniform(0.5, 2.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        shift_res[:, axis] = amp_a * np.sin(2.0 * math.pi * freq * t + phase)
    # Add tiny thermal atom jitter (0.05 A) before OpenMM cleans bonds/angles
    atom_noise = rng.normal(0.0, 0.05, size=pos.shape)
    return (pos.astype(np.float64) + shift_res[res_idx] + atom_noise).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 4 augmented OpenMM-relaxed & long-chain perturbed decoys.")
    parser.add_argument("--train-index", type=Path, default=Path.home() / "data_manifests/train_pt_index.json")
    parser.add_argument("--out-pt-dir", type=Path, default=Path.home() / "Data_PT_V2/train_phase4_aug")
    parser.add_argument("--out-index", type=Path, default=Path.home() / "data_manifests/train_pt_index_phase4_aug.json")
    parser.add_argument("--openmm-python", type=str,
                        default="/storage9920/home/tinghao.xia/miniconda3/envs/openmm_rna_ol3/bin/python")
    parser.add_argument("--relax-script", type=Path,
                        default=Path.home() / "abrefine_rna/scripts/openmm_short_relax.py")
    parser.add_argument("--min-length", type=int, default=100)
    parser.add_argument("--max-pdbs", type=int, default=40)
    parser.add_argument("--variants-per-pdb", type=int, default=3, help="1 relaxed raw + (V-1) perturbed+relaxed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    idx_data = json.loads(args.train_index.read_text(encoding="utf-8"))
    long_pdbs = [rec for rec in idx_data["pdbs"] if int(rec["length"]) >= args.min_length]
    # Sort descending by length and sample evenly to cover both 101-200 nt and >200 nt chains
    long_pdbs.sort(key=lambda r: int(r["length"]), reverse=True)
    selected = long_pdbs[: args.max_pdbs]
    print(f"Selected {len(selected)}/{len(long_pdbs)} long train PDBs (len {selected[-1]['length']}..{selected[0]['length']} nt)", flush=True)

    args.out_pt_dir.mkdir(parents=True, exist_ok=True)
    from abrefine_rna.constants import ATOM_NAME_TO_ID
    ATOM_ID_TO_NAME = {v: k for k, v in ATOM_NAME_TO_ID.items()}

    with tempfile.TemporaryDirectory(prefix="p4_aug_") as tmp:
        tmp_in = Path(tmp) / "in_cifs"
        tmp_out = Path(tmp) / "out_cifs"
        tmp_in.mkdir()
        tmp_out.mkdir()

        job_meta: Dict[str, Dict] = {}
        for rec in selected:
            pid = rec["pdb_id"]
            pts = rec["pts"]
            base_pt = Path(pts[0])
            raw = torch.load(base_pt, map_location="cpu", weights_only=True)
            pos_pred = raw["pos_pred"].float().numpy()
            res_idx = raw["residue_index"].long().numpy()

            for vi in range(args.variants_per_pdb):
                key = f"{pid}_v{vi}"
                if vi == 0:
                    # D1: pure OpenMM relaxation of raw Protenix decoy
                    coords_in = pos_pred.copy()
                else:
                    # D2: smooth low-frequency wave perturbation (0.8-1.6 A) + OpenMM relaxation
                    amp = float(rng.uniform(0.7, 1.5))
                    coords_in = _smooth_long_chain_wave(pos_pred, res_idx, amp_a=amp, rng=rng)
                write_refined_cif(base_pt, torch.from_numpy(coords_in), tmp_in / f"{key}.cif")
                job_meta[key] = {"pdb_id": pid, "base_pt": str(base_pt), "variant": vi}

        print(f"Exported {len(job_meta)} candidate CIFs; launching OpenMM Amber OL3 relaxation...", flush=True)
        cmd = [
            args.openmm_python,
            str(args.relax_script),
            "--input-dir", str(tmp_in),
            "--output-dir", str(tmp_out),
            "--k-restraint", "30.0",
            "--max-iterations", "80",
            "--platform", "CUDA",
        ]
        subprocess.run(cmd, check=True)

        # Convert relaxed CIFs back into Kabsch-aligned Data_PT_V2 .pt files
        added_by_pdb: Dict[str, List[str]] = {}
        ok_count = 0
        for key, meta in job_meta.items():
            out_cif = tmp_out / f"{key}.cif"
            if not out_cif.is_file():
                continue
            cif_map = _parse_cif_heavy_coords(out_cif)
            raw = torch.load(meta["base_pt"], map_location="cpu", weights_only=True)
            pos_pred = raw["pos_pred"].float().numpy().copy()
            pos_gt = raw["pos"].float().numpy()
            tmask = raw["target_mask"].bool().numpy().reshape(-1)
            res_idx = raw["residue_index"].long().numpy()
            aid = raw["atom_name_id"].long().numpy()

            matched = 0
            for i in range(pos_pred.shape[0]):
                aname = ATOM_ID_TO_NAME.get(int(aid[i]), "")
                c = cif_map.get((int(res_idx[i]) + 1, aname))
                if c is not None:
                    pos_pred[i] = c.astype(np.float32)
                    matched += 1
            if matched < int(0.95 * pos_pred.shape[0]):
                continue

            # Re-align relaxed decoy onto native GT via FP64 Kabsch on target_mask
            pos_aligned = _kabsch_align_np(pos_pred, pos_gt, tmask)
            if not np.isfinite(pos_aligned).all():
                continue

            new_raw = dict(raw)
            new_raw["pos_pred"] = torch.from_numpy(pos_aligned)
            # Neutral confidence so confidence-aware or geom-only models both stay clean
            new_raw["atom_plddt"] = torch.full_like(raw["atom_plddt"].float(), 0.5)
            save_path = args.out_pt_dir / f"{key}.pt"
            torch.save(new_raw, save_path)
            added_by_pdb.setdefault(meta["pdb_id"], []).append(str(save_path))
            ok_count += 1

    # Write augmented train index (appending new decoys ONLY to existing train PDBs)
    aug_idx = json.loads(args.train_index.read_text(encoding="utf-8"))
    for rec in aug_idx["pdbs"]:
        extra = added_by_pdb.get(rec["pdb_id"], [])
        if extra:
            # Weight augmented clean decoys prominently inside this long-chain PDB's pool
            rec["pts"] = list(rec["pts"]) + extra * 3
            rec["num_decoys"] = len(rec["pts"])
            rec["phase4_aug_count"] = len(extra)
    args.out_index.write_text(json.dumps(aug_idx, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"PHASE 4 AUG DONE: {ok_count}/{len(job_meta)} clean long-chain decoys across {len(added_by_pdb)} PDBs in {elapsed:.1f}s -> {args.out_index}", flush=True)


if __name__ == "__main__":
    main()
