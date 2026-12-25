#!/usr/bin/env python3
"""OpenMM Amber RNA.OL3 short relaxation v2 (fixes modified-residue chain breaks & GPU NaN).

Root causes diagnosed in 2026-12-18 audit:
  1. Template mismatch on chains containing internal modified residues (e.g. AP7, CBV in 9BCI/9BLM/9G4R):
     Deleting a modified residue with `Modeller.delete(non_rna)` breaks the backbone O3'-P bond without
     splitting the chain, leaving upstream/downstream residues with invalid external bond counts for
     Amber RNA.OL3 templates. Fix: rebuild topology splitting each chain into contiguous standard RNA
     segments (each as its own OpenMM Chain), capping each segment's 5'-end (strip 5'-phosphate if
     needed for RA5/RC5/RG5/RU5) and 3'-end cleanly, while leaving modified residues untouched in output.
  2. Single-precision CUDA L-BFGS NaN on severe local steric overlaps (e.g. 9KGG/9EWW/9G7C):
     Use CUDA Precision='mixed' first; if non-finite energy/coordinates or OpenMMException occurs,
     attempt CUDA Precision='double', then CPU double fallback. Every outcome and TRUE wall-clock time
     (never 0.0 s on failure) is transparently recorded.

Must be run via `/usr/local/bin/openmm-python` (OpenMM 8.4.0 + Amber14 RNA.OL3.xml).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

STD_RNA_MAP = {
    "A": "A", "RA": "A", "RA5": "A", "RA3": "A", "ADE": "A",
    "C": "C", "RC": "C", "RC5": "C", "RC3": "C", "CYT": "C",
    "G": "G", "RG": "G", "RG5": "G", "RG3": "G", "GUA": "G",
    "U": "U", "RU": "U", "RU5": "U", "RU3": "U", "URA": "U",
}
FIVE_PRIME_PHOS_ATOMS = {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"}


def _build_split_standard_rna_topology(
    orig_top: app.Topology,
    orig_pos_nm: np.ndarray,
    strip_segment_5prime_phosphate: bool = False,
) -> Tuple[app.Topology, list, Dict[int, Tuple[str, str, str]], Dict[str, int]]:
    """Extract contiguous standard-RNA segments as separate chains (no dangling bonds).

    Also filters out hydrogen atoms and any non-standard residues cleanly.
    Returns:
      new_top, new_pos (Quantity nm), new_atom_idx -> (orig_chain_id, orig_res_id, atom_name), stats
    """
    # Map original atom index -> position
    orig_idx_map = {a: i for i, a in enumerate(orig_top.atoms())}

    new_top = app.Topology()
    new_pos_list: List[np.ndarray] = []
    idx_to_orig_key: Dict[int, Tuple[str, str, str]] = {}

    n_std_res = 0
    n_mod_skipped = 0
    n_segments = 0

    for orig_chain in orig_top.chains():
        # Split residues into contiguous runs of standard RNA residues
        # Also split if consecutive residues are physically disconnected (> 3.0 A O3'-P gap)
        segments: List[List[app.Residue]] = []
        current: List[app.Residue] = []
        for res in orig_chain.residues():
            rname = res.name.strip().upper()
            if rname not in STD_RNA_MAP:
                n_mod_skipped += 1
                if current:
                    segments.append(current)
                    current = []
                continue
            # Check backbone continuity with previous residue in current segment
            if current:
                prev_res = current[-1]
                prev_o3 = next((a for a in prev_res.atoms() if a.name == "O3'"), None)
                curr_p = next((a for a in res.atoms() if a.name == "P"), None)
                if prev_o3 is None or curr_p is None:
                    segments.append(current)
                    current = []
                else:
                    d_nm = float(np.linalg.norm(orig_pos_nm[orig_idx_map[prev_o3]] - orig_pos_nm[orig_idx_map[curr_p]]))
                    if d_nm > 0.35:  # > 3.5 A chain break
                        segments.append(current)
                        current = []
            current.append(res)
            n_std_res += 1
        if current:
            segments.append(current)

        # Build clean OpenMM chains for each segment of length >= 2 (single isolated residue also supported)
        for seg in segments:
            if not seg:
                continue
            n_segments += 1
            new_chain = new_top.addChain(f"{orig_chain.id}_{n_segments}")
            orig_atom_to_new: Dict[app.Atom, app.Atom] = {}
            new_residues: List[app.Residue] = []

            for r_i, orig_res in enumerate(seg):
                canon_name = STD_RNA_MAP[orig_res.name.strip().upper()]
                new_res = new_top.addResidue(canon_name, new_chain, id=str(orig_res.id))
                new_residues.append(new_res)
                is_first = (r_i == 0)
                for atom in orig_res.atoms():
                    if atom.element is not None and atom.element.symbol in ("H", "D"):
                        continue
                    if is_first and strip_segment_5prime_phosphate and atom.name in FIVE_PRIME_PHOS_ATOMS:
                        continue
                    # Skip OXT or unusual terminal atoms not in Amber RNA.OL3
                    new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                    orig_atom_to_new[atom] = new_atom
                    new_idx = len(new_pos_list)
                    new_pos_list.append(orig_pos_nm[orig_idx_map[atom]])
                    idx_to_orig_key[new_idx] = (orig_chain.id, str(orig_res.id), atom.name)

            # Copy original bonds ONLY between atoms kept inside this segment
            seg_atom_set = set(orig_atom_to_new.keys())
            existing_bonds = set()
            for a1, a2 in orig_top.bonds():
                if a1 in seg_atom_set and a2 in seg_atom_set:
                    na1, na2 = orig_atom_to_new[a1], orig_atom_to_new[a2]
                    if na1.index > na2.index:
                        na1, na2 = na2, na1
                    if (na1.index, na2.index) not in existing_bonds:
                        new_top.addBond(na1, na2)
                        existing_bonds.add((na1.index, na2.index))

            # Ensure consecutive residues in the segment have O3'-P phosphodiester bond
            for r_i in range(len(new_residues) - 1):
                o3 = next((a for a in new_residues[r_i].atoms() if a.name == "O3'"), None)
                p = next((a for a in new_residues[r_i + 1].atoms() if a.name == "P"), None)
                if o3 is not None and p is not None:
                    pair = (min(o3.index, p.index), max(o3.index, p.index))
                    if pair not in existing_bonds:
                        new_top.addBond(o3, p)
                        existing_bonds.add(pair)

    new_top.createStandardBonds()
    pos_arr = np.asarray(new_pos_list, dtype=np.float64)
    pos_qty = [mm.Vec3(float(x), float(y), float(z)) for x, y, z in pos_arr] * unit.nanometer
    stats = {
        "n_std_res": n_std_res,
        "n_mod_skipped": n_mod_skipped,
        "n_segments": n_segments,
    }
    return new_top, pos_qty, idx_to_orig_key, stats


def _minimize_with_platform(
    topology: app.Topology,
    positions,
    system: mm.System,
    max_iterations: int,
    platform_name: str,
    precision: Optional[str] = None,
) -> Tuple[np.ndarray, float, float]:
    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    platform = mm.Platform.getPlatformByName(platform_name)
    props = {}
    if platform_name == "CUDA" and precision:
        props["Precision"] = precision
    sim = app.Simulation(topology, system, integrator, platform, props) if props else app.Simulation(topology, system, integrator, platform)
    sim.context.setPositions(positions)
    e_before = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
    if not math.isfinite(e_before):
        raise ValueError(f"Non-finite initial energy on {platform_name}({precision}): {e_before}")
    sim.minimizeEnergy(maxIterations=max_iterations)
    state = sim.context.getState(getPositions=True, getEnergy=True)
    e_after = float(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
    final_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    if not math.isfinite(e_after) or not np.isfinite(final_nm).all():
        raise ValueError(f"Non-finite minimized state on {platform_name}({precision}): E={e_after}")
    return final_nm, e_before, e_after


def relax_single_cif_v2(
    in_cif: Path,
    out_cif: Path,
    forcefield: app.ForceField,
    k_restraint_kcal: float = 50.0,
    max_iterations: int = 80,
    platform_name: str = "CUDA",
) -> Dict:
    t0 = time.perf_counter()
    pdbx = app.PDBxFile(str(in_cif))
    orig_pos_nm = np.asarray(pdbx.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)

    # Try keeping 5'-phosphates first; if OL3 template requires 5'-terminal without phosphate, strip segment 5'-P
    mod = None
    idx_to_orig_key = None
    split_stats = {}
    system = None
    last_exc = None
    for strip_5p in (False, True):
        try:
            top_s, pos_s, key_map, st = _build_split_standard_rna_topology(
                pdbx.topology, orig_pos_nm, strip_segment_5prime_phosphate=strip_5p
            )
            mod_try = app.Modeller(top_s, pos_s)
            mod_try.addHydrogens(forcefield)
            sys_try = forcefield.createSystem(mod_try.topology, nonbondedMethod=app.NoCutoff)
            mod, idx_to_orig_key, split_stats, system = mod_try, key_map, st, sys_try
            split_stats["stripped_5p_phosphate"] = strip_5p
            break
        except Exception as exc:
            last_exc = exc
            continue

    if mod is None or system is None:
        raise RuntimeError(f"ForceField template creation failed after chain-split: {last_exc}")

    # Build strong harmonic heavy-atom position restraints
    k_kj = k_restraint_kcal * 4.184 * 100.0
    restraint = mm.CustomExternalForce("0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
    restraint.addGlobalParameter("k", k_kj)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")

    init_mod_nm = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    heavy_indices = []
    # Map modeller heavy atom -> original key by matching (chain_idx, res_id, atom_name)
    mod_heavy_key: Dict[int, Tuple[str, str, str]] = {}
    # Note: addHydrogens appends hydrogens; heavy atoms keep their chain/res/name!
    seg_chain_to_orig: Dict[str, str] = {}
    for _, (oc, _, _) in idx_to_orig_key.items():
        pass
    # Build lookup from (new_chain_id, res_id, atom_name) -> (orig_chain_id, orig_res_id, atom_name)
    # Since new_chain_id = f"{orig_chain.id}_{n_segments}", orig_chain_id is new_chain_id.rsplit("_", 1)[0]
    for idx, atom in enumerate(mod.topology.atoms()):
        if atom.element is not None and atom.element.symbol not in ("H", "D"):
            x0, y0, z0 = float(init_mod_nm[idx, 0]), float(init_mod_nm[idx, 1]), float(init_mod_nm[idx, 2])
            restraint.addParticle(idx, [x0, y0, z0])
            heavy_indices.append(idx)
            orig_cid = atom.residue.chain.id.rsplit("_", 1)[0]
            mod_heavy_key[idx] = (orig_cid, str(atom.residue.id), atom.name)
    system.addForce(restraint)

    # Attempt minimization with progressive precision safety ladder
    attempts = []
    if platform_name == "CUDA":
        attempts = [("CUDA", "mixed", "ok_cuda_mixed"), ("CUDA", "double", "ok_cuda_double"), ("CPU", None, "ok_cpu_fallback")]
    else:
        attempts = [(platform_name, None, f"ok_{platform_name.lower()}")]

    final_nm = None
    e_before = float("nan")
    e_after = float("nan")
    used_status = ""
    attempt_errors: List[str] = []

    for plat, prec, status_tag in attempts:
        try:
            final_nm, e_before, e_after = _minimize_with_platform(
                mod.topology, mod.positions, system, max_iterations, plat, prec
            )
            used_status = status_tag
            break
        except Exception as exc:
            attempt_errors.append(f"{plat}({prec}):{type(exc).__name__}:{exc}")

    if final_nm is None:
        raise RuntimeError("All minimization platforms failed: " + " | ".join(attempt_errors))

    diff_a = (final_nm[heavy_indices] - init_mod_nm[heavy_indices]) * 10.0
    drift_rmsd_a = float(np.sqrt(np.mean(np.sum(diff_a * diff_a, axis=1))))

    relaxed_map: Dict[Tuple[str, str, str], np.ndarray] = {}
    for idx in heavy_indices:
        relaxed_map[mod_heavy_key[idx]] = final_nm[idx]

    updated_nm = orig_pos_nm.copy()
    matched = 0
    for idx, atom in enumerate(pdbx.topology.atoms()):
        key = (atom.residue.chain.id, str(atom.residue.id), atom.name)
        if key in relaxed_map:
            updated_nm[idx] = relaxed_map[key]
            matched += 1

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    with out_cif.open("w", encoding="utf-8") as f:
        app.PDBxFile.writeFile(pdbx.topology, updated_nm * unit.nanometer, f, keepIds=True)

    return {
        "in_cif": str(in_cif),
        "out_cif": str(out_cif),
        "status": used_status,
        "attempt_errors": attempt_errors,
        "matched_atoms": matched,
        "n_std_res": split_stats.get("n_std_res", 0),
        "n_mod_skipped": split_stats.get("n_mod_skipped", 0),
        "n_segments": split_stats.get("n_segments", 0),
        "stripped_5p_phosphate": split_stats.get("stripped_5p_phosphate", False),
        "drift_rmsd_a": round(drift_rmsd_a, 4),
        "energy_before_kcal": round(e_before, 2),
        "energy_after_kcal": round(e_after, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k-restraint", type=float, default=50.0)
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--platform", type=str, default="CUDA")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ff = app.ForceField("amber14/RNA.OL3.xml")

    target_ids: Optional[List[str]] = None
    if args.manifest is not None:
        with args.manifest.open(encoding="utf-8") as f:
            target_ids = [row["pdb_id"].upper() for row in csv.DictReader(f, delimiter="\t")]

    jobs: List[Tuple[str, Path]] = []
    if args.variant:
        for pdir in sorted(args.input_dir.iterdir()):
            if not pdir.is_dir():
                continue
            pid = pdir.name.upper()
            if target_ids is not None and pid not in target_ids:
                continue
            cif = pdir / f"{args.variant}.cif"
            if cif.is_file():
                jobs.append((pid, cif))
    else:
        for cif in sorted(args.input_dir.glob("*.cif")):
            pid = cif.stem.upper()
            if target_ids is not None and pid not in target_ids:
                continue
            jobs.append((pid, cif))

    print(f"[OpenMM v2] Relaxing {len(jobs)} structures (k={args.k_restraint}, max_iter={args.max_iterations}, plat={args.platform})...", flush=True)
    results = []
    for pid, in_cif in jobs:
        out_cif = args.output_dir / f"{pid}.cif"
        t_start = time.perf_counter()
        try:
            rec = relax_single_cif_v2(in_cif, out_cif, ff, args.k_restraint, args.max_iterations, args.platform)
            rec["pdb_id"] = pid
        except Exception as exc:
            elapsed = round(time.perf_counter() - t_start, 4)
            out_cif.write_text(in_cif.read_text(encoding="utf-8"), encoding="utf-8")
            rec = {
                "pdb_id": pid,
                "in_cif": str(in_cif),
                "out_cif": str(out_cif),
                "status": f"fallback:{type(exc).__name__}:{exc}",
                "drift_rmsd_a": 0.0,
                "elapsed_sec": elapsed,
                "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
            }
        results.append(rec)
        print(
            f"  {pid}: {rec['status']} seg={rec.get('n_segments','-')} mod_skip={rec.get('n_mod_skipped','-')} "
            f"drift={rec.get('drift_rmsd_a')}A ({rec.get('elapsed_sec')}s)",
            flush=True,
        )

    (args.output_dir / "relax_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    ok = [r for r in results if str(r["status"]).startswith("ok")]
    mean_drift = float(np.mean([r["drift_rmsd_a"] for r in ok])) if ok else 0.0
    mean_sec_ok = float(np.mean([r["elapsed_sec"] for r in ok])) if ok else 0.0
    mean_sec_all = float(np.mean([r["elapsed_sec"] for r in results])) if results else 0.0
    print(
        f"DONE [v2]: {len(ok)}/{len(results)} relaxed cleanly | mean_drift={mean_drift:.4f} A | "
        f"mean_time_ok={mean_sec_ok:.3f}s | mean_time_all={mean_sec_all:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
