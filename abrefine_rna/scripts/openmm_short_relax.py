#!/usr/bin/env python3
"""GPU-accelerated OpenMM Amber RNA.OL3 strongly-restrained short relaxation (Paradigm R3).

Applies 50-100 steps of L-BFGS local energy minimization under strong harmonic heavy-atom
position restraints (default k = 50 kcal/(mol*A^2)) so coordinate drift stays < 0.05 A
while eliminating any residual steric clash or minor bond/angle strain.

Must be run in `/storage9920/home/tinghao.xia/miniconda3/envs/openmm_rna_ol3/bin/python`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit


def _clean_5prime_terminal_phosphate(topology: app.Topology, positions) -> Tuple[app.Topology, list]:
    """Remove 5'-terminal P/OP1/OP2/OP3 atoms if Amber OL3 5'-residue template lacks 5'-phosphate."""
    modeller = app.Modeller(topology, positions)
    to_delete = []
    for chain in modeller.topology.chains():
        residues = list(chain.residues())
        if not residues:
            continue
        first_res = residues[0]
        for atom in first_res.atoms():
            if atom.name in ("P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"):
                to_delete.append(atom)
    if to_delete:
        modeller.delete(to_delete)
    return modeller.topology, modeller.positions


def relax_single_cif(
    in_cif: Path,
    out_cif: Path,
    forcefield: app.ForceField,
    k_restraint_kcal: float = 50.0,
    max_iterations: int = 80,
    platform_name: str = "CUDA",
) -> Dict:
    t0 = time.perf_counter()
    pdbx = app.PDBxFile(str(in_cif))
    # Preserve original heavy-atom map (chain, res_idx, atom_name) -> xyz for exact write-back
    orig_pos_nm = pdbx.getPositions(asNumpy=True).value_in_unit(unit.nanometer)

    # Strip existing hydrogens & 5'-terminal phosphate (if needed for OL3 5' template), then add hydrogens
    mod = app.Modeller(pdbx.topology, pdbx.positions)
    h_atoms = [a for a in mod.topology.atoms() if a.element is not None and a.element.symbol in ("H", "D")]
    if h_atoms:
        mod.delete(h_atoms)

    # Remove non-standard residues/ions/waters so forcefield always succeeds on pure RNA chain
    std_rna = {"A", "C", "G", "U", "RA", "RC", "RG", "RU", "RA5", "RC5", "RG5", "RU5", "RA3", "RC3", "RG3", "RU3"}
    non_rna = [r for r in mod.topology.residues() if r.name.strip().upper() not in std_rna]
    if non_rna:
        mod.delete(non_rna)

    # Try adding hydrogens; if 5'-phosphate causes template mismatch, strip 5'-phosphate first
    try:
        mod.addHydrogens(forcefield)
        system = forcefield.createSystem(mod.topology, nonbondedMethod=app.NoCutoff)
    except Exception:
        top2, pos2 = _clean_5prime_terminal_phosphate(mod.topology, mod.positions)
        mod = app.Modeller(top2, pos2)
        mod.addHydrogens(forcefield)
        system = forcefield.createSystem(mod.topology, nonbondedMethod=app.NoCutoff)

    # Strong harmonic position restraint on all heavy atoms: k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)
    k_kj = k_restraint_kcal * 4.184 * 100.0  # kcal/(mol*A^2) -> kJ/(mol*nm^2)
    restraint = mm.CustomExternalForce("0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
    restraint.addGlobalParameter("k", k_kj)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")

    init_mod_nm = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    heavy_indices = []
    for idx, atom in enumerate(mod.topology.atoms()):
        if atom.element is not None and atom.element.symbol not in ("H", "D"):
            x0, y0, z0 = float(init_mod_nm[idx, 0]), float(init_mod_nm[idx, 1]), float(init_mod_nm[idx, 2])
            restraint.addParticle(idx, [x0, y0, z0])
            heavy_indices.append(idx)
    system.addForce(restraint)

    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    try:
        platform = mm.Platform.getPlatformByName(platform_name)
    except Exception:
        platform = mm.Platform.getPlatformByName("CPU")

    sim = app.Simulation(mod.topology, system, integrator, platform)
    sim.context.setPositions(mod.positions)
    e_before = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    sim.minimizeEnergy(maxIterations=max_iterations)
    state = sim.context.getState(getPositions=True, getEnergy=True)
    e_after = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    final_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)

    # Measure heavy-atom coordinate drift in Angstroms
    diff_a = (final_nm[heavy_indices] - init_mod_nm[heavy_indices]) * 10.0
    drift_rmsd_a = float(np.sqrt(np.mean(np.sum(diff_a * diff_a, axis=1))))

    # Map relaxed heavy-atom coordinates back into original PDBx topology (preserves 5'-P if stripped)
    relaxed_map: Dict[Tuple[str, str, str], np.ndarray] = {}
    for idx, atom in enumerate(mod.topology.atoms()):
        if atom.element is not None and atom.element.symbol not in ("H", "D"):
            key = (atom.residue.chain.id, str(atom.residue.id), atom.name)
            relaxed_map[key] = final_nm[idx]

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
        "status": "ok",
        "matched_atoms": matched,
        "drift_rmsd_a": round(drift_rmsd_a, 4),
        "energy_before_kcal": round(float(e_before), 2),
        "energy_after_kcal": round(float(e_after), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory with <PDB_ID>.cif OR <PDB_ID>/<variant>.cif")
    parser.add_argument("--variant", type=str, default=None,
                        help="If set, read <input_dir>/<PDB_ID>/<variant>.cif")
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

    print(f"Relaxing {len(jobs)} structures (k={args.k_restraint} kcal/mol/A^2, max_iter={args.max_iterations})...", flush=True)
    results = []
    for pid, in_cif in jobs:
        out_cif = args.output_dir / f"{pid}.cif"
        try:
            rec = relax_single_cif(in_cif, out_cif, ff, args.k_restraint, args.max_iterations, args.platform)
            rec["pdb_id"] = pid
        except Exception as exc:
            # Copy original CIF as fallback on failure so downstream scoring stays paired
            out_cif.write_text(in_cif.read_text(encoding="utf-8"), encoding="utf-8")
            rec = {"pdb_id": pid, "status": f"fallback:{type(exc).__name__}:{exc}", "drift_rmsd_a": 0.0, "elapsed_sec": 0.0}
        results.append(rec)
        print(f"  {pid}: {rec['status']} drift={rec.get('drift_rmsd_a')}A ({rec.get('elapsed_sec')}s)", flush=True)

    (args.output_dir / "relax_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    ok = [r for r in results if r["status"] == "ok"]
    mean_drift = float(np.mean([r["drift_rmsd_a"] for r in ok])) if ok else 0.0
    mean_sec = float(np.mean([r["elapsed_sec"] for r in ok])) if ok else 0.0
    print(f"DONE: {len(ok)}/{len(results)} relaxed cleanly | mean_drift={mean_drift:.4f} A | mean_time={mean_sec:.2f} s/RNA", flush=True)


if __name__ == "__main__":
    main()
