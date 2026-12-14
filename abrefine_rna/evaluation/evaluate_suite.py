#!/usr/bin/env python3
"""Unified one-click evaluation suite for ABRefine-RNA.

Computes for any set of predicted mmCIF structures against native & Protenix rank-1 input:
  - OpenStructure 2.8.0 default lDDT (stereochecks ON)
  - OpenStructure 2.8.0 lDDT_no_stereo (--lddt-no-stereochecks)
  - Stereo penalty (lDDT_no_stereo - lDDT)
  - TM-score (USalign via OST)
  - GDT-TS (oligo_gdtts via OST)
  - C3' RMSD (OST rmsd)
  - All-atom Kabsch RMSD (FP64 SVD on matched heavy atoms)
  - OST stereochemistry violations (clashes, bad_bonds, bad_angles: median & mean)
  - High-quality input protection (<2.0 A C3' RMSD subset ΔRMSD)
  - Length-stratified (<=50, 51-100, 101-200, >200 nt) & input-RMSD-stratified summaries
  - Paired Wilcoxon signed-rank p-value, paired t-test p-value, Bootstrap 95% CI vs input

Supports:
  1. Existing structures directory layout: <structures_root>/<PDB_ID>/{input,native,<model>}.cif
  2. Custom model prediction directory: --pred-dir <dir> (containing <PDB_ID>.cif or <PDB_ID>/<variant>.cif)
     paired with canonical input/native CIFs from --reference-structures-dir or manifest paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

try:
    import gemmi
except ImportError:
    gemmi = None


DEFAULT_OST_BIN = "/storage9920/home/tinghao.xia/miniconda3/envs/foldbench/bin/ost"
OST_BASE_FLAGS = ["--fault-tolerant", "--min-pep-length", "4", "--min-nuc-length", "4"]
SCORE_FLAGS = {
    "standard": ["--lddt", "--rigid-scores", "--tm-score", "--dockq"],
    "lddt": ["--lddt"],
    "tm": ["--tm-score"],
    "rigid": ["--rigid-scores"],
}
FALLBACK_FIELDS = {
    "lddt": ("lddt",),
    "tm": ("tm_score",),
    "rigid": ("oligo_gdtts", "rmsd"),
}

LENGTH_BINS: List[Tuple[str, int, int]] = [
    ("<=50", 0, 50),
    ("51-100", 51, 100),
    ("101-200", 101, 200),
    (">200", 201, 10**9),
]

RMSD_BINS: List[Tuple[str, float, float]] = [
    ("<2A", 0.0, 2.0),
    ("2-5A", 2.0, 5.0),
    ("5-10A", 5.0, 10.0),
    (">=10A", 10.0, 1e9),
]

# Metrics and whether higher is better
METRIC_HIGHER_BETTER: Dict[str, bool] = {
    "lddt": True,
    "lddt_no_stereo": True,
    "tm_score": True,
    "gdt_ts": True,
    "c3_rmsd": False,
    "all_atom_rmsd": False,
}


def finite(val) -> Optional[float]:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def kabsch_rmsd_fp64(p: np.ndarray, q: np.ndarray) -> Optional[float]:
    """Compute optimal rigid-body Kabsch RMSD between [N, 3] point clouds in FP64."""
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3 or len(p) < 3:
        return None
    p64 = np.asarray(p, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    p_c = p64 - p64.mean(axis=0, keepdims=True)
    q_c = q64 - q64.mean(axis=0, keepdims=True)
    cov = p_c.T @ q_c
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    diag = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    rot = vt.T @ diag @ u.T
    aligned = p_c @ rot.T
    diff = aligned - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _parse_cif_line(line: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n and not (line[i] == quote and (i + 1 == n or line[i + 1] in " \t\r\n")):
                i += 1
            tokens.append(line[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and line[i] not in " \t\r\n":
                i += 1
            tokens.append(line[start:i])
    return tokens


def _extract_chain_residues_cif(cif_path: Path, chain_name: Optional[str] = None) -> List[Dict[str, np.ndarray]]:
    """Pure-Python fast mmCIF _atom_site parser returning ordered residues as {atom_name: xyz} dicts (heavy atoms only)."""
    tags: List[str] = []
    in_atom_site = False
    reading_rows = False
    chains_by_label: Dict[str, Dict[Tuple[str, str], Dict[str, np.ndarray]]] = {}
    chains_by_auth: Dict[str, Dict[Tuple[str, str], Dict[str, np.ndarray]]] = {}
    idx_group = idx_atom = idx_el = idx_lchain = idx_achain = idx_lseq = idx_aseq = idx_ins = idx_alt = idx_model = -1
    idx_x = idx_y = idx_z = -1
    first_model: Optional[str] = None

    with cif_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s == "loop_":
                if reading_rows:
                    break
                tags = []
                in_atom_site = False
                continue
            if s.startswith("_atom_site."):
                in_atom_site = True
                tags.append(s.split()[0])
                continue
            if in_atom_site and not reading_rows:
                if s.startswith("_"):
                    in_atom_site = False
                    tags = []
                    continue
                # Transition to data rows
                tag_map = {t: i for i, t in enumerate(tags)}
                idx_group = tag_map.get("_atom_site.group_PDB", -1)
                idx_atom = tag_map.get("_atom_site.label_atom_id", tag_map.get("_atom_site.auth_atom_id", -1))
                idx_el = tag_map.get("_atom_site.type_symbol", -1)
                idx_lchain = tag_map.get("_atom_site.label_asym_id", -1)
                idx_achain = tag_map.get("_atom_site.auth_asym_id", idx_lchain)
                idx_lseq = tag_map.get("_atom_site.label_seq_id", -1)
                idx_aseq = tag_map.get("_atom_site.auth_seq_id", idx_lseq)
                idx_ins = tag_map.get("_atom_site.pdbx_PDB_ins_code", -1)
                idx_alt = tag_map.get("_atom_site.label_alt_id", -1)
                idx_model = tag_map.get("_atom_site.pdbx_PDB_model_num", -1)
                idx_x = tag_map.get("_atom_site.Cartn_x", -1)
                idx_y = tag_map.get("_atom_site.Cartn_y", -1)
                idx_z = tag_map.get("_atom_site.Cartn_z", -1)
                reading_rows = True
            if reading_rows:
                if s.startswith("_") or s.startswith("data_") or s == "loop_":
                    break
                parts = _parse_cif_line(s)
                if len(parts) < len(tags):
                    continue
                if idx_model >= 0:
                    mnum = parts[idx_model]
                    if first_model is None:
                        first_model = mnum
                    elif mnum != first_model:
                        continue
                if idx_group >= 0 and parts[idx_group] not in ("ATOM", "HETATM"):
                    continue
                # Only polymer residues (label_seq_id != '.' and != '?')
                lseq = parts[idx_lseq] if idx_lseq >= 0 else "."
                if lseq in (".", "?"):
                    continue
                if idx_alt >= 0 and parts[idx_alt] not in (".", "?", "A", "1"):
                    continue
                el = parts[idx_el].upper() if idx_el >= 0 else ""
                if el in ("H", "D"):
                    continue
                atom_name = parts[idx_atom]
                if atom_name.startswith("H"):
                    continue
                try:
                    xyz = np.array([float(parts[idx_x]), float(parts[idx_y]), float(parts[idx_z])], dtype=np.float64)
                except ValueError:
                    continue
                ins = parts[idx_ins] if idx_ins >= 0 else "."
                res_key = (lseq, ins)
                lch = parts[idx_lchain] if idx_lchain >= 0 else "A"
                ach = parts[idx_achain] if idx_achain >= 0 else lch
                cdict_l = chains_by_label.setdefault(lch, {})
                rdict_l = cdict_l.setdefault(res_key, {})
                if atom_name not in rdict_l:
                    rdict_l[atom_name] = xyz
                if ach != lch:
                    cdict_a = chains_by_auth.setdefault(ach, {})
                    rdict_a = cdict_a.setdefault(res_key, {})
                    if atom_name not in rdict_a:
                        rdict_a[atom_name] = xyz

    chosen = None
    if chain_name is not None:
        if chain_name in chains_by_label:
            chosen = chains_by_label[chain_name]
        elif chain_name in chains_by_auth:
            chosen = chains_by_auth[chain_name]
    if chosen is None and chains_by_label:
        chosen = max(chains_by_label.values(), key=len)
    if not chosen:
        return []
    return list(chosen.values())


def compute_all_atom_rmsd_from_cifs(
    model_cif: Path,
    native_cif: Path,
    ost_std: Optional[Dict] = None,
) -> Tuple[Optional[float], int]:
    """Compute FP64 all-heavy-atom Kabsch RMSD between model_cif and native_cif.

    Uses OST's chain_mapping and pairwise fasta alignment `aln` when available so
    residue correspondence matches OpenStructure exactly.
    """
    if not model_cif.is_file() or not native_cif.is_file():
        return None, 0
    ref_chain = None
    mdl_chain = None
    aln_ref = None
    aln_mdl = None
    if ost_std and isinstance(ost_std.get("chain_mapping"), dict) and ost_std["chain_mapping"]:
        ref_chain, mdl_chain = next(iter(ost_std["chain_mapping"].items()))
        aln_list = ost_std.get("aln") or []
        if aln_list and isinstance(aln_list[0], str):
            lines = [ln.strip() for ln in aln_list[0].splitlines() if ln.strip()]
            seqs = []
            cur = []
            for ln in lines:
                if ln.startswith(">"):
                    if cur:
                        seqs.append("".join(cur))
                        cur = []
                else:
                    cur.append(ln)
            if cur:
                seqs.append("".join(cur))
            if len(seqs) >= 2:
                aln_ref, aln_mdl = seqs[0], seqs[1]

    ref_res = _extract_chain_residues_cif(native_cif, ref_chain)
    mdl_res = _extract_chain_residues_cif(model_cif, mdl_chain)
    if not ref_res or not mdl_res:
        return None, 0

    pairs: List[Tuple[int, int]] = []
    if aln_ref and aln_mdl and len(aln_ref) == len(aln_mdl):
        ri = 0
        mi = 0
        for cr, cm in zip(aln_ref, aln_mdl):
            has_r = cr != "-"
            has_m = cm != "-"
            if has_r and has_m and ri < len(ref_res) and mi < len(mdl_res):
                pairs.append((ri, mi))
            if has_r:
                ri += 1
            if has_m:
                mi += 1
    else:
        n = min(len(ref_res), len(mdl_res))
        pairs = [(i, i) for i in range(n)]

    p_coords = []
    q_coords = []
    for ri, mi in pairs:
        ra = ref_res[ri]
        ma = mdl_res[mi]
        for atom_name in sorted(ra.keys() & ma.keys()):
            q_coords.append(ra[atom_name])
            p_coords.append(ma[atom_name])
    if len(p_coords) < 3:
        return None, len(p_coords)
    rmsd = kabsch_rmsd_fp64(np.stack(p_coords, axis=0), np.stack(q_coords, axis=0))
    return rmsd, len(p_coords)


def run_ost_command(
    ost_bin: str,
    model_cif: Path,
    native_cif: Path,
    out_json: Path,
    extra_flags: Sequence[str],
    timeout: int = 600,
) -> Optional[Dict]:
    if out_json.is_file():
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            if data.get("status") == "SUCCESS":
                return data
        except Exception:
            pass
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".tmp.json")
    cmd = [
        ost_bin,
        "compare-structures",
        "-m",
        str(model_cif),
        "-r",
        str(native_cif),
        "-o",
        str(tmp_json),
        *OST_BASE_FLAGS,
        *extra_flags,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if res.returncode == 0 and tmp_json.is_file():
        tmp_json.replace(out_json)
        try:
            return json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            return None
    if tmp_json.is_file():
        tmp_json.unlink()
    return None


def score_one_structure(
    ost_bin: str,
    model_cif: Path,
    native_cif: Path,
    cache_dir: Path,
    reuse_std_json: Optional[Path] = None,
    reuse_ns_json: Optional[Path] = None,
) -> Dict:
    std_path = reuse_std_json if (reuse_std_json and reuse_std_json.is_file()) else (cache_dir / "standard.json")
    ns_path = reuse_ns_json if (reuse_ns_json and reuse_ns_json.is_file()) else (cache_dir / "no_stereo.json")

    std = run_ost_command(ost_bin, model_cif, native_cif, std_path, SCORE_FLAGS["standard"]) or {}
    # Fallback runs if any core metric missing
    for mode, fields in FALLBACK_FIELDS.items():
        if any(finite(std.get(f)) is None for f in fields):
            fb = run_ost_command(ost_bin, model_cif, native_cif, cache_dir / f"fallback_{mode}.json", SCORE_FLAGS[mode])
            if fb:
                for f in fields:
                    if finite(std.get(f)) is None and finite(fb.get(f)) is not None:
                        std[f] = fb[f]
                if mode == "lddt":
                    for k in ("model_clashes", "model_bad_bonds", "model_bad_angles"):
                        if k not in std and k in fb:
                            std[k] = fb[k]

    ns = run_ost_command(
        ost_bin, model_cif, native_cif, ns_path, ["--lddt", "--lddt-no-stereochecks"]
    ) or {}

    all_atom_rmsd, matched_atoms = compute_all_atom_rmsd_from_cifs(model_cif, native_cif, std)

    lddt_val = finite(std.get("lddt"))
    lddt_ns_val = finite(ns.get("lddt"))
    return {
        "lddt": lddt_val,
        "lddt_no_stereo": lddt_ns_val,
        "stereo_penalty": (lddt_ns_val - lddt_val) if (lddt_val is not None and lddt_ns_val is not None) else None,
        "tm_score": finite(std.get("tm_score")),
        "gdt_ts": finite(std.get("oligo_gdtts")),
        "c3_rmsd": finite(std.get("rmsd")),
        "all_atom_rmsd": finite(all_atom_rmsd),
        "matched_heavy_atoms": matched_atoms,
        "n_clashes": len(std.get("model_clashes") or []),
        "n_bad_bonds": len(std.get("model_bad_bonds") or []),
        "n_bad_angles": len(std.get("model_bad_angles") or []),
    }


def bootstrap_ci(values: Sequence[float], n_boot: int = 5000, seed: int = 42) -> Tuple[Optional[float], Optional[float]]:
    if len(values) < 2:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_tests(diffs: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """Return (paired_wilcoxon_p, paired_ttest_p) on paired differences (improvement > 0)."""
    if scipy_stats is None or len(diffs) < 2:
        return None, None
    arr = np.asarray(diffs, dtype=np.float64)
    if np.allclose(arr, 0.0):
        return 1.0, 1.0
    try:
        nz = arr[np.abs(arr) > 1e-12]
        w_p = float(scipy_stats.wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
    except Exception:
        w_p = None
    try:
        t_p = float(scipy_stats.ttest_1samp(arr, 0.0).pvalue)
        if not math.isfinite(t_p):
            t_p = None
    except Exception:
        t_p = None
    return w_p, t_p


def summarize_group(
    model_rows: List[Dict],
    input_by_pdb: Dict[str, Dict],
    model_name: str,
    group_label: str,
) -> List[Dict]:
    summary_rows: List[Dict] = []
    clashes_med = statistics.median([r["n_clashes"] for r in model_rows]) if model_rows else None
    bonds_med = statistics.median([r["n_bad_bonds"] for r in model_rows]) if model_rows else None
    angles_med = statistics.median([r["n_bad_angles"] for r in model_rows]) if model_rows else None
    clashes_mean = statistics.mean([r["n_clashes"] for r in model_rows]) if model_rows else None
    bonds_mean = statistics.mean([r["n_bad_bonds"] for r in model_rows]) if model_rows else None
    angles_mean = statistics.mean([r["n_bad_angles"] for r in model_rows]) if model_rows else None

    for metric, higher_better in METRIC_HIGHER_BETTER.items():
        paired_before = []
        paired_after = []
        improvements = []
        for r in model_rows:
            inp = input_by_pdb.get(r["pdb_id"])
            if inp is None:
                continue
            b = r.get(metric) if model_name == "input" else inp.get(metric)
            a = r.get(metric)
            if b is None or a is None:
                continue
            paired_before.append(b)
            paired_after.append(a)
            imp = (a - b) if higher_better else (b - a)
            improvements.append(imp)

        n_paired = len(improvements)
        if n_paired == 0:
            continue
        ci_lo, ci_hi = bootstrap_ci(improvements) if model_name != "input" else (0.0, 0.0)
        w_p, t_p = paired_tests(improvements) if model_name != "input" else (1.0, 1.0)
        improved = sum(1 for x in improvements if x > 1e-9)
        worsened = sum(1 for x in improvements if x < -1e-9)
        tied = n_paired - improved - worsened
        summary_rows.append({
            "model": model_name,
            "group": group_label,
            "metric": metric,
            "n_targets": n_paired,
            "before_mean": round(float(np.mean(paired_before)), 4),
            "after_mean": round(float(np.mean(paired_after)), 4),
            "after_median": round(float(np.median(paired_after)), 4),
            "mean_improvement": round(float(np.mean(improvements)), 4),
            "median_improvement": round(float(np.median(improvements)), 4),
            "ci95_low": round(ci_lo, 4) if ci_lo is not None else "",
            "ci95_high": round(ci_hi, 4) if ci_hi is not None else "",
            "wilcoxon_p": f"{w_p:.3e}" if w_p is not None else "",
            "ttest_p": f"{t_p:.3e}" if t_p is not None else "",
            "improved": improved,
            "tied": tied,
            "worsened": worsened,
            "clashes_med": clashes_med,
            "bonds_med": bonds_med,
            "angles_med": angles_med,
            "clashes_mean": round(clashes_mean, 2) if clashes_mean is not None else "",
            "bonds_mean": round(bonds_mean, 2) if bonds_mean is not None else "",
            "angles_mean": round(angles_mean, 2) if angles_mean is not None else "",
        })
    return summary_rows


def load_manifest_pdbs(manifest_path: Optional[Path]) -> Optional[Dict[str, Dict]]:
    if manifest_path is None:
        return None
    mapping = {}
    with manifest_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pid = row["pdb_id"].upper()
            mapping[pid] = row
    return mapping


def write_tsv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ABRefine-RNA evaluation suite.")
    parser.add_argument("--structures-dir", type=Path, required=True,
                        help="Directory with <PDB_ID>/{input,native,<model>}.cif")
    parser.add_argument("--models", nargs="+", default=["input"],
                        help="Model names to evaluate (always includes 'input' as reference baseline).")
    parser.add_argument("--extra-model-dir", action="append", default=[],
                        help="Optional NAME=PATH pairs where PATH has <PDB_ID>.cif or <PDB_ID>/<NAME>.cif")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional manifest TSV (e.g. val_clean.tsv / test_frozen.tsv) restricting PDBs.")
    parser.add_argument("--reuse-ost-root", type=Path, default=None,
                        help="Optional existing OST standard cache root (<root>/<PDB_ID>/<model>/standard.json).")
    parser.add_argument("--reuse-no-stereo-root", type=Path, default=None,
                        help="Optional existing OST no-stereo cache root (<root>/<PDB_ID>/<model>.json).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ost-bin", type=str, default=DEFAULT_OST_BIN)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest_pdbs(args.manifest)

    extra_dirs: Dict[str, Path] = {}
    for item in args.extra_model_dir:
        name, path_str = item.split("=", 1)
        extra_dirs[name] = Path(path_str)

    models = list(dict.fromkeys(["input", *args.models, *extra_dirs.keys()]))

    # Discover targets
    pdb_dirs = {p.name.upper(): p for p in sorted(args.structures_dir.iterdir()) if p.is_dir()}
    if manifest is not None:
        target_ids = [pid for pid in sorted(manifest.keys()) if pid in pdb_dirs]
        missing = sorted(set(manifest.keys()) - set(target_ids))
        if missing:
            print(f"[WARN] {len(missing)} manifest PDBs not found in {args.structures_dir}: {missing[:10]}", flush=True)
    else:
        target_ids = sorted(pdb_dirs.keys())

    print(f"Evaluating {len(target_ids)} targets x {len(models)} models ({models}) with {args.workers} workers...", flush=True)

    tasks = []
    for pid in target_ids:
        pdir = pdb_dirs[pid]
        native_cif = pdir / "native.cif"
        tmeta_path = pdir / "target.json"
        length = None
        if manifest and pid in manifest and manifest[pid].get("length"):
            length = int(manifest[pid]["length"])
        elif tmeta_path.is_file():
            length = json.loads(tmeta_path.read_text(encoding="utf-8")).get("length")
        for m in models:
            if m in extra_dirs:
                cand1 = extra_dirs[m] / f"{pid}.cif"
                cand2 = extra_dirs[m] / pid / f"{m}.cif"
                cand3 = extra_dirs[m] / f"{pid.lower()}.cif"
                model_cif = cand1 if cand1.is_file() else (cand2 if cand2.is_file() else cand3)
            else:
                model_cif = pdir / f"{m}.cif"
            if not model_cif.is_file():
                print(f"[WARN] Missing CIF for {pid}/{m}: {model_cif}", flush=True)
                continue
            reuse_std = (args.reuse_ost_root / pid / m / "standard.json") if args.reuse_ost_root else None
            reuse_ns = (args.reuse_no_stereo_root / pid / f"{m}.json") if args.reuse_no_stereo_root else None
            cache_dir = args.output_dir / "ost_cache" / pid / m
            tasks.append((pid, length, m, model_cif, native_cif, cache_dir, reuse_std, reuse_ns))

    per_target_rows: List[Dict] = []

    def _run(task):
        pid, length, m, mcif, ncif, cdir, rstd, rns = task
        res = score_one_structure(args.ost_bin, mcif, ncif, cdir, rstd, rns)
        return {"pdb_id": pid, "length": length, "model": m, **res}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run, t) for t in tasks]
        for f in as_completed(futs):
            per_target_rows.append(f.result())

    per_target_rows.sort(key=lambda r: (r["model"], r["pdb_id"]))
    write_tsv(args.output_dir / "per_target.tsv", per_target_rows)

    input_by_pdb = {r["pdb_id"]: r for r in per_target_rows if r["model"] == "input"}

    overall_rows: List[Dict] = []
    stratified_rows: List[Dict] = []
    high_quality_summary: Dict[str, Dict] = {}

    for m in models:
        mrows = [r for r in per_target_rows if r["model"] == m]
        overall_rows.extend(summarize_group(mrows, input_by_pdb, m, "all"))

        # Length-stratified
        for label, lo, hi in LENGTH_BINS:
            sub = [r for r in mrows if r["length"] is not None and lo <= r["length"] <= hi]
            if sub:
                stratified_rows.extend(summarize_group(sub, input_by_pdb, m, f"len:{label}"))

        # Input C3' RMSD stratified
        for label, lo, hi in RMSD_BINS:
            sub = [
                r for r in mrows
                if r["pdb_id"] in input_by_pdb
                and input_by_pdb[r["pdb_id"]]["c3_rmsd"] is not None
                and lo <= input_by_pdb[r["pdb_id"]]["c3_rmsd"] < hi
            ]
            if sub:
                stratified_rows.extend(summarize_group(sub, input_by_pdb, m, f"in_rmsd:{label}"))

        # High-quality input (<2.0 A C3' RMSD) protection summary
        hq = [
            r for r in mrows
            if r["pdb_id"] in input_by_pdb
            and input_by_pdb[r["pdb_id"]]["c3_rmsd"] is not None
            and input_by_pdb[r["pdb_id"]]["c3_rmsd"] < 2.0
            and r["c3_rmsd"] is not None
        ]
        if hq:
            # Delta = after - before (positive means regression/worsening for RMSD)
            deltas_c3 = [r["c3_rmsd"] - input_by_pdb[r["pdb_id"]]["c3_rmsd"] for r in hq]
            deltas_aa = [
                r["all_atom_rmsd"] - input_by_pdb[r["pdb_id"]]["all_atom_rmsd"]
                for r in hq
                if r["all_atom_rmsd"] is not None and input_by_pdb[r["pdb_id"]]["all_atom_rmsd"] is not None
            ]
            high_quality_summary[m] = {
                "n_targets": len(hq),
                "mean_delta_c3_rmsd": round(float(np.mean(deltas_c3)), 4),
                "median_delta_c3_rmsd": round(float(np.median(deltas_c3)), 4),
                "max_regression_c3_rmsd": round(float(np.max(deltas_c3)), 4),
                "mean_delta_all_atom_rmsd": round(float(np.mean(deltas_aa)), 4) if deltas_aa else None,
            }

    write_tsv(args.output_dir / "summary.tsv", overall_rows)
    write_tsv(args.output_dir / "stratified.tsv", stratified_rows)

    compact_json = {
        "n_targets": len(target_ids),
        "models": models,
        "manifest": str(args.manifest) if args.manifest else None,
        "overall": overall_rows,
        "high_quality_lt2A": high_quality_summary,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(compact_json, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    print("\n=== UNIFIED EVALUATION SUMMARY ===", flush=True)
    for m in models:
        m_ov = {r["metric"]: r for r in overall_rows if r["model"] == m}
        hq_info = high_quality_summary.get(m, {})
        print(
            f"  [{m}] "
            f"lDDT={m_ov.get('lddt',{}).get('after_mean')} (no_stereo={m_ov.get('lddt_no_stereo',{}).get('after_mean')}) | "
            f"TM={m_ov.get('tm_score',{}).get('after_mean')} | "
            f"GDT={m_ov.get('gdt_ts',{}).get('after_mean')} | "
            f"C3'RMSD={m_ov.get('c3_rmsd',{}).get('after_mean')} | "
            f"AllAtomRMSD={m_ov.get('all_atom_rmsd',{}).get('after_mean')} | "
            f"Viol(med c/b/a)={m_ov.get('lddt',{}).get('clashes_med')}/{m_ov.get('lddt',{}).get('bonds_med')}/{m_ov.get('lddt',{}).get('angles_med')} | "
            f"<2A dC3={hq_info.get('mean_delta_c3_rmsd')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
