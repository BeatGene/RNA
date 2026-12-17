"""Frozen first-chain calculation from 0c73738, for replay only."""
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np
from abrefine_rna.evaluation.evaluate_suite import _extract_chain_residues_cif, kabsch_rmsd_fp64

def compute_all_atom_rmsd_from_cifs(
    model_cif: Path,
    native_cif: Path,
    ost_std: Optional[Dict] = None,
) -> Tuple[Optional[float], int]:
    """Compute FP64 all-heavy-atom Kabsch RMSD between model_cif and native_cif.

    Uses OST's chain_mapping and pairwise fasta alignment `aln` when available for the first chain only.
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
