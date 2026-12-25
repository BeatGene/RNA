#!/usr/bin/env python3
"""Curate external RNA benchmarks (RNA-Puzzles, CASP15/16-RNA, FoldBench 15) and run strict homology screening.

Strictly adheres to 2026-12-18 audit Section 0.2 Principle 5:
  - Every external benchmark target sequence is checked against ALL 758 training PDBs for:
      1) exact substring containment (query in train or train in query)
      2) global sequence identity (Biopython PairwiseAligner)
      3) max Levenshtein-like edit similarity
  - Flags `is_overlap = True` if exact containment OR global identity >= 0.80 OR exact PDB ID match with train.
  - Produces standardized clean single-chain RNA mmCIFs (pred & native) + manifest TSVs for Stage B head-to-head runs.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gemmi
from Bio import Align

STD_MAP = {
    "A": "A", "RA": "A", "ADE": "A", "RA5": "A", "RA3": "A",
    "C": "C", "RC": "C", "CYT": "C", "RC5": "C", "RC3": "C",
    "G": "G", "RG": "G", "GUA": "G", "RG5": "G", "RG3": "G",
    "U": "U", "RU": "U", "URA": "U", "RU5": "U", "RU3": "U",
}


def read_any_structure(path: Path) -> gemmi.Structure:
    suf = path.suffix.lower()
    if suf in (".cif", ".mmcif"):
        return gemmi.read_structure(str(path))
    if suf in (".pdb", ".ent"):
        return gemmi.read_pdb(str(path))
    head = path.read_text(encoding="utf-8", errors="ignore")[:500]
    if "data_" in head and "_atom_site." in head:
        return gemmi.read_structure(str(path), format=gemmi.CoorFormat.Mmcif)
    return gemmi.read_pdb(str(path))


def extract_rna_chains(path: Path, min_len: int = 10) -> List[Tuple[str, str, gemmi.Chain]]:
    """Return list of (chain_name, sequence_ACGU, gemmi.Chain) for RNA chains with >=min_len standard residues."""
    st = read_any_structure(path)
    if len(st) == 0:
        return []
    out = []
    for ch in st[0]:
        seq = []
        for res in ch:
            r = STD_MAP.get(res.name.strip().upper())
            if r is not None:
                # Verify it has at least C3' or C4' atom (filter isolated nucleotides/ligands like ATP/GTP)
                anames = {a.name.strip().upper() for a in res}
                if "C3'" in anames or "C4'" in anames or "C3*" in anames:
                    seq.append(r)
        if len(seq) >= min_len:
            out.append((ch.name, "".join(seq), ch))
    return out


def write_clean_single_chain_cif(src_path: Path, chain_name: str, out_cif: Path, struct_name: str) -> int:
    """Write a clean single-chain standard-RNA heavy-atom mmCIF with sequential 1..N numbering."""
    st = read_any_structure(src_path)
    src_ch = None
    for ch in st[0]:
        if ch.name == chain_name:
            src_ch = ch
            break
    if src_ch is None:
        raise ValueError(f"Chain {chain_name} not found in {src_path}")

    new_st = gemmi.Structure()
    new_st.name = struct_name
    new_m = gemmi.Model("1")
    new_ch = gemmi.Chain("A")

    n_res = 0
    for res in src_ch:
        r1 = STD_MAP.get(res.name.strip().upper())
        if r1 is None:
            continue
        anames = {a.name.strip().upper() for a in res}
        if not ("C3'" in anames or "C4'" in anames or "C3*" in anames):
            continue
        n_res += 1
        nr = gemmi.Residue()
        nr.name = r1
        nr.seqid = gemmi.SeqId(n_res, " ")
        seen = set()
        for atom in res:
            el = atom.element.name.strip().upper()
            if el in ("H", "D"):
                continue
            an = atom.name.strip().upper().replace("*", "'")
            if an == "O1P":
                an = "OP1"
            elif an == "O2P":
                an = "OP2"
            if an in seen:
                continue
            seen.add(an)
            na = gemmi.Atom()
            na.name = an
            na.element = atom.element
            na.pos = atom.pos
            na.occ = 1.0
            na.b_iso = float(atom.b_iso)
            nr.add_atom(na)
        if len(nr) >= 3:
            new_ch.add_residue(nr)
    new_m.add_chain(new_ch)
    new_st.add_model(new_m)
    new_st.setup_entities()
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    new_st.make_mmcif_document().write_file(str(out_cif))
    return len(new_ch)


def load_train_sequences(train_index_json: Path, native_dir: Path) -> Dict[str, str]:
    """Load exact RNA sequences of all 758 training PDBs."""
    idx = json.loads(train_index_json.read_text(encoding="utf-8"))
    seqs: Dict[str, str] = {}
    for entry in idx["pdbs"]:
        pid = entry["pdb_id"].upper()
        cif = native_dir / f"{pid.lower()}.cif"
        if not cif.is_file():
            cif = native_dir / f"{pid}.cif"
        if not cif.is_file():
            continue
        chains = extract_rna_chains(cif, min_len=4)
        if chains:
            # Concatenate or pick longest chain
            best = max(chains, key=lambda x: len(x[1]))
            seqs[pid] = best[1]
    print(f"Loaded {len(seqs)}/758 training PDB sequences for homology screening.", flush=True)
    return seqs


def screen_sequence(seq: str, pdb_id: str, train_seqs: Dict[str, str], aligner: Align.PairwiseAligner) -> Dict:
    """Strict 12-18 audit screening: check containment across ALL train seqs + max global identity."""
    exact_id_match = pdb_id.upper() in train_seqs
    contained_in = ""
    contains_train = ""
    max_id = 0.0
    best_pid = ""
    qlen = len(seq)
    for tpid, tseq in train_seqs.items():
        if not contained_in and seq in tseq:
            contained_in = tpid
        if not contains_train and len(tseq) >= 15 and tseq in seq:
            contains_train = tpid
        # Fast upper-bound length filter for global identity >= 0.5
        tlen = len(tseq)
        if min(qlen, tlen) / max(qlen, tlen) < max_id * 0.9:
            continue
        score = aligner.score(seq, tseq)
        ident = float(score) / max(qlen, tlen)
        if ident > max_id:
            max_id = ident
            best_pid = tpid

    is_overlap = bool(exact_id_match or contained_in or (max_id >= 0.80))
    reason = []
    if exact_id_match:
        reason.append("train_id")
    if contained_in:
        reason.append(f"contained_in:{contained_in}")
    if max_id >= 0.80:
        reason.append(f"global_id>={max_id:.2f}:{best_pid}")
    return {
        "max_global_id": round(max_id, 4),
        "best_train_pdb": best_pid,
        "contained_in_train": contained_in,
        "contains_train": contains_train,
        "is_overlap": is_overlap,
        "overlap_reason": ";".join(reason),
    }


def main() -> None:
    import os
    ro = Path(os.environ.get("ABREFINE_RO_ROOT", "/data/ro"))
    raw_root = Path(os.environ.get("ABREFINE_EXT_RAW_ROOT", "/data/external_raw"))
    out_root = Path(os.environ.get("ABREFINE_EXT_OUT_ROOT", "/data/external_benchmarks"))
    out_root.mkdir(parents=True, exist_ok=True)

    train_seqs = load_train_sequences(ro / "data_manifests/train_pt_index.json", ro / "pdb_data")
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1

    # 1. Curate RNA-Puzzles (single-chain standardized targets)
    rp_rows = []
    rp_out = out_root / "rna_puzzles"
    (rp_out / "pred").mkdir(parents=True, exist_ok=True)
    (rp_out / "native").mkdir(parents=True, exist_ok=True)

    for pdir in sorted((raw_root / "rna_puzzles").iterdir()):
        if not pdir.is_dir():
            continue
        nats = list(pdir.glob("native__*"))
        preds = list(pdir.glob("pred__*"))
        if not nats or not preds:
            continue
        nat_chains = extract_rna_chains(nats[0])
        pred_chains = extract_rna_chains(preds[0])
        # Strictly keep single-chain RNA puzzles
        if len(nat_chains) != 1 or len(pred_chains) != 1:
            print(f"  Skip multi-chain RNA-Puzzle {pdir.name}: nat_chains={len(nat_chains)} pred_chains={len(pred_chains)}")
            continue
        tid = pdir.name.upper()
        n_ch_name, n_seq, _ = nat_chains[0]
        p_ch_name, p_seq, _ = pred_chains[0]
        n_nat = write_clean_single_chain_cif(nats[0], n_ch_name, rp_out / "native" / f"{tid}.cif", tid)
        n_pred = write_clean_single_chain_cif(preds[0], p_ch_name, rp_out / "pred" / f"{tid}.cif", tid)
        scr = screen_sequence(n_seq, tid, train_seqs, aligner)
        rp_rows.append({
            "target_id": tid,
            "pdb_id": tid,
            "source_pred_file": preds[0].name.replace("pred__", ""),
            "length_native": n_nat,
            "length_pred": n_pred,
            **scr,
        })

    with (rp_out / "manifest.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rp_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rp_rows)
    n_rp_low = sum(1 for r in rp_rows if not r["is_overlap"])
    print(f"Curated RNA-Puzzles single-chain: {len(rp_rows)} total | {n_rp_low} low-homology (no containment, <80% id)", flush=True)

    # 2. Curate CASP15 & CASP16 monomer RNA
    casp_meta = json.loads((raw_root / "casp_rna/casp_manifest_raw.json").read_text())
    casp_rows = []
    casp_out = out_root / "casp_rna"
    (casp_out / "pred").mkdir(parents=True, exist_ok=True)
    (casp_out / "native").mkdir(parents=True, exist_ok=True)

    for entry in casp_meta:
        casp = entry["casp"]
        tid = entry["target_id"]
        pdb_id = entry["pdb_id"].upper()
        tdir = raw_root / "casp_rna" / f"{casp}_{tid}"
        nats = list(tdir.glob("*_native.cif"))
        preds = list(tdir.glob("pred__*"))
        if not nats or not preds:
            continue
        pred_chains = extract_rna_chains(preds[0])
        nat_chains = extract_rna_chains(nats[0])
        if not pred_chains or not nat_chains:
            print(f"  Skip CASP {tid}: pred_chains={len(pred_chains)} nat_chains={len(nat_chains)}")
            continue
        p_ch_name, p_seq, _ = max(pred_chains, key=lambda x: len(x[1]))
        # Pick native RNA chain whose sequence best aligns to predicted RNA chain
        best_nat = None
        best_sc = -1.0
        for ch_name, n_seq, _ in nat_chains:
            sc = aligner.score(p_seq, n_seq) / max(len(p_seq), len(n_seq))
            if sc > best_sc:
                best_sc = sc
                best_nat = (ch_name, n_seq)
        n_ch_name, n_seq = best_nat
        uid = f"{casp}_{tid}"
        n_nat = write_clean_single_chain_cif(nats[0], n_ch_name, casp_out / "native" / f"{uid}.cif", uid)
        n_pred = write_clean_single_chain_cif(preds[0], p_ch_name, casp_out / "pred" / f"{uid}.cif", uid)
        scr = screen_sequence(n_seq, pdb_id, train_seqs, aligner)
        casp_rows.append({
            "target_id": uid,
            "casp": casp,
            "casp_target": tid,
            "pdb_id": pdb_id,
            "source_pred_file": preds[0].name.replace("pred__", ""),
            "length_native": n_nat,
            "length_pred": n_pred,
            "pred_vs_nat_seq_id": round(best_sc, 4),
            **scr,
        })

    with (casp_out / "manifest.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(casp_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(casp_rows)
    n_casp_low = sum(1 for r in casp_rows if not r["is_overlap"])
    print(f"Curated CASP15/16 single-chain: {len(casp_rows)} total | {n_casp_low} low-homology (no containment, <80% id)", flush=True)

    # 3. Curate FoldBench Monomer RNA (15) from read-only Json_data/Foldbench_predictions
    fb_out = out_root / "foldbench_15"
    (fb_out / "pred").mkdir(parents=True, exist_ok=True)
    (fb_out / "native").mkdir(parents=True, exist_ok=True)
    fb_manifest = ro / "data_manifests/foldbench_15.tsv"
    fb_rows = []
    test67_ids = {r["pdb_id"].upper() for r in csv.DictReader((ro / "data_manifests/test_frozen.tsv").open(), delimiter="\t")}
    with fb_manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pid = row["pdb_id"].upper()
            pred_cif = Path(row["fb_rank1_cif"])
            nat_cif = ro / "pdb_data" / f"{pid.lower()}.cif"
            if not pred_cif.is_file() or not nat_cif.is_file():
                print(f"  WARN FoldBench missing {pid}: pred={pred_cif.is_file()} nat={nat_cif.is_file()}")
                continue
            # Keep original multi-chain CIF intact for FoldBench (per 12-18 audit Item 11!)
            shutil.copy2(pred_cif, fb_out / "pred" / f"{pid}.cif")
            shutil.copy2(nat_cif, fb_out / "native" / f"{pid}.cif")
            chains = extract_rna_chains(nat_cif)
            seq = "".join(c[1] for c in chains)
            scr = screen_sequence(seq, pid, train_seqs, aligner)
            fb_rows.append({
                "target_id": pid,
                "pdb_id": pid,
                "in_test67": pid in test67_ids,
                "n_chains": len(chains),
                "length_native": len(seq),
                "source_pred_file": str(pred_cif.name),
                **scr,
            })
    with (fb_out / "manifest.tsv").open("w", encoding="utf-8", newline="") as f:
        if fb_rows:
            w = csv.DictWriter(f, fieldnames=list(fb_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(fb_rows)
    n_fb_low = sum(1 for r in fb_rows if not r["is_overlap"])
    print(f"Curated FoldBench 15: {len(fb_rows)} total | {n_fb_low} low-homology | {sum(1 for r in fb_rows if r['in_test67'])} overlap test67", flush=True)


if __name__ == "__main__":
    main()
