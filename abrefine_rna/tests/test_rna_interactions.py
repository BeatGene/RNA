"""Unit tests for Step 6.3 (N2) self-contained RNA INF & backbone conformation evaluator."""

from __future__ import annotations

import math
from pathlib import Path
import torch

from abrefine_rna.evaluation.rna_interactions import (
    compute_inf,
    evaluate_pair_cif,
    extract_rna_annotations,
)
from abrefine_rna.data.cif_loader import _extract_rna_residues


def test_compute_inf_exact() -> None:
    ref = {(0, 10), (1, 9), (2, 8), (3, 7)}
    assert abs(compute_inf(ref, ref) - 1.0) < 1e-9
    assert compute_inf(set(), ref) == 0.0
    assert math.isnan(compute_inf({(0, 1)}, set()))
    # 2 TP out of 4 pred and 4 ref -> PPV=0.5, STY=0.5 -> INF=0.5
    pred = {(0, 10), (1, 9), (4, 6), (5, 7)}
    assert abs(compute_inf(pred, ref) - 0.5) < 1e-9


def _find_sample_cif_pair():
    for root in (
        Path("/remote-home/tinghaoxia/True_XiaTinghao/work/local_cifs/val"),
        Path("Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/val"),
    ):
        if root.is_dir():
            for d in sorted(root.iterdir()):
                inp = d / "input.cif"
                nat = d / "native.cif"
                if inp.is_file() and nat.is_file():
                    return inp, nat
    return None, None


def test_inf_evaluator_self_identity_and_pred_vs_native() -> None:
    inp_cif, nat_cif = _find_sample_cif_pair()
    if inp_cif is None:
        return

    # Native vs Native must yield INF = 1.0, pucker_acc = 1.0, MCQ = 0.0 deg, RMSD = 0.0 A
    self_res = evaluate_pair_cif(nat_cif, nat_cif)
    assert self_res["n_aligned_res"] >= 10
    assert abs(self_res["inf_all"] - 1.0) < 1e-6
    assert abs(self_res["pucker_acc"] - 1.0) < 1e-6
    assert self_res["mcq_deg"] < 1e-3
    assert self_res["c3_rmsd_a"] < 1e-4
    assert self_res["aa_rmsd_a"] < 1e-4

    # Input vs Native yields bounded valid metrics in [0, 1] and positive RMSD
    pred_res = evaluate_pair_cif(inp_cif, nat_cif)
    assert 0.0 <= pred_res["inf_all"] <= 1.0
    assert 0.0 <= pred_res["pucker_acc"] <= 1.0
    assert 0.0 <= pred_res["mcq_deg"] <= 180.0
    assert pred_res["c3_rmsd_a"] >= 0.0
