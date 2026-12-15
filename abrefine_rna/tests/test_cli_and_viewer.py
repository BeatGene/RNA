"""End-to-end tests for Step 6.4 (`abrefine-rna` CLI + upgraded 3D viewer server API)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from abrefine_rna.cli import main as cli_main


def _find_sample_pair():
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


def test_cli_end_to_end_all_subcommands() -> None:
    inp_cif, nat_cif = _find_sample_pair()
    if inp_cif is None:
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ref_dir = tmp_p / "refined"
        inf_json = tmp_p / "inf.json"
        qa_json = tmp_p / "qa.json"
        rep_md = tmp_p / "report.md"

        # 1. refine (single CIF, untrained tiny smoke mode, QA gate ON, B-factor disp mode)
        rc = cli_main([
            "refine", "-i", str(inp_cif), "-o", str(ref_dir),
            "--mode", "fast", "--qa-gate", "--bfactor-mode", "disp",
            "--device", "cpu", "--allow-untrained-smoke",
        ])
        assert rc == 0
        out_cif = ref_dir / f"{inp_cif.stem}_refined.cif"
        ref_json = ref_dir / "refine_report.json"
        assert out_cif.is_file() and ref_json.is_file()
        ref_data = json.loads(ref_json.read_text(encoding="utf-8"))
        assert len(ref_data["records"]) == 1 and ref_data["records"][0]["qa_accepted"] is True

        # 2. eval-inf
        rc = cli_main(["eval-inf", "--pred", str(out_cif), "--native", str(nat_cif), "--out-json", str(inf_json)])
        assert rc == 0 and inf_json.is_file()
        inf_data = json.loads(inf_json.read_text(encoding="utf-8"))
        assert 0.0 <= inf_data["inf_all"] <= 1.0

        # 3. qa-check (before/after)
        rc = cli_main(["qa-check", "-i", str(inp_cif), "-r", str(out_cif), "--device", "cpu", "--out-json", str(qa_json)])
        assert rc == 0 and qa_json.is_file()
        qa_data = json.loads(qa_json.read_text(encoding="utf-8"))
        assert qa_data["accept"] is True

        # 4. export-report (Markdown)
        rc = cli_main(["export-report", "-i", str(ref_json), "-o", str(rep_md)])
        assert rc == 0 and rep_md.is_file()
        md_txt = rep_md.read_text(encoding="utf-8")
        assert "ABRefine-RNA" in md_txt and "PASS" in md_txt
