# ABRefine-RNA CLI Toolkit (`abrefine-rna`)

SE(3)-Equivariant All-Atom RNA 3D Structure Refinement, Ground-Truth-Free QA Gating, and Interaction Network Fidelity (INF) Toolkit.

---

## 1. Installation

Install in editable mode inside any Python ≥ 3.9 environment with PyTorch, `e3nn`, `gemmi`, and `biopython`:

```bash
pip install --no-build-isolation --no-deps -e .
```

Or run directly without installing via:

```bash
PYTHONPATH=. python -m abrefine_rna.cli --help
```

---

## 2. Subcommands & Quick Examples

### 2.1 Refine RNA mmCIF(s) (`abrefine-rna refine`)

Zero-preprocessing direct mmCIF refinement (no RNA-FM / pLDDT / `.pt` files required), with automatic N1 ground-truth-free **Accept-or-Keep QA Gating** and residue-level **B-factor coloring** (displacement in Å or 0–100 QA score):

```bash
abrefine-rna refine -i input.cif -o ./refined_out -c best_ost.pt --mode accurate --qa-gate --bfactor-mode disp
```

- `--mode fast`: 1-step refinement (`scales = [1.0]`, ~0.04 s/RNA on H20 / ~0.12 s/RNA on RTX 3090)
- `--mode accurate`: 2-step damped iterative refinement (`scales = [1.0, 0.5]`, Phase 4 champion)
- `--qa-gate / --no-qa-gate`: automatically rejects stereochemical degradation and safely restores input coordinates
- `--bfactor-mode disp|qa`: writes residue mean displacement (Å) or 0–100 QA score into the output mmCIF B-factor column for direct PyMOL / Mol* / NGL visualization
- Supports passing either a single `.cif` file or a directory of `.cif` files; outputs `refine_report.json`.

### 2.2 Evaluate RNA Interaction Network Fidelity (`abrefine-rna eval-inf`)

Self-contained nucleic-acid geometric evaluator (zero external binary dependencies) reporting `INF_WC`, `INF_NWC`, `INF_STACK`, `INF_all`, sugar pucker accuracy (`C3'-endo` / `C2'-endo`), backbone torsion MCQ MAE (`alpha..zeta + chi`), `C3'` / all-atom RMSD, and covalent bond/angle/clash rates:

```bash
abrefine-rna eval-inf --pred refined.cif --native native.cif --out-json inf_metrics.json
```

### 2.3 Ground-Truth-Free Stereochemical QA Check (`abrefine-rna qa-check`)

Audit a single RNA mmCIF or perform before-vs-after **Accept-or-Keep** gating against international-standard wwPDB CCD / Clowney–Gelbin–Parkinson (1996) rigid-body templates:

```bash
abrefine-rna qa-check -i input.cif -r refined.cif --template-source ccd --out-json qa_decision.json
```

### 2.4 Export Markdown Structural Health Report (`abrefine-rna export-report`)

Convert any `refine_report.json`, `inf_metrics.json`, or `qa_decision.json` into a clean Markdown report:

```bash
abrefine-rna export-report -i ./refined_out/refine_report.json -o ./refined_out/report.md
```

---

## 3. 3D Interactive Viewer Integration

Launch the upgraded local NGL.js 3D viewer (`Code_Flow_matching/viewer/server.py`) to inspect before/after superpositions, B-factor displacement/violation highlights, and Phase 6 Prep QA/INF reports:

```bash
python Code_Flow_matching/viewer/server.py --root Code_Flow_matching/evaluation --reports-dir reports/phase6_prep --port 8765
```
