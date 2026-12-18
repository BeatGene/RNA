"""Check V2 training manifest and the internal consistency of five CPU-loaded PTs."""
import csv
import hashlib
import io
from pathlib import Path
import tarfile

import torch

base = Path(__file__).resolve().parent
manifest, = (base.parents[1] / "Code/pipeline_reports/DATA_PT_GENERATION/V2").glob(
    "PT_V2_AUDIT_20260929T134728Z/combined_pt_log/manifest.tsv")
first = {}
incomplete = set()
n = missing = 0
with manifest.open() as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        if row["split"] != "train":
            continue
        n += 1
        first.setdefault(row["pdb_id"], row)
        if int(row["observed_atom_count"]) < int(row["atom_count"]):
            missing += 1
            incomplete.add(row["pdb_id"])
assert (n, len(first), missing, len(incomplete)) == (151220, 758, 128420, 644)
assert not {"9C6J", "9ISV"}.intersection(first)
chosen = sorted(first, key=lambda pid: float(first[pid]["observed_atom_fraction"]))[:4] + ["4DS6"]

print("pdb", "seed", "sample", "length", "missing_residues", "valid_atoms", "atoms", "pt_sha256", sep="\t")
with tarfile.open(base / "cache/pt_check/train5.tar.gz") as archive:
    for pid in chosen:
        row = first[pid]
        path = row["output"].split("/train/")[1]
        raw = archive.extractfile(path).read()
        z = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        assert z["native_structure_id"].upper() == pid
        assert z["native_sequence_source"] == "entity_poly_seq"
        assert z["sequence"] == z["native_sequence"]
        length = len(z["sequence"])
        assert z["prediction_to_native_residue_index"].tolist() == list(range(length))
        assert z["predicted_label_seq_ids"] == z["native_label_seq_ids"]
        mask = z["target_mask"]
        assert torch.equal(mask, z["native_atom_site_row"] >= 0)
        assert int(mask.sum()) == int(row["observed_atom_count"])
        assert mask.numel() == int(row["atom_count"])
        assert torch.equal(z["pos"][~mask], z["pos_pred"][~mask])
        observed = torch.zeros(length, dtype=torch.bool)
        observed[z["residue_index"][mask].long()] = True
        assert torch.equal(observed, z["observed_residue_mask"])
        print(pid, row["seed"], row["sample"], length, int((~observed).sum()),
              int(mask.sum()), mask.numel(), hashlib.sha256(raw).hexdigest(), sep="\t")
