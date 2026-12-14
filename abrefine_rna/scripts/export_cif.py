"""Write refined RNA heavy-atom coordinates back into a template Protenix mmCIF file."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch


def resolve_prediction_cif(
    pt_data: dict,
    data_v2_root: Path = Path.home() / "Data_V2",
    split_hint: Optional[str] = None,
) -> Path:
    recorded = pt_data.get("source_predicted_cif")
    if recorded and Path(recorded).is_file():
        return Path(recorded)
    pdb_id = str(pt_data["native_structure_id"]).lower()
    seed = int(pt_data["protenix_seed"])
    sample = int(pt_data["protenix_sample"])
    splits = [split_hint] if split_hint else ["train", "val", "test", "holdout_foldbench_val_homology"]
    for sp in splits:
        cand = data_v2_root / sp / pdb_id / f"seed_{seed}" / "predictions" / f"{pdb_id}_sample_{sample}.cif"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find source predicted CIF for {pdb_id} seed={seed} sample={sample}")


def resolve_native_cif(
    pt_data: dict,
    native_root: Path = Path.home() / "pdb_data",
) -> Path:
    recorded = pt_data.get("source_native_cif")
    if recorded and Path(recorded).is_file():
        return Path(recorded)
    pdb_id = str(pt_data["native_structure_id"]).lower()
    for name in (f"{pdb_id}.cif", f"{pdb_id.upper()}.cif"):
        cand = native_root / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find native CIF for {pdb_id}")


def write_refined_cif(
    pt_path: Path,
    refined_all_atom_pos: np.ndarray | torch.Tensor,
    out_cif: Path,
    data_v2_root: Path = Path.home() / "Data_V2",
) -> Path:
    """Update `_atom_site.Cartn_{x,y,z}` of template Protenix CIF with refined all-atom coordinates."""
    import gemmi

    pt_data = torch.load(pt_path, map_location="cpu", weights_only=True)
    src_cif = resolve_prediction_cif(pt_data, data_v2_root=data_v2_root)
    rows = pt_data["predicted_atom_site_row"].long().numpy()
    pos = (
        refined_all_atom_pos.detach().cpu().numpy()
        if isinstance(refined_all_atom_pos, torch.Tensor)
        else np.asarray(refined_all_atom_pos, dtype=np.float64)
    )
    if pos.shape != (len(rows), 3) or not np.isfinite(pos).all():
        raise ValueError(f"Invalid refined coordinate shape/values: {pos.shape} vs {len(rows)}")

    doc = gemmi.cif.read_file(str(src_cif))
    table = doc.sole_block().find_mmcif_category("_atom_site.")
    tags = list(table.tags)
    cols = [tags.index(f"_atom_site.Cartn_{ax}") for ax in "xyz"]
    for row_id, xyz in zip(rows, pos, strict=True):
        row = table[int(row_id)]
        for col, val in zip(cols, xyz, strict=True):
            row[col] = f"{float(val):.6f}"

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(out_cif))
    return out_cif
