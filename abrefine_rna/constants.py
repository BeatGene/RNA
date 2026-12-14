"""Canonical RNA vocabulary, atom groupings, and physical constants for ABRefine-RNA.

Matches Data_PT_V2 schema_version=2 atom_name_id (1..28) and residue_type_id (0..4) exactly.
"""

from __future__ import annotations

from typing import Dict, Tuple

UNKNOWN_ATOM_NAME_ID = 0

RNA_ATOM_NAMES: Tuple[str, ...] = (
    # Phosphate & ribose (ids 1..13)
    "P", "OP1", "OP2", "OP3",
    "O5'", "C5'", "C4'", "O4'",
    "C3'", "O3'", "C2'", "O2'", "C1'",
    # Base rings (ids 14..22)
    "N9", "C8", "N7", "C5", "C6",
    "N1", "C2", "N3", "C4",
    # Exocyclic base atoms (ids 23..28)
    "N6", "O6", "N2", "O2", "N4", "O4",
)

ATOM_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(RNA_ATOM_NAMES, start=1)}
ID_TO_ATOM_NAME: Dict[int, str] = {idx: name for name, idx in ATOM_NAME_TO_ID.items()}
NUM_ATOM_NAME_TYPES = len(RNA_ATOM_NAMES) + 1  # 29 (0 = UNK)

RNA_RESIDUE_TO_ID: Dict[str, int] = {"A": 0, "C": 1, "G": 2, "U": 3}
ID_TO_RNA_RESIDUE: Dict[int, str] = {v: k for k, v in RNA_RESIDUE_TO_ID.items()}
UNKNOWN_RESIDUE_TYPE_ID = 4
NUM_RNA_RESIDUE_TYPES = 5
RNAFM_EMBEDDING_DIM = 640

# Chemical rigid-body groupings for RNA-RB Loss and Paradigm R2
PHOSPHATE_ATOMS: Tuple[str, ...] = ("P", "OP1", "OP2", "O5'", "C5'")
RIBOSE_RING_ATOMS: Tuple[str, ...] = ("C1'", "C2'", "C3'", "C4'", "O4'", "O2'", "O3'")
RIBOSE_CORE_ATOMS: Tuple[str, ...] = ("C1'", "C2'", "C3'", "C4'", "O4'")

# Paradigm R2 (Backbone-Centric): 8 core atoms per nucleotide (node count ~3x smaller than full heavy atoms)
R2_BACKBONE_ATOMS: Tuple[str, ...] = ("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'", "N9", "N1")
# Note: purines (A/G) have N9, pyrimidines (C/U) have N1, so each nucleotide has 8 R2 atoms (7 at 5'-end if P missing)
R2_PURINE_ANCHOR = "N9"
R2_PYRIMIDINE_ANCHOR = "N1"

# Complete rigid base heavy atoms per nucleotide type (ring + exocyclic rigid substituents)
BASE_HEAVY_ATOMS_BY_RES: Dict[int, Tuple[str, ...]] = {
    0: ("N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"),       # A (10 atoms)
    1: ("N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"),                   # C (8 atoms)
    2: ("N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"), # G (11 atoms)
    3: ("N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"),                   # U (8 atoms)
}

# Cross-residue phosphodiester bond & key backbone angles (standard Parkinson / CCD values)
IDEAL_O3P_BOND_A = 1.607
IDEAL_C3_O3_P_ANGLE_DEG = 120.1
IDEAL_O3_P_O5_ANGLE_DEG = 104.0
IDEAL_P_O5_C5_ANGLE_DEG = 120.9
