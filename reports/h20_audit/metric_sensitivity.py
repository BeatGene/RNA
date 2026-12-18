"""CPU-only OST replay on two test examples with verified label numbering."""
from pathlib import Path
from ost import io
from ost.mol.alg.scoring import Scorer

root = Path('/storage9920/home/tinghao.xia')


def load(path):
    return io.LoadMMCIF(str(path), fault_tolerant=True)


def counts(mapping, expected):
    aln = mapping.alns[('A', 'A')]
    pairs = [(int(str(col.GetResidue(1).GetNumber())),
              int(str(col.GetResidue(0).GetNumber())))
             for col in aln if col[0] != '-' and col[1] != '-']
    if expected:
        assert pairs == [(i, i) for i in expected]
    return len(pairs), sum(i != j for i, j in pairs)


print('pdb', 'method', 'alignment', 'pairs', 'shifted', 'rigid_pairs',
      'rigid_shifted', 'lddt', 'tm_score', 'gdt_ts', 'c3_rmsd', sep='\t', flush=True)
for pid, seed, sample, spans in [
    ('9c6j', 307, 0, [(1, 311), (396, 471)]),
    ('9isv', 313, 3, [(6, 208), (333, 356), (424, 474), (505, 577)]),
]:
    native = root / 'pdb_data' / (pid + '.cif')
    model = root / 'abrefine_rna_runs/phase5_test_frozen/abrefine_2step' / (pid.upper() + '.cif')
    rel = f'test/{pid}/seed_{seed}/predictions/{pid}_sample_{sample}.cif'
    initial = next(root / d / rel for d in ('Data_V1', 'Data_V2') if (root / d / rel).is_file())
    labels = [i for a, b in spans for i in range(a, b + 1)]
    for method, path in [('input', initial), ('abrefine_2step', model)]:
        for fixed in (False, True):
            s = Scorer(load(path), load(native), min_pep_length=4, min_nuc_length=4,
                       resnum_alignments=fixed)
            expected = labels if fixed else None
            print(pid.upper(), method, 'label' if fixed else 'default',
                  *counts(s.mapping, expected), *counts(s.rigid_mapping, expected),
                  s.lddt, s.tm_score, s.gdtts, s.rmsd, sep='\t', flush=True)
