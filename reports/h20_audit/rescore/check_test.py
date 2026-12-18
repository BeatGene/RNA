"""Cross-check regenerated test results against independent and historical controls."""
from tabulate import out, root, read

old=read(root/'reports/phase5/eval_test_frozen_67/per_target.tsv')
new=read(out/'test_scores.tsv')
scores={(r['pid'],r['method']):r for r in new}
assert len(new)==len(scores)==67*14 and len(old)==67*12
assert all((r['pdb_id'],r['model']) in scores for r in old)
tm=[(r['pdb_id'],r['model']) for r in old
    if abs(float(r['tm_score'])-float(scores[r['pdb_id'],r['model']]['tm_score']))>0.0005001]
print('TM discrepancies vs historical precision:',len(tm),tm[:10])
for r in read(out.parent/'metric_sensitivity.tsv'):
    if r['alignment']!='label':continue
    s=scores[r['pdb'],r['method']]
    for key in ['lddt','gdt_ts','tm_score','c3_rmsd']:
        assert abs(float(r[key])-float(s[key]))<1e-5,(r['pdb'],r['method'],key)
mismatches=[]
for r in read(out.parent/'fixed.tsv'):
    s=scores[r['pdb'],r['model']]
    if abs(float(s['all_atom_rmsd'])-float(r['fixed_aa']))>0.001:
        mismatches.append((r['pdb'],r['model'],s['matched_heavy_atoms'],r['common_atoms']))
print('vs independent CIF intersection AA:',len(mismatches),mismatches[:12])
for r in read(out.parent/'openmm_status.tsv'):
    if r['split']!='test67' or r['status']=='ok':continue
    m=r['model']
    src='input' if m=='raw_openmm' else m[:-7]
    a,b=[scores[r['pdb'],k] for k in (m,src)]
    assert all(a[k]==b[k] for k in ['lddt','tm_score','gdt_ts','c3_rmsd','all_atom_rmsd']),(m,r['pdb'])
print('Fallback scores verified against pre-relaxation structures.')
