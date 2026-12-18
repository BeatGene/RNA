"""Verify the in-memory OST run against the exact historical CIF and JSON hashes."""
import csv, json, hashlib
from collections import Counter
from pathlib import Path
out=Path(__file__).resolve().parent
snapshot=out/(out/'cache/latest').read_text().strip()
sha=json.loads((snapshot/'evidence.json').read_text())['sha256']
with (out/'foldbench_replay.tsv').open() as f:
    baseline={(r['pdb'],r['model']):r for r in csv.DictReader(f,delimiter='\t')}
with (out.parent/'phase5/eval_foldbench_15/per_target.tsv').open() as f:
    lddt={(r['pdb_id'],r['model']):float(r['lddt']) for r in csv.DictReader(f,delimiter='\t')}
checks=[]
for line in (snapshot/'ost.log').read_text().splitlines():
    if not line.startswith('AUDIT_RESULT '):
        continue
    r=json.loads(line.split(' ',1)[1])
    i,m=r['pdb'],r['model']
    old=baseline[i,m]
    assert not r.get('error'), (i,m,r.get('error'))
    assert r['std_sha']==sha[f'reports/phase5/eval_foldbench_15/ost_cache/{i}/{m}/standard.json']
    for key,name in [('model_sha',m),('native_sha','native')]:
        path=snapshot/'fb'/name/(i+'.cif')
        assert r[key]==hashlib.sha256(path.read_bytes()).hexdigest(), path
    rigid=','.join(k+'>'+v for k,v in sorted(r['rigid'].items()))
    checks.append(dict(pdb=i,model=m,chains=old['chains'],standard_mapping=old['mapping'],
                       rigid_mapping=rigid,rigid_pairs=r['count'],old_c3=old['ost_c3'],
                       replay_c3=r['c3'],match_c3=int(abs(float(old['ost_c3'])-r['c3'])<.000501),
                       old_lddt=lddt[i,m],replay_lddt=r['lddt'],match_lddt=int(abs(lddt[i,m]-r['lddt'])<.000501),
                       scoring_sha=r['scoring_sha']))
assert len(checks)==len(baseline)==120 and {(r['pdb'],r['model']) for r in checks}==baseline.keys()
print(Counter((r['match_c3'],r['match_lddt'],r['standard_mapping']==r['rigid_mapping']) for r in checks))
with (out/'ost_replay.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(checks[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(sorted(checks,key=lambda r:(r['pdb'],r['model'])))
assert all(r["match_c3"] and r["match_lddt"] for r in checks), "Check ost_replay.tsv for differences"
