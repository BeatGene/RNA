"""Prepare the exact PT-supervised atom sets and send archived CIFs via RAM only."""
import sys,json,csv,gzip,base64,hashlib
from pathlib import Path
split=sys.argv[1]
assert split in ('val','test')
root=Path(__file__).resolve().parents[3]
cache=Path('cache/rescore')
old=next((root/'Code_Flow_matching/evaluation').glob('rank1_foldbench_v3e49_abe06_*'))/'structures'/split
manifest=root/'data_manifests'/('val_clean.tsv' if split=='val' else 'test_frozen.tsv')
rows={r['pdb_id']:r for r in csv.DictReader(manifest.open(),delimiter='\t')}
pts={r['pid']:r for r in map(json.loads,(cache/(split+'.pt')).read_text().splitlines())}
assert rows.keys()==pts.keys()
methods=['input']+['ep%02d'%i for i in (2,4,6,8,10)]
if split=='test':
    methods=sorted({r['model'] for r in csv.DictReader((root/'reports/phase5/eval_test_frozen_67/per_target.tsv').open(),delimiter='\t')})
    assert len(methods)==12
    methods.extend(["abrefine_aug_1step","rb08d4_1step"])
if 'input_only' in sys.argv: methods=['input']
if 'legacy' in sys.argv: methods=['v3_epoch49','abrefine_epoch06']
done=set()
log=cache/(split+'.log')
if log.is_file() and 'stereo' not in sys.argv:
    for l in log.open():
        if l.startswith('RESULT '):
            r=json.loads(l[7:])
            if not r.get('error'):done.add((r['pid'],r['method']))
jobs=[]
for pid,r in rows.items():
    z=pts[pid]
    todo=[m for m in methods if (pid,m) not in done]
    if not todo: continue
    inp=old/pid/'input.cif'
    tags={}; atoms=[]
    for line in inp.open():
        if line.startswith('_atom_site.'): tags[line.split()[0][11:]]=len(tags)
        if line.startswith(('ATOM ','HETATM ')):
            a=line.split()
            atoms.append(tuple(a[tags[k]].strip('"') for k in ('label_asym_id','label_seq_id','label_atom_id','type_symbol')))
    keys=[]
    assert len(z["atom_rows"])==len(z["labels"])
    for i,n in zip(z.pop("atom_rows"),z.pop("labels")):
        c,num,name,element=atoms[i]
        assert c==z['pred'] and int(num)==n and element not in ('H','D'),(pid,i,c,num,n)
        keys.append((n,name))
    assert len(set(keys))==len(keys)
    assert len(z['mapping'])==int(r['length']) and all(i==j for i,j in z['mapping'])
    assert abs(float(z['aa'])-float(r['pre_refinement_aligned_rmsd']))<0.001
    z.update(keys=keys,split=split,methods=todo,seed=r['protenix_seed'],sample=r['protenix_sample'],
             archived={},key_sha=hashlib.sha256(json.dumps(keys).encode()).hexdigest())
    for m in set(todo).intersection(('input','v3_epoch49','abrefine_epoch06')):
        z['archived'][m]=base64.b64encode(gzip.compress((old/pid/(m+'.cif')).read_bytes())).decode()
    jobs.append(z)
print('payload='+repr(base64.b64encode(gzip.compress(json.dumps(jobs).encode())).decode()))
