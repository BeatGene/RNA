"""Single-chain diagnostic for the two original test PTs. Run from the repository root."""
import csv,json,torch,hashlib
import numpy as np

from pathlib import Path
base=Path('reports/h20_audit')
cache=base/'cache'
snapshot=base/(cache/'latest').read_text().strip()
evidence=json.loads((snapshot/'evidence.json').read_text())
old=next(Path('Code_Flow_matching/evaluation').glob('rank1_foldbench_v3e49_abe06*'))/'structures/test'
def rmsd(p,q):
    p=p-p.mean(0)
    q=q-q.mean(0)
    u,d,vt=np.linalg.svd(p.T@q)
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    return np.sqrt(np.mean(((p@u@vt-q)**2).sum(1)))
def parse(path):
    tags={};out=[]
    for l in path.open():
        if l.startswith('_atom_site.'): tags[l.split()[0][11:]]=len(tags)
        if not l.startswith(('ATOM ','HETATM ')): continue
        x=l.split()
        def get(key):return x[tags[key]].strip('"')
        out.append((get('label_asym_id'),get('label_seq_id'),get('auth_seq_id'),get('label_atom_id'),[float(get('Cartn_'+k)) for k in 'xyz']))
    return out
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

replay=cache/'pt_check/replay.log'
remote={}
if replay.is_file():
    for line in replay.read_text().splitlines():
        if line.startswith('PAIRS '):
            info=json.loads(line[6:])
            remote[info['pdb'],info['method']]=info
rows=[]
detail=[]
for file in ['9c6j/seed_307/sample_0.pt','9isv/seed_313/sample_3.pt']:
    f=cache/'pt_check'/file
    z=torch.load(f,map_location='cpu',weights_only=True)
    pid=z['native_structure_id'].upper()
    ids=z['predicted_label_seq_ids']; natives=z['native_label_seq_ids']; seq=z['sequence']
    idx=z['prediction_to_native_residue_index'].tolist()
    assert z['native_sequence_source']=='entity_poly_seq' and z['native_sequence']==seq
    assert idx==list(range(len(seq))) and ids==natives
    assert [int(i) for i in ids]==list(range(1,len(seq)+1))
    rot=z['native_to_prediction_rotation'].double().numpy()
    shift=z['native_to_prediction_translation'].double().numpy()
    x=z['pos_pred'].double().numpy();y=z['pos'].double().numpy()
    mask=z['target_mask'].numpy()
    pred=parse(old/pid/'input.cif');ref=parse(old/pid/'native.cif')
    valid=[];byid={};refs={};auth={}
    for k,(i,j,r) in enumerate(zip(z['predicted_atom_site_row'].tolist(),z['native_atom_site_row'].tolist(),z['residue_index'].tolist())):
        a,b=pred[i],ref[j]
        assert a[1]==ids[r] and a[0]=='A' and np.allclose(x[k],a[-1],atol=.001)
        assert mask[k]==(j>=0)
        if a[3]=="C3'":byid[int(a[1])]=k
        if mask[k]:
            assert b[1]==natives[idx[r]] and b[0]=='A' and a[3]==b[3]
            assert np.allclose(b[-1]@rot+shift,y[k],atol=.001,rtol=0)
            valid.append(k)
            if a[3]=="C3'": refs[int(b[1])]=k;auth[int(b[1])]=b[2]
    chosen=list(refs.values())
    assert abs(rmsd(x[mask],y[mask])-z['pre_refinement_aligned_rmsd'])<1e-5
    r=evidence['cache'][f'test67/{pid}/abrefine_2step']
    a,b=[''.join(s.splitlines()[1:]) for s in r['aln'][0].split('>')[1:]]
    xx=iter(sorted(byid));yy=iter(sorted(refs))
    pairs=[(next(xx) if m!='-' else None,next(yy) if n!='-' else None) for n,m in zip(a,b)]
    pairs=[(i,j) for i,j in pairs if i and j]
    ri=[refs[j] for i,j in pairs]
    mi=[byid[i] for i,j in pairs]
    for method,path in [('input',old/pid/'input.cif'),('abrefine_2step',snapshot/'cif/abrefine_2step'/(pid+'.cif'))]:
        record=remote[pid,method]
        assert record['native']==sha(old/pid/'native.cif') and record['prediction']==sha(path)
        assert record['aln']==[a,b], (pid,method)
        assert [(int(i),int(j)) for i,j in record['pairs']]==pairs
    xr=parse(snapshot/'cif/abrefine_2step'/(pid+'.cif'))
    assert all(xr[i][:2]==pred[i][:2] and xr[i][3]==pred[i][3] for i in z['predicted_atom_site_row'].tolist())
    refined=np.array([xr[i][-1] for i in z['predicted_atom_site_row'].tolist()])
    for method,p in [('input',x),('abrefine_2step',refined)]:
        record=remote[pid,method]
        val=rmsd(p[mi],y[ri])
        assert abs(val-record['rmsd'])<.0005
        rows.append(dict(pdb=pid,method=method,length=len(seq),pt_atoms=len(valid),pt_aa=rmsd(p[mask],y[mask]),
            pt_c3_count=len(chosen),pt_c3=rmsd(p[chosen],y[chosen]),shared_ref_count=len(ri),
            pt_c3_shared=rmsd(p[ri],y[ri]),sequence_c3_shared=val,remote_ost_c3=record['rmsd'],
            shifted=sum(i!=j for i,j in pairs),pt_masked_prediction=sum(int(not mask[k]) for k in mi),
            pt_sha256=sha(f)))
    aligned={j:i for i,j in pairs}
    for j in sorted(refs):
        i=aligned.get(j)
        detail.append(dict(pdb=pid,native_label=j,native_auth=auth[j],native_base=seq[j-1],
                           pt_prediction=j,ost_prediction=i if i else '-',ost_base=seq[i-1] if i else '-',
                           match='same' if i==j else 'shifted' if i else 'excluded'))
for name,table in [('single_chain.tsv',rows),('single_chain_pairs.tsv',detail)]:
    with (base/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(table[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(table)
