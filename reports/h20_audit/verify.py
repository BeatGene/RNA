"""Offline Phase 5 audit. Reads a local snapshot, no network or model deserialization."""
import csv, hashlib, json, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'local_audit'))
from provenance import atoms, rmsd, OLD, read, R, PURE, HYBRID, OM, boot, pvalue
folder=out/(out/'cache/latest').read_text().strip()
data=json.loads((folder/'evidence.json').read_text())
sys.path.insert(0,str(R.parent))
from abrefine_rna.evaluation.evaluate_suite import compute_all_atom_rmsd_from_cifs as joint_rmsd
from legacy_rmsd import compute_all_atom_rmsd_from_cifs
from compare_c3_mapping import leading_gtp,measure,backbone_ids

def ost_pairs(record, x, y, skip_first):
    s1,s2=record['aln'][0].split('>')[1:]
    ref,mdl=[''.join(s.splitlines()[1:]) for s in [s1,s2]]
    assert len(ref)==len(mdl)
    ys=sorted({int(i) for i,n in y})[int(skip_first):]
    xs=sorted({int(i) for i,n in x})[int(skip_first):]
    if len(ys)!=len(ref.replace('-','')) or len(xs)!=len(mdl.replace('-','')):
        return []
    itx,ity=iter(xs),iter(ys)
    pairs=[]
    x_valid,y_valid=set(backbone_ids(x)),set(backbone_ids(y))
    for a,b in zip(ref,mdl):
        ri=next(ity) if a!='-' else None
        mi=next(itx) if b!='-' else None
        if ri in y_valid and mi in x_valid:
            pairs.append((mi,ri))
    return pairs

models=['input',OM,'abrefine_1step',PURE,HYBRID]
def save(name,rows):
    with (out/name).open('w',newline='') as handle:
        w=csv.DictWriter(handle,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

for name in ('eval_test_frozen_67','eval_foldbench_15','eval_test_frozen_clean65'):
    relative='reports/phase5/'+name+'/per_target.tsv'
    assert data['sha256'][relative]==sha(R.parent/relative),relative
print('Snapshot',folder.name,'3 tables identical','unreadable files',len(data['errors']))
print('checkpoint SHA256',data['sha256'].get('abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/best_ost.pt'))
metrics={'lddt':'lddt','lddt_no_stereo':'lddt_ns','c3_rmsd':'rmsd','gdt_ts':'oligo_gdtts','tm_score':'tm_score',
         'n_clashes':'model_clashes','n_bad_bonds':'model_bad_bonds','n_bad_angles':'model_bad_angles'}
cachechecks=[]; logs=[]; stats=[]; fixed=[]; align=[]; replay=[]
for split,sub,rep in [('test67','phase5_test_frozen','eval_test_frozen_67'),('fb15','phase5_foldbench_15','eval_foldbench_15')]:
    table=defaultdict(dict)
    for r in read(R/'phase5'/rep/'per_target.tsv'):
        i,m=r['pdb_id'],r['model']
        table[i][m]=r
        j=data['cache']['/'.join((split,i,m))]
        missing=[k for k,v in metrics.items() if j.get(v) is None]
        mismatch=[k for k,v in metrics.items() if k not in missing and float(j[v])!=float(r[k])]
        cachechecks.append(dict(split=split,pdb=i,model=m,standard=j.get('standard_status',''),ns=j.get('no_stereo_status',''),
                                missing=','.join(missing),mismatch=','.join(mismatch)))
    checks=[r for r in cachechecks if r['split']==split]
    print(split,'cache',len(checks),Counter((r['standard'],r['ns'],r['missing'],r['mismatch']) for r in checks))
    ok={}
    for path,records in sorted(data['logs'].items()):
        name,m,f=path.split('/')
        if name!=sub:continue
        if f=='infer_summary.json':
            if m in models: print(split,m,'time',records.get('mean_gpu_sec_per_rna',records.get('mean_sec')))
            continue
        ok[m]=set()
        for rec in records:
            pid=rec['pdb_id'].upper()
            status=rec['status']
            if status=='ok':ok[m].add(pid)
            logs.append(dict(split=split,model=m,pdb=pid,status=status.replace('\n',' '),elapsed=rec['elapsed_sec'],drift=rec.get('drift_rmsd_a','')))
        assert set(table)=={r['pdb_id'].upper() for r in records} and len(table)==len(records)
        print(split,m,len(ok[m]),sorted(set(table)-ok[m]),'mean time ok',round(np.mean([r['elapsed_sec'] for r in records if r['status']=='ok']),4))
    if split=='test67':
        view={r['pdb_id']:r for r in json.loads((OLD/'viewer_manifest.json').read_text())['targets']}
        for pid,g in table.items():
            t=view[pid]
            assert all(r['predicted_label_seq_id']==r['native_label_seq_id'] for r in t['residue_mapping'])
            base=OLD/'structures/test'/pid
            y=atoms(base/'native.cif',t['native_label_chain_id'])
            files={m:(base/'input.cif' if m=='input' else folder/'cif'/m/(pid+'.cif')) for m in models}
            xyz={m:atoms(path,t['predicted_chain_id']) for m,path in files.items()}
            keys=set(y).intersection(*(set(x) for x in xyz.values()))
            c3=[k for k in keys if k[1]=="C3'"]
            omit=leading_gtp(base/'native.cif',t['native_label_chain_id'])
            for m,x in xyz.items():
                if m!='input':
                    rec=data['cache'][f'test67/{pid}/{m}']
                    mapping=ost_pairs(rec,x,y,omit)
                    c3_replayed=measure(x,y,mapping)[0] if mapping else float('nan')
                    aa_replayed,k=compute_all_atom_rmsd_from_cifs(files[m],base/'native.cif',rec)
                    joint,jn=joint_rmsd(files[m],base/"native.cif",rec)
                    replay.append(dict(pdb=pid,model=m,joint_aa=joint,joint_atoms=jn,pairs=len(mapping),shifted=sum(i!=j for i,j in mapping),
                          excluded_leading_gtp=omit,calc_c3=c3_replayed,reported_c3=rec['rmsd'],
                          c3_ok=int(abs(c3_replayed-rec['rmsd'])<.000501),calc_aa=aa_replayed,
                          reported_aa=g[m]['all_atom_rmsd'],matched=k,
                          aa_ok=int(abs(aa_replayed-float(g[m]['all_atom_rmsd']))<1e-6 and k==int(g[m]['matched_heavy_atoms']))))
                pred='input' if m==OM else 'abrefine_1step' if m==HYBRID else None
                digest=sha(files[m])
                if m!='input':assert digest==data['sha256'][f'abrefine_rna_runs/{sub}/{m}/{pid}.cif']
                same=(digest==sha(files[pred])) if pred else ''
                if pred and pid not in ok[m]: print('fallback identical',m,pid,same)
                a=rmsd(x,y,keys)
                c=rmsd(x,y,c3)
                fixed.append(dict(pdb=pid,model=m,common_atoms=len(keys),common_c3=len(c3),fixed_aa=a,fixed_c3=c,
                                  original_aa=g[m]['all_atom_rmsd'],original_c3=g[m]['c3_rmsd'],sha256=digest,same_as_pre_relax=same))
                g[m].update(fixed_aa=a,fixed_c3=c)
            if pid=='9C6J':
                original=data['cache'][f'test67/{pid}/{PURE}']
                s1,s2=original['aln'][0].split('>')[1:]
                ref,mdl=[''.join(s.splitlines()[1:]) for s in [s1,s2]]
                ys=iter(sorted(int(i) for i,n in y if n=="C3'"))
                xs=iter(sorted(int(i) for i,n in xyz[PURE] if n=="C3'"))
                assert len(ref)==len(mdl)
                for a,b in zip(ref,mdl):
                    ri=next(ys) if a!='-' else None
                    mi=next(xs) if b!='-' else None
                    if ri and mi:align.append(dict(predicted=mi,native=ri,pred_base=b,native_base=a,same_position=int(mi==ri)))
                simulated=list(read(R/'local_audit/9C6J_pairs.tsv'))
                print('9C6J actual aln',len(align),'shifted',sum(not r['same_position'] for r in align),'matches simulation', [{k:str(v) for k,v in a.items()} for a in align]==simulated)
    for m in [PURE,HYBRID]:
        for group,ids in [('all',sorted(table)),('paired_success',sorted(ok[OM]&ok.get(m,set(table))))]:
            for metric in ['lddt','lddt_no_stereo','c3_rmsd','all_atom_rmsd']+(['fixed_c3','fixed_aa'] if split=='test67' else []):
                x,y=[np.array([float(table[i][name][metric]) for i in ids]) for name in (m,OM)]
                d=(x-y)*(1 if metric.startswith('lddt') else -1)
                lo,hi=boot(d)
                stats.append(dict(split=split,subset=group,n=len(ids),model=m,control=OM,metric=metric,mean=round(x.mean(),7),
                                  control_mean=round(y.mean(),7),improvement=round(d.mean(),7),ci_low=round(lo,7),ci_high=round(hi,7),
                                  wins=int(sum(d>1e-9)),ties=int(sum(abs(d)<=1e-9)),losses=int(sum(d< -1e-9)),p=f'{pvalue(d.round(12)):.6g}'))
assert len(replay)==268 and all(r['aa_ok'] and r['c3_ok'] for r in replay)
assert len(cachechecks)==924 and not any(r['mismatch'] for r in cachechecks)
assert sum(not r['missing'] and r['standard']=='SUCCESS' and r['ns']=='SUCCESS' for r in cachechecks)>=723
print('replay',len(replay),Counter((r['c3_ok'],r['aa_ok']) for r in replay))
for filename,rows in [('rmsd_replay.tsv',replay),('cache_checks.tsv',cachechecks),('openmm_status.tsv',logs),('fixed.tsv',fixed),('paired.tsv',stats),('9C6J_ost_pairs.tsv',align)]:
    save(filename,rows)
