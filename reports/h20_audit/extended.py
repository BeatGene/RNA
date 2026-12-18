"""Connect Phase 2–4 history and FoldBench structures to archived scores."""
import hashlib, json, csv, sys
from collections import Counter
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'local_audit'))
sys.path.insert(0,str(out.parents[1]))
from recheck import R, D, ROOT, META, read, PURE, HYBRID, OM, np
from abrefine_rna.evaluation.evaluate_suite import aligned_coordinates, kabsch_rmsd_fp64
from legacy_rmsd import compute_all_atom_rmsd_from_cifs as legacy
folder=out/(out/'cache/latest').read_text().strip()
data=json.loads((folder/'evidence.json').read_text())
digests=data['sha256']

def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def training():
    idx=data['index']
    sizes={p:n for p,length,n,actual in idx['records'] if n==actual}
    assert len(sizes)==len(idx['records'])==idx['num_pdbs']
    assert sum(sizes.values())==idx['total_decoys']==idx['distinct_paths']
    pt=next(ROOT.glob('Code/pipeline_reports/DATA_PT_GENERATION/V2/*AUDIT*/combined_pt_log/manifest.tsv'))
    counts=Counter(r['pdb_id'] for r in read(pt) if r['split']=='train')
    test={r['pdb_id'] for name in ['test_frozen','val_clean','foldbench_15'] for r in read(D/(name+'.tsv'))}
    print('config',data['selected_config'])
    print('training',len(sizes),sum(sizes.values()),'ID overlap',sizes.keys()&test,'counts match',sizes==counts)
    epochs=json.loads((folder/'epoch_hashes.json').read_text())
    rows=[]
    details=[]
    for f in sorted(R.glob('phase[23]/runs_metrics/*.json'))+sorted(R.glob('phase4/*history.json')):
        name=f.stem.split('_',1)[1] if 'runs_metrics' in f.parts else (
            'phase4_r1_6A_geom_aug' if 'geom_aug' in f.stem else 'phase3_r1_6A_geom_only_10ep')
        prefix='abrefine_rna_runs/'+name+'/'
        h=digests.get(prefix+'metrics_history.json')
        history=json.loads(f.read_text())
        remote=epochs[name]
        assert remote['file']==h, f"{name} changed between snapshot and epoch check"
        values=[hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest() for item in history]
        other=remote['epochs']
        relation=('identical' if sha(f)==h else 'same_content' if values==other
                  else 'prefix' if values==other[:len(values)] else 'different')
        for j in range(max(len(values),len(other))):
            lh=values[j] if j<len(values) else ''
            rh=other[j] if j<len(other) else ''
            details.append(dict(local=str(f.relative_to(ROOT)),position=j+1,local_digest=lh,
                                remote_digest=rh,status=('server_only' if not lh else 'local_only'
                                                       if not rh else 'match' if lh==rh else 'different')))
        rows.append(dict(local=str(f.relative_to(ROOT)),run=name,epochs=len(history),
                          samples=sum(r.get('samples',0) for r in history),local_sha256=sha(f),
                          remote_sha256=h,config_sha256=digests.get(prefix+'config.json'),identical=int(sha(f)==h),server_epochs=len(other),relation=relation))
    save('history.tsv',rows)
    save('epoch_comparison.tsv',details)
    print('Epoch checks',Counter(row['status'] for row in details))
    assert not any(row['relation']=='different' for row in rows)
    print('histories',len(rows),'different',[(r['run'],r['epochs']) for r in rows if not r['identical']])
    for f in sorted(D.glob('*.tsv'))+list((R/'phase6_prep').glob('*.tsv')):
        rel=str(f.relative_to(ROOT))
        if rel in digests: print(rel,sha(f)==digests[rel])
    pairs=[]
    def selected(path,name):
        return {r['pdb_id']:r for r in read(path) if r['model']==name}
    for m in ['input','geom10_1step']:
        x=selected(folder/'val6.tsv',m if m=='input' else 'phase3_r1_6A_geom_only_10ep')
        y=selected(R/'phase4/eval_final_val_select/per_target.tsv',m)
        assert set(x)==set(y) and len(x)==69
        for i in sorted(x):
            diff=[k for k in y[i] if k!='model' and y[i][k]!=x[i].get(k)]
            pairs.append(dict(model=m,pdb=i,remote_lddt=x[i]['lddt'],local_lddt=y[i]['lddt'],different=','.join(diff)))
    save('epoch6.tsv',pairs)
    print('val6',len(pairs),Counter(r['different'] for r in pairs))
    print('unavailable',Counter('/'.join(k.split('/')[4:6]) for k in data['errors']))

def foldbench():
    rows=[]
    def backbone(atom,ref,mdl):
        return atom=="C3'" and all(k in ref and k in mdl for k in ("O5'","C5'","C4'","C3'","O3'"))
    for row in read(R/'phase5/eval_foldbench_15/per_target.tsv'):
        pid,m=row['pdb_id'],row['model']
        rec=data['cache'][f'fb15/{pid}/{m}']
        fixed=data['cache'][f'fb15/{pid}/input']
        paths=[folder/'fb'/name/(pid+'.cif') for name in (m,'native')]
        for name,path in zip((m,'native'),paths):
            rel='abrefine_rna_runs/phase5_foldbench_15/'+(
                f'structures/{pid}/{name}.cif' if name in ('input','native') else f'{name}/{pid}.cif')
            assert sha(path)==digests[rel],rel
        old,n=legacy(*paths,rec)
        def mapping(r):
            return ','.join(k+'>'+v for k,v in sorted(r['chain_mapping'].items()))
        result=dict(pdb=pid,model=m,chains=len(rec['chain_mapping']),mapping=mapping(rec),input_mapping=mapping(fixed),
                    old_aa=row['all_atom_rmsd'],old_atoms=n,
                    legacy_match=int(abs(old-float(row['all_atom_rmsd']))<1e-6 and n==int(row['matched_heavy_atoms'])),
                    ost_c3=row['c3_rmsd'])
        for key,r,fil in [('joint_aa',rec,None),('joint_c3',rec,backbone),('fixed_aa',fixed,None),('fixed_c3',fixed,backbone)]:
            coords=aligned_coordinates(*paths,r,fil)
            result[key]=kabsch_rmsd_fp64(*coords) if coords is not None else None
            result[key+'_n']=len(coords[0]) if coords is not None else 0
        result['c3_matches_ost']=int(result['joint_c3'] is not None and abs(result['joint_c3']-float(result['ost_c3']))<.000501)
        rows.append(result)
    save('foldbench_replay.tsv',rows)
    print('FoldBench replay',len(rows),'legacy matches',sum(r['legacy_match'] for r in rows),
          'C3 matches',sum(r['joint_c3'] is not None and abs(r['joint_c3']-float(r['ost_c3']))<.000501 for r in rows))
    print('unresolved',set(r['pdb'] for r in rows if r['joint_aa'] is None))
    for m in ['input',PURE,HYBRID,OM]:
        g=[r for r in rows if r['model']==m]
        print(m,'mean',[(k,np.mean([float(r[k]) for r in g if r[k] is not None])) for k in ('old_aa','joint_aa','fixed_aa')])

if __name__=='__main__':
    training()
    foldbench()
