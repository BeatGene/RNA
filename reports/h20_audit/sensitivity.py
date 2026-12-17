"""Offline. Use the test table and previously reviewed status and split ledgers."""
import csv, sys, statistics as st
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'local_audit'))
from recheck import read, R, OM, PURE, HYBRID, boot, pvalue, np, METRICS

def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

review={r['pdb_id']:r for r in read(out/'sequence_review.tsv') if r['split']=='test_frozen'}
keep={i for i,r in review.items() if r['is_overlap']=='False'}
raw=list(read(R/'phase5/eval_test_frozen_67/per_target.tsv'))
scores={(r['pdb_id'],r['model']):r for r in raw}
assert len(scores)==len(raw) and set(review)=={i for i,m in scores}
status={(r['pdb'],r['model']):r['status'] for r in read(out/'openmm_status.tsv') if r['split']=='test67'}
results=[]
for model in (PURE,HYBRID):
    for subset,ids in [('test67',set(review)),('screened',keep)]:
        success={i for i in ids if status[i,OM]=='ok' and (model==PURE or status[i,model]=='ok')}
        for scope,pids in [('all',ids),('paired_success',success)]:
            for metric in METRICS:
                a,b=[np.array([float(scores[i,m][metric]) for i in sorted(pids)]) for m in (model,OM)]
                d=((a-b)*(-1 if 'rmsd' in metric else 1)).round(12)
                lo,hi=boot(d)
                results.append(dict(subset=subset,scope=scope,n=len(d),model=model,control=OM,metric=metric,
                                    mean=round(a.mean(),7),control_mean=round(b.mean(),7),improvement=round(d.mean(),7),
                                    ci_low=round(lo,7),ci_high=round(hi,7),p=f'{pvalue(d):.6g}'))
write('sensitivity.tsv',results)
base=R/'phase6_prep'
runtime=list(read(base/'qrnas_test_frozen_runtime.tsv'))
infrows=list(read(base/'test_frozen_inf_baseline.tsv'))
inf={(r['pdb_id'],r['model']):r for r in infrows}
assert len(inf)==len(infrows) and len(runtime)==len(review) and {r['pdb_id'] for r in runtime}==set(review)
rows=[]
for s in sorted({r['status'] for r in runtime}):
    group=[r for r in runtime if r['status']==s]
    for metric in ['inf_all','c3_rmsd_a','aa_rmsd_a','clash_per_100']:
        x,y=[[float(inf[r['pdb_id'],m][metric]) for r in group] for m in ['Raw-Protenix','QRNAS-500']]
        assert np.isfinite(x+y).all()
        rows.append(dict(status=s,complete=int(s=='ok'),n=len(x),metric=metric,input=round(st.mean(x),7),
                         output=round(st.mean(y),7),seconds=round(st.mean(float(r['elapsed_sec']) for r in group),4)))
write('qrnas_by_status.tsv',rows)
