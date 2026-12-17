"""Offline audit. Run with Python 3.9+, NumPy, SciPy. No model code is imported."""
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R = ROOT / 'reports'
D = ROOT / 'data_manifests'
OLD = ROOT / 'Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348'
META = ROOT / 'Code/pipeline_reports/DATA_V2_FOLDBENCH_TEST_OVERRIDE_20260930T081218Z'
METRICS = ['lddt','lddt_no_stereo','tm_score','gdt_ts','c3_rmsd','all_atom_rmsd']
VIOL = ['n_clashes','n_bad_bonds','n_bad_angles']
PURE, HYBRID, OM = 'abrefine_2step', 'abrefine_1step_openmm', 'raw_openmm'

def read(path):
    with path.open(encoding='utf-8') as f:
        yield from csv.DictReader(f, delimiter='\t')

def save(name, records):
    with (OUT / name).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)

def boot(d):
    b = np.random.default_rng(42).choice(d,(5000,len(d))).mean(axis=1)
    return np.percentile(b,[2.5,97.5])

def pvalue(d, legacy=False):
    z = d[abs(d)>1e-12]
    if not len(z): return 1.
    # Phase 0 values match the older untied null distribution even for tied ranks.
    if len(z)<=50 and (legacy or len(set(abs(z)))==len(z)):
        ranks = stats.rankdata(abs(z))
        counts = [1]
        for rank in range(1,len(z)+1):
            counts = [a+b for a,b in zip(counts+[0]*rank,[0]*rank+counts)]
        tail = int(min(ranks[z>0].sum(),ranks[z<0].sum()))
        return min(1.,2*sum(counts[:tail+1])/2**len(z))
    if len(z)<=13:
        ranks = stats.rankdata(abs(z))
        sums = np.array([0.])
        for rank in ranks:
            sums = np.concatenate([sums,sums+rank])
        return min(1.,2*np.mean(sums<=min(ranks[z>0].sum(),ranks[z<0].sum())))
    return stats.wilcoxon(z, mode='approx').pvalue

def check_summaries():
    results, summaries, problems = {}, [], []
    files = sorted(R.glob('phase[0-5]/eval*/per_target.tsv'))+[R/'phase2/r1_v3_ep02_per_target.tsv']
    for f in files:
        key = f.parent.name if f.name=='per_target.tsv' else 'r1_v3_ep02'
        j = json.loads(f.with_name(f.name.replace('per_target.tsv','summary.json')).read_text())
        data = defaultdict(dict)
        for r in read(f):
            assert r['pdb_id'] not in data[r['model']]
            data[r['model']][r['pdb_id']] = r
        results[key] = data
        manifest = Path(j['manifest']).name
        wanted = {r['pdb_id'] for r in read(D/('test_frozen.tsv' if 'clean65' in key else manifest))
                  if 'clean65' not in key or r['is_overlap']=='False'}
        assert set(j['models'])==set(data)
        assert all(set(rows)==wanted for rows in data.values()), key
        inputs = data['input']
        tab = f.with_name('summary.tsv')
        if tab.exists() and f.name=='per_target.tsv':
            rows = list(read(tab))
            assert len(rows)==len(j['overall'])
            for a,b in zip(rows,j['overall']):
                assert all(str(b[k])==v for k,v in a.items()),(key,a,b)
        def test(k,x,y,tol):
            if abs(x-y)>tol:
                problems.append((key,m,metric,k,x,y))
        assert len(j['overall'])==len(METRICS)*len(data)
        for rec in j['overall']:
            m,metric = rec['model'],rec['metric']
            rows = data[m]
            ids = [i for i in sorted(rows) if rows[i][metric] and inputs[i][metric]]
            a,b = [np.array([float(t[i][metric]) for i in ids]) for t in (inputs,rows)]
            d = (b-a)*(-1 if 'rmsd' in metric else 1)
            lo,hi = boot(d)
            vals = dict(n_targets=len(d),before_mean=a.mean(),after_mean=b.mean(),after_median=np.median(b),
                        mean_improvement=d.mean(),median_improvement=np.median(d),ci95_low=lo,ci95_high=hi,
                        improved=sum(d>1e-9),worsened=sum(d< -1e-9),tied=sum(abs(d)<=1e-9))
            for k,x in vals.items():
                test(k,x,rec[k],0.000050001)
            for k,label in zip(VIOL,['clashes','bonds','angles']):
                v = [int(r[k]) for r in rows.values()]
                test(label+'_mean',st.mean(v),rec[label+'_mean'],.005001)
                test(label+'_med',st.median(v),rec[label+'_med'],0)
            for k,p in [('wilcoxon_p',pvalue(d,'phase0' in f.parts)),('ttest_p',stats.ttest_1samp(d,0.).pvalue if np.any(d) else 1.)]:
                if f'{p:.3e}'!=rec[k]:
                    problems.append((key,m,metric,k,p,rec[k]))
        summaries.append(dict(dataset=key,targets=len(wanted),models=len(data),rows=sum(map(len,data.values())),
                              summaries=len(j['overall']),differences=sum(err[0]==key for err in problems)))
    print('Summary checks',sum(x['rows'] for x in summaries),sum(x['summaries'] for x in summaries),Counter(e[3] for e in problems),problems[:5])
    save('checks.tsv',summaries)
    assert not problems, problems[:5]
    return results

def compare(records,label,group,model,control,ids):
    for k in METRICS:
        a,b = [np.array([float(t[i][k]) for i in sorted(ids)]) for t in (group[control],group[model])]
        d = (b-a)*(-1 if 'rmsd' in k else 1)
        lo,hi = boot(d)
        records.append(dict(subset=label,model=model,control=control,metric=k,n=len(d),
                            mean_model=round(b.mean(),7),mean_control=round(a.mean(),7),
                            improvement=round(d.mean(),7),ci_low=round(lo,7),ci_high=round(hi,7),
                            wins=sum(d>1e-9),ties=sum(abs(d)<=1e-9),losses=sum(d< -1e-9),
                            wilcoxon_p=f'{pvalue(d):.6g}',p_round12=f'{pvalue(d.round(12)):.6g}'))

def same(g,model,control):
    return {i for i,r in g[model].items() if all(v==g[control][i][k] for k,v in r.items() if k!='model')}

def comparisons(res):
    test = res['eval_test_frozen_67']
    clean = res['eval_test_frozen_clean65']
    fb = res['eval_foldbench_15']
    assert all(test[m][i]==r for m,t in clean.items() for i,r in t.items())
    assert all(test[m][i][k]==v or (k=='all_atom_rmsd' and abs(float(test[m][i][k])-float(v))<1e-10)
               for m,t in res['eval_test_frozen'].items() for i,r in t.items() for k,v in r.items())
    pairs = []
    for label,g in [('test67',test),('clean65',clean),('fb15',fb)]:
        for m in [PURE,HYBRID]:
            for c in ['input',OM]:
                compare(pairs,label,g,m,c,g[m])
            bad = [r for r in g[m].values() if any(int(r[k]) for k in VIOL)]
            print(label,m,'any violation',len(bad),'totals',[sum(int(r[k]) for r in bad) for k in VIOL])
        print(label,'identical to pre-relax',[(m,sorted(same(g,m,c))) for m,c in [(OM,'input'),(HYBRID,'abrefine_1step'),(PURE+'_openmm',PURE)]])
    eq = same(test,OM,'input')
    for m in [PURE,HYBRID]:
        compare(pairs,'test63',test,m,OM,set(test[m])-eq)
        compare(pairs,'clean64',clean,m,OM,set(clean[m])-{'9G4I'})
        compare(pairs,'fb14_no_8FB3',fb,m,'input',set(fb[m])-{'8FB3'})
    compare(pairs,'test61',test,HYBRID,OM,set(test[OM])-eq-same(test,HYBRID,'abrefine_1step'))
    for key,g in res.items():
        if key.startswith(('eval_v3_openmm','eval_geom_only','eval_rb08','eval_final_val')):
            g[OM]=res['eval_raw_openmm_relax']['raw_openmm_relax']
            for m in sorted(set(g)-{'input',OM}):
                compare(pairs,key,g,m,OM,g[m])
    six = sorted(set(fb[OM])-set(test[OM]))
    for m in [PURE,HYBRID]:
        for c in ['input',OM]:
            compare(pairs,'fb6',fb,m,c,six)
    save('paired.tsv',pairs)
    save('fb_six.tsv',[dict(pdb_id=i,**{m:fb[m][i]['lddt'] for m in ['input',OM,PURE,HYBRID]}) for i in six])

def phase6():
    base = R/'phase6_prep'
    rt = list(read(base/'qrnas_test_frozen_runtime.tsv'))
    inf = {(r['pdb_id'],r['model']):r for r in read(base/'test_frozen_inf_baseline.tsv')}
    summary = json.loads((base/'test_frozen_inf_summary.json').read_text())
    for m,rec in summary.items():
        for k in list(next(iter(inf.values())))[6:]:
            v=[float(r[k]) for (i,n),r in inf.items() if n==m and math.isfinite(float(r[k]))]
            assert abs(st.mean(v)-rec[k+'_mean'])<.00005001
    for status in ['ok','timeout_partial','timeout']:
        ids = [r['pdb_id'] for r in rt if r['status']==status]
        x,y = [[inf[i,m] for i in ids] for m in ['Raw-Protenix','QRNAS-500']]
        print(status,len(ids),'unchanged',sum(all(a[k]==b[k] for k in a if k!='model') for a,b in zip(x,y)),
              'sec',round(st.mean(float(r['elapsed_sec']) for r in rt if r['status']==status),3),
              'INF and C3',[[round(st.mean(float(r[k]) for r in g),6) for k in ['inf_all','c3_rmsd_a']] for g in [x,y]])
    qa = list(read(base/'n1_qa_gate_val_clean_audit.tsv'))
    a = np.array([float(r['inp_health']) for r in qa])
    b = np.array([float(r[k]) for r in qa for k in ['v3_qa_score','ab_qa_score']])
    print('AUROC from rounded scores',np.mean((a[:,None]>b)+.5*(a[:,None]==b)))
    for f in sorted(base.glob('n[568]*json')):
        j = json.loads(f.read_text())
        print(f.name,j['n_samples'],100*(1-j['final_mean_rmsd_a']/j['init_mean_rmsd_a']),j['rmsd_reduction_pct'])

if __name__=='__main__':
    results = check_summaries()
    comparisons(results)
    phase6()
