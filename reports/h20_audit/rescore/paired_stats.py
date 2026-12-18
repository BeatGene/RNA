"""Paired PDB-level inference on unrounded scores; no model selection on test data."""
import itertools
from functools import lru_cache
import numpy as np
from scipy import stats
from tabulate import read,write,out,metrics

raw=read(out/'test_scores.tsv')
scores={(r['pid'],r['method']):r for r in raw}
ids=sorted({pid for pid,m in scores})
methods=sorted({m for pid,m in scores})
assert len(raw)==len(scores)==len(ids)*len(methods)==938
status={(r['pdb'],r['model']):r['status'] for r in read(out.parent/'openmm_status.tsv') if r['split']=='test67'}
clean={r['pdb_id'] for r in read(out.parent/'sequence_review.tsv') if r['split']=='test_frozen' and r['is_overlap']=='False'}
assert len(clean)==64 and clean<=set(ids)
om='raw_openmm'
pure='abrefine_2step'
hybrid='abrefine_1step_openmm'


@lru_cache(None)
def bootstrap_indices(n):
    return np.random.default_rng(42).integers(n,size=(5000,n))


def signed_p(d):
    # Conditional two-sided signed-rank distribution via integer doubled midranks.
    z=d[d!=0]
    if not len(z):return 1.
    ranks=np.rint(stats.rankdata(abs(z))*2).astype(int)
    tail=int(min(ranks[z>0].sum(),ranks[z<0].sum()))
    counts=[1]+[0]*tail
    for r in ranks.tolist():
        for k in range(tail,r-1,-1): counts[k]+=counts[k-r]
    return min(1.,2*sum(counts)/2**len(z))


def summarize(d):
    d=np.round(d,12)
    n=len(d)
    means=d[bootstrap_indices(n)].mean(axis=1)
    lo,hi=np.percentile(means,[2.5,97.5])
    w,t,l=[int(np.sum(x)) for x in (d>0,d==0,d<0)]
    assert w+t+l==n
    return dict(improvement=float(d.mean()),wins=w,ties=t,losses=l,win_rate=w/n,
                ci_low=lo,ci_high=hi,p=signed_p(d))


def holm(rows,key):
    order=sorted(rows,key=lambda r:r['p'])
    acc=0
    for j,r in enumerate(order):
        acc=max(acc,(len(order)-j)*r['p'])
        r[key]=min(1.,acc)


def evaluate(model,control,subset,scope,chosen,rounded=False):
    rows=[]
    for f in metrics:
        x,y=[np.array([float(scores[i,m][f]) for i in chosen]) for m in (model,control)]
        if rounded:
            x,y=np.round(x,3),np.round(y,3)
        d=(x-y)*(-1 if 'rmsd' in f else 1)
        row=dict(subset=subset,scope=scope,n=len(chosen),model=model,control=control,
                 metric=f,mean=x.mean(),control_mean=y.mean(),**summarize(d))
        rows.append(row)
    holm(rows,'holm5')
    return rows


def success(pid,m):
    return not m.endswith('_openmm') or status[pid,m]=='ok'


def main():
    for z in [np.array([0.,0]),np.array([2.,-1,1,0,2]),np.array([1.,1,2,3,-2,4,0])]:
        nz=z[z!=0]
        ranks=stats.rankdata(abs(nz))
        obs=abs(np.sign(nz)@ranks)
        exact=np.mean([abs(np.dot(s,ranks))>=obs for s in itertools.product([-1,1],repeat=len(nz))])
        assert abs(signed_p(z)-exact)<1e-14
    results=[]
    for control in ('input',om):
        for model in methods:
            if model==control: continue
            for subset,pids in [('test67',ids),('screened64',sorted(clean))]:
                results+=evaluate(model,control,subset,'all',pids)
                if any(m.endswith('_openmm') for m in [model,control]):
                    good=[i for i in pids if success(i,model) and success(i,control)]
                    results+=evaluate(model,control,subset,'paired_success',good)
    write('paired.tsv',results)
    focus=[r.copy() for r in results if r['control']==om and r['model'] in (pure,hybrid)
           and r['subset']=='test67' and r['scope']=='all']
    assert len(focus)==10
    holm(focus,'holm10')
    write('primary.tsv',focus)
    rounded=[]
    for model in (pure,hybrid):
        for control in ('input',om):
            rounded+=evaluate(model,control,'test67','round3',ids,rounded=True)
    write('rounded.tsv',rounded)
    # Validation only: compare the two leading epochs on the same target IDs.
    val={(r['pid'],r['method']):r for r in read(out/'val_scores.tsv')}
    vs=[]
    for pid in sorted({i for i,m in val}):
        a,b=val[pid,'ep08'],val[pid,'ep06']
        vs.append(float(a['lddt'])-float(b['lddt'])+0.05*(float(b['c3_rmsd'])-float(a['c3_rmsd'])))
    write('val_top_two.tsv',[dict(n=len(vs),model='ep08',control='ep06',**summarize(np.array(vs)))])
    print(len(results),'paired comparisons')


if __name__=='__main__':main()
