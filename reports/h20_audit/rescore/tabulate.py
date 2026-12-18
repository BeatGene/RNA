"""Fail closed on partial coverage, mismatched atom masks or non-finite scores."""
import csv,json,sys,math
from statistics import mean
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[2]
cache=out.parent/'cache/rescore'
metrics=['lddt','tm_score','gdt_ts','c3_rmsd','all_atom_rmsd']


def read(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))


def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def tabulate(split):
    val=split=='val'
    ids=[r['pdb_id'] for r in read(root/'data_manifests'/('val_clean.tsv' if val else 'test_frozen.tsv'))]
    assert len(ids)==len(set(ids))==(69 if val else 67)
    methods=['input']+['ep%02d'%i for i in (2,4,6,8,10)] if val else sorted(
        {r['model'] for r in read(root/'reports/phase5/eval_test_frozen_67/per_target.tsv')})
    if not val: methods.extend(["abrefine_aug_1step","rb08d4_1step"])
    scores={}
    errors={}
    for line in (cache/(split+'.log')).open():
        if not line.startswith('RESULT '): continue
        r=json.loads(line[7:])
        k=r['pid'],r['method']
        if 'error' in r:
            errors[k]=r['error']
            continue
        assert all(math.isfinite(r[f]) for f in metrics)
        assert k not in scores or scores[k]==r
        r['excluded']=r['excluded'] or '-'
        scores[k]=r
    need={(i,m) for i in ids for m in methods}
    if set(scores)!=need:
        missing=sorted(need-set(scores))
        print(len(scores),'valid,',len(missing),'missing',missing[:4])
        for k in missing[:2]:print(k,errors.get(k,'pending'))
        raise SystemExit(1)
    for i in ids:
        for key in ('matched_heavy_atoms','mask_sha','pt_sha','native_sha','pt_c3','ost_c3','excluded'):
            assert len({scores[i,m][key] for m in methods})==1,(i,key)
    assert len({r['ost_sha'] for r in scores.values()})==1
    print('OST exclusions',[(i,scores[i,'input']['excluded']) for i in ids if scores[i,'input']['excluded']!='-'])
    write(split+'_scores.tsv',[scores[i,m] for i in ids for m in methods])
    summaries=[]
    for m in methods:
        a={k:mean(scores[i,m][k] for i in ids) for k in metrics}
        row=dict(method=m,n=len(ids),**a)
        if val:
            d=mean(scores[i,'input']['c3_rmsd']-scores[i,m]['c3_rmsd'] for i in ids)
            l=mean(round(scores[i,m]['lddt'],3) for i in ids)
            c=mean(round(scores[i,'input']['c3_rmsd'],3)-round(scores[i,m]['c3_rmsd'],3) for i in ids)
            row.update(c3_improvement=d,selection=a['lddt']+0.05*d,
                       rounded_selection=round(l,4)+0.05*round(c,4))
        summaries.append(row)
    write(split+'_summary.tsv',summaries)
    print(len(scores),'scores')
    if val:
        for field in ('selection','rounded_selection'):
            print(field, sorted([(r[field],r['method']) for r in summaries[1:]],reverse=True))


if __name__=='__main__':
    tabulate(sys.argv[1])
