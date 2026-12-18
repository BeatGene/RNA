"""Verify the actual residue pairs used by OST after stereochemical filtering."""
import json, base64, gzip, traceback
from multiprocessing import get_context
from score import base,load,get_model,scoring,scorer_hash


def check(job):
    pid=job['pid']
    ref=base/'pdb_data'/(pid.lower()+'.cif')
    expected=set(map(tuple,job['mapping']))
    rows=[]
    for m in job['methods']:
        r=dict(split=job['split'],pid=pid,method=m,ost_sha=scorer_hash)
        try:
            model,r['model_sha']=get_model(job,m)
            sc=scoring.Scorer(model,load(ref),min_pep_length=4,min_nuc_length=4,resnum_alignments=True)
            assert not sc.lddt_no_stereochecks
            if not sc.stereochecked_aln:
                assert sc.lddt==0.0
                r.update(stereo_pairs=0,mismatch=0,lddt=sc.lddt,default_lddt='-',default_shifted='-')
                rows.append(r)
                continue
            aln,=sc.stereochecked_aln
            pairs=[(int(str(c.GetResidue(1).GetNumber())),int(str(c.GetResidue(0).GetNumber())))
                   for c in aln if c[0]!='-' and c[1]!='-']
            assert len(pairs)>0 and len(set(pairs))==len(pairs)
            r.update(stereo_pairs=len(pairs),mismatch=len(set(pairs)-expected),lddt=sc.lddt,
                     default_lddt='-',default_shifted='-')
            if job['split']=='val' and m in ('input','ep06','ep08'):
                other,_=get_model(job,m)
                orig=scoring.Scorer(other,load(ref),min_pep_length=4,min_nuc_length=4,resnum_alignments=False)
                a,=orig.stereochecked_aln
                r['default_lddt']=orig.lddt
                r['default_shifted']=sum(str(c.GetResidue(1).GetNumber())!=str(c.GetResidue(0).GetNumber())
                                         for c in a if c[0]!='-' and c[1]!='-')
        except Exception:
            r['error']=traceback.format_exc()[-450:]
        rows.append(r)
    return rows


jobs=[]
for buf in payloads:
    jobs.extend(json.loads(gzip.decompress(base64.b64decode(buf))))
with get_context('fork').Pool(2) as pool:
    for batch in pool.imap_unordered(check,jobs):
        for info in batch: print('RESULT '+json.dumps(info),flush=True)
