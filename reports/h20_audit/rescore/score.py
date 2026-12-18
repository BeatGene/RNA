"""H20 CPU only. The caller supplies compressed jobs in payload. No file output."""
import os,sys,hashlib,json,base64,gzip,traceback
from pathlib import Path
import numpy as np
from ost import io,geom,mol
from ost.mol.alg import scoring

base=Path('/storage9920/home/tinghao.xia')
runs=base/'abrefine_rna_runs'
scorer_hash=hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest()


def load(path):
    return io.LoadMMCIF(str(path), fault_tolerant=True)


def from_memory(buf):
    # The FoldBench Python predates os.memfd_create. Use the same Linux
    # anonymous RAM file API on both versions, without creating a path on disk.
    if hasattr(os,'memfd_create'):
        fd=os.memfd_create('rna.cif')
    else:
        import ctypes
        lib=ctypes.CDLL(None,use_errno=True)
        fd=lib.memfd_create(b'rna.cif',0)
        if fd<0: raise OSError(ctypes.get_errno(),'memfd_create')
    try:
        assert os.write(fd,buf)==len(buf)
        os.lseek(fd,0,0)
        return load('/proc/self/fd/'+str(fd))
    finally:
        os.close(fd)


def get_model(job,m):
    pid=job['pid']
    if m in job['archived']:
        buf=gzip.decompress(base64.b64decode(job['archived'][m]))
        return from_memory(buf), hashlib.sha256(buf).hexdigest()
    if job['split']=='val':
        f=runs/'phase3_r1_6A_geom_only_10ep'/('val_cifs_'+m)/(pid+'.cif')
    else:
        f=runs/'phase5_test_frozen'/m/(pid+'.cif')
    return load(f),hashlib.sha256(f.read_bytes()).hexdigest()


def check(mapping,job):
    (chains,)=mapping.alns.keys()
    assert chains==(job['native'],job['pred']),str(chains)
    pairs=[(int(str(col.GetResidue(1).GetNumber())),int(str(col.GetResidue(0).GetNumber())))
           for col in mapping.alns[chains] if col[0]!='-' and col[1]!='-']
    assert pairs and len(set(pairs))==len(pairs) and set(pairs)<=set(map(tuple,job['mapping'])),chains
    return {i for i,j in pairs}


def atoms(entity,chain,keys):
    coords={(int(str(r.GetNumber())),a.name):a.pos for r in entity.FindChain(chain).residues
            for a in r.atoms}
    return [coords[k] for k in keys]


def fit(x,y):
    a,b=[np.array([[v[0],v[1],v[2]] for v in vec],dtype=float) for vec in (x,y)]
    a-=a.mean(axis=0)
    b-=b.mean(axis=0)
    u,_,vt=np.linalg.svd(a.T@b)
    if np.linalg.det(u@vt)<0: u[:,-1]*=-1
    independent=np.linalg.norm(a@u@vt-b)/np.sqrt(len(a))
    p,q=geom.Vec3List(),geom.Vec3List()
    for v,w in zip(x,y):
        p.append(v)
        q.append(w)
    result=mol.alg.SuperposeSVD(p,q).rmsd
    assert abs(result-independent)<0.0005,(result,independent)
    return result


def process(job):
    pid=job['pid']
    nat=base/'pdb_data'/(pid.lower()+'.cif')
    keys=list(map(tuple,job['keys']))
    expected={i for i,name in keys if name=="C3'"}
    out=[]
    for m in job['methods']:
        info=dict(pid=pid,method=m,pt_sha=job['pt_sha'],mask_sha=job['key_sha'],ost_sha=scorer_hash)
        try:
            model,info['model_sha']=get_model(job,m)
            native=load(nat)
            info['native_sha']=hashlib.sha256(nat.read_bytes()).hexdigest()
            x=atoms(model,job['pred'],keys)
            y=atoms(native,job['native'],keys)
            aa=fit(x,y)
            if m=='input':assert abs(aa-float(job['aa']))<0.002,(aa,job['aa'])
            s=scoring.Scorer(model,native,min_pep_length=4,min_nuc_length=4,resnum_alignments=True)
            simple=check(s.mapping,job)
            rigid=check(s.rigid_mapping,job)
            assert simple==rigid, (len(simple),len(rigid))
            idx=[k for k,(i,name) in enumerate(keys) if name=="C3'" and i in rigid]
            assert len(idx)==len(s.rigid_mapped_model_pos)==len(rigid),(len(idx),len(rigid))
            c3=fit([x[k] for k in idx],[y[k] for k in idx])
            assert abs(c3-s.rmsd)<0.001,(c3,s.rmsd)
            info.update(lddt=s.lddt,tm_score=s.tm_score,gdt_ts=s.gdtts,c3_rmsd=s.rmsd,
                all_atom_rmsd=aa,matched_heavy_atoms=len(keys),pt_c3=len(expected),ost_c3=len(rigid),
                excluded=','.join(map(str,sorted(expected-rigid))))
        except Exception as e:
            info['error']=traceback.format_exc()[-750:]
        out.append(info)
    return out


jobs=json.loads(gzip.decompress(base64.b64decode(payload))) if __name__=="__main__" else []
if jobs:
    from multiprocessing import get_context
    with get_context('fork').Pool(1 if all(j['methods']==['input'] for j in jobs) else 3) as pool:
        for batch in pool.imap_unordered(process,jobs):
            for info in batch:
                print('RESULT '+json.dumps(info),flush=True)
