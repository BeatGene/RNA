"""Re-read two test inputs on H20 and report OST rigid C3' correspondence, without writing there."""
import hashlib,json
from pathlib import Path
from ost import io
from ost.mol.alg.scoring import Scorer
root=Path('/storage9920/home/tinghao.xia')
for pid,seed,sample in [('9c6j',307,0),('9isv',313,3)]:
    native=root/'pdb_data'/(pid+'.cif')
    model=root/'abrefine_rna_runs/phase5_test_frozen/abrefine_2step'/(pid.upper()+'.cif')
    rel=f'test/{pid}/seed_{seed}/predictions/{pid}_sample_{sample}.cif'
    for method,paths in [('input',[root/'Data_V1'/rel,root/'Data_V2'/rel]),('abrefine_2step',[model])]:
        files=[p for p in paths if p.is_file()]
        if not files or not native.is_file():
            print('absent',pid,method,bool(files),native.is_file())
            continue
        path=files[0]
        def load(p):return io.LoadMMCIF(str(p),fault_tolerant=True)
        s=Scorer(load(path),load(native),min_pep_length=4,min_nuc_length=4)
        m=s.rigid_mapping
        a=m.alns[('A','A')]
        pairs=[(str(col.GetResidue(1).GetNumber()),str(col.GetResidue(0).GetNumber()))
               for col in a if col[0]!='-' and col[1]!='-']
        print('PAIRS',json.dumps(dict(pdb=pid.upper(),method=method,rmsd=s.rmsd,pairs=pairs,aln=["".join(col[i] for col in a) for i in (0,1)],
                native=hashlib.sha256(native.read_bytes()).hexdigest(),prediction=hashlib.sha256(path.read_bytes()).hexdigest())))
