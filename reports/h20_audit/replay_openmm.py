"""Independent CPU diagnostic for the nine failed jobs. Never replaces benchmark CIFs."""
import csv, hashlib, importlib.metadata, json, os, random, sys, tempfile
from pathlib import Path
os.environ['OPENMM_CPU_THREADS']='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
from unittest.mock import patch
import numpy as np
import openmm as mm
import openmm.app as app
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
from abrefine_rna.scripts import openmm_short_relax as original

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

version=importlib.metadata.version('openmm')
xml=Path(app.__file__).parent/'data/amber14/RNA.OL3.xml'
assert version=='8.4.0'
assert digest(xml)=='61b793a49ded3c9c3bd9fbab328bc1b20b2b4ce7bc2358d537892ca64b085127'
assert digest(Path(original.__file__))=='3dc5b161782c1244f8123ddfdd384645f59646d29b541c99a6d04dda49f56406'
snapshot=out/(out/'cache/latest').read_text().strip()
prior=json.loads((snapshot/'evidence.json').read_text())
cpu=mm.Platform.getPlatformByName('CPU')
hydrogens=app.Modeller.addHydrogens
def add_cpu(self,*args,**kwargs):
    kwargs['platform']=cpu
    return hydrogens(self,*args,**kwargs)

ff=app.ForceField(str(xml))
def inspect_deletions(path):
    model=app.PDBxFile(str(path))
    mod=app.Modeller(model.topology,model.positions)
    removed=[r for r in mod.topology.residues() if r.name not in {'A','C','G','U','RA','RC','RG','RU','RA5','RC5','RG5','RU5','RA3','RC3','RG3','RU3'}]
    internal=[]
    for residue in removed:
        links=list(residue.external_bonds())
        if len(links)>=2:
            preceding=[a.residue for a,b in links if b.residue==residue and b.name=='P']
            if preceding:
                prev=preceding[0]
                internal.append((residue.name,residue.id,prev.id,len(list(prev.external_bonds()))))
    mod.delete(removed)
    return ','.join(f'{name}@{pos} prev={prev} external={n}->{len(list(r.external_bonds()))}'
                    for name,pos,prev,n in internal for r in mod.topology.residues() if r.id==prev)

rows=[]
with tempfile.TemporaryDirectory(dir=out/'cache') as tmp, patch.object(app.Modeller,'addHydrogens',add_cpu):
    for model in ['raw_openmm','abrefine_1step_openmm']:
        for r in prior['logs'][f'phase5_test_frozen/{model}/relax_summary.json']:
            if r['status']=='ok': continue
            pid=r['pdb_id']
            # Identical bytes to the pre-relax structure, checked by verify.py.
            path=snapshot/'cif'/model/(pid+'.cif')
            source=(out.parents[1]/'Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/test'/pid/'input.cif'
                    if model=='raw_openmm' else snapshot/'cif/abrefine_1step'/(pid+'.cif'))
            assert digest(path)==digest(source)==prior['sha256'][f'abrefine_rna_runs/phase5_test_frozen/{model}/{pid}.cif']
            original_status='template' if 'No template found' in r['status'] else 'NaN'
            deletions=inspect_deletions(path)
            for seed in ([42] if original_status=='template' else [42,43,44]):
                random.seed(seed)
                np.random.seed(seed)
                drift=''
                try:
                    rec=original.relax_single_cif(path,Path(tmp)/(pid+'.cif'),ff,50.0,80,'CPU')
                    drift=rec['drift_rmsd_a']
                    status='ok' if all(np.isfinite(rec[k]) for k in ('energy_after_kcal','drift_rmsd_a')) else 'nonfinite'
                    error=''
                except Exception as exc:
                    error=str(exc).split('For more information')[0].strip()
                    status='template' if 'No template found' in error else 'NaN' if 'NaN' in error else type(exc).__name__
                rows.append(dict(pdb=pid,model=model,server=original_status,release=version,platform='CPU',seed=seed,
                                 cpu=status,drift=drift,deleted_internal=deletions,reason=error,input_sha256=digest(path)))
                print(pid,model,seed,original_status,status,drift,flush=True)
assert len({(r['pdb'],r['model']) for r in rows})==9
with (out/'openmm_cpu.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
