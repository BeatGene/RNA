"""Read-only H20 replay. Read FoldBench inputs, emit digests and scores on stdout."""
import csv, hashlib, json, sys
from pathlib import Path
from ost import io
from ost.mol.alg import scoring

root = Path('/storage9920/home/tinghao.xia')
base = root/'abrefine_rna_runs/phase5_foldbench_15'
report = root/'reports/phase5/eval_foldbench_15'

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def load(path):
    return io.LoadMMCIF(str(path), fault_tolerant=True)

source = sha(Path(scoring.__file__))
with (report/'per_target.tsv').open() as f:
    rows = list(csv.DictReader(f, delimiter='\t'))
for r in sorted(rows, key=lambda r: r['pdb_id']!='8FB3'):
    pid,m=r['pdb_id'],r['model']
    native=base/'structures'/pid/'native.cif'
    model=(base/'structures'/pid/'input.cif' if m=='input' else base/m/(pid+'.cif'))
    std=report/'ost_cache'/pid/m/'standard.json'
    record=dict(pdb=pid,model=m,scoring_sha=source,native_sha=sha(native),model_sha=sha(model),std_sha=sha(std))
    try:
        scorer=scoring.Scorer(load(model),load(native),min_pep_length=4,min_nuc_length=4)
        record.update(c3=scorer.rmsd,rigid=scorer.rigid_mapping.GetFlatMapping(),
                      count=len(scorer.rigid_mapped_model_pos),lddt=scorer.lddt)
    except Exception as e:
        record['error']=repr(e)[:300]
    print('AUDIT_RESULT '+json.dumps(record),flush=True)
