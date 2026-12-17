"""Reassess sequence overlap using project metadata. Never rewrite frozen manifests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"local_audit"))
from recheck import ROOT, META, D, read, json, Counter, defaultdict, csv, Path
import sys
sys.path.insert(0,str(ROOT))
from abrefine_rna.scripts.build_official_splits import check_vs_train

out = Path(__file__).resolve().parent
pt=next(ROOT.glob('Code/pipeline_reports/DATA_PT_GENERATION/V2/*AUDIT*/combined_pt_log/manifest.tsv'))
train=Counter(r['pdb_id'] for r in read(pt) if r['split']=='train')
seq=defaultdict(set)
for r in read(META/'entity_metadata.tsv'):
    seq[r['PDB_ID']].add(r['SEQUENCE'].upper().replace('T','U'))

def record(i):
    s, = seq[i]
    return dict(pdb_id=i,sequence=s,length=len(s),sample_pt='',protenix_seed='',protenix_sample='',pre_refinement_aligned_rmsd='')

refs={i:record(i) for i in train}
rows=[]
for name in ['test_frozen','val_clean','val_overlap']:
    query={r['pdb_id']:record(r['pdb_id']) for r in read(D/(name+'.tsv'))}
    for row in check_vs_train(query,refs):
        rows.append(dict(split=name,**{k:v for k,v in row.items() if v!='' or k in ['substring_pdbs','overlap_reason']}))
    print(name,len(query),[r['pdb_id'] for r in rows if r['split']==name and r['is_overlap']],flush=True)
with (out/'sequence_review.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
