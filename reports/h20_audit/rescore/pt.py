"""Stream only the supervised indices from each selected PT to the local audit."""
import csv, hashlib, json, io
from pathlib import Path
import torch
base = Path('/storage9920/home/tinghao.xia')
manifest = base / 'data_manifests' / ('val_clean.tsv' if split == 'val' else 'test_frozen.tsv')
for row in csv.DictReader(manifest.open(), delimiter='\t'):
    pid,seed,sample = row['pdb_id'],row['protenix_seed'],row['protenix_sample']
    path = base / 'Data_PT_V2' / split / pid.lower() / ('seed_'+seed) / ('sample_'+sample+'.pt')
    raw = path.read_bytes()
    z = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    mask = z['target_mask'].bool()
    idx = z['prediction_to_native_residue_index'].tolist()
    ids = list(map(int,z['predicted_label_seq_ids']))
    ref = list(map(int,z['native_label_seq_ids']))
    assert pid == z['native_structure_id'].upper()
    assert (int(seed),int(sample)) == (int(z['protenix_seed']),int(z['protenix_sample']))
    print(json.dumps(dict(pid=pid,pt_sha=hashlib.sha256(raw).hexdigest(),
        mapping=list(zip(ids,[ref[j] for j in idx])),pred=z['predicted_chain_id'],
        native=z['native_label_chain_id'],atom_rows=z['predicted_atom_site_row'][mask].tolist(),
        labels=[ids[r] for r in z['residue_index'][mask].tolist()],
        aa=z['pre_refinement_aligned_rmsd'])),flush=True)
