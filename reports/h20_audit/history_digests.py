"""Stream per-epoch hashes only. Run on the server via stdin, no file writes."""
import hashlib,json
from pathlib import Path
runs=Path('/storage9920/home/tinghao.xia/abrefine_rna_runs')
records={}
for f in sorted(runs.glob('phase[234]_*/metrics_history.json')):
    raw=f.read_bytes()
    records[f.parent.name]={'file':hashlib.sha256(raw).hexdigest(),
                            'epochs':[hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
                                      for r in json.loads(raw)]}
print(json.dumps(records))
