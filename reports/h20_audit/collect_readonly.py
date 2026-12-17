"""Run via SSH stdin with /usr/bin/python3 -IB -. Read only; stream project evidence to the Mac."""
import csv, gzip, hashlib, io, json, re, sys, tarfile
from pathlib import Path

root = Path('/storage9920/home/tinghao.xia')
runs = root/'abrefine_rna_runs'
old = root/'Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348'
old_ns = root/'Code_Flow_matching/evaluation/phase0_stereo_diagnosis/ost_no_stereo'
evidence = {'sha256':{}, 'errors':{}, 'cache':{}, 'logs':{}}
def get(path):
    try:
        assert root in path.resolve().parents
        data = path.read_bytes()
        evidence['sha256'][str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
        return data
    except (OSError,AssertionError) as e:
        evidence['errors'][str(path)]=str(e)
        return None

def pack(name, data):
    entry=tarfile.TarInfo(name)
    entry.size=len(data)
    arc.addfile(entry,io.BytesIO(data))

def summary(path):
    data=get(path)
    if data is not None:
        evidence['logs'][str(path.relative_to(runs))]=json.loads(data)

def check_cache(folder,pid,m,split):
    rec={}
    for fn in ('standard','no_stereo'):
        path=folder/'ost_cache'/pid/m/(fn+'.json')
        if split=='test67' and m in ('input','abrefine_epoch06','v3_epoch49') and not path.is_file():
            path=old/'ost'/ 'test'/pid/m/'standard.json' if fn=='standard' else old_ns/'test'/pid/(m+'.json')
        raw=get(path)
        if not raw: continue
        j=json.loads(raw)
        rec[fn+'_status']=j.get('status')
        if fn=='standard':
            for k in ('lddt','tm_score','oligo_gdtts','rmsd','chain_mapping','residue_number_alignment','aln'):
                rec[k]=j.get(k)
            for k in ('model_clashes','model_bad_angles','model_bad_bonds'):
                rec[k]=len(j[k]) if isinstance(j.get(k),list) else None
            if pid=='9C6J' and m=='abrefine_2step':
                pack('9C6J_2step_standard.json',raw)
        else:
            rec['lddt_ns']=j.get('lddt')
    return rec

with tarfile.open(mode='w|gz',fileobj=sys.stdout.buffer) as arc:
    get(runs/'phase3_r1_6A_geom_only_10ep/best_ost.pt')
    idx=json.loads(get(root/'data_manifests/train_pt_index.json'))
    evidence['index']={k:idx[k] for k in ('num_pdbs','total_decoys')}
    evidence['index']['records']=[(r['pdb_id'],r['length'],r['num_decoys'],len(r['pts'])) for r in idx['pdbs']]
    evidence['index']['distinct_paths']=len({p for r in idx['pdbs'] for p in r['pts']})
    for path in sorted(runs.glob("phase[234]_*/metrics_history.json")):
        get(path)
        get(path.parent/'config.json')
    model=runs/'phase3_r1_6A_geom_only_10ep'
    evidence['selected_config']={k:v for k,v in json.loads(get(model/'config.json')).items()
                                  if k in ('train_index','seed','max_radius','representation','epochs','use_confidence','use_rnafm')}
    pack('val6.tsv',get(model/'ost_eval_ep06/per_target.tsv'))
    for f in ('test_frozen.tsv','val_clean.tsv','foldbench_15.tsv'):
        get(root/'data_manifests'/f)
    for f in ('qrnas_test_frozen_runtime.tsv','test_frozen_inf_baseline.tsv'):
        get(root/'reports/phase6_prep'/f)
    get(root/'reports/phase5/eval_test_frozen_clean65/per_target.tsv')
    for split,sub,rep in [('test67','phase5_test_frozen','eval_test_frozen_67'),('fb15','phase5_foldbench_15','eval_foldbench_15')]:
        base=runs/sub
        folder=root/'reports/phase5'/rep
        table=get(folder/'per_target.tsv')
        if not table: raise RuntimeError(str(folder))
        rows=list(csv.DictReader(io.StringIO(table.decode()),delimiter='\t'))
        for f in sorted(base.glob('*/*summary.json')):
            if f.name in ('relax_summary.json','infer_summary.json'): summary(f)
        for r in rows:
            pid,m=r['pdb_id'],r['model']
            assert re.fullmatch('[A-Z0-9]{4}',pid) and re.fullmatch('[A-Za-z0-9_]+',m)
            key='/'.join((split,pid,m))
            evidence['cache'][key]=check_cache(folder,pid,m,split)
            if split=='fb15':
                sources={m:base/m/(pid+'.cif')} if m!='input' else {k:base/'structures'/pid/(k+'.cif') for k in ('input','native')}
                for method,path in sources.items():
                    raw=get(path)
                    if raw: pack('fb/'+method+'/'+pid+'.cif',raw)
            if m in ('input','v3_epoch49','abrefine_epoch06'): continue
            if split=='test67' and m in ('raw_openmm','abrefine_1step','abrefine_2step','abrefine_1step_openmm'):
                data=get(base/m/(pid+'.cif'))
                if data: pack('cif/'+m+'/'+pid+'.cif',data)
        print('read',split,len(rows),file=sys.stderr)
    pack('evidence.json',json.dumps(evidence,ensure_ascii=False).encode())
