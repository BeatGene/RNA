"""Compare archived CIF coordinates, pre-project reports and sequence inventories."""
from recheck import *
import ast
import re

def atoms(path,chain):
    """Local files use one atom per line. Match polymer by label_seq_id and atom name."""
    tags = {}
    chains = defaultdict(dict)
    for line in path.open():
        if line.startswith('_atom_site.'):
            tags[line.split()[0][11:]]=len(tags)
        if not line.startswith(('ATOM ','HETATM ')):
            continue
        row = line.split()
        def get(k):
            return row[tags[k]].strip('"')
        if get('label_seq_id') in ('.','?') or get('type_symbol') in ('H','D'):
            continue
        if 'pdbx_PDB_model_num' in tags and get('pdbx_PDB_model_num')!='1':
            continue
        if get('label_alt_id') not in ('.','?','A','1'): continue
        k = get('label_seq_id'),get('label_atom_id')
        chains[get('label_asym_id')].setdefault(k,[float(get('Cartn_'+x)) for x in 'xyz'])
    assert chain in chains, (path,chain)
    return chains[chain]

def rmsd(x,y,keys):
    if not keys: return math.nan
    p,q = [np.array([t[k] for k in sorted(keys)]) for t in [x,y]]
    p -= p.mean(axis=0)
    q -= q.mean(axis=0)
    u,s,vh = np.linalg.svd(p.T @ q)
    if np.linalg.det(u @ vh)<0: u[:,-1]*=-1
    return np.linalg.norm(p @ u @ vh-q)/np.sqrt(len(p))

def coordinates():
    baseline={(r['pdb_id'],r['model']):r for f in (R/'phase0').glob('eval*/per_target.tsv') for r in read(f)}
    original=list(read(OLD/'paired_metrics.tsv'))
    for r in original:
        for which in ('before','after'):
            m=Path(r[which+'_structure']).stem
            ref = baseline[r['pdb_id'],m]
            for k in ('lddt','tm_score','gdt_ts','c3_rmsd'):
                assert float(ref[k])==float(r[which+'_'+k+('_a' if k=='c3_rmsd' else '')])
    print('old rows checked',len(original))
    viewer = {r['pdb_id']:r for r in json.loads((OLD/'viewer_manifest.json').read_text())['targets']}
    rows=[]
    for split in ('val','test'):
        for folder in sorted((OLD/'structures'/split).iterdir()):
            if not folder.is_dir(): continue
            v = viewer[folder.name]
            assert all(t['native_label_seq_id'] in (None,t['predicted_label_seq_id']) for t in v['residue_mapping'])
            y=atoms(folder/'native.cif',v['native_label_chain_id'])
            for m in ('input','v3_epoch49','abrefine_epoch06'):
                x=atoms(folder/(m+'.cif'),v['predicted_chain_id'])
                match = x.keys() & y.keys()
                a=rmsd(x,y,match)
                c=rmsd(x,y,[k for k in match if k[1]=="C3'"])
                r=baseline[folder.name,m]
                rows.append(dict(split=split,pdb_id=folder.name,model=m,matched=len(match),
                                 reported_count=r['matched_heavy_atoms'],aa_calc=round(a,9),
                                 aa_report=r['all_atom_rmsd'],c3_calc=round(c,9),c3_report=r['c3_rmsd'],
                                 aa_agree=int(abs(a-float(r['all_atom_rmsd']))<1e-6),
                                 c3_agree=int(abs(c-float(r['c3_rmsd']))<0.000501)))
    save('coordinates.tsv',rows)
    for split in ['val','test']:
        rr=[r for r in rows if r['split']==split]
        print(split,len(rr),'AA, C3, count match',sum(r['aa_agree'] for r in rr),sum(r['c3_agree'] for r in rr),
              sum(r['matched']==int(r['reported_count']) for r in rr))
        print('AA differences',sorted({r['pdb_id'] for r in rr if not r['aa_agree']}))

def sequences():
    pt=next(ROOT.glob('Code/pipeline_reports/DATA_PT_GENERATION/V2/*AUDIT*/combined_pt_log/manifest.tsv'))
    train=Counter()
    ranks=defaultdict(list)
    for r in read(pt):
        if r['split']=='train':
            train[r['pdb_id']]+=1
        elif r['ranking_score']:
            ranks[r['pdb_id']].append(float(r['ranking_score']))
    seq=defaultdict(list)
    for r in read(META/'entity_metadata.tsv'):
        seq[r['PDB_ID']].append(r['SEQUENCE'].upper().replace('T','U'))
    test={r['pdb_id'] for r in read(D/'test_frozen.tsv')}
    val={r['pdb_id'] for r in read(D/'val_clean.tsv')}
    fb={r['pdb_id'] for r in read(D/'foldbench_15.tsv')}
    print('train IDs, entries',len(train),sum(train.values()),'train ID overlap',train.keys()&(test|val|fb))
    print('sequence multiplicities',Counter(len(seq[i]) for i in set(train)|test|val|fb))
    viewer = {r['pdb_id']:r for r in json.loads((OLD/'viewer_manifest.json').read_text())['targets']}
    manifest = {r['pdb_id']:r for split in ('test_frozen','val_clean','val_overlap') for r in read(D/(split+'.tsv'))}
    assert set(viewer)==set(manifest)
    for i,r in viewer.items():
        assert r['sequence']==seq[i][0]
        assert str(r['seed'])==manifest[i]['protenix_seed'] and str(r['sample'])==manifest[i]['protenix_sample']
        if i in ranks: assert abs(max(ranks[i])-r['ranking_score'])<1e-6
    print('no previous ranking',set(viewer)-set(ranks))
    matches=[]
    for i in sorted(test|val|fb):
        for j in sorted(set(train)|test|val):
            if i==j or (i in test|val and j in test|val): continue
            for a in seq[i]:
                for b in seq[j]:
                    if min(len(a),len(b))/max(len(a),len(b))>=.6 and (a in b or b in a):
                        matches.append(dict(query=i,other=j,other_set='train' if j in train else 'test' if j in test else 'val',
                                            query_len=len(a),other_len=len(b),equal=a==b,query_in_other=a in b))
    print('containment at >=60% length ratio',matches)
    save('containment.tsv',matches)
    for i in ('4FAU','4DS6','6T3S'):
        print(i,'offset',seq[i][0].find(seq['9G4I'][0]))
    for r in read(META/'final_manifest.tsv'):
        if r['PDB_ID'] in fb-test: print(r['PDB_ID'],r['RELEASE_DATE'],r['FINAL_STATUS'])

def training():
    gate=R/'phase1/smoke_r2_gate1'
    rows=list(read(gate/'smoke_r2_per_target.tsv'))
    data=json.loads((gate/'smoke_r2.json').read_text())
    for k in ('in_lddt','ref_lddt','in_c3_rmsd','ref_c3_rmsd','in_aa_rmsd','ref_aa_rmsd'):
        assert abs(st.mean(float(r[k]) for r in rows)-data[k+'_mean'])<=.000050001
    log = gate.with_suffix('.log').read_text()
    for r in data['history']:
        assert r==ast.literal_eval(re.search(r'\[R2 step +'+str(r['step'])+r'\] (.+)',log)[1])
    print('smoke samples, logged steps',len(rows),len(data['history']))
    logs=sorted(R.glob('phase[23]/runs_metrics/*.json'))+sorted(R.glob('phase4/*history.json'))
    entries=0
    for f in logs:
        records=json.loads(f.read_text())
        entries+=len(records)
        for i,r in enumerate(records,1):
            assert r['epoch']==i
            if abs(r['samples']/r['ep_sec']-r['samp_per_sec'])>.05+0.05*r['samp_per_sec']/r['ep_sec']: print('check speed',f.name,i,r['samples'],r['ep_sec'],r['samp_per_sec'])
    a=json.loads(next((R/'phase3/runs_metrics').glob('*10ep.json')).read_text())
    b=json.loads((R/'phase4/geom_only_10ep_metrics_history.json').read_text())
    print('histories, epochs (including repeated prefix)',len(logs),entries,'prefix',len(a),a==b[:len(a)],'best',max((r.get('ost_lddt',0),r['epoch']) for r in b))
    print('samples seen',sum(r['samples'] for r in b))

def templates():
    folder = ROOT/'abrefine_rna/templates'
    c,e=[json.loads((folder/('rna_'+k+'_templates.json')).read_text()) for k in ['ccd','ideal']]
    j=json.loads((R/'phase6_prep/ccd_vs_empirical_template_audit.json').read_text())
    for k,v in j['direct_template_rmsd_a'].items():
        if k.startswith('base_'):
            x,y = [t['bases'][k[-1]] for t in (c,e)]
        elif 'ribose' in k:
            a,b = k.split('_c',1)
            x,y = [t[a]['c'+b] for t in (c,e)]
        else:
            x,y = [t[k] for t in (c,e)]
        assert abs(rmsd(x['coords'],y['coords'],list(range(len(x['coords']))))-v)<0.0000051
    print('template comparisons',len(j['direct_template_rmsd_a']))

if __name__=='__main__':
    templates()
    sequences()
    training()
    coordinates()
