"""Join stereo-filtered alignments to scores by hashes, not only by target name."""
import json
from statistics import mean
from tabulate import out,cache,read,write

rows=[json.loads(l[7:]) for l in (cache/'stereo.log').open() if l.startswith('RESULT ')]
assert len(rows)==69*6+67*14
index={(r['split'],r['pid'],r['method']):r for r in rows}
assert len(index)==len(rows)
# Initial replay assumed a nonempty alignment. Accept a replacement only
# from the separate rerun of the two legacy methods on identical CIFs.
if any('error' in r for r in rows):
    rerun=[json.loads(l[7:]) for l in (cache/'legacy.log').open() if l.startswith('RESULT ')]
    assert len(rerun)==134
    for r in rerun:
        key=r['split'],r['pid'],r['method']
        prev=index[key]
        assert r['model_sha']==prev['model_sha'] and r['ost_sha']==prev['ost_sha']
        if 'error' in prev:
            assert 'expected 1, got 0' in prev['error'] and r['stereo_pairs']==r['lddt']==0
            index[key]=r
        else: assert prev==r
checked=[]
for split in ['val','test']:
    for s in read(out/(split+'_scores.tsv')):
        r=index[split,s['pid'],s['method']]
        assert not r.get('error') and r['mismatch']==0, r
        assert r['model_sha']==s['model_sha'] and r['ost_sha']==s['ost_sha']
        assert abs(r['lddt']-float(s['lddt']))<1e-7
        checked.append({k:r[k] for k in ('split','pid','method','stereo_pairs','mismatch',
                                          'lddt','default_lddt','default_shifted')})
assert len(checked)==len(rows)
for m in ['input','ep06','ep08']:
    sample=[r for r in checked if r['split']=='val' and r['method']==m]
    print(m,'old mean',mean(r['default_lddt'] for r in sample),'new mean',mean(r['lddt'] for r in sample),
          'shifted',sum(r['default_shifted']>0 for r in sample),
          'max shift',max((r['default_shifted'],r['pid']) for r in sample))
for r in read(out.parent/'epoch6.tsv'):
    new=index['val',r['pdb'],'input' if r['model']=='input' else 'ep06']
    assert abs(new['default_lddt']-float(r['remote_lddt']))<0.000501,(r,new)
print('No stereo pairs',sum(r['stereo_pairs']==0 for r in checked))
write('stereo_pairs.tsv',checked)
print('Verified',len(rows),'rows,',sum(r['stereo_pairs'] for r in checked),'pairs.')
