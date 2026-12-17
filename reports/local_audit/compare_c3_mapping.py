"""Test a sequence-alignment hypothesis against archived 2.8 results, not an OST invocation.
Use historical sequence labels at positions with the five RNA backbone atoms.
Free end gaps, canonical match +5, mismatch -4, linear gap -4.
Tie priority diagonal / skip reference / skip prediction chosen on 9C6J.
All targets use the same rule. Also test removal of a leading native GTP for C3 only.
This second hypothesis was chosen after examining the seven discrepant inputs.
Neither calculation invokes OST or proves which alignment OST used.
"""
import json
from provenance import OLD, OUT, read, save, rmsd, atoms


def align(pred_ids, ref_ids, seq):
    n, m = len(pred_ids), len(ref_ids)
    prev = [0] * (m + 1)
    trace = [bytearray(m + 1) for _ in range(n + 1)]
    for i, pos in enumerate(pred_ids, 1):
        row = [0] * (m + 1)
        for j, ref in enumerate(ref_ids, 1):
            diagonal = prev[j-1] + (5 if seq[pos-1] == seq[ref-1] else -4)
            skip_ref = row[j-1] - (0 if i == n else 4)
            skip_pred = prev[j] - (0 if j == m else 4)
            best = row[j] = max(diagonal, skip_ref, skip_pred)
            trace[i][j] = 0 if diagonal == best else (1 if skip_ref == best else 2)
        prev = row
    ans = []
    i, j = n, m
    while i and j:
        step = trace[i][j]
        if step == 0:
            ans.append((pred_ids[i-1], ref_ids[j-1]))
        if step != 1:
            i -= 1
        if step != 2:
            j -= 1
    return ans[::-1]


def backbone_ids(a):
    return sorted(set.intersection(*[{int(i) for i, atom in a if atom == name}
                   for name in ("O5'", "C5'", "C4'", "C3'", "O3'")]))


def measure(x, y, pairs):
    ids = {str(i): str(j) for i, j in pairs}
    mapped = {(ids[i], a): pos for (i, a), pos in x.items() if i in ids}
    keys = mapped.keys() & y.keys()
    return rmsd(mapped, y, [k for k in keys if k[1] == "C3'"]), rmsd(mapped, y, keys), len(keys)


def leading_gtp(path, chain):
    tags = {}
    with path.open() as f:
        for line in f:
            if line.startswith('_atom_site.'):
                tags[line.split()[0][11:]] = len(tags)
            if line.startswith(('ATOM ', 'HETATM ')):
                row = line.split()
                if row[tags['label_asym_id']] == chain and row[tags['label_seq_id']] == '1':
                    return row[tags['label_comp_id']] == 'GTP'
    return False


def main():
    viewer = json.loads((OLD/'viewer_manifest.json').read_text())['targets']
    archive = {(r['pdb_id'], r['model']):r for r in read(OUT/'coordinates.tsv')}
    output = []
    for t in viewer:
        if t['split'] != 'test':
            continue
        pid = t['pdb_id']
        path = OLD/'structures/test'/pid
        x = atoms(path/'input.cif', t['predicted_chain_id'])
        y = atoms(path/'native.cif', t['native_label_chain_id'])
        seq = t['sequence']
        pred, ref = backbone_ids(x), backbone_ids(y)
        pairs = align(pred, ref, seq)
        skip = leading_gtp(path/'native.cif', t['native_label_chain_id'])
        alt_pairs = [(i,j) for i,j in pairs if not (skip and j==1)]
        if pid == '9C6J':
            save('9C6J_pairs.tsv', [dict(predicted=i, native=j, pred_base=seq[i-1],
                 native_base=seq[j-1], same_position=int(i==j)) for i,j in pairs])
        for model in ['input','v3_epoch49','abrefine_epoch06']:
            if model != 'input':
                x = atoms(path/(model+'.cif'), t['predicted_chain_id'])
            c, a, count = measure(x, y, pairs)
            alt = measure(x, y, alt_pairs)[0] if skip else c
            r = archive[pid, model]
            output.append(dict(pdb_id=pid,model=model,ref_backbone=len(ref),pairs=len(pairs),
                shifted=sum(i != j for i,j in pairs),c3_fixed=r['c3_calc'],
                c3_sequence=round(c,7),c3_report=r['c3_report'],aa_sequence=round(a,7),
                aa_report=r['aa_report'],heavy_atoms=count,reported_count=r['reported_count'],
                exclude_initial_gtp=int(skip),c3_filtered=round(alt,7),
                c3_filtered_match=int(abs(alt-float(r['c3_report']))<=0.0005001),
                c3_match=int(abs(c-float(r['c3_report']))<=0.0005001),
                aa_match=int(abs(a-float(r['aa_report']))<1e-6)))
    save('sequence_alignment_check.tsv', output)
    for m in ['input','v3_epoch49','abrefine_epoch06']:
        rr = [r for r in output if r['model']==m]
        print(m,len(rr),'C3 matches',sum(r['c3_match'] for r in rr),'AA matches',sum(r['aa_match'] for r in rr))
        print('after testing leading native GTP exclusion',sum(r['c3_filtered_match'] for r in rr))
        if m=='input':
            print('C3 differences', [r['pdb_id'] for r in rr if not r['c3_match']])


if __name__ == '__main__':
    main()
