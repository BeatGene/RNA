import unittest
from abrefine_rna.scripts.build_official_splits import check_vs_train, levenshtein_sim


def record(name, sequence):
    return dict(pdb_id=name, sequence=sequence, length=len(sequence), protenix_seed=0,
                protenix_sample=0, pre_refinement_aligned_rmsd=0, sample_pt='')


class ReviewTests(unittest.TestCase):
    def test_substring_outside_best_alignment(self):
        s = 'ACGU' * 3
        query = {'q': record('q', s)}
        train = {'a': record('a', s[:6]+'AAAA'+s[6:]),
                 'b': record('b', s+'G'*7), 'c': record('c', 'U'*7+s)}
        r, = check_vs_train(query, train)
        self.assertEqual(r['best_train_pdb'], 'a')
        self.assertEqual(r['substring_pdbs'], 'b,c')
        self.assertEqual(r['overlap_reason'], 'exact_substring_cov>=0.60')

    def test_length_and_coverage(self):
        for q,t in [('ACGU','ACGUAUU'), ('A'*12, 'A'*21)]:
            r, = check_vs_train({'q':record('q',q)}, {'t':record('t',t)})
            self.assertFalse(r['is_overlap'])
        self.assertEqual(levenshtein_sim('AA','CCCCCC'),0)
