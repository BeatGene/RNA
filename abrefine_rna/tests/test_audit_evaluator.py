import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from abrefine_rna.evaluation import evaluate_suite as ev


class EvaluatorAudit(unittest.TestCase):
    def test_joint_fit_and_missing_alignment(self):
        rec = {'chain_mapping': {'A':'B','B':'A'},
               'aln': ['>reference:B\nA\n>model:A\nA', '>reference:A\nU\n>model:B\nU']}
        def extract(path, chain, strict):
            self.assertTrue(strict)
            z = 0 if chain == 'A' else (2 if path == 'model' else 6)
            return [{'P':[0,1,z], 'O':[1,0,z], 'C':[0,0,z]}]
        with patch.object(ev, '_extract_chain_residues_cif', extract):
            x,y = ev.aligned_coordinates('model','ref',rec)
            self.assertEqual(x.shape, (6,3))
            self.assertGreater(ev.kabsch_rmsd_fp64(x,y), 1)
            self.assertIsNone(ev.aligned_coordinates('model','ref',{}))
            rec['aln'][1] = '>reference:A\nUU\n>model:B\nUU'
            self.assertIsNone(ev.aligned_coordinates('model','ref',rec))
            rec['aln'].pop()
            self.assertIsNone(ev.aligned_coordinates('model','ref',rec))

    def test_no_stale_score(self):
        with TemporaryDirectory() as temp:
            d=Path(temp)
            m,n,o=d/'m',d/'n',d/'o.json'
            m.write_text('a')
            n.write_text('b')
            def run(cmd,**kwargs):
                Path(cmd[cmd.index('-o')+1]).write_text(json.dumps({'status':'SUCCESS','lddt':0.4}))
                return ev.subprocess.CompletedProcess(cmd,0)
            with patch.object(ev.subprocess,'run',side_effect=run) as mock:
                for _ in range(2):
                    ev.run_ost_command('ost',m,n,o,[])
                self.assertEqual(mock.call_count,1)
                m.write_text('updated')
                self.assertIsNone(ev._read_explicit_cache(o,m,n,'ost',[]))
                ev.run_ost_command('ost',m,n,o,[])
                ev.run_ost_command('ost',m,n,o,['--lddt'])
                self.assertEqual(mock.call_count,3)

    def test_no_missing_as_zero(self):
        with TemporaryDirectory() as tmp, patch.object(ev,'run_ost_command',return_value={'lddt':0.5}):
            d=Path(tmp)
            r=ev.score_one_structure('ost',d/'m',d/'n',d)
            self.assertIsNone(r['n_clashes'])
            r.update(pdb_id='a')
            b=dict(r,pdb_id='b',n_clashes=0,n_bad_bonds=2,n_bad_angles=0)
            rows=ev.summarize_group([r,b],{'a':r,'b':b},'sample','all')
            self.assertEqual(rows[0]['n_stereo_scored'],1)
            self.assertEqual(rows[0]['n_any_violation'],1)
