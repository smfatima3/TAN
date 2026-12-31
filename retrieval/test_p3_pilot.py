"""Synthetic CPU integration coverage for the training-only pilot."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
import p3_pilot
from test_p3_teacher import example


class PilotTests(unittest.TestCase):
    def test_pilot(self):
        torch.set_num_threads(1)
        reports = {}
        for ds, n, v, pattern in (
                ('wiki', 180, 30, ['comparison']*8 + ['inference', 'compositional']),
                ('hotpot', 307, 37, ['bridge']*4 + ['comparison'])):
            arrays = example(n, seed=n)
            types = np.resize(np.array(pattern),n)
            with patch.object(p3_pilot.p3_teacher, 'fit',
                              wraps=p3_pilot.p3_teacher.fit) as fit:
                report = p3_pilot.check(arrays, types, v)
            fit.assert_called_once()
            for seen, orig in zip(fit.call_args.args, arrays):
                np.testing.assert_array_equal(seen, orig[:-v])
            self.assertEqual(report['valid'],v)
            self.assertEqual(report['train'],n-v)
            self.assertEqual(set(report['means']),set(p3_pilot.MODES))
            self.assertEqual(len(report['by_seed']),5)
            self.assertTrue(np.isfinite(report['teacher']).all())
            for mode in p3_pilot.MODES:
                values = np.asarray(report['by_seed'][mode])
                self.assertEqual(values.shape,(3,2))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(((values[:,0]>=0)&(values[:,0]<=100)).all())
                self.assertTrue((values[:,1]>=0).all())
                np.testing.assert_allclose(report['means'][mode], values.mean(0))
            print('Synthetic pilot', ds, report['teacher'], report['means'], flush=True)
            reports[ds] = report
        self.assertIsInstance(p3_pilot.decide(reports),bool)
        json.dumps(reports,allow_nan=False)


if __name__ == '__main__':
    unittest.main()
