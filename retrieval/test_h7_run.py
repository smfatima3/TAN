"""Synthetic checks of the shared-logit comparator."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import load_file
import torch

import h7_run as h
from test_h5_model import rows


class TestH7(unittest.TestCase):
    def test_incoming_pool(self):
        v = torch.tensor([[[1., 4.], [3., 8.], [0., 15.]]], requires_grad=True)
        idx = torch.tensor([[[2, 1], [2, 0], [1, 0]]])
        mask = torch.tensor([[[True, True], [True, True], [True, False]]])
        z = h.pool_incoming(v, idx, mask)
        torch.testing.assert_close(z, torch.tensor([[[2., 2.], [2., 8.], [2., 0.]]]))
        z.sum().backward()
        torch.testing.assert_close(v.grad, mask.float())

    def test_fit(self):
        self.assertEqual(len(set(h.JOBS)), 25)
        h.configure()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ds, mode in (('musique', 'pooled'), ('hotpot', 'pooled'), ('hotpot', 'lexical')):
                r = rows(ds)
                train, val = (h.prev.batches(ds, r, 'cpu', t) for t in (True, False))
                job = (ds, mode, 42)
                stats = h.fit(root, *job, train, val, r, 'cpu')
                self.assertEqual(len(stats['losses']), 6)
                self.assertNotIn(job, h.pending(root))
                path = h.prev.prefix(root, *job)
                model = h.ranker(16, mode).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 sum(p.numel() for p in h.h5.Ranker(16, 'learned1').parameters()))
                model.load_state_dict(load_file(str(path.with_suffix('.safetensors'))))
                pred = h.evaluate(model, val, r)
                with np.load(path.with_suffix('.npz')) as saved:
                    np.testing.assert_array_equal(pred['scores'], saved['scores'])
                inputs = val[0][1]
                out = model(*inputs)
                if mode == 'pooled':
                    base = h.h5.Ranker(16, 'learned1').eval()
                    base.load_state_dict(model.state_dict())
                    normal = base(*inputs)
                    torch.testing.assert_close(normal['base'], out['base'])
                    for i in range(len(out['base'])):
                        for j in range(out['base'].size(1)):
                            reach = (inputs[-2][i] == j) & out['live'][i]
                            if not reach.any():
                                continue
                            same = out['edge_logits'][i][reach]
                            orig = normal['edge_logits'][i][reach]
                            torch.testing.assert_close(orig.mean().expand_as(same), same)
                    out['logits'][:, 0].sum().backward()
                    self.assertGreater(float(model.sender[0].weight.grad.abs().sum()), 0)
                else:
                    torch.testing.assert_close(out['weights'], h.h5.masked_prob(
                        h.baseline.affinity(inputs[-1]), out['live']))


if __name__ == '__main__':
    unittest.main()
