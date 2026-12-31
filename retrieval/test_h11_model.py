"""Independent invariants for the two nested temperature controls."""
import math
import unittest

import torch

from h11_model import ranker
from h10_model import ranker as original
from test_h10_model import batch


class TestScope(unittest.TestCase):
    def test_counts_initialization_and_loss(self):
        _, inputs, *_ = batch()
        for arm, size in [('global', 29506), ('question', 29519)]:
            self.assertEqual(sum(p.numel() for p in ranker(384, arm).parameters()), size)
            torch.manual_seed(211)
            ctrl = ranker(16, arm)
            state = torch.get_rng_state()
            torch.manual_seed(211)
            ref = original(16, 'weighted')
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            for k, p in ref.named_parameters():
                self.assertTrue(torch.equal(p, ctrl.state_dict()[k]), k)
            out = ctrl(*inputs)
            for k, value in ref(*inputs).items():
                self.assertTrue(torch.equal(out[k], value), k)
            self.assertTrue((out['temperature'] == 1.).all())
        with self.assertRaises(ValueError):
            ranker(16, 'source')

    def test_scope_permutation_and_padding(self):
        x = torch.zeros(2, 4, 12, requires_grad=True)
        b = torch.tensor([[2., 4., 3., 1.], [-8., 4., 3., 7.]], requires_grad=True)
        mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        with torch.no_grad():
            x[:, :, 0] = torch.tensor([[0., .2, .4, .6], [.7, .9, 40., -4.]])
        for arm in ('global', 'question'):
            net = ranker(16, arm)
            with torch.no_grad():
                if arm == 'global':
                    net.log_scale.fill_(.5)
                else:
                    net.temp_head.weight[0, 0] = 1.
                    net.temp_head.weight[0, 12] = -.125
            tau = net.source_temperature(x, b, mask)
            self.assertTrue((tau[~mask] == 1.).all())
            self.assertTrue((tau[mask] >= .25).all() and (tau[mask] <= 4.).all())
            self.assertEqual(float(tau[0].detach().std()), 0.)
            self.assertEqual(bool(tau[0, 0] == tau[1, 0]), arm == 'global')
            for i, n in enumerate((4, 2)):
                arg = .5 if arm == 'global' else (.3+.125*1.5/4 if i == 0 else .8+.125)
                self.assertAlmostEqual(tau[i, 0].item(), 4**math.tanh(arg), places=5)
                t = net.source_temperature(x[i:i+1, :n], b[i:i+1, :n], mask[i:i+1, :n])
                torch.testing.assert_close(t[0], tau[i, :n])
            for perm in ([1, 0, 2, 3], [2, 1, 3, 0]):
                torch.testing.assert_close(net.source_temperature(x[:,perm], b[:,perm], mask[:,perm]),
                                           tau[:,perm])
            tau.sum().backward()
            self.assertIsNone(b.grad)
            self.assertIsNone(x.grad)
            head = net.log_scale if arm == 'global' else net.temp_head.weight
            self.assertTrue(head.grad.abs().sum().item() > 0.)

    def test_nested_non_unit_equivalence(self):
        _, inputs, *_ = batch()
        results = []
        for arm in ('global', 'question', 'temperature'):
            torch.manual_seed(73)
            m = original(16, arm) if arm == 'temperature' else ranker(16, arm)
            with torch.no_grad():
                if arm == 'global':
                    m.log_scale.fill_(-.9)
                else:
                    m.temp_head.bias.fill_(-.9)
                results.append(m(*inputs))
        for key in ('temperature','edge_logits','weights','base','shared','logits'):
            for out in results[1:]:
                torch.testing.assert_close(out[key], results[0][key])
