"""CPU checks for the fixed-budget ParaSet reconstruction."""
import random
import unittest

import numpy as np
import torch

import h4_paraset as ps


def fixtures():
    rng = np.random.default_rng(937)
    rows = []
    for n in (7, 1, 4, 6, 2, 3):
        v = rng.standard_normal((n + 1, 16), dtype=np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        y = (np.arange(n) < min(3, n)).astype(np.float32)
        rows.append(dict(q=v[0], p=v[1:], y=y, groups=[np.flatnonzero(y).tolist()]))
    return rows


class ParaSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def test_quality_order_and_hinge(self):
        groups = [(0, 1), (0, 1, 2), (0,), (1, 2), (2,), (2, 3), (1,)]
        self.assertEqual(ps.levels(groups), [0, 1, 2, 3, 4, 4, 2])
        ranks = torch.tensor([[0, 1, 2, 2, -1]])
        scores = torch.tensor([[0., .1, .2, -.4, 50.]], requires_grad=True)
        # Gold losses (.2, .3, 0), adjacent losses (.2, .2, 0).
        loss = ps.ranking_loss(scores, ranks, .8)
        self.assertAlmostEqual(loss.item(), .5 + .8 * .4, places=6)
        loss.backward()
        self.assertTrue(scores.grad.isfinite().all())
        self.assertEqual(scores.grad[0, -1], 0)

    def test_perturbations_and_in_batch_negatives(self):
        groups = ps.contrasts([2, 3], [0, 1], random.Random(1))
        self.assertEqual(groups[0], (2, 3))
        self.assertEqual(len(groups), len(set(groups)))
        self.assertIn((0, 2, 3), groups)
        self.assertIn((2,), groups)
        self.assertTrue(any(len(set(s) & {2, 3}) == 1 and len(s) == 2 for s in groups))
        rows = fixtures()[:2]
        _, p, sets, ranks = ps._training_batch(rows, random.Random(1), "cpu")
        self.assertTrue((sets[0] >= 7).any())
        self.assertEqual(ranks[0, 0], 0)
        torch.testing.assert_close(p[0, 7], torch.from_numpy(rows[1]["p"][0]))
        # A shared gold passage cannot be used as a negative.
        rows[1]["p"][0] = rows[0]["p"][0]
        _, _, sets, _ = ps._training_batch(rows, random.Random(1), "cpu")
        self.assertFalse((sets[0] >= 7).any())

    def test_cached_attention_and_padding(self):
        torch.manual_seed(7)
        model = ps.ParaSet(16)
        q, p = ps._inputs(fixtures()[:1], "cpu")
        scores = model.score(model.cache(q, p), torch.tensor([[[1, 3, -1], [3, 1, -1]]]))
        # Explicit attention over just the query and the selected two passages.
        x = model.norm(torch.cat((q, p[0, [1, 3]])))
        k, v = model.kv(x).reshape(3, 2, 8, 2).unbind(1)
        cls = model.query(model.norm(model.cls)).view(8, 2)
        weights = torch.einsum("hd,thd->ht", cls, k).div(2**.5).softmax(-1)
        h = model.out(torch.einsum("ht,thd->hd", weights, v).flatten()) + model.cls
        expected = model.readout(h + model.ff(h))
        torch.testing.assert_close(scores, expected.expand_as(scores))
        scores.sum().backward()
        self.assertTrue(all(a.grad is not None and a.grad.isfinite().all() for a in model.parameters()))

    def test_fixed_beam_size_and_no_duplicate_trajectories(self):
        self.assertEqual(ps._expand([(0,), (1,)], 3), [(0, 1), (0, 2), (1, 2)])
        torch.manual_seed(42)
        model = ps.ParaSet(16)
        rows = fixtures()
        full, proposals = ps.predict(model, rows, 3, return_proposals=True)
        self.assertEqual(proposals.shape, (len(rows), 10, 3))
        np.testing.assert_array_equal(proposals[1, 0], [0, -1, -1])
        self.assertTrue(np.all(proposals[1, 1:] == -1))
        single = np.concatenate([ps.predict(model, [r], 3) for r in rows])
        np.testing.assert_array_equal(full, single)
        q, p = ps._inputs(rows[:1], "cpu")
        beam = [()]
        for _ in range(3):
            candidates = ps._expand(beam, 7)
            def score(s):
                sub = p[:, list(s)]
                ids = torch.arange(len(s)).view(1, 1, -1)
                return model.score(model.cache(q, sub), ids).item()
            beam = sorted(candidates, key=score, reverse=True)[:2]
        self.assertEqual(set(np.argsort(-full[:7])[:3]), set(beam[0]))
        self.assertEqual(tuple(proposals[0, 0]), beam[0])

    def test_inference_does_not_read_labels(self):
        rows = fixtures()
        rows[0]["groups"] = []
        inputs = [dict(q=r["q"], p=r["p"]) for r in rows]
        scores, meta = ps.fit_and_predict("qasper", rows, inputs, epochs=2)
        self.assertEqual(len(meta["losses"]), 2)
        self.assertEqual(meta["budget"], 3)
        self.assertFalse(meta["setce"])
        model, _ = ps.train("qasper", rows, epochs=2)
        np.testing.assert_array_equal(ps.predict(model, rows, 3), scores)
        self.assertEqual(len(scores), sum(len(r["p"]) for r in rows))
        self.assertTrue(np.isfinite(scores).all())

    def test_invalid_training_labels(self):
        bad = fixtures()[0]
        bad["groups"] = [[0, 3]]
        with self.assertRaises(ValueError):
            ps._reference(bad, random.Random(1))


if __name__ == "__main__":
    unittest.main()
