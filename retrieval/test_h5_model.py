"""Architectural invariants of the matched transfer experiment."""
import itertools
import unittest

import numpy as np
import torch

import h5_data as data
import h5_model as model
import h5_run as run
from verify_h5 import forward_reference
from h3_model import Ranker as H3


def rows(ds):
    rng = np.random.default_rng(31)
    out = []
    for n in (7, 9, 12):
        # No ties. Original local route on QASPER and three pool neighbors on MuSiQue.
        q = rng.normal(size=16).astype(np.float32)
        p = rng.normal(size=(n, 16)).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        x = rng.normal(size=(n, 12)).astype(np.float32)
        x[:, 4:6] = 0.
        pos = np.arange(n)
        if ds == "qasper":
            topic = (pos+n//2) % n
            gold = [1, 3, 5]
        else:
            topic = (pos[:, None]+np.arange(1, 4)) % n
            gold = [0, 2, 4, 6]
        f = rng.random((n, n, 8), dtype=np.float32)
        edges, attrs = data.graph(topic, f)
        out.append(dict(x=x, q=q, p=p, topic=topic, edges=edges, attributes=attrs,
                        y=np.isin(pos, gold).astype(np.float32), groups=[gold]))
    return out


class TestTransfer(unittest.TestCase):
    def test_chain_and_termination(self):
        # A uniform walk starting at 0 on 0--1--2--3 has one possible path.
        t = torch.tensor([[[0., 1., 0., 0.], [.5, 0., .5, 0.],
                           [0., .5, 0., .5], [0., 0., 1., 0.]]])
        p = torch.tensor([[1., 0., 0., 0.]])
        for i, stage in enumerate(model.propagate(p, t)):
            torch.testing.assert_close(stage, torch.eye(4)[i+1:i+2])
        for t in (torch.zeros(1, 2, 2), torch.tensor([[[0., 1.], [1., 0.]]])):
            steps = model.propagate(p[:, :2], t)
            self.assertTrue(all(torch.equal(step, steps[0]) for step in steps))
            self.assertEqual(float(steps[-1].sum()), 1.)

    def test_enumerate_paths(self):
        rng = np.random.default_rng(23)
        prob = rng.dirichlet(np.ones(5))
        t = rng.random((5, 5))
        np.fill_diagonal(t, 0.)
        t /= t.sum(1, keepdims=True)
        stages = model.propagate(torch.tensor(prob)[None], torch.tensor(t)[None])
        for depth, stage in enumerate(stages, 1):
            truth = np.zeros(5)
            for path in itertools.product(range(5), repeat=depth+1):
                value = prob[path[0]]
                for k, (i, j) in enumerate(zip(path, path[1:])):
                    if k and path[k-1] == j:
                        value = 0.
                        break
                    value *= t[i, j] / (1. - (t[i, path[k-1]] if k else 0.))
                truth[path[-1]] += value
            np.testing.assert_allclose(stage[0], truth, atol=1e-12)

    def test_control_identity_and_gradients(self):
        for ds in data.DATASETS:
            _, args, *_ = run.batches(ds, rows(ds), "cpu", False)[0]
            for m in model.MODES:
                torch.manual_seed(34)
                net = model.Ranker(16, m).eval()
                out = net(*args, diagnostics=True)
                self.assertTrue(torch.equal(out["logits"], out[m]))
                original = H3(16, "mix").eval()
                original.load_state_dict(net.reader.state_dict(), strict=True)
                expected = original(*args[:5])
                torch.testing.assert_close(out["base"], expected["logits"], atol=0, rtol=0)
                self.assertTrue(torch.equal(out["read_edges"], args[-2][..., :3]))
                self.assertEqual(len(out["visits"]), int(m[-1]))
                for stage in out["visits"]:
                    torch.testing.assert_close(stage.sum(1), torch.ones(len(stage)))
                    self.assertFalse(stage[~args[3]].any())
                out["logits"][:, 0].sum().backward()
                grads = [p.grad for p in net.sender.parameters() if p.grad is not None]
                self.assertEqual(bool(grads), m.startswith("learned"))
                if grads:
                    self.assertTrue(all(g.isfinite().all() for g in grads))
                    self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.)
                self.assertGreater(float(net.reader.read.weight.grad.abs().sum()), 0.)

    def test_equal_logits_reproduce_equal_transition(self):
        args = run.batches("musique", rows("musique"), "cpu", False)[0][1]
        net = model.Ranker(16, "learned3")
        with torch.no_grad():
            for p in net.sender.parameters():
                p.zero_()
        out = net(*args, diagnostics=True)
        for depth in ("1", "3"):
            torch.testing.assert_close(out["equal"+depth], out["learned"+depth])

    def test_no_label_use_and_reordering(self):
        pool = rows("musique")[-1:]
        args = run.batches("musique", pool, "cpu", False)[0][1]
        net = model.Ranker(16, "learned3").eval()
        expected = net(*args)["logits"]
        pool[0].update(y=1.-pool[0]["y"], groups=[], hops=999, answer="forbidden")
        after = run.batches("musique", pool, "cpu", False)[0][1]
        torch.testing.assert_close(net(*after)["logits"], expected, rtol=0, atol=0)
        x, q, p, mask, topic, edges, attrs = args
        perm = torch.randperm(x.size(1))
        inv = perm.argsort()
        out = net(x[:, perm], q, p[:, perm], mask[:, perm], inv[topic[:, perm]],
                  inv[edges[:, perm]], attrs[:, perm])
        torch.testing.assert_close(out["logits"], expected[:, perm], atol=2e-6, rtol=1e-5)

    def test_mixed_padding_and_bad_edges(self):
        for n in range(1, 7):
            pos = np.arange(n)
            topic = np.full((n, 3), -1, dtype=np.int64)
            for i in range(1, min(n, 4)):
                topic[:, i-1] = (pos+i) % n
            edges, attrs = data.graph(topic, np.zeros((n, n, 8)))
            self.assertTrue(np.all((edges >= 0).sum(1) == n-1))
            self.assertTrue(np.all(attrs[edges < 0] == 0))
        topic[0, 1] = topic[0, 0]
        with self.assertRaises(ValueError):
            data.graph(topic, np.zeros((n, n, 8)))

    def test_training_and_diagnostics(self):
        for ds in data.DATASETS:
            sample = rows(ds)
            train = run.batches(ds, sample, "cpu", True)
            val = run.batches(ds, sample, "cpu", False)
            for mode in model.MODES:
                net, hist, delta = run.train_one(ds, train, 16, mode, 42, "cpu", epochs=2)
                self.assertGreater(delta, 0.)
                self.assertTrue(np.isfinite(hist).all())
                pred = run.evaluate(net, val, sample)
                expected, error = forward_reference(
                    pred["base"], pred["edges"], pred["weights"], pred["lengths"])
                self.assertLess(error, 2e-6)
                for head in model.MODES:
                    np.testing.assert_allclose(pred[head], expected[head], rtol=0, atol=5e-5)
                np.testing.assert_array_equal(pred["scores"], pred[mode])
                self.assertFalse(np.allclose(pred["equal3"], pred["learned3"]))
                self.assertFalse(np.allclose(pred["learned3"], pred["learned1"]))


if __name__ == "__main__":
    unittest.main()
