"""Synthetic tests for the fit-only Phase 1 teacher."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import p1_model
import p1_pair
import p3_teacher as t


def example(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 10, 27), dtype=np.float32)
    link = rng.random((n, 10, 10, 12), dtype=np.float32)
    valid = np.arange(10) < rng.integers(4, 11, size=(n, 1))
    y = np.zeros_like(valid)
    best = np.argsort(-np.where(valid, x[..., 2]+x[..., 3], -1.))[:, :2]
    y[np.arange(n)[:, None], best] = True
    return x, link, valid, y


class TeacherTests(unittest.TestCase):
    def test_match_and_replay(self):
        models = t.fit(*example(72, 41))
        x, links, valid, _ = example(13, 87)
        pred = t.predict(models, x, links, valid)
        score = pred["teacher"]
        self.assertEqual(score.dtype, np.float32)
        self.assertEqual(pred["tree"].dtype, np.float32)
        allowed = valid[:, :, None] & valid[:, None, :] & ~np.eye(10, dtype=bool)
        self.assertTrue((score[~allowed] == t.PAD).all())
        self.assertTrue((pred["tree"][~valid] == t.PAD).all())
        i, a, j = np.nonzero(allowed)
        features = p1_model.design(x, links, i, a, j, True)
        c = p1_model.tree_logits(p1_model.pack_forest(models["conditional"]), features)
        p = p1_pair.predict(models["pair"], x, links, valid)
        np.testing.assert_allclose(score[i, a, j], (2*c+p[i, a, j])/3, atol=1e-6)
        # Request only the first tree choice, independently of gold labels.
        anchors = np.arange(10) == pred["tree"].argmax(1)[:, None]
        part = t.predict(models, x, links, valid, anchors)["teacher"]
        np.testing.assert_array_equal(part[anchors], score[anchors])
        self.assertTrue((part[~anchors] == t.PAD).all())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"weights.npz"
            t.save(models, path)
            other = t.predict(t.load(path), x, links, valid)
            for k in pred:
                np.testing.assert_allclose(pred[k], other[k], rtol=0., atol=1e-6)

    def test_invalid(self):
        x, links, valid, y = example(6, 52)
        y[0] = False
        with self.assertRaises(ValueError):
            t.fit(x, links, valid, y)


if __name__ == "__main__":
    unittest.main()
