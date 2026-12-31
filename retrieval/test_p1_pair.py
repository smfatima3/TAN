"""Small synthetic checks for the CPU-only pair scorer."""
import io
import itertools
import unittest
import numpy as np
import p1_pair as pair


def toy(n=64):
    rng = np.random.default_rng(73)
    x = rng.random((n, 6, 27), dtype=np.float32)
    link = rng.random((n, 6, 6, 12), dtype=np.float32)
    valid = np.arange(6) < rng.integers(3, 7, (n, 1))
    y = np.zeros((n, 6), dtype=bool)
    for b, mask in enumerate(valid):
        a, c = rng.choice(np.flatnonzero(mask), 2, replace=False)
        y[b, [a, c]] = True
        link[b, :, :, 0] = 0.
        link[b, a, c, 0] = 1.
    return x, link, valid, y


class PairTest(unittest.TestCase):
    def test_uniform_and_padding(self):
        mask = np.array([[1, 1, 1, 1], [1, 0, 0, 1]], bool)
        y = np.array([[1, 1, 0, 0], [1, 0, 0, 1]], bool)
        scores = np.zeros((2, 6))
        scores[1, [0, 1, 3, 4, 5]] = 1000
        (joint, full, cond), grad = pair._loss_grad(scores, mask, y)
        self.assertAlmostEqual(full, np.log(6)/2)
        self.assertAlmostEqual(cond, np.log(3)/2)
        self.assertAlmostEqual(joint, (full+cond)/2)
        self.assertFalse(grad[1].any())

    def test_reference_and_gradient(self):
        _, _, valid, y = toy(3)
        s = np.random.default_rng(211).normal(size=(3, 15))
        losses, grad = pair._loss_grad(s, valid, y)
        expected = []
        pairs = list(itertools.combinations(range(6), 2))
        for m, truth, row in zip(valid, y, s):
            gold = tuple(np.flatnonzero(truth))
            live = {p: val for p, val in zip(pairs, row) if m[p[0]] and m[p[1]]}
            full = np.log(sum(np.exp(v) for v in live.values())) - live[gold]
            cond = np.mean([np.log(sum(np.exp(v) for p, v in live.items() if anchor in p))
                            for anchor in gold]) - live[gold]
            expected.append([(full+cond)/2, full, cond])
        np.testing.assert_allclose(losses, np.mean(expected, 0), atol=1e-10)
        for index in np.ndindex(s.shape):
            epsilon = np.zeros_like(s)
            epsilon[index] = 1e-5
            plus = pair._loss_grad(s+epsilon, valid, y)[0][0]
            minus = pair._loss_grad(s-epsilon, valid, y)[0][0]
            self.assertAlmostEqual((plus-minus)/2e-5, grad[index], places=7)

    def test_inference(self):
        x, link, valid, y = toy()
        model = pair.fit(x, link, valid, y)
        self.assertLess(model["losses"][-1], model["losses"][0])
        result = pair.predict(model, x, link, valid)
        np.testing.assert_array_equal(result, result.swapaxes(1, 2))
        i, j = np.triu_indices(6, 1)
        self.assertTrue(np.isneginf(result[:, np.arange(6), np.arange(6)]).all())
        self.assertTrue(np.isfinite(result[:, i, j]).sum() == (valid[:, i] & valid[:, j]).sum())
        x[~valid] = np.nan
        link[~(valid[..., None] & valid[:, None])] = np.nan
        perm = [5, 3, 0, 1, 4, 2]
        score = pair.predict(model, x[:, perm], link[:, perm][:, :, perm], valid[:, perm])
        np.testing.assert_allclose(score, result[:, perm][:, :, perm], atol=1e-5)
        saved = io.BytesIO()
        np.savez(saved, **model)
        saved.seek(0)
        with np.load(saved, allow_pickle=False) as checkpoint:
            np.testing.assert_array_equal(pair.predict(dict(checkpoint), x, link, valid), result)

    def test_malformed_gold(self):
        x, link, valid, y = toy(3)
        y[1] = False
        with self.assertRaises(ValueError):
            pair.fit(x, link, valid, y)


if __name__ == "__main__":
    unittest.main()
