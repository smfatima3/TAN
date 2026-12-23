import unittest

import numpy as np

from h5_paths import coverage
from h5_ties import cosine, tied


class TestPaths(unittest.TestCase):
    def test_scalar_ties_cannot_replace_a_higher_scoring_neighbor(self):
        sim = cosine(["red", "red", "red", "red", "blue"])
        np.fill_diagonal(sim, -np.inf)
        links = np.argsort(-sim, axis=1)[:, :3].copy()
        self.assertEqual(tied(sim, links[:, ::-1]), 0.)
        links[0, 2] = 4
        with self.assertRaisesRegex(ValueError, "not a tied"):
            tied(sim, links)

    def test_directed_paths_and_random_sampling(self):
        # Each source connects to the next six nodes in a cycle.
        edges = (np.arange(10)[:, None]+np.arange(1, 7)) % 10
        rng = np.random.default_rng(21)
        a, b, c = coverage(edges, [[2, 1, 0, 3]], rng)
        self.assertTrue(a and b and c.all())
        # 0 and 5 can reach one another through the new links, not the first three.
        # Each endpoint has 6 possibilities for the 3 random extras.
        # P(at least one direction) = 1 - (1 - 3/6)^2.
        a, b, c = coverage(edges, [[5, 0]], rng, draws=4096)
        self.assertFalse(a)
        self.assertTrue(b)
        self.assertAlmostEqual(c.mean(), .75, delta=.025)
        a, b, c = coverage(edges, [[5, 0], [0, 1]], rng)
        self.assertTrue(a and b and c.all())

    def test_no_path(self):
        edges = (np.arange(20)[:, None]+np.arange(1, 7)) % 20
        a, b, _ = coverage(edges, [[0, 9, 10]], np.random.default_rng(1))
        self.assertFalse(a or b)
        edges[5, 3] = 5
        with self.assertRaises(ValueError):
            coverage(edges, [[0, 1]], np.random.default_rng(1))
