import unittest

import numpy as np

from tan.structure import diagnose, h0_merges, peer_recall


class StructureTests(unittest.TestCase):
    def test_path_has_three_finite_deaths_and_one_survivor(self):
        x = np.array([0, 1, 4, 6])
        merges, deaths = h0_merges(np.abs(x[:, None] - x))
        np.testing.assert_array_equal(deaths, [1, 2, 3])
        np.testing.assert_array_equal(merges, [
            [0, 1, 3, 3], [1, 0, 3, 3], [3, 3, 0, 2], [3, 3, 2, 0],
        ])

    def test_zero_and_equal_edges_are_permutation_equivariant(self):
        x = np.array([0, 0, 1, 2])
        d = np.abs(x[:, None] - x)
        order = np.ix_([2, 0, 3, 1], [2, 0, 3, 1])
        full, deaths = h0_merges(d)
        shuffled, shuffled_deaths = h0_merges(d[order])
        np.testing.assert_array_equal(deaths, [0, 1, 1])
        np.testing.assert_array_equal(shuffled_deaths, deaths)
        np.testing.assert_array_equal(shuffled, full[order])

    def test_cutoff_ties_do_not_reveal_order_or_include_self(self):
        labels = [0, 0, 1, 1]
        self.assertAlmostEqual(peer_recall(np.zeros((4, 4)), labels, 1), 1 / 3)
        self.assertAlmostEqual(peer_recall(np.zeros((4, 4)), labels, 2), 2 / 3)
        x = np.array([0, 1, 10, 11])
        self.assertEqual(peer_recall(np.abs(x[:, None] - x), labels, 1), 1)

    def test_seeded_controls_and_sizes(self):
        report = diagnose([16, 32], trials=2)
        self.assertEqual(report, diagnose([16, 32], trials=2))
        self.assertEqual(len(report["results"]), 4)
        for row in report["results"]:
            scores = row["recall_mean"]
            self.assertTrue(all(0 <= v <= 1 for v in scores.values()))
            for name in ("euclidean", "h0_merge"):
                self.assertAlmostEqual(scores[name], scores[name + "_shuffled_order"])
            self.assertGreater(scores["adjacent"], scores["adjacent_shuffled_order"])

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            h0_merges([[0, 1], [2, 0]])
        with self.assertRaises(ValueError):
            diagnose([19])
        with self.assertRaises(ValueError):
            diagnose([16], trials=0)


if __name__ == "__main__":
    unittest.main()
