"""Small examples for the proposal ceiling and recovery counts."""
import unittest
import numpy as np

from analyze_selection import any_complete, coverage


class CoverageTest(unittest.TestCase):
    def test_no_union_across_proposals(self):
        self.assertFalse(any_complete([[0, 2]], [[0, 1], [1, 2]]))
        self.assertTrue(any_complete([[0, 1], [2, 3]], [[2, 3, -1]]))
        self.assertFalse(any_complete([], [[0, 1]]))

    def test_counts_exclude_ineligible(self):
        labels = [{"groups": [[0, 1]]}]*3 + [{"groups": []}]
        sets = [[[0, 1]], [[1, 0]], [[0, 2]], [[0, 1]]]
        first = np.array([100, 0, 0, np.nan])
        selected = np.array([0, 100, 0, np.nan])
        self.assertEqual(coverage(labels, sets, first, selected),
                         dict(eligible=3, feasible=2, first=1, selected=1,
                              recovered=1, lost=1))

    def test_impossible_winner(self):
        yes = np.array([100])
        with self.assertRaises(ValueError):
            coverage([{"groups": [[0, 1]]}], [[[0, 2]]], yes, yes)


if __name__ == "__main__":
    unittest.main()
