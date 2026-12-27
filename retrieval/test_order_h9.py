"""Offline tests of the post hoc holdout checks."""
import unittest
import numpy as np

from order_h9 import completions, summarize, SEEDS
from support_budget import finish
from test_analyze_h9 import fixture


class TestOrder(unittest.TestCase):
    def setUp(self):
        self.s = fixture()
        self.ranks = np.tile([0, 2, 3, 1], (len(SEEDS), 4, 1))
        self.d = dict(seeds=np.array(SEEDS), source_sha256=np.zeros(32, np.uint8))
        self.c = dict(y=self.s["y"], lengths=self.s["lengths"], cluster=self.s["cluster"], **self.d)
        for enc in ("bge", "mini"):
            self.d[enc] = self.ranks.copy()
            self.d[enc+"_changes"] = np.ones(len(SEEDS), int)
            self.c[enc+"_FF"] = self.s[enc+"_tan"]
            self.c[enc+"_FS"] = self.s[enc+"_weighted"]

    def test_two_and_four(self):
        m = summarize(self.s, self.d, self.c, 20)["encoders"]["mini"]
        self.assertEqual(m["complete2"]["points"], 100.)
        self.assertEqual(m["complete4"]["points"], 0.)
        self.assertEqual(m["complete4"]["reordered_minus_weighted"]["points"], 75.)

    def test_reject_misalignment(self):
        self.c["cluster"] = self.c["cluster"][::-1]
        with self.assertRaises(ValueError):
            summarize(self.s, self.d, self.c, 20)

    def test_reject_padding_or_duplicates(self):
        for x in (-1, 2, 4):
            self.ranks[0, 0, 0] = x
            with self.assertRaises(ValueError):
                completions(self.ranks, self.s["y"], self.s["lengths"])

    def test_support_budget(self):
        scores = np.tile([4., 1., 2., 3., 2., 3., 4.], (len(SEEDS), 1))
        gold = np.array([1, 0, 1, 0, 0, 1, 1], bool)
        ranks = finish(scores, np.array([3, 4]), gold)
        np.testing.assert_array_equal(ranks, np.tile([2, 2], (len(SEEDS), 1)))
