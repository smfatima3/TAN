"""Synthetic checks of the two different passage-reuse exclusions."""
from hashlib import sha256
import json
import unittest

import numpy as np

from h6_overlap import ordered, scan


def item(labels, q):
    return dict(question=q, context=dict(title=list(labels), sentences=[["Body."]]*len(labels)),
                supporting_facts=dict(title=list(labels[:2])))


def inputs(rows):
    pairs = [[row["question"], ordered(row)[0]] for row in rows]
    text = "".join(json.dumps(pair, separators=(",", ":"))+"\n" for pair in pairs)
    return sha256(text.encode()).hexdigest()


class OverlapTest(unittest.TestCase):
    def setUp(self):
        train = [item("ABCD", "Training question?")]
        self.seen = set()
        scan(train, inputs(train), self.seen)
        self.rows = [item("DEFG", "Shared target?"), item("EFGA", "Shared distractor?"),
                     item("EFGH", "Unseen pool?")]
        self.grid = dict(lengths=np.full(3, 4), gold=np.concatenate([ordered(r)[1] for r in self.rows]))

    def test_subsets(self):
        actual = scan(self.rows, inputs(self.rows), self.seen, self.grid)
        np.testing.assert_array_equal(actual, [[False, True, True], [False, False, True]])

    def test_reject_permuted_questions_and_misplaced_labels(self):
        self.assertRaises(ValueError, scan, list(reversed(self.rows)), inputs(self.rows), self.seen)
        self.grid["gold"][0] ^= True
        self.assertRaises(ValueError, scan, self.rows, inputs(self.rows), self.seen, self.grid)


if __name__ == "__main__":
    unittest.main()
