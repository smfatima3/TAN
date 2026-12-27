"""In-memory checks of the fresh holdout. No network or GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import h9_data as data


def example(uid, pool="ABCDE"):
    return {"id": uid, "question": "The author of book "+uid+" lived where?",
            "context": {"title": list(pool),
                        "sentences": [["The writer "+s+".", " Another sentence."] for s in pool]},
            "supporting_facts": {"title": [pool[0], pool[1], pool[1]]}}


class HoldoutTest(unittest.TestCase):
    def setUp(self):
        self.dev = [example("dev-ID")]
        self.train = [example(str(i)) for i in range(20)]
        self.train.append(example("short", "AB"))
        self.train.append(dict(self.train[0], id="repeated", question=self.dev[0]["question"].upper()))
        self.enterContext(patch.object(data.hp, "N_TRAIN", 6))
        self.enterContext(patch.object(data.hp, "SIZES", {"train": len(self.train), "validation": 1}))
        self.enterContext(patch.object(data.hp, "obtain"))
        self.enterContext(patch.object(data, "N_HOLDOUT", 4))
        self.enterContext(patch.object(data.hp, "stream", self.stream))

    def stream(self, cache, split, selected=None):
        for row in (self.train if split == "train" else self.dev):
            if selected is None or row["id"] in selected:
                yield row

    def test_sampling(self):
        expected = data.hp.select(self.train, {data.hp.canonical(self.dev[0]["question"])}, 6)[0]
        fit, held, _, info = data.select(None)
        self.assertEqual(fit, expected)
        self.assertEqual(held, set(sorted({str(i) for i in range(20)}-fit,
                                         key=lambda k: data.tree.hashed("TAN-h9-holdout-1\0"+k))[:4]))
        self.assertEqual(info["holdout_eligible"], 14)
        # Block all questions in the fit group, including case/whitespace aliases.
        same = self.train[int(next(iter(fit)))]["question"].upper()
        self.train[int(next(iter(held)))]["question"] = " "+same+"   "
        self.train.reverse()
        train, revised, _, info = data.select(None)
        self.assertEqual(fit, train)
        self.assertEqual(info["additional_fit_question_duplicates_removed"], 1)
        self.assertEqual(len(revised & held), 3)

    def test_bad_alignment(self):
        index, item = {}, example("a")
        row = data.hp.row_for(item, 0, lambda text: index.setdefault(text, len(index)))
        row["y"] = 1-row["y"]
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            data.aligned(item, row, index)

    def test_tree_and_grid(self):
        fit, held, _, _ = data.select(None)
        shown = [int(k) for k in sorted(held)]
        self.train[shown[0]] = example(str(shown[0]), "WXYZ")
        # Same normalized question for two eligible holdout IDs.
        self.train[shown[2]]["question"] = self.train[shown[1]]["question"].upper()
        with self.assertRaisesRegex(ValueError, "differ from H6"):
            data.build(None)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(data, "FIT_DIGESTS", unittest.mock.ANY):
                texts, groups = data.prepare(root)
            self.assertEqual([r["qid"] for r in groups["train"]],
                             [r["id"] for r in self.train if r["id"] in fit])
            with np.load(root/"targets.npz", allow_pickle=False) as z:
                self.assertEqual(z["y"].shape, (4, 10))
                self.assertEqual(z["clean"].sum(), 1)
                self.assertEqual(len(set(z["cluster"])), 3)
                for i, row in enumerate(groups["holdout"]):
                    n = z["lengths"][i]
                    self.assertEqual(texts[row["qi"]], self.train[int(row["qid"])]["question"])
                    self.assertEqual(z["clean"][i], n == 4)
                    np.testing.assert_array_equal(z["y"][i, :n], row["y"])
                    self.assertFalse(z["y"][i, n:].any())
                    self.assertFalse(z["trees"][i, n:].any())
            summary = (root/"split.json").read_text()
            self.assertNotIn("The author", summary)
            self.assertNotIn("dev-ID", summary)
            self.assertEqual(json.loads(summary)["targets_sha256"], data.tree.digest(root/"targets.npz"))


if __name__ == "__main__":
    unittest.main()
