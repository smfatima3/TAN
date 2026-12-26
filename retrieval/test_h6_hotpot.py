"""Offline HotpotQA adapter checks. No Hub download, encoder or GPU required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import h6_hotpot as hp
import h5_model
import h5_run


def item(uid="x", order="ABCDE", gold="AAB"):
    return {"id": uid, "question": "Where was writer "+uid+" born?",
            "context": {"title": list(order),
                        "sentences": [[f"Writer {s}.", " Another fact."] for s in order]},
            "supporting_facts": {"title": list(gold)}}


def make_row(example):
    index = {}
    row = hp.row_for(example, 0, lambda text: index.setdefault(text, len(index)))
    return row, list(index)


class HotpotTest(unittest.TestCase):
    def test_content_order_and_reference_isolation(self):
        row, texts = make_row(item())
        permuted, new_texts = make_row(item(order="EDCBA"))
        changed, _ = make_row(item(gold="CE"))
        self.assertEqual(texts, new_texts)
        self.assertEqual(row["groups"], permuted["groups"])
        self.assertNotEqual(row["groups"], changed["groups"])
        for field in ("pi", "qi", "base", "topic", "edges", "attributes"):
            np.testing.assert_array_equal(row[field], permuted[field])
            np.testing.assert_array_equal(row[field], changed[field])
        self.assertEqual(2, sum(row["y"]))
        np.testing.assert_array_equal(row["base"][:, 4:6], 0)

    def test_exact_labels_and_tiny_pools(self):
        for order, gold in (("AACBD", "AB"), ("ADEFC", "AB"), ("ABCDE", "aa"),
                            ("ABCDE", "ABC"), ("ABCDE", "Ab")):
            with self.assertRaises(ValueError):
                make_row(item(order=order, gold=gold))
        row, _ = make_row(item(order="BA"))
        self.assertEqual(row["groups"], [[0, 1]])
        np.testing.assert_array_equal(row["edges"][:, 1:], -1)

    def test_sampling_and_split_guard(self):
        rows = [item(str(i)) for i in range(12)]
        blocked = {hp.canonical(" WHERE was writer 3 BORN? ")}
        ids, _, _, excluded = hp.select(rows, blocked, 5)
        self.assertEqual(ids, hp.select(reversed(rows), blocked, 5)[0])
        self.assertNotIn("3", ids)
        self.assertEqual({"cross_split_question": 1}, excluded)
        with self.assertRaises(ValueError):
            hp.select([rows[0], rows[0]], blocked)
        with self.assertRaises(ValueError):
            hp.select([item(order="AB")], set(), count=1)

    def test_short_validation_pools(self):
        rows = []
        for order in ("AB", "ABC", "ABCD", "ABCDEFGHIJ"):
            r, _ = make_row(item(order=order))
            n = len(order)
            r.update(q=np.zeros(384, np.float32), p=np.zeros((n, 384), np.float32),
                     x=np.column_stack((r["base"], np.zeros((n, 2), np.float32))))
            rows.append(r)
        with patch.dict(hp.br.BATCH, hotpot=256):
            [(ids, inputs, *_)] = h5_run.batches("hotpot", rows, "cpu", False)
        self.assertEqual(len(ids), 4)
        with torch.no_grad():
            pred = h5_model.Ranker(384, "learned1").eval()(*inputs)
        self.assertTrue(torch.equal(pred["read_edges"], inputs[-2][..., :3]))
        self.assertTrue(torch.isfinite(pred["logits"]).all())


if __name__ == "__main__":
    unittest.main()
