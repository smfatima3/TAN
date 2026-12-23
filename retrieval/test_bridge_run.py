"""Tiny offline end-to-end checks for the revised TAN learner and evaluator."""
import json
import math
import unittest

import numpy as np
import torch

from bridge_run import make_batches, train_one, evaluate


DIM = 8


def fixture(pid, n, gold, groups=(), singleton=False):
    rng = np.random.default_rng(100 + pid + n)
    vectors = rng.normal(size=(n + 1, DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    q, p = vectors[0], vectors[1:]
    x = rng.normal(size=(n, 12)).astype(np.float32)
    x[:, 10] = p @ q
    x[:, 11] = x[:, 10] - x[:, 10].mean()
    y = np.zeros(n, dtype=np.float32)
    y[list(gold)] = 1
    pos = np.arange(n)
    topic = np.full(n, -1, dtype=np.int64)
    for i in pos:
        order = np.argsort(abs(pos-i), kind="stable")
        if len(order) > 3:
            topic[i] = order[-1]
    return dict(x=x, q=q, p=p, topic=topic, y=y, groups=list(groups),
                singleton=singleton, pid=pid)


class TestBridgeRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def fit(self, rows, mode, epochs=1):
        batches = make_batches(rows, device="cpu", batch=2)
        self.assertEqual(len(batches), (len(rows)+1)//2)
        model, losses = train_one(batches, DIM, mode, 42, epochs=epochs, device="cpu")
        self.assertEqual(len(losses), epochs)
        self.assertTrue(all(math.isfinite(v) for v in losses))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        return model, batches, losses

    def check_records(self, records, rows):
        json.dumps(records, allow_nan=False)
        self.assertEqual(len(records), len(rows))
        self.assertEqual(sorted(r["qid"] for r in records), list(range(len(rows))))
        for r in records:
            row = rows[r["qid"]]
            y = row["y"]
            n = len(y)
            order = r["order"]
            gold = set(np.flatnonzero(y))
            self.assertEqual(r["seed"], 42)
            self.assertEqual((r["pid"], r["n"]), (row["pid"], n))
            self.assertEqual(r["singleton"], row["singleton"])
            self.assertEqual(set(r["gold"]), gold)
            self.assertEqual(len(order), min(n, 10))
            self.assertEqual(len(set(order)), len(order))
            self.assertTrue(set(order) <= set(range(n)))
            top = set(order[:3])
            hits = len(gold & top)
            self.assertAlmostEqual(r["f1"], 2*hits/(len(gold)+len(top)), places=6)
            self.assertAlmostEqual(r["recall"], hits/len(gold), places=6)
            dcg = sum(1/math.log2(i+2) for i, j in enumerate(order) if j in gold)
            ideal = sum(1/math.log2(i+2) for i in range(min(10, len(gold))))
            self.assertAlmostEqual(r["ndcg"], dcg/ideal, places=6)
            if row["groups"]:
                self.assertEqual(r["complete"], int(any(set(g) <= top for g in row["groups"])))
                self.assertTrue(0 <= r["edge"] <= 1)
            else:
                self.assertIsNone(r["complete"])
                self.assertIsNone(r["edge"])

    def test_no_pairs_and_singleton_documents(self):
        # No eligible pair in the entire fit. A zero auxiliary denominator must be safe.
        rows = [fixture(7, 1, [0], singleton=True), fixture(9, 2, [0, 1], singleton=True),
                fixture(4, 1, [0], singleton=True)]
        model, batches, _ = self.fit(rows, "tan")
        records = evaluate(model, batches, rows, 42)
        self.check_records(records, rows)
        self.assertTrue(all(r["f1"] == 1 and r["mode"] == "tan" for r in records))

    def test_paired_training_padding_and_metrics(self):
        # Unsorted lengths, repeated paper IDs, separate answers and a singleton alternative.
        rows = [fixture(7, 13, [0, 4, 8, 12], [(0, 4), (8, 12)], True),
                fixture(2, 1, [0], singleton=True),
                fixture(3, 2, [0, 1], [(0, 1)]),
                fixture(7, 13, [1, 2, 3], [(1, 2, 3)]),
                fixture(1, 3, [0, 2], [(0, 2)])]
        for mode in ("self", "local", "knn", "mix", "tan"):
            with self.subTest(mode=mode):
                model, batches, _ = self.fit(rows, mode)
                records = evaluate(model, batches, rows, 42)
                self.check_records(records, rows)
                self.assertTrue(all(r["mode"] == mode for r in records))
                for r in records:
                    if mode == "self" and r["complete"] is not None:
                        self.assertEqual(r["edge"], 0)
                    if r["n"] in (2, 3):
                        self.assertEqual(r["complete"], 1)
                        self.assertEqual(r["edge"], int(mode != "self"))
                if mode == "tan":
                    swapped = evaluate(model, batches, rows, 42, override="self")
                    self.check_records(swapped, rows)
                    self.assertTrue(all(r["edge"] == 0 for r in swapped if r["complete"] is not None))

    def test_seed_reproduction_and_no_gold_features(self):
        rows = [fixture(1, 6, [0, 1], [(0, 1)]), fixture(2, 5, [0], singleton=True)]
        a, batches, loss_a = self.fit(rows, "tan", epochs=2)
        b, _, loss_b = self.fit(rows, "tan", epochs=2)
        np.testing.assert_allclose(loss_a, loss_b, rtol=1e-6)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(pa, pb)
        alternate = [fixture(1, 6, [4], singleton=True), fixture(2, 5, [1, 4], [(1, 4)])]
        def ranked(records):
            return {r["qid"]: r["order"] for r in records}
        before = ranked(evaluate(a, batches, rows, 42))
        after = ranked(evaluate(a, make_batches(alternate, batch=2), alternate, 42))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
