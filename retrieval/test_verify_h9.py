"""Synthetic holdout archive checks for independent CPU replay."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

import h5_data
import h5_run
import h6_run
import h8_run
import verify_h9 as audit


def fixture():
    rng = np.random.default_rng(8)
    labels, rows = [], []
    lengths = np.array([4, 10, 6, 8])
    for i, n in enumerate(lengths.tolist()):
        gold = [1, n-1]
        labels.append(dict(n=n, gold=gold, groups=[gold], singleton=False, hops=2,
                           order=list(range(n)), qid=str(i), pid=i, cluster=str(i//2)))
        topic = (np.arange(n)[:, None] + np.arange(1, 4)) % n
        edges, attributes = h5_data.graph(topic, rng.random((n, n, 8), dtype=np.float32))
        base = rng.random((n, 10), dtype=np.float32)
        base[:, 4:6] = 0.
        rows.append(dict(base=base, y=np.isin(np.arange(n), gold).astype(np.float32),
                         topic=topic, edges=edges, attributes=attributes))
    graph = dict(lengths=lengths, pi=np.arange(lengths.sum()), qi=lengths.sum()+np.arange(4),
                 **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    valid = np.arange(10) < lengths[:, None]
    y = np.zeros_like(valid)
    y[valid] = graph["y"]
    scores = dict(y=y, lengths=lengths, cluster=np.array([0, 0, 1, 1]),
                  clean=np.array([True, True, False, False]), seeds=audit.SEEDS)
    for key in ("trees", "ce", "adapted"):
        scores[key] = rng.random(y.shape)
    for enc in audit.ENCODERS:
        for arm in audit.ARMS:
            scores[enc + "_" + arm] = np.zeros((len(audit.SEEDS), *y.shape))
    return labels, graph, scores, valid


class TestReplay(unittest.TestCase):
    def test_changes_by_cutoff(self):
        valid = np.arange(10)[None, :] < 5
        gold = np.isin(np.arange(10)[None, :], [0, 1])
        original = np.array([[6., 5., 4., 3., 2., 99., 99., 99., 99., 99.]])
        for a, b, expected in [(0, 1, (0, 0, 0, 0)), (1, 2, (1, 0, 1, 0)),
                               (2, 4, (0, 1, 0, 0)), (1, 4, (1, 1, 1, 1))]:
            cpu = original.copy()
            cpu[:, [a, b]] = cpu[:, [b, a]]
            row = audit.differences(original, cpu, valid, gold)
            self.assertEqual(row["order_changes"], 1)
            keys = ("top2_set_changes", "top4_set_changes", "complete2_changes", "complete4_changes")
            self.assertEqual(tuple(row[k] for k in keys), expected)

    def test_reject_bad_graph_and_misaligned_reference(self):
        labels, graph, scores, mask = fixture()
        np.testing.assert_array_equal(audit.validate(labels, graph, scores), mask)
        for key, index, value in [("y", (0, 0), True), ("cluster", 1, 1),
                                  ("adapted", (0, 0), np.nan), ("bge_tan", (1, 0, 0), np.inf)]:
            changed = scores[key].copy()
            changed[index] = value
            with self.assertRaises(ValueError):
                audit.validate(labels, graph, dict(scores, **{key: changed}))
        edges = graph["edges"].copy()
        edges[0, 3] = 0
        with self.assertRaises(ValueError):
            audit.validate(labels, dict(graph, edges=edges), scores)
        labels[0]["gold"] = [1, 2]
        with self.assertRaises(ValueError):
            audit.validate(labels, graph, scores)
        with self.assertRaises(ValueError):
            next(audit.inputs(graph, np.zeros((50, 384), np.float32), mask))

    def test_twenty_checkpoint_roundtrip(self):
        labels, graph, scores, valid = fixture()
        rng = np.random.default_rng(72)
        with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            folder = Path(temp)
            (folder/"holdout.json").write_text(json.dumps(labels), encoding="utf-8")
            np.savez(folder/"holdout.npz", **graph)
            (folder/"checkpoints").mkdir()
            hidden = rng.normal(size=(*valid.shape, 384)).astype(np.float16)
            coef = rng.normal(size=(1, 384))
            scores["adapted"] = hidden.astype(float) @ coef[0] + .15
            np.save(folder/"hidden_holdout.npy", hidden)
            np.savez(folder/"head.npz", coef=coef, intercept=np.array([.15]))
            for enc in audit.ENCODERS:
                vecs = rng.normal(size=(32, 384)).astype(np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                np.save(folder/(enc+".npy"), vecs)
                # Use the study's loader and sorted evaluation batches for
                # the test reference only. Verification uses neither.
                rows = h5_data.load(folder, "holdout", vecs)
                val = h5_run.batches("musique", rows, "cpu", False)
                for arm in audit.ARMS:
                    key = enc + "_" + arm
                    for i, seed in enumerate(audit.SEEDS):
                        torch.manual_seed(int(rng.integers(10000000)))
                        net = (h6_run.ranker(384, "learned1") if arm == "tan"
                               else h8_run.Weighted(384)).eval()
                        save_file(net.state_dict(), str(folder/"checkpoints"/f"{key}_{seed}.safetensors"))
                        scores[key][i, valid] = h6_run.evaluate(net, val, rows)["scores"]
            np.savez(folder/"scores.npz", **scores)
            result = audit.verify(folder)
            self.assertTrue(result["within_tolerance"])
            self.assertLess(result["adapted_head"]["max_score_error"], 1e-10)
            self.assertLess(result["maxima"]["max_score_error"], 1e-5)
            self.assertEqual(result["question_model_pairs"], 80)
            self.assertFalse(any(result["changes"].values()))
            scores["mini_tan"][0, 0, 0] += 1.
            np.savez(folder/"scores.npz", **scores)
            self.assertFalse(audit.verify(folder)["within_tolerance"])


if __name__ == "__main__":
    unittest.main()
