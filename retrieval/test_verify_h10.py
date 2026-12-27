"""Offline checks for H10 replay and reader alignment."""
import unittest

import numpy as np
import torch

import h10_run
import verify_h10 as audit
from test_verify_h9 import fixture as h9_fixture


def fixture():
    labels, graph, scores, valid = h9_fixture()
    rng = np.random.default_rng(342)
    scores["seeds"] = np.array(audit.SEEDS)
    del scores["ce"], scores["adapted"]
    for e in audit.ENCODERS:
        for a in audit.ARMS:
            scores[e + "_" + a] = rng.normal(size=(len(audit.SEEDS), *valid.shape))
    for row in labels:
        row["order"].reverse()
    return labels, graph, scores, valid


class TestAudit(unittest.TestCase):
    def test_archive_shape_and_compact_vectors(self):
        labels, graph, scores, valid = fixture()
        np.testing.assert_equal(audit.validate(labels, graph, scores), valid)
        sparse = dict(graph, qi=graph["qi"] * 9 + 3, pi=graph["pi"] * 9 + 3)
        ids = np.unique(np.r_[sparse["qi"], sparse["pi"]])
        dense = audit.compact(sparse, ids)
        for field in ("pi", "qi"):
            np.testing.assert_equal(dense[field], graph[field])
        with self.assertRaises(ValueError):
            audit.compact(sparse, ids[::-1])
        with self.assertRaises(ValueError):
            audit.validate(labels, graph, dict(scores, seeds=scores["seeds"][::-1]))
        with self.assertRaises(ValueError):
            audit.validate(labels, graph, dict(scores, bge_temperature=scores["bge_temperature"][:-1]))
        broken = graph["edges"].copy()
        broken[0, 1] = broken[0, 0]
        with self.assertRaises(ValueError):
            audit.validate(labels, dict(graph, edges=broken, topic=broken[:, :3]), scores)

    @torch.inference_mode()
    def test_recompute_each_arm(self):
        _, graph, _, valid = fixture()
        rng = np.random.default_rng(252)
        vectors = rng.normal(size=(int(valid.sum()) + len(valid), 384)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        _, args = next(audit.inputs(graph, vectors, valid))
        for arm in audit.ARMS:
            torch.manual_seed(42)
            net = audit.ranker(384, arm).eval()
            if arm == "temperature":
                net.temp_head.weight[0, 0] = 1.25
                net.temp_head.weight[0, -1] = .6
            out = net(*args)
            checks = audit.independent(net, arm, out, args)
            self.assertTrue(all(v < 1e-5 for k, v in checks.items() if k.endswith("_error")))
            if arm == "temperature":
                self.assertGreater(checks["neighbor_pairs"], 0)
                self.assertGreater(checks["tau_max"], checks["tau_min"])
                out["temperature"][0, 0] = 0.
                with self.assertRaises(ValueError):
                    audit.independent(net, arm, out, args)

    def test_no_reversal_or_broken_tie(self):
        shared = np.array([[1., 1., 3., 0.]])
        live = np.array([[True, True, True, False]])
        edge = shared / 2
        prob = np.array([[.2, .2, .6, 0.]])
        self.assertEqual(audit._check_order(shared, edge, prob, live), 3)
        with self.assertRaises(ValueError):
            audit._check_order(shared, -edge, prob, live)
        prob[0, 0] += .01
        with self.assertRaises(ValueError):
            audit._check_order(shared, edge, prob, live)

    def test_input_order_and_reader_metrics(self):
        labels, _, scores, valid = fixture()
        scores["mini_tan"][0] = 0.  # Resolve this entire fit by stable order.
        scores["yesno"] = np.array([True, False, False, False])
        pairs = audit.reader_pairs(scores, labels, valid)
        np.testing.assert_equal(pairs, h10_run.reader_indices(scores, labels))
        np.testing.assert_equal(pairs[0, 0], [3, 2])
        np.testing.assert_equal(pairs[-1, 0], [2, 0])
        key = np.arange(len(valid)) + 10 * (pairs[..., 0] + 10 * pairs[..., 1])
        _, idx = np.unique(key, return_inverse=True)
        idx = idx.reshape(key.shape)
        unique = int(idx.max() + 1)
        metrics = np.column_stack([np.zeros(unique), np.arange(unique) % 100])
        scores["qa"] = metrics[idx]
        reader = dict(yesno=scores["yesno"], top2=pairs, index=idx,
                      metrics=scores["qa"], unique_metrics=metrics)
        meta = dict(shape=pairs.shape, unique=unique)
        info = audit.check_reader(scores, pairs, reader, meta)
        self.assertTrue(info["order_verified"])
        self.assertEqual(info["unique_reader_requests"], unique)
        self.assertLess(info["unique"], info["requests"])
        for changed in (dict(top2=pairs[..., ::-1]), dict(index=idx[:, ::-1]),
                        dict(yesno=~scores["yesno"]), dict(metrics=scores["qa"] + .01)):
            with self.assertRaises(ValueError):
                audit.check_reader(scores, pairs, dict(reader, **changed), meta)


if __name__ == "__main__":
    unittest.main()
