"""Small offline regression tests for control replay and H10 comparisons."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import verify_h11 as audit
from test_verify_h10 import fixture


def control_fixture():
    labels, graph, old, valid = fixture()
    old["yesno"] = np.array([True, False, False, False])
    current = {k: old[k] for k in ("y", "cluster", "trees", "lengths", "clean", "seeds", "yesno")}
    for e in audit.ENCODERS:
        current[e + "_global"] = old[e + "_weighted"]
        current[e + "_question"] = old[e + "_temperature"]
    current["qa"] = np.zeros((len(audit.JOBS)+2, len(labels), 2))
    return labels, graph, old, current, valid


def model_inputs():
    _, graph, _, _, valid = control_fixture()
    rng = np.random.default_rng(563)
    table = rng.normal(size=(int(valid.sum())+len(valid), 384)).astype(np.float32)
    table /= np.linalg.norm(table, axis=1, keepdims=True)
    return next(audit.inputs(graph, table, valid))[1]


class TestControlReplay(unittest.TestCase):
    def test_compact_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp)
            old = new / "old"
            old.mkdir()
            source = old / "vectors.npz"
            source.write_bytes(b"data")
            with self.assertRaises(ValueError):
                audit.vector_path(new, old)
            meta = new / "reuse.json"
            meta.write_text(json.dumps({"vectors.npz": audit.digest(source)}))
            self.assertEqual(audit.vector_path(new, old), source)
            target = new / "vectors.npz"
            target.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                audit.vector_path(new, old)
            target.write_bytes(b"data")
            self.assertEqual(audit.vector_path(new, old), target)
            source.write_bytes(b"wrong baseline")
            with self.assertRaises(ValueError):
                audit.vector_path(new, old)

    def test_alignment(self):
        _, _, reference, scores, valid = control_fixture()
        audit.check_scores(scores, reference, valid)
        for change in (dict(yesno=~scores["yesno"]), dict(lengths=scores["lengths"][::-1]),
                       dict(qa=scores["qa"][:-1]), dict(mini_global=scores["mini_global"][:1])):
            with self.assertRaises(ValueError):
                audit.check_scores(dict(scores, **change), reference, valid)

    def test_reader_overlap(self):
        labels, _, old, scores, valid = control_fixture()
        old_pairs = audit.prior.reader_pairs(old, labels, valid)
        pairs = audit.reader_pairs(scores, labels, valid)
        np.testing.assert_equal(pairs[:-2], np.delete(old_pairs[:-2], np.s_[::3], axis=0))
        np.testing.assert_equal(pairs[-2:], old_pairs[-2:])
        old_qa = np.zeros_like(old_pairs, dtype=float)
        report = audit.overlap(pairs, scores["qa"], old_pairs, old_qa)
        self.assertEqual(report["shared_control_requests"], 20*len(labels))
        self.assertEqual(report["unique_shared_f1_changes"], 0)
        select = (pairs[:, 0] == pairs[0, 0]).all(axis=1)
        scores["qa"][select, 0, 1] = 12.
        report = audit.overlap(pairs, scores["qa"], old_pairs, old_qa)
        self.assertEqual(report["unique_shared_f1_changes"], 1)
        self.assertEqual(report["unique_shared_em_changes"], 0)
        self.assertEqual(report["changed_control_requests"], select[:-2].sum())
        self.assertEqual(report["max_abs_f1_change"], 12.)
        pairs[-1, 0] = pairs[-1, 0, ::-1]
        with self.assertRaises(ValueError):
            audit.overlap(pairs, scores["qa"], old_pairs, old_qa)

    def test_variation(self):
        fixed = np.array([.5, .5])
        changing = np.array([.6, .5])
        self.assertEqual(audit.temperature_stats(fixed, "global")["tau_sd"], 0.)
        self.assertGreater(audit.temperature_stats(changing, "question")["tau_sd"], 0.)
        with self.assertRaises(ValueError):
            audit.temperature_stats(fixed, "question")
        with self.assertRaises(ValueError):
            audit.temperature_stats(changing, "global")

    def test_vector_comparison(self):
        table = np.random.default_rng(1).normal(size=(2100, 3))
        self.assertTrue(audit.vector_check(table, table)["exact"])
        drift = table.copy()
        drift[-1, 1] += .02
        check = audit.vector_check(table, drift)
        self.assertEqual(check["changed_rows"], 1)
        self.assertAlmostEqual(check["max_abs_error"], .02)
        with self.assertRaises(ValueError):
            audit.vector_check(table, table[1:])

    @torch.inference_mode()
    def test_independent_replay_and_permutation(self):
        args = model_inputs()
        twice = audit.reversed_inputs(audit.reversed_inputs(args)[0])[0]
        for x, y in zip(args, twice):
            self.assertTrue(torch.equal(x, y))
        for arm in audit.ARMS:
            torch.manual_seed(42)
            net = audit.ranker(384, arm).eval()
            self.assertEqual(sum(p.numel() for p in net.parameters()), audit.PARAMS[arm])
            if arm == "global":
                net.log_scale.fill_(-.5)
            else:
                net.temp_head.weight[0, 0] = .9
                net.temp_head.weight[0, -1] = .4
                net.temp_head.bias.fill_(-.6)
            out = net(*args)
            stats = audit.independent(net, arm, out, args)
            stats.update(audit.permutation_check(net, args, out))
            self.assertGreater(stats["neighbor_pairs"], 0)
            self.assertTrue(all(v < 1e-5 for k, v in stats.items() if k.endswith("_error")))
            audit.temperature_stats(out["temperature"][:, 0].numpy(), arm)
            altered = dict(out, temperature=out["temperature"].clone())
            altered["temperature"][0, 1] += .1
            with self.assertRaises(ValueError):
                audit.independent(net, arm, altered, args)
            altered = dict(out, temperature=out["temperature"].clone())
            altered["temperature"][0, :4] += .1
            errors = audit.independent(net, arm, altered, args)
            self.assertGreater(errors["temperature_error"], audit.ROUTE_TOL)
            wrong = dict(out, logits=out["logits"].clone())
            wrong["logits"][0, 1] += .1
            self.assertGreater(audit.independent(net, arm, wrong, args)["transfer_error"],
                               audit.ROUTE_TOL)


if __name__ == "__main__":
    unittest.main()
