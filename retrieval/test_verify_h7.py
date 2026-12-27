"""CPU-only H7 replay tests using in-memory checkpoints and synthetic pools."""
from io import BytesIO
import math
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from safetensors.torch import save
import torch

from test_h5_model import rows
import verify_h7 as audit


def fixture():
    examples = rows("musique")
    for r in examples:
        r.update(n=len(r["y"]), gold=r["groups"][0],
                 q=np.pad(r["q"], (0, 368)), p=np.pad(r["p"], ((0, 0), (0, 368))))
    val = audit.run.prev.batches("musique", examples, "cpu", False)
    return examples, val, audit.study.Scorer(examples, 4)


def npz(out):
    buf = BytesIO()
    np.savez(buf, **out)
    return buf.getvalue()


class TestVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit.run.configure()
        torch.manual_seed(7)
        cls.rows, cls.val, cls.scorer = fixture()

    def test_inputs(self):
        ref = dict(vectors=np.zeros((4, 2), np.float32), edges=np.arange(4))
        self.assertLess(audit.compare_inputs(dict(ref, vectors=ref["vectors"]+1e-5), ref), 2e-5)
        with self.assertRaisesRegex(ValueError, "mismatch edges"):
            audit.compare_inputs(dict(ref, edges=ref["edges"][::-1]), ref)
        with self.assertRaisesRegex(ValueError, "embeddings"):
            audit.compare_inputs(dict(ref, vectors=ref["vectors"]+.01), ref)

    def test_odds(self):
        targets = np.array([[1, 2, 3], [3, 2, 0], [3, 0, 1], [2, 0, 1]])
        live = np.ones_like(targets, dtype=bool)
        p = np.array([1., 2., 3., 4.])[targets]
        p /= p.sum(1, keepdims=True)
        self.assertEqual(audit.pooled_odds(targets, live, p)["shared_destination_pairs"], 6)
        p[0, :2] = p[0, 1::-1]
        with self.assertRaisesRegex(ValueError, "source-dependent"):
            audit.pooled_odds(targets, live, p)

    def test_average_rule(self):
        model = audit.run.ranker(384, "pooled").eval()
        out = audit.run.evaluate(model, self.val, self.rows)
        self.assertLess(audit.independent_pool(model, self.val, out)["routing_error"], 1e-6)
        # Uniform odds satisfy source invariance but violate the sender mean.
        m = out["edges"] >= 0
        out["weights"] = m/m.sum(1, keepdims=True)
        with self.assertRaisesRegex(ValueError, "pooled routing"):
            audit.independent_pool(model, self.val, out)

    def test_rank_changes(self):
        x = np.arange(self.scorer.n.sum(), dtype=np.float32)
        y = x.copy()
        y[0], y[1] = x[1], x[0]
        y[-1], y[-5] = x[-5], x[-1]
        self.assertEqual(audit.rank_changes(self.scorer, x, y),
                         dict(rank_orders_changed=2, selected_sets_changed=1))

    @torch.inference_mode()
    def test_replay(self):
        mask = self.val[0][1][3]
        timing = dict(queries=len(mask), candidates=int(mask.sum()), padded_width=mask.shape[1],
                      samples_ms=[1.]*10, repeats=10, warmup=3, median_ms=1.,
                      device="cuda", peak_extra_bytes=10)
        tan = audit.run.h5.Ranker(384, "learned1").eval()
        frozen = save(tan.state_dict())
        for mode in ("lexical", "pooled", "joint4", "tanjoint"):
            ds = "hotpot" if mode == "lexical" else "musique"
            job = dict(seed=42, dataset=ds, mode=mode, losses=[1.]*6, fit_seconds=1.,
                       eval_seconds=1., benchmark=timing.copy())
            if mode in audit.study.JOINT:
                residual = mode == "tanjoint"
                model = audit.joint.SetScorer(384, mode).eval()
                out = audit.joint.evaluate(model, self.val, self.rows, tan if residual else None)
                job.update(parameters=27649, tan1_residual=residual, score_scale=.5,
                           frozen_ranker_parameters=29505 if residual else 0, budget=4,
                           listwise_warmup_epochs=1, margin=.5, adjacent=.2, lr=.002,
                           features=12, encoder_trainable=False, token_limit=256,
                           valid_sets=sum(math.comb(int(n), 4) for n in self.scorer.n))
                job["benchmark"]["includes_tan1"] = residual
                if residual:
                    job["tan1_sha256"] = audit.sha(frozen)
            else:
                model = audit.run.ranker(384, mode).eval()
                out = audit.run.evaluate(model, self.val, self.rows)
                job.update(parameters=29505, sender_delta_l2=1.)
            weights, preds = save(model.state_dict()), npz(out)
            job.update(weights_sha256=audit.sha(weights), predictions_sha256=audit.sha(preds))
            with self.subTest(mode=mode), ZipFile(BytesIO(), "w") as z, \
                    patch.dict(audit.study.TAN1, {42: audit.sha(frozen)}):
                z.writestr(f"{ds}/{mode}-42.safetensors", weights)
                z.writestr(f"{ds}/{mode}-42.npz", preds)
                z.writestr("artifacts/learned1-42.safetensors", frozen)
                args = self.rows, self.val, self.scorer, z
                report = audit.replay(z, job, *args)
                self.assertEqual(report["rank_orders_changed"], 0)
                self.assertEqual(report["selected_sets_changed"], 0)
                if mode in audit.study.JOINT:
                    self.assertEqual(report["questions_searched"], len(self.rows))
                if mode == "tanjoint":
                    with self.assertRaisesRegex(ValueError, "TAN-1 identity"):
                        audit.replay(z, dict(job, tan1_sha256="bad"), *args)
                with self.assertRaisesRegex(ValueError, "digest"):
                    audit.replay(z, dict(job, predictions_sha256="bad"), *args)


if __name__ == "__main__":
    unittest.main()
