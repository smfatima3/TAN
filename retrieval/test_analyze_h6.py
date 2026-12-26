"""Small CPU fixtures for H6 export validation and anonymous paired replay."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import analyze_h3 as h3
import analyze_h6 as h


def packed(**values):
    f = BytesIO()
    np.savez(f, **values)
    return f.getvalue()


def labels(ds):
    rows = [dict(n=n, gold=[0, 1], groups=[[0, 1]], cluster=str(i//2),
                 qid="private_id_"+str(i), singleton=False) for i,n in enumerate((4, 6, 8))]
    if ds == "qasper":
        rows[1].update(gold=[0, 1, 3], groups=[[0, 1], [0, 3, 1]])
        rows[2].update(groups=[], singleton=True)
    if ds == "musique":
        rows[1].update(gold=[0, 1, 2], groups=[[0, 1, 2]])
        rows[2].update(gold=[0, 1, 2, 3], groups=[[0, 1, 2, 3]])
    return rows


def graph(s):
    edges = np.full((s.n.sum(), 6), -1, np.int32)
    for i,n in enumerate(s.n):
        for j in range(n):
            ids = [k for k in range(n) if j != k][:6]
            edges[s.n[:i].sum()+j, :len(ids)] = ids
    active = edges >= 0
    p = (active / active.sum(1, keepdims=True)).astype(np.float32)
    base = np.concatenate([np.arange(n, dtype=np.float32) for n in s.n])
    w = h.Walk(base, edges, p, s.n)
    return dict(scores=w.forward(w.mass, 1).astype(np.float32), lengths=s.n,
                base=base, edges=edges, weights=p)


def benchmark(t=1.):
    return dict(queries=3, candidates=18, padded_width=8, device="cuda:0", median_ms=t,
                samples_ms=[t]*10, peak_extra_bytes=2**20, warmup=3, repeats=10)


def fixtures(folder, damage=""):
    """Create all three datasets without using production data or model weights."""
    path = folder/"TAN-h6-40.zip"
    pools = {}
    shared = dict(encoder="mock", encoder_revision="0", token_limit=256, lr=.002, seeds=h.SEEDS)
    meta = dict(**shared, datasets={}, schedule=sorted(h.JOBS), fits=[], source={}, calls=[])
    with ZipFile(path, "w") as z:
        for ds in h.ARMS:
            rows = labels(ds)
            s = h.Scorer(rows, h.BUDGET[ds])
            record = graph(s)
            blob = json.dumps(rows).encode()
            val = dict(questions=len(rows), candidates=18, input_sha256="text", labels_sha256=h._sha(blob))
            info = dict(train=dict(questions=20000), validation=val)
            meta["datasets"][ds] = dict(info=info, budget=s.k)
            z.writestr(ds+"/labels.json", blob)
            vectors = np.eye(18, 384, dtype=np.float32)
            emb = dict(ids=np.arange(18), vectors=vectors)
            anon = h.anonymize(rows, s)
            attributes = np.zeros((18, 6, 12), np.float32)
            z.writestr(ds+"/replay.npz", packed(**emb, lengths=s.n, edges=record["edges"],
                pi=np.arange(18), qi=np.arange(3), y=anon["gold"], attributes=attributes))
            if ds == "hotpot":
                info.update(revision=h.HOT_REVISION)
                val.update(source_rows=7405, excluded={"fixture":7402},
                           sampled_out=0, trivial_at_four=1, clusters=2)
            else:
                pools[ds] = dict(val)
                old_emb = packed(**emb)
                prior = dict(**shared, dataset=ds, budget=s.k, data=info,
                             modes=h.h5.MODES, fits=[], embeddings_sha256=h._sha(old_emb))
                pred = packed(**record, **{m:record["scores"] for m in h.h5.MODES})
                with ZipFile(folder/f"TAN-h5-{ds}.zip", "w") as old:
                    old.writestr("labels.json", blob)
                    old.writestr("embeddings.npz", old_emb)
                    for seed in h.SEEDS:
                        for mode in h.h5.MODES:
                            prior["fits"].append(dict(seed=seed, mode=mode, parameters=29,
                                weights_sha256="tan1-hash", predictions_sha256=h._sha(pred)))
                            old.writestr(f"artifacts/{mode}-{seed}.npz", pred)
                    old.writestr("manifest.json", json.dumps(prior))
            if damage == "pool" and ds == "musique":
                val["input_sha256"] = "changed"
            for seed in h.SEEDS:
                for mode in h.ARMS[ds]:
                    stats = dict(dataset=ds, mode=mode, seed=seed, train_queries=20000, epochs=6,
                                 losses=[1.]*6, parameters=29, sender_delta_l2=1.,
                                 benchmark=benchmark(), fit_seconds=1., eval_seconds=.1)
                    predictions = packed(**record)
                    if ds == "musique" and mode == "destination":
                        stats.update(tan1_benchmark=benchmark(), tan1_sha256="tan1-hash")
                    if mode == "setce":
                        scores = np.concatenate([-np.arange(n, dtype=np.float32) for n in s.n])
                        predictions = packed(scores=scores, lengths=s.n, singletons=record["base"])
                        stats.update(valid_sets=86, budget=4, listwise_warmup_epochs=1, token_limit=256,
                                     encoder_trainable=False)
                    name = f"{ds}/{mode}-{seed}"
                    stats.update(weights_sha256=h._sha(b"fake"), predictions_sha256=h._sha(predictions))
                    z.writestr(name+".safetensors", b"fake")
                    z.writestr(name+".npz", predictions if damage != "digest" else b"corrupt")
                    meta["fits"].append(stats)
        if damage == "grid":
            meta["fits"][-1] = meta["fits"][0]
        z.writestr("manifest.json", json.dumps(meta))
    return path, pools


class FollowupTests(unittest.TestCase):
    @patch.object(h3, "REPEATS", 50)
    def test_all_exports_and_anonymous_replay(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, pools = fixtures(folder)
            with patch.dict(h.POOLS, pools):
                h.export(folder, archive, folder)
            result = h.replay(folder)
            self.assertEqual(result["fits"], 40)
            json.dumps(result, allow_nan=False)
            q, m, hp = [result["results"][k] for k in ("qasper", "musique", "hotpot")]
            self.assertEqual(q["counts"]["eligible"], 2)
            self.assertEqual(q["contrasts"]["destination"]["recall"]["questions"], 3)
            self.assertEqual(hp["counts"]["questions"], 3)
            self.assertEqual(hp["nontrivial"]["counts"]["questions"], 2)
            self.assertEqual(hp["contrasts"]["destination"]["complete"]["points"], 0.)
            self.assertEqual(m["means"]["joint"]["complete"], 100.)
            self.assertEqual(m["budgets"]["3"]["questions"], 2)
            self.assertNotIn("joint", m["budgets"]["4"]["means"])
            self.assertEqual(m["by_support"]["4"]["counts"]["questions"], 1)
            self.assertEqual(m["efficiency"]["learned1"]["median_peak_extra_mib"], 1.)
            private = h.arrays((folder/"musique.npz").read_bytes())
            self.assertFalse({"qid","text","embeddings","weights","order"} & set(private))
            (folder/"musique.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                h.replay(folder)

    def test_grid_population_and_file_corruption_rejected(self):
        for damage, message in (("grid","job grid"), ("pool","populations differ"), ("digest","digest")):
            with self.subTest(damage=damage), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                archive, pools = fixtures(folder, damage)
                with patch.dict(h.POOLS, pools), self.assertRaisesRegex(ValueError, message):
                    h.export(folder, archive, folder)

    def test_ties_and_alternative_references(self):
        rows = labels("qasper")
        s = h.Scorer(rows, 3)
        restored, support = h.reconstruct(h.anonymize(rows,s), 3)
        scores = np.zeros(s.n.sum())
        np.testing.assert_array_equal(s(scores), restored(scores))
        np.testing.assert_array_equal(support, [2, 2, 0])

    def test_benchmark_rejects_changed_input_and_inconsistent_median(self):
        data = {"learned1":[dict(seed=seed, parameters=5, benchmark=benchmark(i+1))
                             for i,seed in enumerate(h.SEEDS)]}
        self.assertEqual(h.efficiency(data)["learned1"]["median_batch_ms"], 3.)
        data["learned1"][0]["benchmark"]["queries"] = 5
        with self.assertRaisesRegex(ValueError, "batch mismatch"):
            h.efficiency(data)
        data["learned1"][0]["benchmark"]["median_ms"] = 500.
        with self.assertRaisesRegex(ValueError, "sample mismatch"):
            h.efficiency(data)

    def test_wrong_lexical_weights_rejected_even_if_forward_pass_matches(self):
        s = h.Scorer(labels("qasper"), 3)
        record = graph(s)
        features = np.zeros((18, 6, 12))
        features[:, 0, 0] = 1.
        with self.assertRaisesRegex(ValueError, "Routing mismatch"):
            h.check_scores(record, "lexical", s, dict(edges=record["edges"], attributes=features))


if __name__ == "__main__":
    unittest.main()
