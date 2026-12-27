"""CPU fixtures for H7 alignment, seed pairing and anonymous replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import analyze_h3 as h3
import analyze_h7 as h
from test_analyze_h6 import labels, graph, packed


def fixture(root, damage=""):
    """Generate an intentionally reordered complete schedule, with no real weights."""
    path = root/"test.zip"
    for name in ("h6diag", "diag"):
        (root/name).mkdir()
    manifest = dict(encoder=h.ENCODER, encoder_revision=h.REVISION, lr=.002, token_limit=256,
                    seeds=h.SEEDS, schedule=sorted(h.JOBS, reverse=True), fits=[],
                    source={}, datasets={}, calls=[dict(seconds=1.5)])
    provenance, audit = dict(datasets={}), dict(datasets={})
    with ZipFile(path, "w") as z:
        for ds, modes in h.ARMS.items():
            rows = labels(ds)
            s = h.Scorer(rows, 4)
            record = graph(s)
            blob = json.dumps(rows).encode()
            val = dict(input_sha256="text", labels_sha256=h._sha(blob))
            info = dict(train=dict(questions=17), validation=val)
            manifest["datasets"][ds] = dict(info=info, budget=4)
            z.writestr(ds+"/labels.json", blob)
            anon = h.h6.anonymize(rows, s)
            edges = record["edges"]
            z.writestr(ds+"/replay.npz", packed(lengths=s.n, y=anon["gold"], edges=edges,
                                                attributes=np.zeros((*edges.shape, 12))))
            for m in h.h6.methods(ds):
                anon[m] = np.stack([record["scores"]]*len(h.SEEDS))
            if damage == "alignment":
                anon["cluster"] = np.arange(3)
            earlier = root/"h6diag"/(ds+".npz")
            np.savez(earlier, **anon)
            provenance["datasets"][ds] = dict(anonymous_sha256=h._digest(earlier),
                                               audit=dict(info=info))
            fingerprint = h._sha(edges.astype("<i4").tobytes())
            audit["datasets"][ds] = dict(graph_sha256=fingerprint if damage != "graph" else "invalid")
            if ds == "musique":
                metrics = np.stack([s(row) for row in anon["learned1"]])
                np.savez(root/"diag/musique.npz", lengths=s.n, cluster=anon["cluster"],
                         singleton=anon["singleton"], seeds=h.SEEDS, fields=h.FIELDS,
                         min_support=s.g, learned1_metrics=metrics, equal1_metrics=metrics,
                         setce_metrics=metrics)
            for seed in h.SEEDS:
                for mode in modes:
                    stats = dict(dataset=ds, mode=mode, seed=seed, train_queries=17, epochs=6,
                                 losses=[1.]*6, parameters=20)
                    if mode in h.JOINT:
                        stats.update(valid_sets=86)
                        ordered = np.concatenate([-np.arange(n, dtype=np.float32) for n in s.n])
                        if mode == "tanjoint":
                            stats["tan1_sha256"] = h.TAN1[seed]
                            if damage == "repeat":
                                stats["tan1_sha256"] = h._sha(b"shared")
                            ordered = np.concatenate([a[::-1] for a in np.split(ordered, [4,10])])
                        if damage == "ranks":
                            ordered[0] = ordered[1]
                        result = packed(scores=ordered, lengths=s.n, singletons=record["base"])
                    else:
                        result = packed(**record)
                    name = f"{ds}/{mode}-{seed}"
                    stats.update(predictions_sha256=h._sha(result), weights_sha256=h._sha(b"weights"))
                    z.writestr(name+".npz", result if damage != "digest" else b"corrupt")
                    z.writestr(name+".safetensors", b"weights")
                    manifest["fits"].append(stats)
        if damage == "grid":
            manifest["schedule"][0] = manifest["schedule"][1]
        z.writestr("manifest.json", json.dumps(manifest))
    h.h6.write(root/"h6diag/provenance.json", provenance)
    h.h6.write(root/"h6diag/audit.json", audit)
    return path, {name: h._digest(root/name) for name in h.REFERENCE_FILES}


class TargetedTests(unittest.TestCase):
    @patch.object(h3, "REPEATS", 40)
    def test_export_replay_and_contrast_direction(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, ref = fixture(folder)
            with patch.dict(h.REFERENCE_FILES, ref):
                h.export(archive, folder, folder)
            report = h.replay(folder)
            self.assertEqual(report["fits"], 25)
            self.assertEqual(report["recorded_seconds"], 1.5)
            mu, hp = [report["results"][ds] for ds in h.ARMS]
            self.assertEqual(mu["counts"], dict(questions=3, clusters=2))
            self.assertEqual(mu["means"]["joint4"]["complete"], 100.)
            self.assertEqual(mu["contrasts"]["setce"]["complete"]["points"], 0.)
            self.assertEqual(mu["tanjoint_contrasts"]["learned1"]["complete"]["points"], 0.)
            self.assertAlmostEqual(mu["tanjoint_contrasts"]["joint4"]["complete"]["points"], -200/3)
            self.assertEqual(mu["by_support"]["4"]["tanjoint_contrasts"]["joint4"]["complete"]["worse"], 5)
            self.assertEqual(hp["nontrivial"]["counts"]["questions"], 2)
            self.assertNotIn("by_type", hp)
            self.assertIn("complete2", hp["means"]["lexical"])
            raw = h.h6.arrays((folder/"hotpot.npz").read_bytes())
            self.assertFalse({"qid", "text", "vectors", "order", "weights"} & raw.keys())
            raw["question_type"] = np.array(["bridge", "comparison", "bridge"])
            self.assertEqual(h.summarize("hotpot", raw)["by_type"]["comparison"]["counts"]["questions"], 1)
            self.assertNotIn("private_id_", json.dumps(report, allow_nan=False))
            (folder/"musique.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                h.replay(folder)

    def test_reject_corruption(self):
        for damage, reason in (("alignment", "alignment"), ("grid", "job grid"), ("digest", "digest"),
                               ("repeat", "frozen TAN"), ("graph", "graph"), ("ranks", "joint ranking")):
            with self.subTest(damage=damage), TemporaryDirectory() as temp:
                folder = Path(temp)
                archive, ref = fixture(folder, damage)
                with patch.dict(h.REFERENCE_FILES, ref), self.assertRaisesRegex(ValueError, reason):
                    h.export(archive, folder, folder)

    def test_matches_h6_paired_intervals(self):
        rng = np.random.default_rng(9283)
        v = {name: rng.integers(0, 2, (5, 19, 2))*100. for name in ("learned1", "pooled", "lexical")}
        groups, keep = np.arange(19)//3, np.ones(19, bool)
        cols = ("complete", "complete2")
        a = h.cohort(v, groups, keep, cols)
        means, b = h.h6.compare(v, groups, cols)
        self.assertEqual(means, a["means"])
        for method, rows in b.items():
            for col, result in rows.items():
                self.assertEqual(result.pop("questions"), 19)
                self.assertEqual(a["contrasts"][method][col], result)


if __name__ == "__main__":
    unittest.main()
