"""Synthetic CPU checks for paired H5 scoring and archive provenance."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import analyze_h3 as h3
import analyze_h5 as h5


def _labels(ds):
    rows = []
    for i, hop in enumerate((2, 3, 4, 4)):
        groups = [[0, 1]] if ds == "musique" or i < 3 else []
        rows.append(dict(n=6, gold=[0, 1], cluster=str(i // 2), groups=groups,
                         singleton=(i == 2), hops=hop if ds == "musique" else 0))
    return rows


def _scores(n=4):
    good = np.tile(np.array([5, 4, 3, 2, 1, 0], np.float32), n)
    bad = np.tile(np.array([0, 1, 2, 3, 4, 5], np.float32), n)
    return good, bad


def _array(mode, seed, **changes):
    good, bad = _scores()
    arrays = dict(learned3=good if seed != 211 else bad, equal3=bad, learned1=bad,
                  equal1=good, base=bad, edges=np.zeros((24, 3)), weights=np.ones((24, 3)),
                  lengths=np.full(4, 6))
    arrays.update(scores=arrays[mode])
    arrays.update(changes)
    blob = BytesIO()
    np.savez(blob, **arrays)
    return blob.getvalue()


def _archive(path, ds="qasper", missing=None, **meta_overrides):
    jobs = [dict(mode=m, seed=s, predictions_sha256=h5._sha(_array(m, s)))
            for m in h5.MODES for s in h3.SEEDS]
    meta = dict(dataset=ds, budget=h5.h4.BUDGET[ds], seeds=h3.SEEDS,
                modes=h5.MODES, fits=jobs)
    meta.update(meta_overrides)
    labels = json.dumps(_labels(ds)).encode()
    with ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(meta))
        z.writestr("labels.json", labels)
        z.writestr("embeddings.npz", b"held out for checkpoint replay")
        for r in jobs:
            if not missing or any(r[k] != v for k, v in missing.items()):
                mode, seed = r["mode"], r["seed"]
                z.writestr(f"artifacts/{mode}-{seed}.npz", _array(mode, seed))
    return hashlib.sha256(labels).hexdigest()


class AnalysisTests(unittest.TestCase):
    def test_seed_alignment_and_factorial_interaction(self):
        # A constant difference across questions with a single losing fit.
        values = {arm: np.zeros((5, 4, 5)) for arm in h5.ARMS}
        values["learned3"][:4] = 80
        values["equal3"][:] = 40
        values["learned1"][:] = 50
        values["equal1"][:] = 20
        clusters = np.array(["a", "a", "b", "c"])
        report = h5._summary(values, clusters, np.full(4, 6), True)
        pair = report["contrasts"]["equal3"]["complete"]
        self.assertEqual(pair["paired_seed_points"], [40, 40, 40, 40, -40])
        self.assertEqual((pair["wins"], pair["better"], pair["worse"], pair["tied"]), (4, 16, 4, 0))
        self.assertEqual(pair["points"], 24)
        self.assertEqual(report["by_seed"]["learned3"]["211"]["complete"], 0)
        self.assertEqual(report["factorial"]["weighting"]["complete"]["points"], 27)
        self.assertEqual(report["factorial"]["depth"]["complete"]["points"], 17)
        self.assertEqual(report["factorial"]["interaction"]["complete"]["points"], -6)
        self.assertIn("query_low", pair)
        self.assertEqual(report["counts"]["eligible_clusters"], 3)
        json.dumps(report, allow_nan=False)

    def test_paired_bounds_reuse_paper_clusters_and_eligible_rows(self):
        values = {arm: np.zeros((5, 4, 5)) for arm in h5.ARMS}
        values["learned3"][:, 0, :] = 100
        values["learned3"][:, 1, :] = 100
        for value in values.values():
            value[:, 3, [0, 4]] = np.nan
        clusters = np.array(["paper1", "paper1", "paper2", "paper3"])
        out = h5._summary(values, clusters, np.full(4, 6))
        self.assertEqual(out["counts"]["eligible"], 3)
        self.assertEqual(out["counts"]["eligible_clusters"], 2)
        for i, field in enumerate(h3.FIELDS):
            n = 3 if i in (0, 4) else 4
            result = out["contrasts"]["equal3"][field]
            self.assertEqual(result["questions"], n)
            self.assertAlmostEqual(result["points"], 200/n)
            bounds = h3.intervals(values["learned3"][:, :n, i], clusters[:n])
            np.testing.assert_allclose([result["low"], result["high"]], bounds)
            self.assertNotIn("query_low", result)

    def test_invalid_grid_and_labels(self):
        for kwargs, message in [({"seeds": list(reversed(h3.SEEDS))}, "order"),
                                ({"modes": h5.MODES[:-1]}, "order"),
                                ({"fits": [dict(mode="learned3", seed=42)] * 20}, "fits"),
                                ({"missing": dict(mode="equal1", seed=73)}, "files"),
                                ({"budget": 4}, "budget"), ({}, "labels")]:
            with self.subTest(message=message):
                blob = BytesIO()
                digest = _archive(blob, **kwargs)
                with ZipFile(blob) as z, self.assertRaisesRegex(ValueError, message):
                    h5._grid(z, "qasper", digest if kwargs else "invalid")

    def test_active_head_alignment_and_finiteness(self):
        scorer = h3.Scorer(_labels("qasper"), 3)
        for changes, message in [({"scores": _scores()[1]}, "active mode"),
                                 ({"lengths": np.array([5, 7, 6, 6])}, "lengths"),
                                 ({"equal1": np.full(24, np.nan)}, "equal1")]:
            with self.subTest(message=message), ZipFile(BytesIO(), "w") as z:
                z.writestr("artifacts/learned3-42.npz", _array("learned3", 42, **changes))
                with self.assertRaisesRegex(ValueError, message):
                    h5._predictions(z, "learned3", 42, scorer)

    def test_whole_grid_and_reference_integrity(self):
        # Only replace the archived H3/H4 fit readers. The H5 files, masks,
        # seed matching and archive digest checks go through the main entry point.
        def reference(path, ds, primary):
            labels = _labels(ds)
            scorer = h3.Scorer(labels, h5.h4.BUDGET[ds])
            values = {name: np.stack([scorer(_scores()[1])] * 5) for name in ("hybrid", "uniform")}
            return labels, scorer, values

        with TemporaryDirectory() as folder, patch.object(h3, "REPEATS", 128):
            p = Path(folder)
            raw = dict(complete=True, missing=[], results={},
                       manifest={"records": {ds + "-setce": {} for ds in h5.h4.BUDGET}},
                       supplement={"status": "complete"})
            for key, suffix in (("archive", "complete"), ("supplement", "repeats")):
                item = p/f"TAN-h4-{suffix}.zip"
                with ZipFile(item, "w") as z:
                    z.writestr("manifest.json", suffix)
                raw[key+"_sha256"] = h5._digest(item)
            pools = {}
            for ds in h5.h4.BUDGET:
                older = p/f"TAN-h3-{ds}.zip"
                older.write_bytes(ds.encode())
                label_hash = _archive(p/f"TAN-h5-{ds}.zip", ds)
                pools[ds] = dict(labels_sha256=label_hash)
                labels, scorer, prior = reference(older, ds, None)
                counts = dict(questions=4, clusters=2, eligible=int(scorer.eligible.sum()),
                              eligible_clusters=2, candidates=24)
                fields = dict(zip(h3.FIELDS, np.nanmean(prior["hybrid"][0], axis=0).tolist()))
                table = {name: {str(s): fields for s in h3.SEEDS} for name in h5.REFERENCE_ARMS.values()}
                raw["results"][ds] = dict(run_sha256=h5._digest(older), labels_sha256=label_hash,
                                          counts=counts, by_seed=table)
            ref = p/"reference.json"
            ref.write_text(json.dumps(raw), encoding="utf8")
            with patch.object(h5.h4, "POOLS", pools), patch.object(h5.h4, "_reference", reference), \
                    patch.object(h5.h4, "_predictions", return_value=_scores()[1]), \
                    patch.object(h5, "_repeat_scores", return_value=_scores()[1]):
                result = h5.analyze(p, ref)
                standalone = h5.analyze(p, None)
                self.assertEqual(len(standalone["archive_sha256"]), 2)
                for ds in h5.h4.BUDGET:
                    self.assertEqual(standalone["results"][ds]["factorial"],
                                     result["results"][ds]["factorial"])
                    self.assertEqual(set(standalone["results"][ds]["means"]),
                                     set(h5.MODES) | set(h5.FROZEN))
                self.assertEqual(len(result["archive_sha256"]), 6)
                q, m = result["results"]["qasper"], result["results"]["musique"]
                self.assertEqual(q["means"]["learned3"]["complete"], 80)
                self.assertEqual(q["means"]["frozen_base"]["complete"], 0)
                self.assertEqual(q["without_singleton"]["counts"]["eligible"], 2)
                self.assertEqual(m["by_hop"]["4"]["counts"]["questions"], 2)
                self.assertEqual(m["by_hop"]["4"]["contrasts"]["setce"]["complete"]["points"], 80)
                self.assertEqual(set(q["contrasts"]), set(h5.ARMS) - {"learned3"})
                json.dumps(result, allow_nan=False)
                (p/"TAN-h4-repeats.zip").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "archive digest mismatch"):
                    h5.analyze(p, ref)


if __name__ == "__main__":
    unittest.main()
