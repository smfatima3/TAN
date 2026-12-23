"""Small in-memory checks for the offline H3 verifier."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import verify_h3 as v


class Verification(unittest.TestCase):
    def setUp(self):
        self.lengths = np.array([4, 6])
        self.local = np.concatenate([v.local_edges(n) for n in self.lengths])
        self.mix = self.local[:, [2, 0, 1]]

    def check(self, mode, edges):
        v.check_graph(mode, edges, self.lengths, self.local, self.mix)

    def test_routes_and_errors(self):
        own = np.full((10, 3), -1, dtype=int)
        own[:, 0] = np.r_[np.arange(4), np.arange(6)]
        self.check("self", own)
        self.check("local", self.local)
        for mode in ("mix", "uniform", "hybrid", "tan", "knn"):
            self.check(mode, self.mix)
        for mode in ("mix", "uniform", "hybrid", "tan"):
            with self.assertRaises(ValueError):
                self.check(mode, self.local)
        for bad in (0, 4, -1, self.local[0, 1]):
            graph = self.local.copy()
            graph[0, 0] = bad
            with self.assertRaises(ValueError):
                self.check("knn", graph)
        own[1, 1] = 0
        with self.assertRaises(ValueError):
            self.check("self", own)

    def test_score_arrays(self):
        def check(scores, lengths):
            data = BytesIO()
            np.savez(data, scores=scores, lengths=lengths, edges=self.local)
            return v.check_predictions(data.getvalue(), "local", self.lengths,
                                       self.local, self.mix)
        self.assertEqual(len(check(np.zeros(10, dtype=np.float32), self.lengths)), 64)
        for scores in (np.zeros(11), np.full(10, np.nan), np.zeros((10, 1))):
            with self.assertRaises(ValueError):
                check(scores, self.lengths)
        with self.assertRaises(ValueError):
            check(np.zeros(10), self.lengths[::-1])

    def test_hybrid_only_scores(self):
        votes = np.concatenate([np.bincount(g.ravel(), minlength=len(g))/3
                                for g in np.split(self.mix, [4])])
        updated = (.65*np.log1p(votes)).astype(np.float32)
        def check(mode, extra):
            data = BytesIO()
            np.savez(data, scores=updated, lengths=self.lengths, edges=self.mix,
                     scores_base=np.zeros(10, dtype=np.float32), scores_uniform=extra)
            return v.check_predictions(data.getvalue(), mode, self.lengths,
                                       self.local, self.mix)
        self.assertEqual(len(check("hybrid", updated)), 64)
        with self.assertRaises(ValueError):
            check("mix", np.zeros(10, dtype=np.float32))
        for invalid in (np.zeros(11, dtype=np.float32), np.zeros(10), updated+.01,
                        np.full(10, np.inf, dtype=np.float32)):
            with self.assertRaises(ValueError):
                check("hybrid", invalid)

    def test_musique_labels_follow_permutation(self):
        candidates = [dict(idx=i, title="T", paragraph_text=f"Body {i}", is_supporting=i < 2)
                      for i in range(8)]
        raw = dict(question="Which pair?", paragraphs=candidates, id="question1",
                   question_decomposition=[dict(id=3), dict(id=4)])
        row, graph = v.musique_row(raw, 7)
        self.assertEqual({row["order"][i] for i in row["gold"]}, {0, 1})
        self.assertEqual(row["groups"], [row["gold"]])
        candidates[0]["is_supporting"] = False
        candidates[5]["is_supporting"] = True
        changed, other_graph = v.musique_row(raw, 7)
        self.assertEqual(row["order"], changed["order"])
        self.assertEqual({changed["order"][i] for i in changed["gold"]}, {1, 5})
        np.testing.assert_array_equal(graph, other_graph)
        candidates[0]["idx"] = 1
        with self.assertRaises(ValueError):
            v.musique_row(raw, 7)

    def test_grid(self):
        fits = [dict(mode=m, seed=s, epochs=6, losses=[1.]*6, seconds=1., parameters=27649)
                for m, s in v.JOBS]
        meta = dict(dataset="musique", modes=list(v.MODES), budget=4,
                    source={f: "test" for f in v.SOURCE_FILES}, seeds=list(v.SEEDS), fits=fits,
                    gain=.65, batch_size=256, optimizer="AdamW", auxiliary_weight=.25,
                    set_weight=.15, diversity_weight=.15, diversity_temperature=.5,
                    learning_rate=.002, weight_decay=.01, clip=1.)
        with patch.object(v, "digest", return_value="test"):
            v.check_manifest(meta, Path("."))
            with self.assertRaises(ValueError):
                v.check_manifest(dict(meta, budget=3), Path("."))
            with self.assertRaises(ValueError):
                v.check_manifest(dict(meta, fits=fits[1:]+[fits[1]]), Path("."))
            meta["source"]["app.py"] = "tampered"
            with self.assertRaises(ValueError):
                v.check_manifest(meta, Path("."))


if __name__ == "__main__":
    unittest.main()
