"""Offline fixtures for the MuSiQue-Ans fixed-pool input pipeline."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import data
import h3_musique as musique


def example(qid="2hop__1_2", supports=(1, 3)):
    bodies = ["In France, Lyon is a city.", "The lion is a cat.",
              "The Seine flows through Paris.", "Paris Paris in France!", "London"]
    titles = ["Lyon", "Big cats", "River", "Capital", "England"]
    return dict(id=qid, question="Paris in FRANCE, capital?", answerable=True, answer="SECRET",
                question_decomposition=[dict(id=i, question="Hidden", answer="FAKE") for i in (9, 12)],
                paragraphs=[dict(idx=i, title=t, paragraph_text=b, is_supporting=i in supports)
                            for i, (t, b) in enumerate(zip(titles, bodies))])


class TestMuSiQue(unittest.TestCase):
    def test_features_match_lexical_baseline_without_position(self):
        item = example()
        docs = [p["paragraph_text"] for p in item["paragraphs"]]
        titles = [p["title"] for p in item["paragraphs"]]
        x, topic = musique.features(docs, titles, item["question"])
        raw, headers = data.features(docs, [item["question"]], titles, np.arange(len(docs)))
        expected = np.concatenate((raw, headers(titles)), -1)[0]
        expected[:, 4:6] = 0
        np.testing.assert_allclose(x, expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(topic.dtype, np.int64)
        mat = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit_transform(docs)
        cosine = (mat @ mat.T).toarray()
        np.fill_diagonal(cosine, -np.inf)
        np.testing.assert_array_equal(topic, np.argsort(-cosine, kind="stable")[:, :3])

    def test_labels_and_file_order_do_not_affect_inputs(self):
        inputs = {}
        def encode(t):
            return inputs.setdefault(t, len(inputs))
        item = example()
        a = musique._row(item, 0, encode)
        altered = example("4hop__2_3_4_5", supports=(0, 1, 2, 4))
        altered["paragraphs"].reverse()
        altered["question_decomposition"] *= 2
        b = musique._row(altered, 12, encode)
        for key in ("topic", "base", "pi", "qi", "order", "cluster"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["hops"], 2)
        self.assertEqual(b["hops"], 4)
        self.assertEqual(set(inputs), {item["question"]} | {
            p["title"] + "\n" + p["paragraph_text"] for p in item["paragraphs"]})
        for row, expected in ((a, {1, 3}), (b, {0, 1, 2, 4})):
            self.assertEqual({row["order"][i] for i in row["groups"][0]}, expected)
            self.assertEqual(row["groups"], [np.flatnonzero(row["y"]).tolist()])
            self.assertEqual(row["y"].dtype, np.float32)

    def test_short_pools_repeated_text_and_inconsistent_indices(self):
        fixture = example(supports=(0,))
        fixture["paragraphs"] = fixture["paragraphs"][:2]
        fixture["paragraphs"][1].update(title="Lyon", paragraph_text="In France, Lyon is a city.")
        row = musique._row(fixture, 0, lambda s: 0)
        self.assertTrue(row["singleton"])
        self.assertEqual(len(row["pi"]), 2)
        np.testing.assert_array_equal(row["topic"], [[1, -1, -1], [0, -1, -1]])
        fixture["paragraphs"][1]["idx"] = 0
        with self.assertRaisesRegex(ValueError, "Repeated candidate"):
            musique._row(fixture, 0, lambda s: 0)
        with self.assertRaisesRegex(ValueError, "support"):
            musique._row(example(supports=()), 0, lambda s: 0)

    def test_build_retains_repeat_questions_and_checks_manifest(self):
        def jsonl(*records):
            return b"".join(json.dumps(r).encode() + b"\n" for r in records)
        fixture = example()
        other = deepcopy(fixture)
        other["id"] = "2hop__3_4"
        train, dev = musique.FILES
        blobs = {train: jsonl(fixture, other), dev: jsonl(other)}
        hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
        def opened(path, mode):
            self.assertEqual(mode, "rb")
            return io.BytesIO(blobs[path.name])
        splits = {"train": ("train", 2), "validation": ("dev", 1)}
        with (patch.object(Path, "open", opened), patch.object(musique, "FILES", hashes),
              patch.object(musique, "SPLITS", splits), redirect_stdout(io.StringIO())):
            texts, rows = musique.build("unused")
            self.assertEqual(len(texts), 6)
            self.assertEqual([r["pid"] for r in rows["train"]], [0, 1])
            self.assertEqual(rows["validation"][0]["pid"], 0)
            self.assertEqual(rows["validation"][0]["qi"], rows["train"][0]["qi"])
            splits["validation"] = ("dev", 2)
            with self.assertRaisesRegex(ValueError, "rows"):
                musique.build("unused")
            blobs[dev] += b"\n"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                musique.build("unused")


if __name__ == "__main__":
    unittest.main()
