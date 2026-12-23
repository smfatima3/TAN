"""Offline fixtures for the revised QASPER training input."""
import unittest
from unittest.mock import patch

import numpy as np
import bridge_data as bridge


def paper(ident, alternate=False):
    def annotations(*items):
        return {"answer": [{"unanswerable": False, "evidence": item} for item in items]}

    return dict(id=ident,
                full_text={"section_name": ["alpha", "beta"],
                           "paragraphs": [["alpha", "beta", "repeat"], ["repeat", "gamma"]]},
                qas={"question": ["alpha?", "absent", "alpha?", "mixed"],
                     "answers": [
                         annotations(["alpha", "beta"], ["beta", " alpha "], ["gamma"])
                         if not alternate else annotations(["gamma"]),
                         annotations(["no match"]),
                         annotations(["alpha"], ["beta"]),
                         annotations(["repeat", "gamma"], ["beta", "not in document"])
                     ]})


def encode(texts):
    return np.tile(np.array([[0.6, 0.8]]), (len(texts), 1))


class TestBridgeData(unittest.TestCase):
    def test_topics(self):
        texts = ["alpha one", "beta", "gamma", "other", "alpha"]
        target = bridge.topic_indices(texts)
        # The first and last share a word, while remaining eligible scores tie at zero.
        np.testing.assert_array_equal(target, [4, 3, 0, 0, 0])
        self.assertEqual(target.dtype, np.int64)
        for n in (1, 2, 3):
            np.testing.assert_array_equal(bridge.topic_indices(texts[:n]), [-1] * n)

    def test_reference_groups_and_no_label_features(self):
        with patch.object(bridge.data, "fetch", side_effect=lambda _, s: [paper(s, s=="validation")]) as fetch:
            result = bridge.prepare("offline", encode)
        self.assertEqual([c.args[1] for c in fetch.call_args_list], ["train", "validation"])
        a, b, c = result["train"]
        self.assertEqual(a["groups"], [(0, 1)])
        self.assertTrue(a["singleton"])
        np.testing.assert_array_equal(a["y"], [1, 1, 0, 0, 1])
        self.assertEqual(b["groups"], [])  # Two singleton alternatives must not form a pair.
        self.assertTrue(b["singleton"])
        self.assertEqual(c["groups"], [])  # Repeated paragraph text and partial matches.
        self.assertFalse(c["singleton"])
        np.testing.assert_array_equal(c["y"], [0, 1, 1, 1, 1])
        self.assertIs(a["p"], b["p"])
        self.assertEqual(a["x"].shape, (5, 12))
        self.assertGreater(a["x"][0, 8], 0)
        np.testing.assert_allclose(a["x"][:, 10], 1)
        np.testing.assert_allclose(a["x"][:, 11], 0, atol=1e-6)
        for field in ("x", "q", "p", "topic"):
            np.testing.assert_array_equal(a[field], result["validation"][0][field])
        for field in ("x", "q", "p", "y"):
            self.assertEqual(a[field].dtype, np.float32)

    def test_encoder_order_and_blocks(self):
        calls = []
        def fetch(cache, split):
            return [paper(f"{split}-{i}") for i in range(13)]
        def embed(texts):
            calls.append(texts)
            return encode(texts)
        with patch.object(bridge.data, "fetch", side_effect=fetch):
            result = bridge.prepare("offline", embed)
        self.assertEqual(list(map(len, calls)), [96, 8, 96, 8])
        self.assertEqual(calls[1], ["alpha", "beta", "repeat", "repeat", "gamma", "alpha?", "alpha?", "mixed"])
        self.assertEqual(result["train"][-1]["pid"], 12)

    def test_invalid_split_and_embedding(self):
        with patch.object(bridge.data, "fetch", return_value=[paper("same")]):
            with self.assertRaisesRegex(ValueError, "Repeated"):
                bridge.prepare("offline", encode)
            with self.assertRaisesRegex(ValueError, "normalized"):
                bridge.prepare("offline", lambda texts: np.zeros((len(texts), 2)))


if __name__ == "__main__":
    unittest.main()
