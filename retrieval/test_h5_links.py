"""Synthetic checks for directed, query-conditioned lexical features."""
import math
import random
import unittest

import numpy as np

from h5_links import DocumentLinks, FEATURE_NAMES, links


def reference(question, titles, bodies):
    """Independent, direct set calculations for pre-tokenized content words."""
    n = len(titles)
    b, t = [set(text.split()) for text in bodies], [set(text.split()) for text in titles]
    q = set(question.split())
    terms = set().union(*b, *t, q)
    df = {word: sum(word in passage for passage in b) for word in terms}
    idf = {word: 1 + math.log((n+1) / (df[word]+1)) for word in terms}

    def mass(words):
        return sum(idf[w] for w in words)

    def mention(i, j):
        tokens = bodies[i].split()
        name = titles[j].split()
        return bool(name) and any(tokens[k:k+len(name)] == name for k in range(len(tokens)))

    def cosine(i, j):
        def squares(words):
            return sum(idf[w]**2 for w in words)
        divisor = math.sqrt(squares(b[i]) * squares(b[j]))
        return squares(b[i] & b[j]) / divisor if divisor else 0.

    out = np.zeros((n, n, 8))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            strength = sum((2 / df[w])**2 for w in ((b[i] & b[j]) - q) if df[w] < n)
            novel = (q & (b[j] | t[j])) - (b[i] | t[i])
            out[i, j] = (mention(i, j), mention(j, i),
                         mass(t[j] & b[i]) / max(1., mass(t[j])),
                         mass(t[i] & b[j]) / max(1., mass(t[i])),
                         cosine(i, j), strength / (1 + strength),
                         mass(novel) / max(1., mass(q)),
                         bool(t[i]) and titles[i] == titles[j])
    return out


class TestLinks(unittest.TestCase):
    def test_exact_feature_meanings(self):
        self.assertEqual(FEATURE_NAMES, (
            "destination_title_mention", "source_title_mention",
            "destination_title_coverage", "source_title_coverage",
            "body_cosine", "nonquery_bridge", "novel_query_coverage", "same_heading"))
        q = "cat lion paris unseen lion"
        titles = ["paris", "blue river", "blue ocean", "paris"]
        bodies = ["lion blue river lion cat cat", "blue lion dog", "cat ocean blue", ""]
        np.testing.assert_allclose(links(q, titles, bodies), reference(q, titles, bodies),
                                   rtol=1e-6, atol=1e-7)

    def test_randomized_against_reference_and_permutations(self):
        rng = random.Random(881)
        vocab = [f"word{i}" for i in range(36)]
        for n in (2, 4, 8, 20, 40):
            def sample(max_len):
                return " ".join(rng.choices(vocab, k=rng.randrange(max_len+1)))
            titles = [sample(4) for _ in range(n)]
            bodies = [sample(90) for _ in range(n)]
            question = sample(17)
            expected = reference(question, titles, bodies)
            actual = links(question, titles, bodies)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            order = rng.sample(range(n), k=n)
            permuted = links(question, [titles[k] for k in order], [bodies[k] for k in order])
            np.testing.assert_array_equal(permuted, actual[order][:, order])

    def test_mention_directions_and_disambiguators(self):
        titles = ["Orion", "New-York (state)", "York", "New York (band)"]
        bodies = ["He left ＮＥＷ_YORK.", "From Yorkshire", "Orion appeared", "York, new"]
        edges = links("band", titles, bodies)
        self.assertEqual(edges[0, 1, 0], 1.)
        self.assertEqual(edges[1, 0, 1], 1.)
        self.assertEqual(edges[0, 1, 1], 0.)
        self.assertEqual(edges[1, 2, 0], 0.)  # No substring match inside Yorkshire.
        self.assertEqual(edges[3, 1, 0], 0.)  # Reversed words cover but do not name.
        self.assertEqual(edges[3, 1, 2], 1.)
        self.assertEqual(edges[1, 3, 7], 0.)  # Distinct full headings.
        self.assertEqual(edges[1, 3, 6], 1.)  # Full title counts for query coverage.
        self.assertEqual(edges[3, 1, 6], 0.)
        np.testing.assert_array_equal(edges[..., 0], edges[..., 1].T)
        np.testing.assert_array_equal(edges[..., 2], edges[..., 3].T)

    def test_four_paragraph_bridge_without_query_leakage(self):
        titles = ["Ash", "Beech", "Cedar", "Dogwood", "Elm"]
        bodies = ["Route starts at Beech", "Trail meets Cedar", "Pass leads to Dogwood",
                  "Road finishes near Maple", "Unrelated valley"]
        document = DocumentLinks(titles, bodies)
        x = document.for_question("Ash")
        np.testing.assert_array_equal(np.argwhere(x[..., 0]), [[0, 1], [1, 2], [2, 3]])
        self.assertTrue(np.all(x[0, :, 6] == 0.))
        for i in (1, 2, 3, 4):
            self.assertEqual(x[i, 0, 6], 1.)
        new = document.for_question("Maple")
        self.assertEqual(new[0, 3, 6], 1.)
        self.assertEqual(x[0, 3, 6], 0.)

    def test_rarity_excludes_query_and_universal_words(self):
        bodies = ["common rare broad", "common rare", "common broad", "common broad", "common"]
        pool = DocumentLinks([""]*5, bodies)
        base = pool.for_question("")
        self.assertAlmostEqual(base[0, 1, 5], .5)
        self.assertAlmostEqual(base[0, 2, 5], 4/13)
        self.assertEqual(base[0, 4, 5], 0.)
        self.assertEqual(pool.for_question("rare rare")[0, 1, 5], 0.)
        self.assertGreater(pool.for_question("rare")[0, 2, 5], 0.)

    def test_cache_isolation_and_identical_headings(self):
        titles = ["Main-Résults", "main re\u0301sults", "the", "THE"]
        bodies = ["Wheat", "Oats", "Rye", "Wheat"]
        document = DocumentLinks(titles, bodies)
        before = document.for_question("wheat")
        self.assertEqual(before[0, 1, 7], 1.)
        self.assertEqual(before[2, 3, 7], 0.)
        np.testing.assert_array_equal(before, links("wheat", titles, bodies))
        before[:] = np.nan
        titles[0], bodies[1] = "Other", "Changed"
        repeated = document.for_question("wheat")
        self.assertTrue(np.isfinite(repeated).all())
        self.assertEqual(repeated[0, 1, 7], 1.)
        self.assertEqual(document.for_question("oats")[0, 1, 6], 1.)

    def test_empty_singleton_and_duplicate_inputs(self):
        for n in (0, 1, 2, 7):
            for text in ("", "the and a", "word", "!!!", "7 7 7"):
                with self.subTest(n=n, text=text):
                    out = links(text, [text]*n, [text]*n)
                    self.assertEqual(out.shape, (n, n, 8))
                    self.assertEqual(out.dtype, np.float32)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertTrue(((out >= 0.) & (out <= 1.)).all())
                    self.assertFalse(out.diagonal(axis1=0, axis2=1).any())
                    if text in ("", "the and a", "!!!"):
                        self.assertFalse(out.any())
        with self.assertRaisesRegex(ValueError, "one title"):
            links("", ["x"], [])


if __name__ == "__main__":
    unittest.main()
