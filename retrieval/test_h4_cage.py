"""Offline checks for the independent CAGE reranking implementation."""
import io
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import h4_cage as cage


TEXTS = ["A trip to New York.", "Boston has 3 bridges.", "The mayor visited York.",
         "A ball bounced on a distant shore.", "No rain fell.", "21 ships arrived in New York."]
BASE = np.asarray([0.1, 0.6, -0.3, 0.54, -0.8, 0.13], np.float32)


def _direct(texts, epochs, seed):
    """Small, deliberately unbatched reference using explicit loops."""
    graphs = [cage._lexical(t) for t in texts]
    names = sorted({r for g in graphs for _, _, r, _ in g.edges})
    gen = torch.Generator().manual_seed(seed)
    bound = math.sqrt(6 / (cage.WIDTH + 128))
    w = torch.empty(len(names) + 1, cage.WIDTH, 128).uniform_(-bound, bound, generator=gen)
    w.requires_grad_(True)
    opt = torch.optim.Adam([w], lr=.001)

    def forward():
        z = []
        for g in graphs:
            x = torch.from_numpy(g.x)
            h = list(x @ w[0])
            for s, d, r, c in g.edges:
                h[d] = h[d] + c * (x[s] @ w[1 + names.index(r)])
            z.append(F.relu(torch.stack(h)).sum(0))
        z = F.normalize(torch.stack(z), dim=1)
        matrix = z @ z.T
        return (matrix.sum(1) - matrix.diag()) / (len(z) - 1)

    for _ in range(epochs):
        opt.zero_grad()
        forward().mean().backward()
        opt.step()
    return forward().detach().numpy()


class GraphTests(unittest.TestCase):
    def test_min_out_degree_and_relation_normalization(self):
        node = (np.ones(300), "NUM", "CARDINAL")
        g = cage._graph([node] * 4, [(0, 2, "a"), (1, 2, "a"), (1, 2, "a"),
                                    (0, 2, "b"), (1, 0, "b")])
        np.testing.assert_array_equal(g.x[:, -1], [1, 1, 2, 2])
        np.testing.assert_allclose(np.linalg.norm(g.x[:, :300], axis=1), [1, 1, 2, 2], atol=1e-6)
        self.assertEqual(set(g.edges), {(0, 2, "a", 1), (1, 2, "a", 1),
                                        (0, 2, "b", 2), (1, 0, "b", 1)})

    def test_parser_links_with_negation_and_pronoun(self):
        # Minimal spaCy-compatible fixture for "Ann ... She did not hire Bob".
        class Doc(list):
            sents = []

        doc = Doc()
        for i, (word, pos, dep) in enumerate([("Ann", "PROPN", "ROOT"), ("she", "PRON", "nsubj"),
                                              ("not", "PART", "neg"), ("hire", "VERB", "ROOT"),
                                              ("Bob", "PROPN", "dobj")]):
            tok = SimpleNamespace(i=i, lemma_=word, lower_=word.lower(), pos_=pos, tag_="",
                                  ent_type_="PERSON" if pos == "PROPN" else "", dep_=dep,
                                  vector=np.ones(300), children=[])
            doc.append(tok)
        doc[3].children = [doc[i] for i in (1, 2, 4)]
        graph = cage._parsed(doc)
        self.assertEqual(len(graph.x), 3)
        self.assertEqual(graph.edges, [(0, 2, "verb/not/hire", 2.)])

    def test_off_diagonal_cosine_is_within_query_only(self):
        z = torch.tensor([[1., 0.], [0., 1.], [3., 4.], [1., 0.]])
        result = cage._coherence(z, torch.tensor([0, 0, 0, 1]), torch.tensor([3, 1]))
        torch.testing.assert_close(result, torch.tensor([.3, .4, .7, 0.]))


class RerankingTests(unittest.TestCase):
    def test_spacy_cache_and_large_variable_length_queries(self):
        class Doc(list):
            sents = []

        class FakeParser:
            seen = []

            def pipe(self, texts, batch_size):
                self.seen.extend(texts)
                return [Doc() for _ in texts]

        nlp = FakeParser()
        large = [str(i) for i in range(257)]
        rows = [("q", large)] * 2 + [("q", ["0", "1"])] * 64
        base = np.zeros(2 * 257 + 2 * 64)
        batches = list(cage.prepare({"test": rows}, {"test": base}, nlp=nlp,
                                    batch_size=64, max_candidates=256))
        self.assertEqual(nlp.seen, large)
        self.assertEqual([start for _, start, _ in batches], [0, 257, 514])
        self.assertEqual([len(a["sizes"]) for _, _, a in batches], [1, 1, 64])
        for _, _, a in batches:
            got = cage.score_batch(a, epochs=1)
            np.testing.assert_allclose(got, .3, atol=1e-6)

    def test_matches_unbatched_reference_and_replay(self):
        groups = {"d": [("q", TEXTS, None, None)]}
        ds, start, arrays = next(cage.prepare(groups, {"d": BASE}, backend="lexical"))
        self.assertEqual((ds, start), ("d", 0))
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as saved:
            got = cage.score_batch(saved, seed=41, epochs=4)
        expected = .7 * BASE + .3 * _direct(TEXTS, epochs=4, seed=41)
        np.testing.assert_allclose(got, expected, atol=1e-6)

    def test_independent_of_labels_query_order_and_batch_size(self):
        groups = {"d": [("q", TEXTS, None, {"y": np.ones(len(TEXTS))})]}
        kwargs = dict(epochs=3, backend="lexical")
        expected = cage.scores(groups, {"d": BASE}, **kwargs)["d"]
        other = ["blue shore blue", "42", "!!!"]
        groups = {"d": [("x", other), ("q", TEXTS, None, {"y": np.zeros(len(TEXTS))}),
                        ("z", ["a"]), ("q", TEXTS[::-1])]}
        base = {"d": np.concatenate((BASE[:3], BASE, BASE[:1], BASE[::-1]))}
        for size in (1, 3, 4):
            got = cage.scores(groups, base, batch_size=size, **kwargs)["d"]
            np.testing.assert_allclose(got[3:9], expected, atol=1e-6)
            np.testing.assert_allclose(got[10:], expected[::-1], atol=1e-6)
            self.assertEqual(got[9], BASE[0])

    def test_top_five_set_fixed_and_tail_preserved(self):
        texts = TEXTS + ["New York", "a different city"]
        base = np.append(BASE, [-.32, -.82])
        out = cage.scores({"d": [("q", texts)]}, {"d": base},
                          backend="lexical", top_k=5, epochs=3)["d"]
        order = np.argsort(-out)
        self.assertEqual(set(order[:5]), set(np.argsort(-base)[:5]))
        np.testing.assert_array_equal(order[5:], np.argsort(-base)[5:])

    def test_invalid_input(self):
        groups = {"d": [("q", TEXTS)]}
        for values in (BASE[:-1], BASE[:, None], BASE * 5, BASE * np.nan):
            with self.assertRaises(ValueError):
                cage.scores(groups, {"d": values}, backend="lexical")
        with self.assertRaises(ValueError):
            cage.scores(groups, {"d": BASE}, backend="unknown")


if __name__ == "__main__":
    unittest.main()
