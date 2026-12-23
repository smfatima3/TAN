"""Offline tests of the BEAR-inspired fixed-pool proxy."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

import h4_bear as bear


class TreeExpansion(unittest.TestCase):
    def test_recursion_and_negative_ancestors(self):
        # Root 0 has two children. Its first child has its own child.
        # Root 4 and its child are a second, entirely negative, tree.
        cos = [.2, .8, .6, .9, -.6, -.4]
        parents = [-1, 0, 0, 1, -1, 4]
        child = (.9 / 3 + .8 / 2) / 3
        left = (.8 / 2 + .2 + child) / 3
        right = (.6 / 2 + .2) / 3
        root = (.2 + (left + right) / 2) / 3
        negative = (-.4 / 2 - .6) / 3
        expected = [root, left, right, child, (-.6 + negative) / 3, negative]
        np.testing.assert_allclose(bear.tree_expansion(cos, parents), expected)

    def test_bad_parent_or_score(self):
        for cosine, parents in [([.3], [0]), ([.3], [-2]), ([np.inf], [-1]),
                                ([.1, .2], [1, -1]), ([.1, .2], [-1])]:
            with self.assertRaises(ValueError):
                bear.tree_expansion(cosine, parents)


class Allocation(unittest.TestCase):
    def setUp(self):
        self.texts = [f"Title {i}\nA sentence. Another!" for i in range(8)]
        self.q = np.array([1., 0.])
        self.p = np.array([[1., i] for i in range(8)])
        self.pair = np.arange(8)

    def test_guided_then_recovered(self):
        args = self.texts, self.q, self.p, self.pair
        # Pair logits favor 7,6. Dense recovery favors 0,1.
        order = bear.rank(*args, dataset="musique")
        self.assertEqual(order[:4].tolist(), [7, 6, 0, 1])
        score = bear.scores(*args, dataset="musique")
        np.testing.assert_array_equal(np.argsort(-score), order)
        self.assertEqual(score.dtype, np.float32)
        np.testing.assert_array_equal(np.sort(order), np.arange(8))

    def test_qasper_within_document_order_and_overlap(self):
        args = self.texts, self.q, self.p, self.pair
        # A section containing guided slots should cost each paragraph once.
        order = bear.rank(*args, dataset="qasper", sections=[0, 0, 0, 1, 1, 2, 2, 2])
        self.assertEqual(order[:3].tolist(), sorted(order[:3]))
        self.assertTrue({6, 7}.issubset(order[:3]))
        np.testing.assert_array_equal(np.sort(order), np.arange(8))

    def test_section_and_sentence_levels_together(self):
        sections = [0, 0, 0, 1, 1, 2, 2, 2]
        blocks = [np.tile(row, (3, 1)) for row in self.p]
        with patch.object(bear, "tree_expansion", wraps=bear.tree_expansion) as expand:
            scores = bear.scores(self.texts, self.q, self.p, self.pair,
                                 dataset="qasper", sections=sections, sentence_vecs=blocks)
        parents = expand.call_args.args[1]
        self.assertEqual(parents[:4], [-1, 0, 0, 0])
        np.testing.assert_array_equal(parents[4:12], np.array(sections) + 1)
        np.testing.assert_array_equal(parents[12:], np.repeat(np.arange(4, 12), 3))
        np.testing.assert_array_equal(np.sort(scores), np.arange(1, 9))

    def test_single_document_fits_without_expansion(self):
        with patch.object(bear, "tree_expansion", side_effect=AssertionError):
            out = bear.rank(self.texts[:2], self.q, self.p[:2], self.pair[:2],
                            dataset="qasper")
        self.assertEqual(out.tolist(), [0, 1])

    def test_sentence_hits_use_distinct_paragraph_slots(self):
        self.assertEqual(bear.sentences(self.texts[0]), ["Title 0", "A sentence.", "Another!"])
        blocks = [np.repeat(self.q[None, :], 3, axis=0) for _ in self.texts]
        # Make paragraph 4's child evidence break a direct cosine tie.
        for i, block in enumerate(blocks):
            if i != 4:
                block *= -1
        out = bear.rank(self.texts, self.q, np.zeros_like(self.p), self.pair,
                        dataset="musique", sentence_vecs=blocks)
        self.assertEqual(out[:3].tolist(), [7, 6, 4])
        np.testing.assert_array_equal(np.sort(out), np.arange(8))

    def test_same_title_and_duplicate_text_remain_distinct_slots(self):
        texts = ["Shared\nSame."] * 8
        out = bear.rank(texts, self.q, self.p, self.pair, dataset="musique")
        self.assertEqual(out[:4].tolist(), [0, 1, 6, 7])
        np.testing.assert_array_equal(np.sort(out), np.arange(8))

    def test_invalid_inputs(self):
        args = self.texts, self.q, self.p, self.pair
        for kwargs in (dict(k=0), dict(sections=[1]), dict(sentence_vecs=[])):
            with self.assertRaises(ValueError):
                bear.rank(*args, dataset="qasper", **kwargs)
        with self.assertRaises(ValueError):
            bear.rank(self.texts, self.q, self.p, [np.nan] * 8, dataset="musique")
        with self.assertRaises(ValueError):
            bear.rank(self.texts, self.q, self.p[:-1], self.pair, dataset="musique")


@unittest.skipUnless(find_spec("transformers"), "Optional local HF parity check")
class EncoderParity(unittest.TestCase):
    def test_tiny_xlm_roberta_and_bert(self):
        import torch
        from transformers import BertConfig, BertModel, XLMRobertaConfig, XLMRobertaModel
        import h4_bge

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            for config, model, pad, types, eps in (
                (XLMRobertaConfig, XLMRobertaModel, 1, 1, 1e-5),
                (BertConfig, BertModel, 0, 2, 1e-12),
            ):
                cfg = config(vocab_size=128, hidden_size=32, intermediate_size=80,
                             num_hidden_layers=2, num_attention_heads=4, pad_token_id=pad,
                             type_vocab_size=types, layer_norm_eps=eps, max_position_embeddings=32)
                reference = model(cfg, add_pooling_layer=False).eval()
                net = h4_bge._Encoder(cfg.to_dict(), reference.state_dict()).eval()
                x = torch.tensor([[9, 6, 18, pad, pad], [5, 31, 24, 28, 7]])
                live = x.ne(pad)
                hidden = reference(input_ids=x, attention_mask=live).last_hidden_state
                if pad:
                    expected = torch.nn.functional.normalize(hidden[:, 0], dim=1)
                else:
                    expected = (hidden * live[..., None]).sum(1) / live.sum(1, keepdim=True)
                torch.testing.assert_close(net(x, live), expected, atol=2e-6, rtol=2e-6)
                low = net.bfloat16()(x, live)
                self.assertEqual(low.dtype, torch.float32)
                torch.testing.assert_close(low, expected, atol=.03, rtol=.03)


if __name__ == "__main__":
    unittest.main()
