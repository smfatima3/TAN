"""Small CPU regression checks. No external datasets are required."""

import unittest

import torch

from tan.model import TANClassifier, _neighbor_mean


def tiny(variant):
    return TANClassifier(
        vocab_size=32, num_labels=3, dim=12, heads=3, layers=2,
        max_length=8, k=2, dropout=0.0, variant=variant,
    )


class NeighborhoodTests(unittest.TestCase):
    def test_knn_gathers_other_tokens_within_each_batch_item(self):
        values = torch.tensor([[[0.], [8.], [2.]], [[7.], [6.], [2.]]], requires_grad=True)
        valid = torch.ones(2, 3, dtype=torch.bool)
        actual = _neighbor_mean(values, valid, 1, "knn")
        expected = torch.tensor([[[2.], [2.], [0.]], [[6.], [7.], [6.]]])
        torch.testing.assert_close(actual, expected)
        actual[0, 0].backward()
        torch.testing.assert_close(values.grad, torch.tensor([[[0.], [0.], [1.]], [[0.], [0.], [0.]]]))

    def test_local_uses_positions_and_self_does_not_mix(self):
        x = torch.tensor([[[0.], [8.], [2.]]])
        valid = torch.ones(1, 3, dtype=torch.bool)
        local = _neighbor_mean(x, valid, 1, "local")
        torch.testing.assert_close(local, torch.tensor([[[8.], [0.], [8.]]]))
        torch.testing.assert_close(_neighbor_mean(x, valid, 1, "self"), x)

    def test_padding_never_counts_as_a_neighbor(self):
        x = torch.tensor([[[4.], [4.1], [9.], [11.]], [[4.], [3.], [8.], [9.]]])
        valid = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 0]], dtype=torch.bool)
        expected = torch.tensor([[[10.], [0.], [7.5], [6.5]], [[0.], [3.], [0.], [0.]]])
        for variant in ("knn", "local"):
            with self.subTest(variant=variant):
                torch.testing.assert_close(_neighbor_mean(x, valid, 8, variant), expected)
        self.assertEqual(_neighbor_mean(x, valid, 1, "knn")[0, 0].item(), 9.)


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_all_variants_ignore_pad_ids_and_pad_positions(self):
        ids = torch.tensor([[5, 7, 1, 2, 3], [9, 5, 6, 7, 1], [0, 0, 0, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 0, 1, 1], [0, 0, 0, 0, 0]])
        for variant in ("knn", "local", "self", "dense"):
            with self.subTest(variant=variant), torch.no_grad():
                model = tiny(variant).eval()
                logits = model(ids, mask)
                self.assertEqual(logits.shape, (3, 3))
                self.assertTrue(torch.isfinite(logits).all())
                single = model(ids[:1, :3], mask[:1, :3])
                torch.testing.assert_close(logits[:2], single.expand(2, -1))
                torch.testing.assert_close(logits[2], model.classifier.bias)

    def test_matched_controls_and_projection_gradients(self):
        ids = torch.tensor([[5, 7, 1, 2], [9, 5, 6, 7]])
        sizes = {}
        for variant in ("knn", "local", "self", "dense"):
            model = tiny(variant)
            sizes[variant] = sum(p.numel() for p in model.parameters())
            loss = torch.nn.functional.cross_entropy(model(ids, ids > 0), torch.tensor([1, 2]))
            loss.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, (variant, name))
                self.assertTrue(torch.isfinite(p.grad).all(), (variant, name))
            if variant != "dense":
                self.assertGreater(model.layers[0].project.weight.grad.abs().sum().item(), 0)
        self.assertEqual(sizes["knn"], sizes["local"])
        self.assertEqual(sizes["knn"], sizes["self"])
        self.assertLess(sizes["dense"], sizes["knn"])

    def test_configuration_and_input_errors(self):
        for kwargs in ({"variant": "invalid"}, {"k": 0}, {"dim": 5, "heads": 2}):
            with self.assertRaises(ValueError):
                TANClassifier(32, 3, **kwargs)
        model = tiny("knn")
        ids = torch.ones(2, 9, dtype=torch.long)
        with self.assertRaises(ValueError):
            model(ids, ids)
        with self.assertRaises(ValueError):
            model(ids[:, :3], ids[:, :2])


if __name__ == "__main__":
    unittest.main()
