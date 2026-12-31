"""Exercise the exact H10 key layouts and the full gradient path on CPU."""
import unittest
from unittest.mock import patch

import torch

import bridge_encoder
import h9_encoder
import p2_full
import p2_net
from test_p2_net import example


def mock_weights(kind):
    # Narrow feedforward sublayers keep the synthetic CPU tests lightweight.
    prefix = "bert." if kind == "bge" else ""
    state = {}
    def add(key, value):
        state[prefix+key] = value
    def norm(base):
        add(base+".weight", torch.ones(384))
        add(base+".bias", torch.zeros(384))
    def linear(base, h=384, w=384):
        add(base+".weight", torch.randn(h, w)*.02)
        add(base+".bias", torch.randn(h)*.02)
    add("embeddings.word_embeddings.weight", torch.randn(1024, 384))
    add("embeddings.position_embeddings.weight", torch.randn(128, 384))
    add("embeddings.token_type_embeddings.weight", torch.randn(2, 384))
    add("embeddings.position_ids", torch.arange(128))
    norm("embeddings.LayerNorm")
    linear("pooler.dense")
    for i in range(6 if kind == "mini" else 12):
        base = f"encoder.layer.{i}."
        for proj in ("query", "key", "value"):
            linear(base+"attention.self."+proj)
        linear(base+"attention.output.dense")
        norm(base+"attention.output.LayerNorm")
        linear(base+"intermediate.dense", h=32)
        linear(base+"output.dense", w=32)
        norm(base+"output.LayerNorm")
    return state


class FullTests(unittest.TestCase):
    def check_kind(self, kind):
        torch.manual_seed(42)
        with patch.object(bridge_encoder, "load_file", return_value=mock_weights(kind)):
            net = p2_full.Encoder("synthetic", kind)
            frozen = (bridge_encoder.MiniLM("synthetic") if kind == "mini"
                      else h9_encoder.FrozenBert("synthetic", kind))
        ids = torch.tensor([[101, 301, 213, 102], [101, 102, 0, 0]])
        reference = frozen(ids if kind == "mini" else ids.masked_fill(ids == 0, -1))
        torch.testing.assert_close(net(ids), reference)
        self.assertTrue(torch.equal(net(ids*0), torch.zeros(2, 384)))
        self.assertFalse(any("pooler" in name for name in net.state_dict()))
        batches, truth = example()
        mask = batches[3]
        qt = torch.randint(1, 1024, (4, 8))
        pt = torch.randint(1, 1024, (4, 10, 8)).masked_fill(~mask[..., None], 0)
        qt[:, 0] = 101
        pt[..., 0] = mask.long()*101
        inputs = p2_full.encode(net, (*batches[:-2], qt, pt))
        x, q, p, _, _, idx, attr = inputs[:7]
        torch.testing.assert_close(p.norm(dim=-1), mask.float())
        torch.testing.assert_close(x[..., 10], (p*q[:, None]).sum(-1))
        torch.testing.assert_close(x[..., 11].sum(1), torch.zeros(4))
        for k in range(4):
            expected = (p[k][:, None]*p[k][idx[k]]).sum(-1).masked_fill(idx[k] < 0, 0.)
            torch.testing.assert_close(attr[k, ..., 11], expected)
        ranker = p2_net.Net()
        loss = p2_net.loss(ranker(*inputs), *truth)
        loss.backward()
        groups = p2_full.groups(net)
        self.assertEqual(len(groups), net.depth+1)
        self.assertEqual(set(sum(groups.values(), [])), set(net.parameters()))
        for name, params in groups.items():
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in params), name)
            self.assertGreater(sum(float(p.grad.norm()) for p in params), 0., name)
        self.assertGreater(float(net.get(net.prefix+"embeddings.word_embeddings.weight").grad.norm()), 0.)

    def test_bge(self):
        self.check_kind("bge")

    def test_mini(self):
        self.check_kind("mini")


if __name__ == "__main__":
    unittest.main()
