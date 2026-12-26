"""Small CPU checks of the follow-up protocol."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from safetensors.torch import load_file
from test_h5_model import rows
import h6_run as h


class TestH6(unittest.TestCase):
    def test_matched_inputs(self):
        self.assertEqual(len(set(h.JOBS)), 40)
        for ds in ("qasper", "musique"):
            _, inputs, *_ = h.prev.batches(ds, rows(ds), "cpu", False)[0]
            for mode in ("destination", "lexical"):
                net = h.ranker(16, mode).eval()
                out = net(*inputs)
                self.assertTrue(torch.equal(out["read_edges"], inputs[-2][..., :3]))
                torch.testing.assert_close(out["weights"].sum(-1), inputs[3].float())
                if mode == "lexical":
                    torch.testing.assert_close(out["weights"], h.h5.masked_prob(
                        h.affinity(inputs[-1]), out["live"]))
                    with torch.no_grad():
                        for p in net.sender.parameters():
                            p.add_(3.)
                    torch.testing.assert_close(out["logits"], net(*inputs)["logits"])
                else:
                    changed = net(*inputs[:-1], torch.randn_like(inputs[-1]))
                    torch.testing.assert_close(out["logits"], changed["logits"])
                    for dest in range(inputs[0].size(1)):
                        v = out["edge_logits"][0][inputs[-2][0] == dest]
                        if len(v):
                            torch.testing.assert_close(v, v[0].expand_as(v))
                    out["logits"][:, 0].sum().backward()
                    self.assertGreater(float(net.sender[0].weight.grad.abs().sum()), 0.)

    def test_roundtrip(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h.br.BATCH["hotpot"], h.br.BUDGET["hotpot"] = 256, 4
            for ds, modes in h.ARMS.items():
                r = rows(ds)
                train, val = (h.prev.batches(ds, r, "cpu", training) for training in (True, False))
                for mode in modes:
                    if mode == "setce":
                        continue
                    job = (ds, mode, 42)
                    s = h.fit(root, *job, train, val, r, "cpu")
                    self.assertEqual(len(s["losses"]), 6)
                    path = h.prev.prefix(root, *job)
                    self.assertNotIn(job, h.pending(root))
                    net = h.ranker(16, mode).eval()
                    net.load_state_dict(load_file(str(path.with_suffix(".safetensors"))))
                    with np.load(path.with_suffix(".npz")) as z:
                        np.testing.assert_array_equal(h.evaluate(net, val, r)["scores"], z["scores"])


if __name__ == "__main__":
    unittest.main()
