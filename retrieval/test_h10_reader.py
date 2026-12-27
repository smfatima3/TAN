"""Synthetic checks of frozen-reader inference, score layout, ties and normalisation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, processors

import h10_reader as reader


def fixture(folder):
    vocab = "[UNK] [CLS] [SEP] London France England Paris is in Europe".split()
    tok = Tokenizer(models.WordLevel(dict(zip(vocab,range(len(vocab)))), unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]",1),("[SEP]",2)])
    tok.save(str(folder/"tokenizer.json"))
    return tok


class TestReader(unittest.TestCase):
    def test_evaluate(self):
        self.assertEqual(reader.evaluate("The Louvre!", "louvre"), (100.,100.))
        self.assertEqual(reader.evaluate("Paris, France", "Paris London"), (0.,50.))
        self.assertEqual(reader.evaluate("yes indeed", "Yes"), (0.,0.))
        self.assertEqual(reader.evaluate("noanswer", "no"), (0.,0.))
        self.assertEqual(reader.evaluate("noanswer", "noanswer"), (100.,100.))
        self.assertEqual(reader.evaluate("no", "NO."), (100.,100.))

    def test_span(self):
        offsets = np.zeros((2,40,2), int)
        offsets[:,3:39] = np.stack((np.arange(36),np.arange(1,37)),axis=1)
        logits = np.zeros_like(offsets, dtype=float)
        logits[:,0,:] = 100.
        logits[:,39,:] = 100.
        logits[1,3,0] = 11.
        logits[1,33,1] = 10.
        logits[1,32,1] = 9.
        self.assertEqual(list(reader.decode(logits, offsets)), [(0,1),(0,30)])

    def test_pack_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"reader"
            folder.mkdir()
            tok = fixture(folder)
            context = [["France", ["Paris is in France"]], ["England", ["London is in England"]]]
            rows = [dict(question="Where?", context=context, answer=s) for s in ("Paris","YES")]
            ranks = np.array([[[0,1],[0,1]],[[1,0],[1,0]],[[0,1],[0,1]]])
            meta = reader.pack(root, rows, ranks)
            self.assertEqual(meta["unique"],4)
            self.assertEqual(reader.remaining(root),1)
            self.assertFalse(reader.encode(root,"cpu",0))
            with np.load(folder/"tokens-0.npz") as z:
                x = np.repeat((z["ids"] == tok.token_to_id("Paris"))[...,None],2,-1).astype(float)
            np.save(folder/"logits-0.npy",x)
            self.assertEqual(reader.remaining(root),0)
            actual = reader.score(root)
            self.assertEqual(actual.shape, (3,2,2))
            np.testing.assert_array_equal(actual[:,0], np.full((3,2),100.))
            np.testing.assert_array_equal(actual[:,1], np.zeros((3,2)))
            self.assertEqual(json.loads((root/"reader.json").read_bytes())["yesno"],1)
            with np.load(root/"reader.npz") as z:
                np.testing.assert_array_equal(z["yesno"], [False,True])
                np.testing.assert_array_equal(actual,z["unique_metrics"][z["index"]])
                np.testing.assert_array_equal(ranks,z["top2"])
            for bad in (np.zeros_like(ranks), ranks+1, ranks-1):
                with self.assertRaises(ValueError):
                    reader.pack(root, rows, bad)

    def test_bad_context(self):
        with self.assertRaises(ValueError):
            list(reader.decode(np.zeros((1,7,2)), np.zeros((1,7,2), int)))


if __name__ == "__main__":
    unittest.main()
