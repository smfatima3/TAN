"""Offline checks of hash selection, text overlap filters, and source provenance."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import h10_data as h


def record(qid, n=6):
    return dict(_id=qid, question="Where is " + qid + "?", answer="Anywhere", type="synthetic",
                context=[[str(i), ["Body", qid + str(i)]] for i in range(n)],
                supporting_facts=[["2", 0], ["0", 0], ["0", 1]])


def source(rows):
    return pa.Table.from_pylist([dict(r, context=json.dumps(r["context"]),
                                      supporting_facts=json.dumps(r["supporting_facts"])) for r in rows])


class DataTest(unittest.TestCase):
    def test_ordered_and_masked(self):
        dev = [record("D0"), record("D1"), record("D2")]
        shared = record("X0")
        shared["context"][3] = ["new title", [" ＢＯＤＹ\n", "d05 "]]
        repeated = dict(record("X1"), question=" WHERE\tis   d1? ")
        train = [shared, repeated, dict(record("X2"), _id="D2"), record("fit")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for base, rows in [("dev", dev), ("train", train)]:
                pq.write_table(source(rows), root/(base+".parquet"))
            expected = {p.name: h.digest(p) for p in root.glob("*.parquet")}
            with patch.object(h, "FILES", expected):
                got, held, report = h.load(root)
                self.assertEqual(got, [record("fit")])
                self.assertEqual(held, sorted(dev, key=lambda r: sha256(
                    b"TAN-h10-wiki-1\0"+r["_id"].encode()).digest()))
                self.assertEqual(report["train_skipped_before_limit"]["passage_overlap"], 1)
                self.assertEqual(report["train_skipped_before_limit"]["question_or_id"], 2)
                self.assertFalse(any(report["overlap"].values()))
                self.assertNotIn("Anywhere", json.dumps(report))
                (root/"train.parquet").write_bytes(b"bad file")
                with self.assertRaisesRegex(ValueError, "digest"):
                    h.load(root)

    def test_eligibility(self):
        missing = dict(record("bad"), supporting_facts=[["0", 0], ["extra", 1]])
        three = dict(record("three"), supporting_facts=[["0", 0], ["1", 0], ["2", 0]])
        duplicate = record("dup")
        duplicate["context"][3][1] = duplicate["context"][2][1]
        dup_title = record("title")
        dup_title["context"][3][0] = "0"
        alias = dict(record("alias"), question="WHERE IS A?")
        rows = [missing, three, duplicate, dup_title, record("b", 3), record("c", 11),
                record("a", 4), alias, record("z", 10)]
        got, _ = h.select(rows, 9)
        self.assertEqual(got, [record("a", 4), record("z", 10)])
        with self.assertRaisesRegex(ValueError, "repeated"):
            list(h.ordered(source([record("q"), record("q")])))


if __name__ == "__main__":
    unittest.main()
