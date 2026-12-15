import unittest

from tan.qasper import paper_scores


class RetrievalTests(unittest.TestCase):
    def test_coverage_and_no_duplicate_gold(self):
        answers = [{"answer": [{"unanswerable": False, "evidence": ["  green frog", "table"]}]},
                   {"answer": [{"unanswerable": True, "evidence": ["red cat"]}]},
                   {"answer": [{"unanswerable": False, "evidence": ["table"]}]}]
        paper = {"id": "abc", "full_text": {"section_name": ["one", "two"],
                 "paragraphs": [["red cat", "blue hen"], ["green frog", "brown cow"]]},
                 "qas": {"question": ["green", "red", "brown"], "answers": answers}}
        n, coverage, scores = paper_scores(paper)
        self.assertEqual(n, 8)
        self.assertEqual(coverage, dict(questions=3, scored=1, no_text_evidence=1,
                                       unmatched=1, partly_matched=1))
        self.assertEqual(scores["body"], [(1.0, 0.5)])
        self.assertEqual(paper_scores(paper), (n, coverage, scores))
