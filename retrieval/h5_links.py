"""Question-conditioned lexical edges for supplied pools of candidate passages.

Rows are sources, columns are destinations. All statistics are local to the
current pool. Only the question, titles and bodies are inputs. Use one
DocumentLinks instance per QASPER paper or links() for a single MuSiQue pool.
"""
import re
import unicodedata

import numpy as np


FEATURE_NAMES = (
    "destination_title_mention", "source_title_mention",
    "destination_title_coverage", "source_title_coverage",
    "body_cosine", "nonquery_bridge", "novel_query_coverage", "same_heading",
)

_WORD = re.compile(r"\w+")
_QUALIFIER = re.compile(r"\s+\([^()]*\)\s*$")
_STOP = frozenset("""
    a an and are as at be been being by did do does for from had has have he her
    his how in into is it its of on or s she that the their there these they this
    those to was were what when where which who whom whose why will with would
""".split())


def _words(text):
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold().replace("_", " "))


class DocumentLinks:
    """Precompute pool statistics and the six lexical features independent of q.

    Text uses Unicode NFKC, case folding and alphanumeric words. Phrases retain
    internal function words. Word sets omit _STOP. For mentions and title
    coverage only, remove a final parenthetical qualifier such as "(film)".
    IDF(t) = 1 + log((n+1)/(df(t)+1)), with df counting distinct bodies.

    Channels for i -> j, in FEATURE_NAMES order:

    0, 1. Body i contains the full title phrase of j, and conversely. A title
          with no content words never matches.
    2, 3. Fraction of the IDF mass of distinct title words of j present in
          body i, and conversely.
    4.    Cosine of binary body word vectors scaled by IDF.
    5.    x/(1+x), where x sums (2/df)**2 over distinct words shared by both
          bodies, excluding question words and terms present in every body.
    6.    Fraction of query IDF mass covered by j but absent from i. Both
          titles and bodies count. Unseen query terms stay in the denominator.
    7.    Equal full title word sequences containing at least one content word.

    Zero denominators and self edges produce zero. No truncation, corpus-wide
    vocabulary, ordering, label, answer or decomposition features are used.
    """

    def __init__(self, titles: list[str], bodies: list[str]):
        n = len(bodies)
        if len(titles) != n:
            raise ValueError("Expected one title per body")
        body_words = [_words(text) for text in bodies]
        title_words = [_words(text) for text in titles]
        short = [_words(_QUALIFIER.sub("", t)) if "(" in t else words
                 for t, words in zip(titles, title_words)]
        text = [" " + " ".join(words) + " " for words in body_words]
        body = [set(words) - _STOP for words in body_words]
        title = [set(words) - _STOP for words in short]
        full = title if short == title_words else [set(words) - _STOP for words in title_words]
        headings = [" ".join(tokens) if words else "" for tokens, words in zip(title_words, full)]
        vocab = sorted(set().union(*body, *full))
        self._index = {word: j for j, word in enumerate(vocab)}

        def presence(sets):
            result = np.zeros((n, len(vocab)), dtype=bool)
            for i, words in enumerate(sets):
                result[i, [self._index[t] for t in words]] = True
            return result

        b = self._body = presence(body)
        title_bits = presence(title)
        self._all = b | (title_bits if full is title else presence(full))
        df = b.sum(axis=0)
        self._idf = 1 + np.log((n+1) / (df+1))
        self._unseen = 1 + np.log(n+1)
        self._base = np.zeros((n, n, len(FEATURE_NAMES)), dtype=np.float32)
        for j, words in enumerate(short):
            if title[j]:
                phrase = " " + " ".join(words) + " "
                self._base[:, j, 0] = [phrase in passage for passage in text]
            if headings[j]:
                self._base[:, j, 7] = [h == headings[j] for h in headings]
        self._base[..., 1] = self._base[..., 0].T
        selected = title_bits.any(axis=0)
        weights = title_bits[:, selected] * self._idf[selected]
        fraction = weights / np.maximum(1., weights.sum(axis=1, keepdims=True))
        self._base[..., 2] = b[:, selected] @ fraction.T
        self._base[..., 3] = self._base[..., 2].T

        # Unique words count towards norms but cannot contribute to a dot
        # product across two different passages.
        shared = df >= 2
        common = b[:, shared].astype(np.float64)
        norms = np.sqrt(np.maximum(1., b @ np.square(self._idf)))
        unit = common * self._idf[shared] / norms[:, None]
        self._base[..., 4] = unit @ unit.T
        self._rarity = np.zeros(len(vocab))
        self._rarity[shared] = np.where(df[shared] < n, (2 / df[shared])**2, 0.)
        self._overlap = (common * self._rarity[shared]) @ common.T

    def for_question(self, question: str) -> np.ndarray:
        """Return independent float32 features of shape (n, n, 8) in [0, 1]."""
        edges = self._base.copy()
        query = set(_words(question)) - _STOP
        ix = [self._index[t] for t in sorted(query) if t in self._index]
        shared = self._overlap
        if ix:
            present = self._body[:, ix]
            shared = shared - (present * self._rarity[ix]) @ present.T
            present = self._all[:, ix]
            weights = self._idf[ix]
            total = weights.sum() + self._unseen * (len(query) - len(ix))
            edges[..., 6] = ((~present) * (weights / total)) @ present.T
        shared = np.maximum(0., shared)
        edges[..., 5] = shared / (1 + shared)
        indices = np.arange(len(edges))
        edges[indices, indices] = 0.
        return np.clip(edges, 0., 1., out=edges)


def links(question: str, titles: list[str], bodies: list[str]) -> np.ndarray:
    """Compute the eight directed features for one question and its pool."""
    return DocumentLinks(titles, bodies).for_question(question)
