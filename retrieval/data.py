"""Paper-disjoint QASPER features. All statistics for ranking are within a paper."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import re
import numpy as np
import pyarrow.parquet as pq
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

REVISION = '06806e4608976fc2fac0a090ac425d5b2b29caf4'
MANIFEST = {
    'train': (888, '9af08092ee26c4f700202c1f90d1592b662926f23f3a308a10ff0a53345e37fe'),
    'validation': (281, '089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222'),
    'test': (416, '206d05a86672dc330a47de4ff95eb0042d5ce0c74a84885bc3d15c36ae67b86e'),
}


def fetch(cache, split):
    path = Path(cache) / ('qasper-' + split + '.parquet')
    count, sha = MANIFEST[split]
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f'https://huggingface.co/datasets/allenai/qasper/resolve/{REVISION}/qasper/{split}/0000.parquet'
        response = requests.get(url, timeout=(15, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != sha:
            raise ValueError('Invalid parquet download')
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError('Check data revision')
    records = pq.read_table(path, columns=['id', 'qas', 'full_text']).to_pylist()
    assert len(records) == len({r['id'] for r in records}) == count
    return records


def match(paper, counts):
    def norm(t):
        return ' '.join(t.split())
    sections = paper['full_text']
    names = [t or '' for t in sections['section_name']]
    pairs = [(i, norm(p)) for i, group in enumerate(sections['paragraphs'])
             for p in group if p and norm(p)]
    index = defaultdict(list)
    for i, (_, p) in enumerate(pairs):
        index[p].append(i)
    qas = paper['qas']
    assert len(qas['question']) == len(qas['answers'])
    matched = []
    for q, annotations in zip(qas['question'], qas['answers']):
        counts['questions'] += 1
        evidence = {norm(e) for a in annotations['answer'] if not a['unanswerable']
                    for e in a['evidence'] if e and norm(e)}
        hits = {i for text in evidence for i in index.get(text, [])}
        if not hits:
            counts['unmatched' if evidence else 'no_evidence'] += 1
            continue
        partial = any(e not in index for e in evidence)
        counts['partial'] += int(partial)
        counts['scored'] += 1
        matched.append((q, hits, partial))
    return names, pairs, matched


def features(texts, queries, names, section):
    """Construct features without gold arguments. Last two dimensions are heading features."""
    n = len(texts)
    vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
    x = vec.fit_transform(texts)
    q = vec.transform(queries)
    cosine = (q @ x.T).toarray()
    analyze = vec.build_analyzer()
    docs = [Counter(analyze(t)) for t in texts]
    wordsets = [set(analyze(t)) for t in queries]
    lengths = np.array([sum(d.values()) for d in docs])
    freq = Counter(t for d in docs for t in d)
    inv = {t: np.log(1 + (n - df + .5) / (df + .5)) for t, df in freq.items()}
    denom = 1.2 * (.25 + .75 * lengths / max(1., lengths.mean()))
    positions = np.arange(n) / max(n - 1, 1)
    all_rows = []
    for qi, words in enumerate(wordsets):
        bm, overlap = [], []
        for i, doc in enumerate(docs):
            common = words.intersection(doc)
            bm.append(sum(inv[t] * 2.2 * doc[t] / (doc[t] + denom[i]) for t in sorted(common)))
            overlap.append(len(common) / max(1, len(words)))
        lexical = np.array(bm)
        all_rows.append(np.column_stack([cosine[qi], lexical / 10, overlap, np.log1p(lengths) / 6,
                            positions, positions ** 2, cosine[qi] / max(.001, cosine[qi].max()),
                            lexical / max(.001, lexical.max())]))
    def heading_features(titles):
        sets = [set(analyze(t)) for t in titles]
        ov = [[len(words.intersection(sets[s])) / max(1, len(words)) for s in section]
              for words in wordsets]
        return np.stack([ov, (q @ vec.transform(titles).T).toarray()[:, section]], -1)
    return np.array(all_rows, dtype=np.float32), heading_features


def prepare(cache, splits):
    data, coverage, seen = {}, {}, set()
    for split in splits:
        records = fetch(cache, split)
        ids = {r['id'] for r in records}
        if not ids.isdisjoint(seen):
            raise ValueError('Shared paper IDs across splits')
        seen.update(ids)
        rows, counts = [], Counter(papers=len(ids))
        for pid, paper in enumerate(records):
            names, pairs, matched = match(paper, counts)
            if not matched:
                continue
            counts['scored_papers'] += 1
            texts = [p for _, p in pairs]
            sec = np.array([s for s, _ in pairs], dtype=np.int64)
            length = sum(len(re.findall(r'\w+|[^\w\s]', t.casefold())) for t in texts)
            raw, headers = features(texts, [q for q, _, _ in matched], names, sec)
            shuffled = names.copy()
            random.Random('42:' + str(paper['id'])).shuffle(shuffled)
            full = np.concatenate((raw, headers(names)), -1).astype('float32')
            swap = np.concatenate((raw, headers(shuffled)), -1).astype('float32')
            for i, (_, hits, partial) in enumerate(matched):
                y = np.zeros(len(texts), dtype=np.float32)
                y[sorted(hits)] = 1
                rows.append((full[i], y, pid, length, partial, swap[i], sec))
        coverage[split] = dict(counts)
        data[split] = rows
        print(split, dict(counts), flush=True)
    return data, coverage
