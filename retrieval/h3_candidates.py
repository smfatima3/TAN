"""Replay the two validation pools in exact H3 order for external retrieval baselines."""
from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import data
import bridge_data as bd
import h3_musique as mu
import h3_run as br


def pools(qcache, mcache):
    """Return (query, list of paragraphs, BM25 rank scores, annotations)."""
    qrows, mrows = [], []
    for pid,paper in enumerate(data.fetch(Path(qcache),"validation")):
        names,pairs,matched = data.match(paper,Counter())
        if not matched:
            continue
        labels = list(bd.reference_sets(paper,pairs))
        texts = [t for _,t in pairs]
        raw,_ = data.features(texts,[r[0] for r in labels],names,[s for s,_ in pairs])
        for (query,hits,groups,singleton),x in zip(labels, raw, strict=True):
            y = np.zeros(len(texts),dtype=np.float32)
            y[sorted(hits)] = 1
            qrows.append((query,texts,x[:,1],dict(pid=pid,y=y,groups=groups,singleton=singleton)))
    name = "musique_ans_v1.0_dev.jsonl"
    path = Path(mcache)/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=mu.FILES[name]:
        raise ValueError("Validation data digest mismatch")
    with path.open("rb") as f:
        for pid,line in enumerate(f):
            record = json.loads(line)
            texts = []
            def intern(t):
                texts.append(t)
                return len(texts)-1
            r = mu._row(record,pid,intern)
            mrows.append((texts[r["qi"]],[texts[i] for i in r["pi"]],r["base"][:,1],r))
    result = {"qasper":qrows,"musique":mrows}
    for ds,expected in (("qasper",(888,40973)),("musique",(2417,48315))):
        if (len(result[ds]),sum(len(r[1]) for r in result[ds]))!=expected:
            raise ValueError(ds+" population mismatch")
    return result


def digests(groups):
    result = {}
    for ds,rows in groups.items():
        h = hashlib.sha256()
        for q,ps,_,_ in rows:
            h.update(json.dumps([q,ps],ensure_ascii=False,separators=(",",":")).encode()+b"\n")
        labels = json.dumps(br.labels([r[3] for r in rows]),allow_nan=False).encode()
        result[ds] = dict(labels_sha256=hashlib.sha256(labels).hexdigest(),
                          input_sha256=h.hexdigest(),questions=len(rows),
                          candidates=sum(len(row[1]) for row in rows))
    return result


def inputs(groups,name,prompt):
    index = {}
    def intern(t):
        return index.setdefault(t,len(index))
    lookup = {}
    for ds,rows in groups.items():
        if name=="ettin":
            pair = [intern((q,t)) for q,ps,_,_ in rows for t in ps]
            lookup[ds+"_pair"] = np.array(pair,dtype=np.int64)
        else:
            query,doc = [],[]
            for q,ps,_,_ in rows:
                query.extend([intern(prompt+q)]*len(ps))
                doc.extend(intern(t) for t in ps)
            lookup[ds+"_q"] = np.array(query,dtype=np.int64)
            lookup[ds+"_p"] = np.array(doc,dtype=np.int64)
    return list(index),lookup


def scores(name,vec,lookup):
    if name=="ettin":
        return {ds:vec[lookup[ds+"_pair"]].reshape(-1) for ds in ("qasper","musique")}
    if not np.allclose(np.linalg.norm(vec,axis=1),1,atol=2e-3):
        raise ValueError("Expected normalized embeddings")
    return {ds:np.einsum("ij,ij->i",vec[lookup[ds+"_q"]],vec[lookup[ds+"_p"]])
            for ds in ("qasper","musique")}
