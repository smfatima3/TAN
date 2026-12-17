"""Gold-independent candidates with matched, disjoint QASPER splits."""
import hashlib, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import contextual, data

def read(cache,split,small,seen):
    source,counts=contextual.read_split(cache,split,small,seen)
    if small:
        source=sorted(source,key=lambda r:len(r[3]))[:2]
    titles={}
    if split!='squad_dev':
        table=pq.read_table(Path(cache)/('qasper-'+split+'.parquet'),columns=['id','title'])
        titles={r['id']:r['title'] or '' for r in table.to_pylist()}
    docs=[]; rows=[]
    for i,(pid,ident,names,pairs,qs) in enumerate(source):
        texts=[p for _,p in pairs]
        sec=np.array([s for s,_ in pairs],dtype=np.int64)
        questions=[q for q,_,_ in qs]
        qy=np.zeros((len(qs),len(texts)),dtype='float32')
        features,_=data.features(texts,questions,names,sec)
        features=np.pad(features,((0,0),(0,0),(0,2)))
        for j,(_,hits,partial) in enumerate(qs):
            qy[j,sorted(hits)]=1
            rows.append((features[j],qy[j],i,0,partial,features[j],sec))
        docs.append(dict(title=titles.get(ident,''),sections=names,texts=texts,questions=questions,
                         sec=sec,targets=qy))
    ids=[r[1] for r in source]
    info=dict(scored=len(rows),scored_papers=len(docs),
              ordered_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
              paragraphs=sum(len(d['texts']) for d in docs),pairs=sum(len(r[1]) for r in rows))
    if not small:
        assert counts['scored']==len(rows)
        info.update(counts)
    return docs,rows,info

