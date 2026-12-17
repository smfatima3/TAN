"""Two independent corpora, with frozen MiniLM cosine and identical candidate sets."""
from collections import Counter
from pathlib import Path
import hashlib, json, os, random, re
import requests
import numpy as np
import torch
import data

ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
WEIGHTS = {
 'config.json':'953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
 'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
 'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
 'tokenizer_config.json':'acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b',
 'special_tokens_map.json':'303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3',
 'model.safetensors':'53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'}
SQUAD_URL='https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json'
SQUAD_SHA='95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9'
WIDTH=256


def verified(path,url,sha):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with requests.get(url,timeout=(30,180)) as response:
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=sha:
                raise ValueError('Unexpected download for '+path.name)
            tmp=path.with_suffix(path.suffix+'.part')
            tmp.write_bytes(response.content)
            tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Corrupt cache file '+path.name)
    return path


class Encoder:
    def __init__(self,cache):
        from transformers import AutoTokenizer, AutoModel
        self.cache=Path(cache)
        for name,sha in WEIGHTS.items():
            verified(self.cache/name,f'https://huggingface.co/{ENCODER}/resolve/{REVISION}/{name}',sha)
        opts=dict(local_files_only=True,trust_remote_code=False)
        self.tok=AutoTokenizer.from_pretrained(str(self.cache),**opts)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.net=AutoModel.from_pretrained(str(self.cache),use_safetensors=True,**opts)
        self.net.requires_grad_(False).to(self.device).eval()
        self.calls=0
        print('Frozen encoder',ENCODER,self.device,flush=True)

    @torch.inference_mode()
    def embed(self,texts):
        """Cache by ordered input, revision and pooling rule. No targets are encoded."""
        key=json.dumps([REVISION,WIDTH,'mean-v1',texts],ensure_ascii=False).encode('utf-8')
        dest=self.cache/'embedding'/ (hashlib.sha256(key).hexdigest()+'.npz')
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as cached:
                vectors=cached['vectors']
                clipped=cached['clipped']
        else:
            vectors=np.empty((len(texts),384),dtype='float32')
            clipped=np.zeros(len(texts),dtype=bool)
            batch=48 if self.device=='cuda' else 12
            order=np.argsort([len(t) for t in texts],kind='stable')
            for st in range(0,len(texts),batch):
                ix=order[st:st+batch]
                items=[texts[i] for i in ix]
                tokens=self.tok(items,add_special_tokens=True,truncation=False,padding=False,verbose=False)
                clipped[ix]=[len(t)>WIDTH for t in tokens['input_ids']]
                enc=self.tok(items,padding=True,truncation=True,max_length=WIDTH,return_tensors='pt')
                enc={k:v.to(self.device) for k,v in enc.items()}
                h=self.net(**enc).last_hidden_state.float()
                m=enc['attention_mask'].unsqueeze(-1)
                v=(h*m).sum(1)/m.sum(1).clamp_min(1)
                vectors[ix]=torch.nn.functional.normalize(v,dim=1).cpu().numpy()
            tmp=dest.with_suffix('.part.npz')
            np.savez_compressed(tmp,vectors=vectors,clipped=clipped)
            tmp.replace(dest)
            self.calls+=1
        if vectors.shape!=(len(texts),384) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
            raise ValueError('Invalid encoder output')
        return vectors,clipped


def squad(cache):
    source=verified(Path(cache)/'dev-v1.1.json',SQUAD_URL,SQUAD_SHA)
    articles=json.loads(source.read_text(encoding='utf-8'))['data']
    ids=[q['id'] for a in articles for p in a['paragraphs'] for q in p['qas']]
    assert len(articles)==len({a['title'] for a in articles})==48
    assert len(ids)==len(set(ids))==10570
    assert sum(len(a['paragraphs']) for a in articles)==2067
    return articles


def squad_pairs(article):
    # No answer offsets, strings, article titles, or section identifiers in the features.
    pairs=[(0,p['context']) for p in article['paragraphs']]
    if len(pairs)<4 or len(set(pairs))!=len(pairs):
        raise ValueError('Non-unique or trivial SQuAD candidate list')
    matched=[(q['question'],{i},False) for i,p in enumerate(article['paragraphs']) for q in p['qas']]
    return [''],pairs,matched


def read_split(cache,split,small,seen):
    iswiki=split=='squad_dev'
    records=squad(cache) if iswiki else data.fetch(cache,split)
    if not iswiki:
        ids={r['id'] for r in records}
        if not ids.isdisjoint(seen):
            raise ValueError('Paper ID reused')
        seen.update(ids)
    counts=Counter(available_documents=len(records))
    if small:
        n={'train':12,'validation':5,'squad_dev':3}[split]
        records=random.Random(2027).sample(records,n)
    counts['papers']=len(records)
    docs=[]
    for pid,record in enumerate(records):
        if iswiki:
            names,pairs,qs=squad_pairs(record)
            if small:
                qs=random.Random(pid+73).sample(qs,min(12,len(qs)))
            counts['questions']+=len(qs)
            counts['scored']+=len(qs)
        else:
            names,pairs,qs=data.match(record,counts)
        if not qs:
            continue
        counts['scored_papers']+=1
        counts['candidate_paragraphs']+=len(pairs)
        docs.append((pid,record.get('id',pid),names,pairs,qs))
    if not docs:
        raise ValueError('No scored documents')
    return docs,counts


def prepare(cache,split,small,seen,encoder):
    docs,counts=read_split(cache,split,small,seen)
    rows,cosines=[],[]
    for block in range(0,len(docs),12):
        group=docs[block:block+12]
        inputs=[]
        for _,_,_,pairs,qs in group:
            inputs.extend(t for _,t in pairs)
            inputs.extend(q for q,_,_ in qs)
        embeddings,clipped=encoder.embed(inputs)
        off=0
        for pid,ident,names,pairs,matched in group:
            texts=[p for _,p in pairs]
            sec=np.array([s for s,_ in pairs],dtype=np.int64)
            queries=[q for q,_,_ in matched]
            a=off+len(texts)
            b=a+len(matched)
            similarities=embeddings[a:b]@embeddings[off:a].T
            counts['clipped_paragraphs']+=int(clipped[off:a].sum())
            counts['clipped_questions']+=int(clipped[a:b].sum())
            off=b
            raw,headers=data.features(texts,queries,names,sec)
            shuffled=names.copy()
            random.Random('42:'+str(ident)).shuffle(shuffled)
            full=np.concatenate([raw,headers(names)],-1).astype('float32')
            alt=np.concatenate([raw,headers(shuffled)],-1).astype('float32')
            length=sum(len(re.findall(r'\w+|[^\w\s]', t.casefold())) for t in texts)
            for i,(_,hits,partial) in enumerate(matched):
                y=np.zeros(len(texts),dtype='float32')
                y[sorted(hits)]=1
                rows.append((full[i],y,pid,length,partial,alt[i],sec))
                cosines.append(similarities[i])
        assert off==len(inputs)
        if block%120==0 or block+12>=len(docs):
            print(split,'encoded documents',min(block+12,len(docs)),'/',len(docs),flush=True)
    assert len(rows)==len(cosines)==counts['scored']
    return rows,cosines,dict(counts)


def representation(rows,cosines,track):
    """Keep ten input slots for both tracks. Never access a heading in transfer."""
    if track not in ('body','hybrid') or len(rows)!=len(cosines):
        raise ValueError('Representation or alignment')
    transformed=[]
    for row,score in zip(rows,cosines):
        x,y,pid,length,partial,_,sec=row
        z=x.copy()
        z[:,8:10]=0
        if track=='hybrid':
            z[:,8]=score
            z[:,9]=score-score.mean()
        transformed.append((z,y,pid,length,partial,z,sec))
    return transformed
