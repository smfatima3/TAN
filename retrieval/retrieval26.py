"""Frozen 2026 retrieval controls with immutable files and explicit scoring routes."""
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import requests
import torch
import contextual

MODELS=json.loads(Path(__file__).with_name('models.json').read_text(encoding='utf-8'))
DENSE=('granite_r2','bekko','ultrabert')
POLICIES={'off':(), 'dense':DENSE, 'all':DENSE+('ettin',),
          **{name:(name,) for name in MODELS}}
LIMIT=256
PAIR_LIMIT=512


def prepare_files(name,store,registry=MODELS):
    manifest=registry[name]
    root=Path(store)/manifest['repo'].split('/')[-1]
    for file,sha in manifest['files'].items():
        path=root/file
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            url='https://huggingface.co/{}/resolve/{}/{}'.format(manifest['repo'],manifest['revision'],file)
            tmp=path.with_suffix(path.suffix+'.partial')
            digest=hashlib.sha256()
            with requests.get(url,stream=True,timeout=(20,180)) as res:
                res.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in res.iter_content(1024**2):
                        digest.update(chunk)
                        f.write(chunk)
            if digest.hexdigest()!=sha:
                raise ValueError('Unexpected download for '+file)
            tmp.replace(path)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
                raise ValueError('Unexpected cache file '+str(path))
    return root


class Scorer:
    def __init__(self,name,store):
        from transformers import AutoTokenizer,AutoModel
        self.name=name
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        root=prepare_files(name,store)
        self.limit=PAIR_LIMIT if name=='ettin' else LIMIT
        opts=dict(trust_remote_code=False,local_files_only=True)
        self.tok=AutoTokenizer.from_pretrained(str(root),**opts)
        self.prompt=''
        if name=='ettin':
            from sentence_transformers import CrossEncoder
            self.net=CrossEncoder(str(root),device=self.device,max_length=self.limit,**opts)
        else:
            # CPU BF16 emulation can be much slower than native FP32 kernels.
            dtype='auto' if self.device=='cuda' and torch.cuda.get_device_capability()[0]>=8 else torch.float32
            self.net=AutoModel.from_pretrained(str(root),use_safetensors=True,dtype=dtype,**opts)
            self.net.requires_grad_(False).to(self.device).eval()
            if name=='ultrabert':
                conf=json.loads((root/'config_sentence_transformers.json').read_text(encoding='utf-8'))
                self.prompt=conf['prompts']['query']
                assert self.prompt
        self.batch=32 if self.device=='cuda' else 8

    @torch.inference_mode()
    def vectors(self,texts):
        order=np.argsort([len(t) for t in texts],kind='stable')
        pieces=[]
        clipped=0
        for start in range(0,len(order),self.batch):
            items=[texts[i] for i in order[start:start+self.batch]]
            lengths=self.tok(items,padding=False,truncation=False,verbose=False)['input_ids']
            clipped+=sum(len(tokens)>self.limit for tokens in lengths)
            inp=self.tok(items,padding=True,truncation=True,max_length=self.limit,return_tensors='pt')
            inp={k:v.to(self.device) for k,v in inp.items() if k in ('input_ids','attention_mask')}
            h=self.net(**inp).last_hidden_state.float()
            if self.name=='bekko':
                mask=inp['attention_mask'].unsqueeze(-1)
                vec=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            else:
                vec=h[:,0,:]
            pieces.append(torch.nn.functional.normalize(vec,dim=1).cpu().numpy())
        return np.concatenate(pieces,axis=0)[np.argsort(order)],clipped

    def score(self,queries,texts):
        if self.name=='ettin':
            # Score every pair, with no first-stage shortlist or supervision.
            pairs=[(q,p) for q in queries for p in texts]
            clipped=0
            for start in range(0,len(pairs),128):
                q,p=zip(*pairs[start:start+128])
                toks=self.tok(list(q),list(p),padding=False,truncation=False,verbose=False)
                clipped+=sum(len(x)>self.limit for x in toks['input_ids'])
            pred=self.net.predict(pairs,batch_size=self.batch,show_progress_bar=False)
            scores=np.asarray(pred,dtype='float32').reshape(len(queries),len(texts))
            return scores,[0,0,clipped]
        doc,dp=self.vectors(texts)
        query,qp=self.vectors([self.prompt+q for q in queries])
        return query@doc.T,[dp,qp,0]


def verified_docs(cache,split,small,rows):
    source,_=contextual.read_split(cache,split,small,set())
    offset=0
    result=[]
    for pid,ident,names,pairs,matched in source:
        texts=[t for _,t in pairs]
        queries=[q for q,_,_ in matched]
        for _,hits,partial in matched:
            _,gold,row_id,_,flag,_,sections=rows[offset]
            if (row_id!=pid or len(gold)!=len(texts) or set(np.flatnonzero(gold))!=hits
                or bool(flag)!=bool(partial) or [i for i,_ in pairs]!=sections.tolist()):
                raise ValueError('Candidate or question order mismatch')
            offset+=1
        result.append((texts,queries))
    if offset!=len(rows):
        raise ValueError('Question counts differ')
    return result


def score_split(scorer,documents,cache,split):
    # Resume at document boundaries. Saved files contain scores only, never labels.
    dest=Path(cache)/'rank26'/scorer.name
    dest.mkdir(parents=True,exist_ok=True)
    predictions=[]
    fresh=0
    clip=np.zeros(3,dtype=int)
    elapsed=0.
    pair_count=0
    if scorer.device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for i,(texts,queries) in enumerate(documents):
        sig=['v2',MODELS[scorer.name]['revision'],scorer.limit,scorer.device,
             str(next(scorer.net.parameters()).dtype),texts,queries]
        key=hashlib.sha256(json.dumps(sig,ensure_ascii=False).encode('utf-8')).hexdigest()
        file=dest/(key+'.npz')
        if file.exists():
            with np.load(file,allow_pickle=False) as data:
                matrix=data['scores']
                clipped=data['clipped']
        else:
            begin=time.perf_counter()
            matrix,clipped=scorer.score(queries,texts)
            if scorer.device=='cuda': torch.cuda.synchronize()
            elapsed+=time.perf_counter()-begin
            fresh+=1
            tmp=file.with_suffix('.partial.npz')
            np.savez_compressed(tmp,scores=matrix,clipped=clipped)
            tmp.replace(file)
        assert matrix.shape==(len(queries),len(texts)) and np.isfinite(matrix).all()
        pair_count+=matrix.size
        clip+=clipped
        predictions.extend(list(matrix))
        if (i+1)%25==0 or i+1==len(documents):
            print(scorer.name,split,i+1,'/',len(documents),'documents',flush=True)
    cold=fresh==len(documents)
    stat=dict(model=scorer.name,split=split,device=scorer.device,
              dtype=str(next(scorer.net.parameters()).dtype),limit=scorer.limit,
              pairs=pair_count,documents=len(documents),new_documents=fresh,
              clipped_paragraphs=int(clip[0]) if scorer.name!='ettin' else None,
              clipped_queries=int(clip[1]) if scorer.name!='ettin' else None,
              clipped_pairs=int(clip[2]) if scorer.name=='ettin' else None,
              cold_scoring_seconds=elapsed if cold else None,
              cold_queries_per_second=len(predictions)/elapsed if cold and elapsed>0 else None,
              peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20
              if cold and scorer.device=='cuda' else None)
    return predictions,stat


def evaluate(names,cache,splits,small,docs,scores,metric):
    import transformers
    if not names:return []
    sources={s:verified_docs(cache,s,small,docs[s]) for s in splits}
    stats=[]
    for name in names:
        print('Loading',name,MODELS[name]['revision'],flush=True)
        scorer=Scorer(name,Path(cache)/'models26')
        for s in splits:
            pred,stat=score_split(scorer,sources[s],cache,s)
            scores[s][name]['fixed']=metric(docs[s],pred,extended=True)[0]
            stat.update(transformers=transformers.__version__,revision=MODELS[name]['revision'])
            stats.append(stat)
        del scorer
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return stats
