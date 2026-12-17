"""Document preparation and fixed sentence embeddings for the HQDR reimplementation."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import torch
from torch.nn import functional as F
import retrieval26

PINS=json.loads(Path(__file__).with_name('hq_models.json').read_text())
LIMIT=384

def download(name,cache):
    return retrieval26.prepare_files(name,Path(cache)/'models26',PINS)

def words(vocab):
    tokens=(t.lstrip(chr(9601)).strip().lower() for t in vocab)
    return sorted({t for t in tokens if re.fullmatch('[a-z]+',t)})

class MPNet:
    def __init__(self,cache,device):
        from transformers import AutoTokenizer,AutoModel
        self.device=device
        root=download('mpnet',cache)
        self.store=Path(cache)/'mpnet-v1'
        self.store.mkdir(parents=True,exist_ok=True)
        opts=dict(local_files_only=True,trust_remote_code=False)
        self.tok=AutoTokenizer.from_pretrained(str(root),**opts)
        self.net=AutoModel.from_pretrained(str(root),use_safetensors=True,**opts).requires_grad_(False).eval().to(device)
        self.batch=24 if device=='cuda' else 6
    @torch.inference_mode()
    def encode(self,texts,*,cached=True):
        if cached:
            key=[PINS['mpnet']['revision'],LIMIT,self.device,texts]
            path=self.store/(hashlib.sha256(json.dumps(key).encode()).hexdigest()+'.npz')
            if path.exists():
                with np.load(path,allow_pickle=False) as r:
                    a=r['a']
                    assert a.shape==(len(texts),768) and np.isfinite(a).all()
                    return torch.from_numpy(a),int(r['clipped'])
        order=np.argsort([len(t) for t in texts],kind='stable')
        result=torch.empty((len(texts),768))
        clipped=0
        for i in range(0,len(texts),self.batch):
            ix=order[i:i+self.batch]
            batch=[texts[j] for j in ix]
            if cached:
                raw=self.tok(batch,truncation=False,padding=False,verbose=False)
                clipped+=sum(len(x)>LIMIT for x in raw['input_ids'])
            items=self.tok(batch,truncation=True,padding=True,max_length=LIMIT,return_tensors='pt')
            inp={k:t.to(self.device) for k,t in items.items() if k in ['input_ids','attention_mask']}
            hidden=self.net(**inp).last_hidden_state.float()
            mask=inp['attention_mask'].unsqueeze(-1)
            result[ix]=F.normalize((hidden*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1).cpu()
        assert torch.isfinite(result).all()
        if cached:
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,a=result.numpy(),clipped=clipped)
            tmp.replace(path)
        return result,clipped
    def codebook(self,cache,small):
        root=download('llama_vocab',cache)
        words_all=words(json.loads((root/'tokenizer.json').read_text(encoding='utf8'))['model']['vocab'])
        assert len(words_all)==15562
        if small:words_all=words_all[::122][:128]
        return self.encode(words_all)[0].clone().to(self.device)
    def document(self,doc,cached=True):
        inputs=[doc['title']]+doc['sections']+doc['texts']+doc['questions']
        e,clipped=self.encode(inputs,cached=cached)
        cut=len(inputs)-len(doc['questions'])
        return dict(x=e[:cut].clone().to(self.device),q=e[cut:].clone().to(self.device),
                    sec=torch.as_tensor(doc['sec'],dtype=torch.long,device=self.device),
                    ns=len(doc['sections']),clipped=clipped)
