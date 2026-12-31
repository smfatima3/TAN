"""Independent archive check. Run from p2 with downloaded zip and published SHA256."""
from pathlib import Path
import argparse, json, hashlib, io
import numpy as np
from zipfile import ZipFile

def require(ok,key):
    if not ok:
        raise ValueError(key)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify(path,digest):
    import safetensors.numpy as st
    require(sha(path)==digest.lower(),'Export file hash')
    with ZipFile(path) as z:
        def read(key):
            return json.loads(z.read(key))
        def load(key):
            with np.load(io.BytesIO(z.read(key)),allow_pickle=False) as zz:
                return dict(zz)
        ready=read('ready.json')
        ds=ready['dataset']
        require(ds in ('wiki','hotpot') and ready['protocol']=='P2','Run ID')
        expected={n:sha(Path(__file__).with_name(n)) for n in ready['source'] if Path(n).name==n}
        if expected!=ready['source']:
            for n,d in ready['source'].items():
                if expected.get(n)!=d:
                    print('Source mismatch',n)
            raise ValueError('Check source against deployed revision')
        jobs=[[e,s] for e in ('mini','bge') for s in (42,73,101,151,211)]
        require(jobs==ready['jobs'],'Seed order')
        a=load('scores.npz')
        labels=read('holdout.json')
        tr,n=ready['train'],ready['questions']
        require((tr,n)=={'wiki':(10000,2500),'hotpot':(20000,10000)}[ds],'Examples')
        require(len(labels)==n and all(row['n']==k and row['gold']==np.flatnonzero(y).tolist()
                for k,y,row in zip(a['lengths'],a['y'],labels)),'Support labels')
        complete=not path.name.endswith('-small.zip')
        fits=[]
        for index,(kind,s) in enumerate(jobs):
            prefix=f'checkpoints/{kind}_{s}'
            meta=read(prefix+'.json')
            warm=read(prefix+'.warm.json')
            require(meta['seed']==s and meta['encoder']==kind and meta['examples']==tr
                    and meta['steps']==(tr+63)//64 and len(warm['loss'])==6,'Coverage')
            require(len(meta['first_gradient'])=={'mini':17,'bge':23}[kind] and
                    set(meta['change'])==set(meta['first_gradient']),'Layer coverage')
            for d in (warm['change'],meta['first_gradient'],meta['change']):
                require(all(np.isfinite(v) and v>0 for v in d.values()),'Invalid layer gradient or update')
            require(np.isfinite(warm['loss']+[meta['joint_loss']]).all(),'Invalid loss')
            for suffix,d in meta['hashes'].items():
                if not complete and suffix in ('.npz','.encoder.safetensors'):
                    continue
                raw=z.read(prefix+suffix)
                require(hashlib.sha256(raw).hexdigest()==d,'Checkpoint mismatch '+prefix+suffix)
                if suffix.endswith('.safetensors'):
                    state=st.load(raw)
                    count=sum(w.size for w in state.values())
                    require(count==meta['encoder_parameters' if suffix.startswith('.encoder') else 'parameters']
                            and all(np.isfinite(w).all() for w in state.values()),'Weights')
                    del state
                else:
                    with np.load(io.BytesIO(raw)) as scores:
                        for k in ['first','second','joint','set','warm']:
                            require(np.array_equal(scores[k],a[kind+'_'+k][index%5]),'Score export')
                del raw
            first=a[kind+'_first'][index%5]
            second=a[kind+'_second'][index%5]
            pred=a[kind+'_joint'][index%5]
            valid=np.arange(10)<a['lengths'][:,None]
            row=np.arange(n)
            require(np.isfinite(first).all() and np.isfinite(second).all()
                    and (first[~valid]<-1e6).all() and (second[~valid]<-1e6).all()
                    and (second[row,pred[:,0]]<-1e6).all(),'Padding or repeated pick')
            require(np.array_equal(np.stack([x.argmax(1) for x in (first,second)],axis=1),pred),'Pair decision')
            hits=a['y'][row[:,None],pred]
            require((pred[:,0]!=pred[:,1]).all() and valid[row[:,None],pred].all(),'Invalid support set')
            fits.append(dict(**meta,warm=warm,complete2=100*float(hits.all(1).mean()),
                             recall2=100*float(hits.mean())))
            print(kind,s,round(fits[-1]['complete2'],3),'verified',flush=True)
        require(len({v['hashes']['.encoder.safetensors'] for v in fits})==10,'Repeated encoder')
        out=Path('results')/ds
        out.mkdir(exist_ok=True,parents=True)
        for name in ('scores.npz','reader.npz','reader.json','ready.json','packed.json',
                    'holdout.json','calls.json','extras.json','split.json','encoders.json'):
            if name in z.namelist():
                (out/name).write_bytes(z.read(name))
        dest=Path('analysis')/ds
        dest.mkdir(exist_ok=True,parents=True)
        record=dict(dataset=ds,archive=path.name,sha256=digest,full_weight_audit=complete,
                    fits=fits,calls=read('calls.json'),source=ready['source'])
        (dest/'audit.json').write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')
        print('Verified',ds,'calls',len(record['calls']),'total seconds',sum(x['seconds'] for x in record['calls']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('digest')
    args=p.parse_args()
    verify(args.file,args.digest)
