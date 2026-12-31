"""Phase 2. Six ranker warm-up epochs, then one full joint epoch per seed.
No evaluation outcome is used for fitting, checkpoint selection or stopping.
"""
import random
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import numpy as np
import torch
from safetensors.torch import save_file, load_file

import h11_run as h
from h11_run import br, prev, data, old, enc, configure
import p2_data
import p2_net
import p2_full

KINDS = ('mini','bge')
JOBS = [(e, int(s)) for e in KINDS for s in br.SEEDS]
SOURCE = h.SOURCE + ('p1_features.py','p2_data.py','p2_net.py','p2_full.py','p2_run.py','app.py')
BS, FT_LR, HEAD_LR = 64, 1.e-5, 2.e-4

def prepare(root,ds):
    start=time.monotonic()
    configure()
    p2_data.prepare(root,ds)
    r=data.read(root/'ready.json')
    sources={n:data.sha(Path(__file__).with_name(n)) for n in SOURCE}
    if r['protocol']=='P2':
        if r['source']!=sources:
            raise ValueError('Code changed')
        return
    if r['protocol']!='H11':
        raise ValueError('Unknown protocol')
    r.update(protocol='P2',source=sources,jobs=JOBS, warm_epochs=br.EPOCHS,
             warm_lr=br.LR, warm_batch=256, joint_epochs=1, joint_batch=BS,
             transformer_lr=FT_LR, head_lr=HEAD_LR, cpu_seconds=time.monotonic()-start)
    br.write_json(root/'ready.json',r)

def base(root,e,s):
    return root/'checkpoints'/f'{e}_{s}'

def pending(root):
    return [j for j in JOBS if not base(root,*j).with_suffix('.json').exists()]

def snapshot(groups):
    return {k:[w.detach().clone() for w in p] for k,p in groups.items()}

def stats(groups,initial=None):
    vals=[]
    for k,params in groups.items():
        vec=[p.grad for p in params if p.grad is not None] if initial is None else [
            a.detach()-b for a,b in zip(params,initial[k],strict=True)]
        vals.append(torch.stack([v.float().square().sum() for v in vec]).sum().sqrt())
    out=dict(zip(groups,torch.stack(vals).tolist()))
    if not all(np.isfinite(x) and x>0 for x in out.values()):
        raise ValueError(f'Invalid gradient or change: {out}')
    return out

@torch.inference_mode()
def predict(net,encoder,val,n):
    net.eval()
    if encoder is not None:
        encoder.eval()
    scores=np.full((n,10),-1e8,np.float32)
    second=scores.copy()
    pairs=np.empty((n,2),np.int32)
    seen=np.zeros(n,int)
    for ids,inputs,*_ in val:
        v=inputs if encoder is None else p2_full.encode(encoder,inputs)
        out=net(*v)
        mask=inputs[3]
        a=out['logits'].masked_fill(~mask,-1.e8)
        j=a.argmax(1)
        b=out['conditional'][torch.arange(len(ids),device=a.device),j]
        k=out['joint'].flatten(1).argmax(1)
        w=a.size(1)
        scores[ids,:w]=a.cpu().numpy()
        second[ids,:w]=b.cpu().numpy()
        pairs[ids]=torch.stack((k//w,k%w),1).cpu().numpy()
        seen[ids]+=1
    order=np.stack((scores.argmax(1),second.argmax(1)),1).astype(np.int32)
    if (not (seen==1).all() or not np.isfinite(scores).all() or not np.isfinite(second).all()
        or (order[:,0]==order[:,1]).any() or (pairs[:,0]==pairs[:,1]).any()):
        raise ValueError('Bad predictions')
    return dict(first=scores,second=second,joint=order,set=pairs)

def warm(root,e,s,train,val,device,n):
    start=time.monotonic()
    torch.manual_seed(s)
    rng=random.Random(s)
    net=p2_net.Net().to(device)
    g=p2_net.groups(net)
    before=snapshot(g)
    opt=torch.optim.AdamW(net.parameters(),lr=br.LR,weight_decay=.01,fused=str(device).startswith('cuda'))
    history=[]
    for epoch in range(br.EPOCHS):
        total=torch.zeros((),device=device)
        count=0
        for ids,inputs,y,aux,groups,edge in rng.sample(train,len(train)):
            opt.zero_grad(set_to_none=True)
            loss=p2_net.loss(net(*inputs),y,aux,groups,edge)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(ids)
            count+=len(ids)
        history.append(float(total)/count)
    changes=stats(g,before)
    stop=time.monotonic()
    result=predict(net,None,val,n)
    dest=base(root,e,s)
    np.save(dest.with_suffix('.warm.npy'),result['joint'])
    save_file(net.state_dict(),str(dest.with_suffix('.warm.safetensors')))
    br.write_json(dest.with_suffix('.warm.json'),dict(loss=history,change=changes,
                  train_seconds=stop-start,total_seconds=time.monotonic()-start))

def full(root,e,s,train,val,device,n,deadline):
    start=time.monotonic()
    dest=base(root,e,s)
    partial=dest.with_suffix('.resume')
    torch.manual_seed(s)
    net=p2_net.Net().to(device)
    net.load_state_dict(load_file(str(dest.with_suffix('.warm.safetensors'))))
    tr=p2_full.Encoder(root,e).to(device)
    groups={**p2_net.groups(net),**{'encoder_'+k:v for k,v in p2_full.groups(tr).items()}}
    before=snapshot(groups)
    opt=torch.optim.AdamW([dict(params=net.parameters(),lr=HEAD_LR),
                           dict(params=tr.parameters(),lr=FT_LR)],weight_decay=.01,
                           fused=str(device).startswith('cuda'))
    done,count,loss_sum,elapsed,grad=0,0,0.,0.,None
    if partial.is_file():
        state=torch.load(partial,map_location='cpu',weights_only=True)
        net.load_state_dict(state['net'])
        tr.load_state_dict(state['tr'])
        opt.load_state_dict(state['opt'])
        done,count,loss_sum,elapsed,grad=state['progress']
        del state
    acc=torch.zeros((),device=device)
    order=random.Random(s+1000).sample(range(len(train)),len(train))
    for ix in range(done,len(order)):
        ids,inputs,y,aux,sets,edge=train[order[ix]]
        opt.zero_grad(set_to_none=True)
        loss=p2_net.loss(net(*p2_full.encode(tr,inputs)),y,aux,sets,edge)
        loss.backward()
        if grad is None:
            grad=stats(groups)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        torch.nn.utils.clip_grad_norm_(tr.parameters(),1.)
        opt.step()
        acc+=loss.detach()*len(ids)
        count+=len(ids)
        if (ix+1)%8==0 or ix+1==len(order):
            loss_sum+=float(acc)
            acc.zero_()
            if time.monotonic()>deadline-4:
                state=dict(net=net.state_dict(),tr=tr.state_dict(),opt=opt.state_dict(),
                           progress=[ix+1,count,loss_sum,elapsed+time.monotonic()-start,grad])
                torch.save(state,dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').replace(partial)
                br.write_json(dest.with_suffix('.progress.json'),dict(step=ix+1,steps=len(order)))
                return False
    if count!=data.read(root/'ready.json')['train']:
        raise ValueError('Fit coverage changed')
    changes=stats(groups,before)
    stop=time.monotonic()
    result=predict(net,tr,val,n)
    result['warm']=np.load(dest.with_suffix('.warm.npy'))
    np.savez(dest.with_suffix('.npz'),**result)
    for module,suffix in [(net,'.safetensors'),(tr,'.encoder.safetensors')]:
        save_file({k:v.detach().cpu().contiguous() for k,v in module.state_dict().items()},
                  str(dest.with_suffix(suffix)))
    hashes={f:data.sha(dest.with_suffix(f)) for f in
            ('.safetensors','.encoder.safetensors','.warm.safetensors','.npz')}
    br.write_json(dest.with_suffix('.json'),dict(encoder=e,seed=s,steps=len(order),examples=count,
                  joint_loss=loss_sum/count,first_gradient=grad,change=changes,
                  train_seconds=elapsed+stop-start,total_seconds=elapsed+time.monotonic()-start,
                  parameters=sum(p.numel() for p in net.parameters()),
                  encoder_parameters=sum(p.numel() for p in tr.parameters()),hashes=hashes))
    partial.unlink(missing_ok=True)
    dest.with_suffix('.progress.json').unlink(missing_ok=True)
    return True

def batches(root,e,device,warmup):
    br.BATCH['hotpot']=256 if warmup else BS
    v=np.load(root/(e+'.npy'),mmap_mode='r')
    return tuple(p2_data.batches(root,split,v,device,kind=e) for split in ('train','holdout'))

def run_slice(root,device,seconds=94,qa=False):
    start=time.monotonic()
    deadline=start+seconds
    configure()
    r=data.read(root/'ready.json')
    if r['protocol']!='P2':
        raise ValueError('Not ready')
    done=[]
    if qa:
        import h10_reader as reader
        if reader.encode(root,device,deadline):
            done.append('reader')
    else:
        if not (root/'mini.npy').exists():
            data.encode(root,device,deadline)
            if all(p.exists() for _,p in data.blocks(root)):
                np.save(root/'mini.npy',data.vector_table(root/'mini'))
        if time.monotonic()<deadline and enc.encode(root,device,deadline):
            for e in KINDS:
                todo=[s for kind,s in pending(root) if kind==e]
                if not todo or time.monotonic()>deadline-10:
                    continue
                warmdata=ftdata=None
                for s in todo:
                    dest=base(root,e,s)
                    if not dest.with_suffix('.warm.json').exists():
                        if time.monotonic()>deadline-14:
                            break
                        if warmdata is None:
                            warmdata=batches(root,e,device,True)
                        if time.monotonic()>deadline-12:
                            break
                        warm(root,e,s,*warmdata,device,r['questions'])
                        done.append(f'warm {e} {s}')
                    if time.monotonic()>deadline-8:
                        break
                    if ftdata is None:
                        ftdata=batches(root,e,device,False)
                    if time.monotonic()>deadline-5:
                        break
                    if not full(root,e,s,*ftdata,device,r['questions'],deadline):
                        break
                    done.append(f'joint {e} {s}')
                    print('Saved',done[-1],flush=True)
                if any(kind==e for kind,_ in pending(root)):
                    break
                del warmdata,ftdata
    cuda=str(device).startswith('cuda')
    if cuda:
        torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name() if cuda else 'cpu',
                seconds=time.monotonic()-start,completed=done,reader=qa)

def retrieve(root):
    if pending(root):
        raise ValueError('Incomplete fits')
    with np.load(root/'targets.npz') as z:
        a=dict(z)
    a['seeds']=np.asarray(br.SEEDS)
    for e in KINDS:
        for s in br.SEEDS:
            with np.load(base(root,e,s).with_suffix('.npz')) as z:
                for k in z.files:
                    a.setdefault(e+'_'+k,[]).append(z[k])
        for k in list(a):
            if k.startswith(e+'_'):
                a[k]=np.stack(a[k])
    if data.read(root/'ready.json')['dataset']=='wiki':
        a['types']=np.array([x['type'] for x in data.read(root/'qa-input.json')])
    return a

def pack(root):
    import h10_reader as reader
    if (root/'packed.json').exists():
        return
    start=time.monotonic()
    a=retrieve(root)
    rows=data.read(root/'holdout.json')
    order=np.full(a['y'].shape,-1,int)
    for i,row in enumerate(rows):
        if sorted(row['order'])!=list(range(a['lengths'][i])):
            raise ValueError('Permutation mismatch')
        order[i,:len(row['order'])]=row['order']
    ix=np.concatenate([a[e+'_joint'] for e in KINDS])
    pairs=np.take_along_axis(order[None],ix,axis=2)
    if np.any(pairs<0):
        raise ValueError('Padded selection')
    reader.prepare(root)
    reader.pack(root,data.read(root/'qa-input.json'),pairs)
    br.write_json(root/'packed.json',dict(order=JOBS,shape=list(pairs.shape),seconds=time.monotonic()-start))

def export(root,folder,compact=False):
    a=retrieve(root)
    files=['calls.json','split.json','encoders.json','ready.json','extras.json','holdout.json']
    if (root/'packed.json').exists():
        import h10_reader as reader
        if not reader.remaining(root):
            a['qa']=reader.score(root)
            with np.load(root/'reader.npz') as z:
                a['yesno']=z['yesno']
            files+=['reader.json','reader.npz','packed.json']
    np.savez_compressed(root/'scores.npz',**a)
    ds=data.read(root/'ready.json')['dataset']
    out=folder/('TAN-p2-'+ds+('-small' if compact else '')+'.zip')
    with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=1) as z:
        for f in files+['scores.npz']:
            z.write(root/f,f)
        for f in sorted((root/'checkpoints').glob('*')):
            if f.name.endswith(('.npz','.warm.npy','.encoder.safetensors')) and compact:
                continue
            if f.suffix in ('.json','.safetensors','.npz'):
                z.write(f,'checkpoints/'+f.name,compress_type=ZIP_STORED if f.name.endswith('.encoder.safetensors') else ZIP_DEFLATED)
    return out
