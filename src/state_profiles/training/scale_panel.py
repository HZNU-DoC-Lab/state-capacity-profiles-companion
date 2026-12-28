"""Paired widths, identical data stream, mixed or task-specific training."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from state_profiles import artificial as n
from state_profiles.persistence import atomic,atomic_save
from state_profiles.training.width import batches,block
from state_profiles.interventions.recurrent import evaluate,metrics

def execute(k,inputs,out,t):
    cfg=json.loads(Path(inputs['design']).read_text())
    stream,a,ss,ww=k.split(':');width=int(ww);cell=k.rsplit(':',1)[0]
    s=int(ss)
    assert s in cfg['seeds'] and a in n.MODEL_FAMILIES
    assert stream in n.TASKS or stream=='mixed'
    assert cfg['updates']==1000 and width in (16,64,128,256)
    torch.set_num_threads(1)
    models={};opts={}
    for w in [width]:
        torch.manual_seed(s+w+37*n.MODEL_FAMILIES.index(a))
        models[w]=n.ArtificialRNN(a,w)
        opts[w]=torch.optim.AdamW(models[w].parameters(),lr=n.LR,weight_decay=1e-4)
    rng=np.random.default_rng(s+8)
    valid=block(batches(s+2000,8))
    parent=json.loads(Path(inputs['parents']).read_text())[cell]
    from state_profiles.persistence import file_digest
    path=Path(parent['path'])/'learning.csv'
    assert file_digest(path)==parent['files']['learning.csv']
    import csv
    expected=[r['stimuli_sha256'] for r in csv.DictReader(path.open()) if int(r['width'])==8]
    assert len(expected)==1000
    ck=t.root/'paired.pt'
    marks=cfg['marks']
    start=0;log=[];val=[]
    def read(p):
        return torch.load(p,map_location='cpu',weights_only=False)
    if ck.exists():
        z=read(ck)
        assert z['task']==t.id and z['budget']==1000 and z['cell']==k and z['step']==len(z['steps'])
        start,log,val=z['step'],z['steps'],z['validation']
        for w in models:
            models[w].load_state_dict(z[w]['model'])
            opts[w].load_state_dict(z[w]['optimizer'])
            assert all(int(v['step'])==start for v in opts[w].state.values())
        torch.set_rng_state(z['torch_rng']);rng.bit_generator.state=z['numpy_rng']
    assert [r['stimuli_sha256'] for r in log]==expected[:start]
    for i in range(start+1,1001):
        if stream=='mixed':
            x,y,m,_,_=n.mixed_batch(128,36,rng)
        else:
            x,y,m,_=n.task_batch(stream,128,36,rng)
        h=hashlib.sha256(b''.join(b.numpy().tobytes() for b in [x,y,m])).hexdigest()
        if h!=expected[i-1]:raise ValueError(('stream mismatch',k,i))
        for w in [width]:
            model=models[w];opt=opts[w];model.train()
            loss=n.masked_bce(torch.sigmoid(model(x)[0]),y,m)
            if not torch.isfinite(loss):raise ValueError((k,w,i,'nonfinite'))
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(width=w,update=i,loss=loss.item(),gradient=float(grad),stimuli_sha256=h))
        if i in marks:
            with torch.no_grad():
                for w,model in models.items():
                    model.eval();vx,vy,vm,tasks,_=valid
                    prob=torch.sigmoid(model(vx)[0]).numpy()
                    for task in n.TASKS:
                        if stream not in ('mixed',task):continue
                        idx=vm.numpy()&(tasks[:,None]==task)
                        val.append(dict(update=i,width=w,task=task,**metrics(prob[idx],vy.numpy()[idx],1/6 if task=='nback' else .5)))
        if i%50==0:
            z=dict(task=t.id,attempt=t.attempt,cell=k,step=i,budget=1000,steps=log,validation=val,
                   torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,scheduler=None,selection='none')
            for w in models:z[w]=dict(model=models[w].state_dict(),optimizer=opts[w].state_dict())
            if i in marks:atomic_save(out/f'paired{i}.pt',z)
            atomic_save(ck,z);t.heartbeat(dict(cell=k,update=i,widths=[width],resumed_from=start))
    pd.DataFrame(log).to_csv(out/'learning.csv',index=False)
    pd.DataFrame(val).to_csv(out/'validation.csv',index=False)
    ev=block(batches(s+1000,8))
    frames=[];features=[]
    for i in marks:
        z=read(out/f'paired{i}.pt')
        assert z['step']==i and z['task']==t.id
        for w,model in models.items():
            model.load_state_dict(z[w]['model']);model.eval()
            f,g=evaluate(model,ev,s,'expanded'+str(width))
            if stream!='mixed':
                f=f[f.task==stream];g=g[g.task==stream]
            frames.append(f.assign(update=i,width=w));features.append(g.assign(update=i,width=w))
        t.heartbeat(dict(cell=k,update=1000,evaluated=i))
    pd.concat(frames).to_csv(out/'metrics.csv',index=False)
    pd.concat(features).to_csv(out/'features.csv',index=False)
    atomic(out/'origin.json',dict(cell=k,seed=s,source=stream,task=t.id,attempt=t.attempt,resumed_from=start,stream_equal=True,parent_task=parent["task"],parent_attempt=parent["attempt"],stream_hash=parent["stream"],params=sum(p.numel() for p in model.parameters()),init=s+width+37*n.MODEL_FAMILIES.index(a)))
