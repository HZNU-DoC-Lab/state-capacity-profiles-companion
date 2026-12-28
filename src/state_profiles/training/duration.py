import hashlib, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from state_profiles import artificial as n
from state_profiles.persistence import atomic, atomic_save, file_digest
from state_profiles.interventions.recurrent import evaluate, metrics
from state_profiles.training.width import batches, block
marks=(200,500,1000)
def execute(k,inputs,out,t):
    if k=='dose':return dose(inputs,out)
    if k=='panels':return panels(Path(inputs['dose']),out)
    a,ss=k.split('_seed');s=int(ss)
    def read(p):return torch.load(p,map_location='cpu',weights_only=False)
    old=read(inputs[k+'_h8']);prior=read(inputs[k+'_paired'])
    assert (old['model_family'],old['seed'],old['hidden_size'])==(a,s,8)
    assert prior['step']==prior['budget']==len(prior['steps'])==50 and prior['stream']==8 and prior['selection']=='last' and prior['scheduler'] is None
    assert all(int(z['step'])==50 for z in prior['optimizer']['state'].values())
    models={};opts={}
    for w in [32,8]:
        torch.manual_seed(s+w+37*n.MODEL_FAMILIES.index(a))
        models[w]=n.ArtificialRNN(a,w)
        opts[w]=torch.optim.AdamW(models[w].parameters(),lr=n.LR,weight_decay=1e-4)
    rng=np.random.default_rng(s+8)
    valid=block(batches(s+2000,8));ev=block(batches(s+1000,8))
    ck=t.root/'paired.pt'
    start=0;log=[];val=[];identity={}
    def restore(w,z):
        models[w].load_state_dict(z['model']);opts[w].load_state_dict(z['optimizer'])
    if ck.exists():
        z=read(ck)
        assert z['task']==t.id and z['budget']==1000
        for w in models:restore(w,z[w])
        torch.set_rng_state(z['torch_rng']);rng.bit_generator.state=z['numpy_rng']
        start,log,val,identity=z['step'],z['steps'],z['validation'],z['identity']
    else:restore(32,prior)
    for i in range(start+1,1001):
        x,y,m,_,_=n.mixed_batch(128,36,rng)
        h=hashlib.sha256(b''.join(z.numpy().tobytes() for z in [x,y,m])).hexdigest()
        if i<=50:assert prior['steps'][i-1]['stimuli_sha256']==h
        for w in (8,32):
            if i<=50 and w==32:
                log.append(dict(width=32,origin='scale01',**prior['steps'][i-1]));continue
            model=models[w];opt=opts[w];model.train()
            loss=n.masked_bce(torch.sigmoid(model(x)[0]),y,m)
            if not torch.isfinite(loss):raise ValueError((a,s,w,i,'nonfinite'))
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(width=w,origin='rebuild' if w==8 else 'resume',update=i,loss=loss.item(),gradient=float(grad),stimuli_sha256=h))
        if i==50:
            assert rng.bit_generator.state==prior['numpy_rng']
            torch.set_rng_state(prior['torch_rng'])
            weights=old['model_state_dict']
            reference=n.ArtificialRNN(a,8);reference.load_state_dict(weights);reference.eval()
            with torch.no_grad():
                gap=(torch.sigmoid(reference(ev[0])[0])-torch.sigmoid(models[8](ev[0])[0])).abs()
                identity=dict(old_H8=file_digest(inputs[k+'_h8']),paired_H32=file_digest(inputs[k+'_paired']),parent=prior['task'],parent_attempt=prior['attempt'],h8_weight_max=max(float((z-weights[j]).abs().max()) for j,z in models[8].state_dict().items()),h8_prob_max=float(gap.max()),stream_equal=True,steps_reused=50)
            torch.set_rng_state(prior['torch_rng'])
        if i==50 or i in marks:
            with torch.no_grad():
                for w,model in models.items():
                    model.eval();x,y,m,tasks,_=valid
                    p=torch.sigmoid(model(x)[0]).numpy()
                    for task in n.TASKS:
                        idx=m.numpy()&(tasks[:,None]==task)
                        val.append(dict(update=i,width=w,task=task,**metrics(p[idx],y.numpy()[idx],1/6 if task=='nback' else .5)))
        if i%50==0:
            z=dict(task=t.id,attempt=t.attempt,step=i,budget=1000,steps=log,validation=val,identity=identity,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,scheduler=None,selection='none')
            for w in models:z[w]=dict(model=models[w].state_dict(),optimizer=opts[w].state_dict())
            if i==50 or i in marks:atomic_save(t.root/f'paired{i}.pt',z)
            atomic_save(ck,z);t.heartbeat(dict(update=i,widths=[8,32]))
    atomic(out/'origin.json',identity)
    pd.DataFrame(log).to_csv(out/'learning.csv',index=False)
    pd.DataFrame(val).to_csv(out/'validation.csv',index=False)
    frames=[];features=[]
    for i in (50,*marks):
        z=read(t.root/f'paired{i}.pt')
        assert z['step']==i and z['task']==t.id
        atomic_save(out/f'paired{i}.pt',z)
        for w,model in models.items():
            restore(w,z[w]);model.eval()
            f,g=evaluate(model,ev,s,'paired32' if w==32 else 'rebuild8')
            frames.append(f.assign(update=i,width=w));features.append(g.assign(update=i,width=w))
        t.heartbeat(dict(evaluation=i))
    pd.concat(frames).to_csv(out/'metrics.csv',index=False)
    pd.concat(features).to_csv(out/'features.csv',index=False)

def dose(inputs,out):
    import json
    def merge(f):
        z=pd.concat([pd.read_csv(Path(p)/f).assign(arch=k.split('_seed')[0],seed=int(k.split('_seed')[1])) for k,p in inputs.items()],ignore_index=True)
        z.to_csv(out/f,index=False);return z
    d=merge('metrics.csv');merge('features.csv');merge('validation.csv');merge('learning.csv')
    pd.DataFrame([dict(key=k,**json.loads((Path(p)/'origin.json').read_text())) for k,p in inputs.items()]).to_csv(out/'checks.csv',index=False)
    keys=['update','arch','seed','task','load','period','width']
    b=d.query("condition=='baseline' and period=='all'").copy()
    b['above_prior']=b.prior_nll-b.nll;b['above_majority']=b.accuracy-b.majority
    b.groupby(['update','arch','task','load','width'])[['balanced_accuracy','accuracy','above_majority','above_prior','nll','predicted_positive']].mean().to_csv(out/'baseline.csv')
    rows=[]
    for metric in ('nll','accuracy','balanced_accuracy'):
        q=d.pivot(index=keys,columns='condition',values=metric)
        for c in q.columns:
            base='step_clean' if c.startswith('internal') else 'baseline'
            on=c[:-4].replace('output','state_noise') if c.endswith('_off') else c
            z=pd.DataFrame(dict(effect=q[c]-q[base],value=q[c],removal=q[c]-q[on] if c.endswith('_off') else np.nan)).unstack('width')
            z.columns=[j+str(w) for j,w in z.columns]
            rows.append(z.assign(condition=c,metric=metric,interaction=z.effect32-z.effect8,width_difference=z.value32-z.value8))
    pd.concat(rows).reset_index().to_csv(out/'contrasts.csv',index=False)
def panels(root,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    d=pd.read_csv(root/'metrics.csv').query("period=='all' and load==0 and condition=='baseline'")
    fig,axes=plt.subplots(3,3,figsize=(10,8),sharex=True,sharey=True)
    for i,a in enumerate(n.MODEL_FAMILIES):
        for j,task in enumerate(n.TASKS):
            ax=axes[i,j];ax.axhline(.5,ls=':',color='gray')
            for w,c in [(8,'#315688'),(32,'#c9692d')]:
                z=d.query('arch==@a and task==@task and width==@w').pivot(index='update',columns='seed',values='balanced_accuracy')
                ax.plot(range(4),z,color=c,alpha=.25);ax.plot(range(4),z.mean(axis=1),'o-',color=c,label=f'H={w}')
            if i==0:ax.set_title(task)
            if j==0:ax.set_ylabel(a+'\nBalanced accuracy')
            ax.set_xticks(range(4),[50,200,500,1000])
            if i==2:ax.set_xlabel('Optimization updates')
    axes[0,0].legend();fig.tight_layout()
    for ext in ('svg','pdf'):fig.savefig(out/('training.'+ext))
