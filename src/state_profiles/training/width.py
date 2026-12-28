import importlib,os,hashlib,math,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from state_profiles.persistence import atomic_save
from state_profiles.persistence import file_digest,atomic
from state_profiles import artificial as n
def batches(seed,count):
    rng=np.random.default_rng(seed)
    return [n.mixed_batch(128,36,rng) for _ in range(count)]
def block(data):
    x,y,m,t,l=zip(*data)
    return torch.cat(x),torch.cat(y),torch.cat(m).bool(),np.array(sum(t,[])),np.concatenate(l)
from state_profiles.interventions.recurrent import evaluate, metrics
def train(arch,seed,stream,t,out,valid):
    rng=np.random.default_rng(seed+stream)
    torch.manual_seed(seed+32+37*n.MODEL_FAMILIES.index(arch))
    model=n.ArtificialRNN(arch,32)
    opt=torch.optim.AdamW(model.parameters(),lr=n.LR,weight_decay=1e-4)
    ck=t.root/('train'+str(stream)+'.pt')
    steps=[];val=[];start=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=False)
        assert state['task']==t.id and state['stream']==stream
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']);rng.bit_generator.state=state['numpy_rng']
        steps,val,start=state['steps'],state['valid'],state['step']
    for i in range(start,50):
        model.train()
        x,y,m,_,_=n.mixed_batch(128,36,rng)
        h=hashlib.sha256(b''.join(z.numpy().tobytes() for z in [x,y,m])).hexdigest()
        logits,_=model(x);loss=n.masked_bce(torch.sigmoid(logits),y,m)
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        steps.append(dict(update=i+1,loss=loss.item(),gradient=float(grad),stimuli_sha256=h))
        if (i+1)%5==0:
            model.eval()
            with torch.no_grad():
                x,y,m,tasks,_=valid
                p=torch.sigmoid(model(x)[0]).numpy()
                for task in n.TASKS:
                    idx=m.numpy()&(tasks[:,None]==task)
                    val.append(dict(update=i+1,task=task,**metrics(p[idx],y.numpy()[idx],1/6 if task=='nback' else .5)))
            atomic_save(ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,steps=steps,valid=val,step=i+1,stream=stream,task=t.id,attempt=t.attempt,budget=50,selection='last',scheduler=None))
            t.heartbeat(dict(stream=stream,update=i+1))
    assert len(steps)==50
    pd.DataFrame(steps).to_csv(out/f'train{stream}.csv',index=False)
    pd.DataFrame(val).to_csv(out/f'validation{stream}.csv',index=False)
    atomic_save(out/f'h32_stream{stream}.pt',torch.load(ck,weights_only=False,map_location='cpu'))
    return model.eval()
def summary(inputs,out):
    data=[];curves=[]
    for k,path in inputs.items():
        arch,seed=k.split('_seed')
        data.append(pd.read_csv(Path(path)/'metrics.csv').assign(arch=arch,seed=seed))
        for i in [8,32]:curves.append(pd.read_csv(Path(path)/f'validation{i}.csv').assign(arch=arch,seed=seed,stream=i))
    d=pd.concat(data);d.to_csv(out/'all_metrics.csv',index=False)
    pd.concat(curves).to_csv(out/'learning.csv',index=False)
    b=d.query("period=='all' and load==0 and condition=='baseline'").copy()
    b['acc_adv']=b.accuracy-b.majority;b['nll_adv']=b.prior_nll-b.nll
    b.groupby(['arch','task','arm'])[['accuracy','balanced_accuracy','nll','acc_adv','nll_adv','predicted_positive']].mean().reset_index().to_csv(out/'baseline.csv',index=False)
    keys=['arch','seed','task','load','period']
    rows=[]
    for key,g in d.groupby(keys):
        for metric in ['accuracy','balanced_accuracy','nll']:
            m=g.pivot(index='arm',columns='condition',values=metric)
            for cond in m.columns:
                ref='step_clean' if cond.startswith('internal') else 'baseline'
                effect=m[cond]-m[ref]
                on=cond[:-4] if cond.endswith('_off') else None
                if on and on.startswith('output'):on=on.replace('output','state_noise')
                for arm in ['paired32','native32']:
                    rows.append(dict(zip(keys,key),metric=metric,condition=cond,arm=arm,state8=effect.h8,state32=effect[arm],width=m.loc[arm,cond]-m.loc['h8',cond],interaction=effect[arm]-effect.h8,withdrawal8=m.loc['h8',cond]-m.loc['h8',on] if on else np.nan,withdrawal32=m.loc[arm,cond]-m.loc[arm,on] if on else np.nan))
    pd.DataFrame(rows).to_csv(out/'effects.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    fig,axs=plt.subplots(1,3,figsize=(11,4),sharey=True)
    for ax,task in zip(axs,n.TASKS):
        for i,a in enumerate(n.MODEL_FAMILIES):
            for arm,col in [('h8','#314964'),('paired32','#158877'),('native32','#c07637')]:
                z=b.query('task==@task and arch==@a and arm==@arm').sort_values('seed')
                ax.scatter(np.arange(len(z))+4*i,z.balanced_accuracy,s=32,facecolors='none' if arm=='native32' else col,edgecolors=col,label=arm if not i else None)
        ax.set_title(task);ax.set_xticks([1,5,9],['RNN','GRU','LSTM']);ax.axhline(.5,ls=':',color='grey')
    axs[0].set_ylabel('Balanced accuracy');axs[-1].legend();fig.tight_layout();fig.savefig(out/'competence.svg')
def execute(k,inputs,out,t):
    if k=='scale_summary':return summary(inputs,out)
    arch,ss=k.split('_seed');seed=int(ss)
    ck=torch.load(inputs[k+'_h8'],map_location='cpu',weights_only=True)
    assert (ck['model_family'],ck['seed'],ck['hidden_size'])==(arch,seed,8)
    model=n.ArtificialRNN(arch,8);model.load_state_dict(ck['model_state_dict']);model.eval()
    data=block(batches(seed+1000,8));valid=block(batches(seed+2000,8))
    orig=pd.read_csv(inputs['architecture_artificial_agent_fingerprints'])
    orig=orig[orig.agent_id==f'{arch}_s{seed}_h8_capacity'].iloc[0]
    frames=[];features=[]
    for arm,stream in [('h8',0),('paired32',8),('native32',32)]:
        z=model if not stream else train(arch,seed,stream,t,out,valid)
        f,ft=evaluate(z,data,seed,arm)
        if not stream:
            b=f.query("period=='all' and load==0 and condition=='baseline'").copy()
            b['old']=b.task.map(lambda task:orig['accuracy_'+task]);b['diff']=b.accuracy-b.old;b.to_csv(out/'readback.csv',index=False)
        frames.append(f);features.append(ft);t.heartbeat(dict(arm=arm,status='evaluated'))
    pd.concat(frames).to_csv(out/'metrics.csv',index=False)
    pd.concat(features).to_csv(out/'feature.csv',index=False)
