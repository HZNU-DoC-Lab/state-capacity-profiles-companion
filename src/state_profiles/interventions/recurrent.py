import numpy as np,pandas as pd,torch
from state_profiles import artificial as n
def metrics(p,y,prior):
    y=y.astype(bool);q=p>=.5
    tp=int((q&y).sum());tn=int((~q&~y).sum());pos=int(y.sum());neg=len(y)-pos
    p=np.clip(p.astype(float),1e-6,1-1e-6)
    return dict(n=len(y),tp=tp,tn=tn,fp=neg-tn,fn=pos-tp,positive_rate=pos/len(y),predicted_positive=q.mean(),accuracy=(tp+tn)/len(y),balanced_accuracy=(tp/pos+tn/neg)/2 if pos*neg else np.nan,majority=max(pos,neg)/len(y),prior_nll=-(pos*np.log(prior)+neg*np.log(1-prior))/len(y),nll=-np.where(y,np.log(p),np.log1p(-p)).mean(),brier=np.mean((p-y)**2))
@torch.no_grad()
def evaluate(model,data,seed,arm):
    x,y,mask,tasks,loads=data;hidden=model.hidden_size
    rows=[];features=[]
    h,_=model.rnn(x)
    noise=torch.randn(h.shape,generator=torch.Generator().manual_seed(seed+3000))
    def record(name,z,tau=1,lapse=0):
        p=n.apply_lapse(torch.sigmoid(model.out(z).squeeze(-1)/tau),lapse).numpy()
        for task in n.TASKS:
            for load in ([0,1,2,3] if task=='nback' else [0]):
                use=(tasks==task)&((loads==load) if load else True)
                for period,start,end in [('all',0,36),('early',0,18),('late',18,36)]:
                    idx=mask.numpy()&use[:,None]&(np.arange(36)>=start)&(np.arange(36)<end)
                    rows.append(dict(arm=arm,task=task,load=load,period=period,condition=name,**metrics(p[idx],y.numpy()[idx],1/6 if task=='nback' else .5)))
                if load:continue
                idx=mask.numpy()&use[:,None]
                v=z.numpy()[idx].astype(float);v0=v-v.mean(0)
                eig=np.linalg.eigvalsh(v0.T@v0/len(v)).clip(0)
                vals=p[idx].astype(float).clip(1e-6,1-1e-6)
                err=((p>=.5)!=y.numpy());adj=idx[:,1:]&idx[:,:-1]
                features.append(dict(arm=arm,task=task,condition=name,participation=eig.sum()**2/(eig@eig) if eig.sum() else np.nan,hidden_variability=v.std(0).mean(),mean_hidden_abs=np.abs(v).mean(),entropy=-np.mean(vals*np.log(vals)+(1-vals)*np.log1p(-vals)),confidence_sd=np.abs(vals-.5).std(),error_transition=(err[:,1:]&err[:,:-1])[adj].mean(),volatility=np.abs(np.diff(p,axis=1))[adj].mean()))
    record('baseline',h)
    for st in n.STATE_CONFIGS:
        record(st.name,h*st.update_gain*st.memory_decay+noise*st.hidden_noise_sigma,st.tau,st.lapse)
    for sd in (0.,.06,.16):
        for stop in ([36] if not sd else [36,18]):
            state=None;seq=[]
            for i in range(36):
                z,state=model.rnn(x[:,i:i+1],state)
                u=z[:,0]+noise[:,i]*(sd if i<stop else 0)
                state=(u[None],state[1]) if isinstance(state,tuple) else u[None]
                seq.append(u)
            z=torch.stack(seq,1)
            if not sd:
                record('step_clean',z)
                record('step_check',h)
            else:
                label='mild' if sd==.06 else 'strong'
                record('internal_'+label+('_off' if stop==18 else ''),z)
                if stop==18:record('output_'+label+'_off',torch.cat([h[:,:18]+noise[:,:18]*sd,h[:,18:]],1))
    return pd.DataFrame(rows),pd.DataFrame(features)
