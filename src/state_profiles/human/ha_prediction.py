"""HA5. Experiment-local, schedule-grouped, prospective readouts."""
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from .external import inference
from .replay import correct

def splits(g):
    if len(np.unique(g))<2:return
    for a,b in GroupKFold(n_splits=min(5,len(np.unique(g)))).split(g,groups=g):
        assert not set(g[a])&set(g[b])
        yield a,b

def gain(v):
    n=len(v)
    if not n:return dict(n=0)
    err=np.array(v)
    w=np.random.default_rng(20261221).multinomial(n,np.full(n,1/n),size=2000)
    return dict(inference(err.mean(),w@err/n,n),benefit=np.mean(err>0))

def early_summary(tape,events):
    z=[]
    for a,e in zip(tape['steps'],events):
        if not a.get('early') or not a.get('valid'):continue
        if a['options']:
            if a['observed'] not in a['options']:continue
            p=np.array(e['B'])
            z.append([-np.log(max(p[a['options'].index(a['observed'])],1e-300)),p.max(),
                      -np.sum(p*np.log(p.clip(1e-300))),p[a['options'].index(a['target'])]])
        elif e['open_nll'] is not None:z.append([e['open_nll']])
    if z:return np.mean(z,axis=0)

def later(h,rows,*,loss_only=False):
    keep=[];a=[];b=[]
    for r,x,y in rows:
        u,v=early_summary(r,x),early_summary(r,y)
        if u is None or v is None:continue
        keep.append(r['index']);a.append(u);b.append(v)
    if not keep:return [],[]
    f=h.set_index('index').loc[keep]
    q=np.isfinite(f.high)
    f=f[q];y=f.high.to_numpy();g=f.schedule.to_numpy()
    z=f[['early','recent','trend','mix','n','S','priorHard']].to_numpy()
    X=np.asarray(a)[q];Y=np.asarray(b)[q]
    preds={'frequency':100*z[:,0]}
    for tag,m in [('history',z),('parent',X),('adapted',Y),('augmented',np.c_[z,Y])]:
        est=np.full(len(f),np.nan)
        for i,j in splits(g):
            scaler=StandardScaler().fit(m[i])
            est[j]=Ridge(alpha=1.).fit(scaler.transform(m[i]),y[i]).predict(scaler.transform(m[j])).clip(0,100)
        preds[tag]=est
    df=pd.DataFrame(preds).sub(y,axis=0).abs().dropna()
    v=df.groupby(g[df.index]).mean()
    if v.empty:return [],[]
    if loss_only:return v
    return [dict(model=k,endpoint='lateMAE',n=len(v),loss=v[k].mean()) for k in v],contrasts(v,'lateMAE')

def contrasts(v,endpoint):
    return [dict(endpoint=endpoint,pair=a+'-'+b,**gain(v[a]-v[b])) for a,b in [('parent','adapted'),('history','augmented')]]

def stimulus(k,a):
    # Read observable cue fields, never the stored solution or condition outcome.
    text=a['prompt']
    if k in ('Stroop','Navon'):
        return [int(x in text.split(',')[-1].split('colored in ')[-1].split('small letters ')[-1]) for x in ['red','green','blue',' H',' S']]+[int(text.split('small letters ')[-1].startswith('H'))]
    if k.startswith('Keys'):return [int('press '+x+',' in text) for x in 'DFJK']
    if k.startswith('Switch'):return [int(x in text) for x in ['color trial','body is blue','stomach is striped','10 cent']]
    if k in ('Brightness','Contrast','Dots'):return [float(x) for x in re.findall(r'\d+(?:\.\d+)?',text)]
    if k.startswith('Category'):return [int(x) for x in re.search(r'image (\d+)',text)[1]]
    if k=='Weather':return [int('card '+str(x) in text) for x in range(1,5)]
    return [int(x in text) for x in ('small','black','square','new problem')]

def next_choice(k,rows,*,loss_only=False):
    X=[];g=[];y=[];base=[];parent=[];adapt=[]
    for r,u,v in rows:
        count=np.ones(len(r['steps'][0]['options']))
        recent=[];hits=0;valid=0
        for j,(a,b,c) in enumerate(zip(r['steps'],u,v)):
            if not a['options'] or a['observed'] not in a['options']:continue
            code=a['options'].index(a['observed'])
            p=count/count.sum()
            X.append([np.log1p(j),hits/max(valid,1),float(a.get('d') or 0),*p,
                      *[recent[-8:].count(s)/8 for s in range(len(p))],*stimulus(k,a)])
            g.append(r['schedule']);y.append(code);base.append(p)
            parent.append(b['B']);adapt.append(c['B'])
            count[code]+=1;recent.append(code)
            if a.get('valid'):hits+=correct(a,a['observed']);valid+=1
    if not g:return [],[]
    g=np.asarray(g);y=np.asarray(y);X=np.asarray(X,float)
    pred=dict(frequency=np.array(base),parent=np.array(parent),adapted=np.array(adapt))
    for tag,m in [('history',X),('augmented',np.c_[X,pred['adapted']])]:
        est=np.full_like(pred['frequency'],np.nan)
        for i,j in splits(g):
            if len(np.unique(y[i]))!=est.shape[1]:continue
            scaler=StandardScaler().fit(m[i])
            est[j]=LogisticRegression(C=1,max_iter=1000).fit(scaler.transform(m[i]),y[i]).predict_proba(scaler.transform(m[j]))
        pred[tag]=est
    ok=np.isfinite(pred['history']).all(axis=1)&np.isfinite(pred['augmented']).all(axis=1)
    if not ok.any():return [],[]
    g=g[ok];y=y[ok];losses={};out=[]
    for name,p in pred.items():
        p=p[ok];assert np.allclose(p.sum(1),1)
        loss=-np.log(p[np.arange(len(y)),y].clip(1e-300));hit=p.argmax(1)==y
        conf=p.max(1);bins=np.minimum(9,(10*conf).astype(int))
        unique,idx,n=np.unique(g,return_inverse=True,return_counts=True)
        wt=1/n[idx]/len(unique)
        ece=sum(abs(np.sum(wt[bins==i]*(conf-hit)[bins==i])) for i in range(10))
        losses[name]=np.bincount(idx,weights=loss)/n
        out.append(dict(model=name,endpoint='choiceNLL',n=len(n),choices=len(y),
                        loss=losses[name].mean(),accuracy=wt@hit,calibration=ece,first=wt@p[:,0]))
    if loss_only:return pd.DataFrame(losses)
    return out,contrasts(pd.DataFrame(losses),'choiceNLL')
