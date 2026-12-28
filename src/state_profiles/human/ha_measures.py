"""Common pre-landmark features and independent schedule inference."""
import numpy as np
import pandas as pd
from .external import stem,SERIES,inference
from .replay import correct,MEM
from collections import Counter
N=np.nan
def features(k,r,actions=None,median=None):
    events=r['steps']
    keys=[a['observed'] for a in events] if actions is None else actions
    assert len(events)==len(keys)
    z=[(a,key) for a,key in zip(events,keys) if a.get('valid')]
    y=np.array([correct(a,h) for a,h in z],float)
    d=np.array([a['d'] for a,h in z],float)
    mask=np.array([a['early'] for a,h in z],bool)
    e=y[mask];n=len(e)
    o=dict(index=r['index'],schedule=r['schedule'],n=n,nt=len(y)-n,eligible=False)
    if n<(4 if k in MEM else 8) or len(y)-n<4:return o
    if k in ('Brightness','Contrast','Dots'):d=(d<=np.median(d[mask])).astype(float)
    if k in MEM:d=np.where(np.isfinite(d),d>median,N)
    h=y[~mask&(d==1)];l=y[~mask&(d==0)]
    high=100*h.mean() if len(h)>=4 else N
    low=100*l.mean() if len(l)>=4 else N
    o.update(eligible=True,hits=sum(e),early=e.mean(),late=100*y[~mask].mean(),high=high,low=low,
             gap=high-low,nh=len(h),nl=len(l),S=-np.std([s.mean() for s in np.array_split(e,4)]),
             mix=np.nanmean(d[mask]) if np.isfinite(d[mask]).any() else 0,
             recent=e[-max(1,n//4):].mean(),trend=np.polyfit(np.linspace(0,1,n),e,1)[0],
             priorHard=y[mask&(d==1)].mean() if (mask&(d==1)).any() else e.mean())
    if stem(k) in ('Stroop','Navon','Switch'):
        c=np.array([a['change'] for a,h in z],float) if stem(k)=='Switch' else d
        stim=np.array([a['stim'] for a,h in z]);keys=np.array([h for a,h in z])
        i=np.arange(2,len(y));pos=i/len(y)
        X=np.column_stack([c[i],c[i-1],c[i]*c[i-1],1-y[i-1],stim[i]==stim[i-1],keys[i-1]==keys[i-2],pos,pos**2,np.ones_like(i)])
        if stem(k)=='Switch':X=np.column_stack([X,d[i]])
        for j,key in enumerate(['cost','previous','sequence','posterror']):
            w=np.delete(X,j,axis=1)
            v=X[:,j]-w@np.linalg.lstsq(w,X[:,j],rcond=None)[0]
            o[key]=100*(v@y[i])/(v@v) if v@v>1e-8 else N
    return o

def estimate(frame,measure,*,weights=None,return_draws=False):
    # The input is one trajectory per independent randomisation schedule.
    v=frame.dropna(subset=['high' if measure=='matched' else 'gap' if measure=='loadSlope' else measure]).copy()
    match=measure in ('matched','loadSlope')
    if match:v=v[v.duplicated(['hits','n'],keep=False)]
    d=dict(n=len(v),draws=0,effect=N)
    if not len(v):return d
    y=v['high' if measure=='matched' else 'gap' if match else measure].to_numpy()
    n=len(y);rng=np.random.default_rng(20261221)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)]) if weights is None else weights
    if match:
        x=v.S.to_numpy();a=v.mix.to_numpy()
        cells=pd.factorize(pd.MultiIndex.from_frame(v[['hits','n']]))[0]
        b=np.eye(cells.max()+1)[cells]
        count=w@b
        def cov(i,j):
            return w@(i*j)-(((w*i)@b)*((w*j)@b)/np.maximum(count,1)).sum(1)
        sd=np.sqrt(np.maximum(0,w@(x*x)/n-(w@x/n)**2))
        aa=cov(a,a);xa=cov(x,a)
        coef=np.divide(xa,aa,out=np.zeros_like(aa),where=aa>1e-10)
        num=cov(x,y)-coef*cov(a,y)
        den=cov(x,x)-coef*xa
        vals=np.divide(num*sd,den,out=np.full_like(num,N),where=den>1e-10)
        d.update(strata=b.shape[1],SD=sd[0],imbalance=xa[0]/n)
    else:vals=w@y/n
    if return_draws:return vals
    d.update(inference(vals[0],vals[1:],n))
    return d

def summarize(k,frame):
    z=frame[frame.eligible].copy()
    # Exact matched scores are defined only for unambiguous histories.
    counts=z.schedule.value_counts()
    z0=z[z.schedule.isin(counts[counts==1].index)]
    agg=z.groupby('schedule',as_index=False).mean(numeric_only=True)
    if not len(z):return []
    rows=[]
    for key in ['matched','gap','loadSlope','high','low','late','cost','previous','sequence','posterror']:
        if key not in z and key not in ('matched','loadSlope'):continue
        a=estimate(z0 if key in ('matched','loadSlope') else agg,key)
        rows.append(dict(stream=k,series=SERIES[stem(k)],metric=key,**a))
    v=z0.dropna(subset=['high'])
    if len(v):
        x=v.S.to_numpy();w=np.column_stack([np.ones(len(v)),v.early,v.early**2,v.n,v.mix,v.recent,v.trend])
        u=x-w@np.linalg.lstsq(w,x,rcond=None)[0]
        rows.append(dict(stream=k,series=SERIES[stem(k)],metric='continuous',effect=u@v.high.to_numpy()*x.std()/(u@u) if u@u>1e-10 else N,n=len(v)))
    return rows
