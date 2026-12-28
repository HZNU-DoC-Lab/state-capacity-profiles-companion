"""Independent point estimators, guarded disclosure and fixed-clock correction."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

def execute(name,ip,out,ctx=None):
    rd=lambda k,f:pd.read_csv(ip[f])
    x=rd('prepare','people').set_index('worker_id')
    a=x[x.visit==1].copy()
    b=x[x.visit==2].copy()
    est={}
    def beta(y,X,i):
        X=np.column_stack([np.ones(len(X)),X])
        return (np.linalg.pinv(X)@y)[i]*X[:,i].std()
    h=a.dropna(subset=['acc3','acc1','base','order','C']).copy()
    h['diff']=h.pos3-h.pos1
    est['E1']=beta(h.acc3-h.acc1,h[['C','base','order','diff']],1)
    j=a.join(b,rsuffix='_r',how='inner').dropna(subset=['S','C','S_r','C_r'])
    est['E2']=pearsonr(j.C,j.C_r)[0]-pearsonr(j.S,j.S_r)[0]
    m=rd('E3','conditional')
    mat=np.column_stack([m.C,m.S,pd.get_dummies(m.base,drop_first=True,dtype=float)])
    est['E3']=beta(m.acc3,mat,1)
    assert np.isclose(beta(m.acc3,mat,2),rd('E3','effects').set_index('contrast').loc['acc3 S','estimate'])
    for key,y in [('later','base'),('transfer','probe')]:
        t=rd('E4',key).set_index('worker_id')
        assert t.index.is_unique and np.allclose(t.observed,b.loc[t.index,y])
        X=a.loc[t.index,['base','last','lastload','meanload','order','S','C']].values
        Z=np.c_[np.ones(len(X)),X,X[:,2,None]*X[:,5:]]
        for fold in range(5):
            test=t.fold==fold
            for k,cols in enumerate([[0],list(range(6)),list(range(7)),[*range(6),7],list(range(8)),list(range(10))]):
                v=Z[:,cols]
                pred=v[test]@np.linalg.pinv(v[~test])@t.observed[~test]
                assert np.allclose(pred,t['B'+str(k)][test])
        if key=='later':est['E4']=np.linalg.norm(t.B1-t.observed)/np.sqrt(len(t))-np.linalg.norm(t.B4-t.observed)/np.sqrt(len(t))
    d=rd('prepare','sequences')
    d['cell']=2*d.prior+d.current
    means=d.groupby(['worker_id','cell']).speed.mean().unstack().dropna()
    est['E5']=float((means[1]+means[2]-means[0]-means[3]).mean())
    p=rd('pool','primary').set_index('family')
    assert np.allclose(p.estimate,[est[i] for i in p.index])
    assert np.allclose(multipletests(p.p,method='holm')[1],p.holm)
    # Fixed-duration probe clock. Derive within-run elapsed differences directly.
    raw=pd.read_csv(ip['raw'])
    raw=raw[raw.exp_stage=='test'].copy()
    prev=raw.groupby('worker_id').shift()
    take=raw.probeType.str.endswith('neg')&prev.probeType.str.endswith('neg',na=False)&(prev.correct==1)&((raw.trial_num-prev.trial_num)==1)
    assert np.array_equal(raw.worker_id[take].values,d.worker_id.values)
    d['interval']=(raw.time_elapsed-prev.time_elapsed)[take].values
    s=rd('pool','contrasts')
    for y in ['speed','ok']:
        effects=[]
        for _,q in d.dropna(subset=[y]).groupby('worker_id'):
            # Retain the frozen covariates. No subtraction of outcome from clock.
            M=np.c_[np.ones(len(q)),q.prior,q.current,q.prior*q.current,q.trial_num,q.interval,q.priorRT]
            if len(q)>7 and np.linalg.matrix_rank(M)==7:effects.append(-(np.linalg.pinv(M)@q[y])[3])
        rng=np.random.default_rng(20261221)
        z=np.mean(effects);boot=rng.choice(effects,(2000,len(effects))).mean(1)
        s.loc[s.contrast==y+' adjusted',['n','estimate','lower','upper','p']]=[len(effects),z,*np.quantile(boot,[.025,.975]),(1+(abs(boot-z)>=abs(z)).sum())/2001]
    s.to_csv(out/'final.csv',index=False)
    support=rd('E1','support')
    support.loc[support.n<10,['accuracy','error','rt','Cmin','Cmax']]=np.nan
    support.to_csv(out/'exposure.csv',index=False)
    # Binned summaries only for shared plots. No individual mark or join key.
    bins=[]
    for field in ['C','S']:
        for level,q in j.groupby(pd.qcut(j[field],5,labels=False),observed=True):
            bins.append(dict(measure=field,band=level+1,n=len(q),first=q[field].mean(),second=q[field+'_r'].mean()))
    pd.DataFrame(bins).to_csv(out/'bands.csv',index=False)
    (out/'checks.json').write_text(json.dumps(dict(verified=est,paired=len(j),unique_union=len(a.index.union(b.index)),both_all=len(j.dropna(subset=['base_r'])),models_checked=12,interval_median=float(d.interval.median()),timing_fix='test clock difference, no outcome subtraction'),indent=2))
