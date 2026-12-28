"""Refine only HA2 and HA5 using private, hash-verified original inputs."""
from pathlib import Path
import gzip,json
from collections import defaultdict
import numpy as np
import pandas as pd
from .ha_measures import estimate,features
from .ha_prediction import later,next_choice
from .external import inference
from .ha_comparison import holm

B=500000
SEED=20261221

def prepare(k,size,tape,hfile,dirs):
    h=pd.read_csv(hfile)
    data=[];scores=[]
    with gzip.open(tape) as f:
        for line in f:
            r=json.loads(line)
            pair=[]
            for role in ['parent','adapted']:
                obj=json.loads((Path(dirs[role])/(str(r['index'])+'.json')).read_text())
                assert obj['schedule']==r['schedule'] and len(obj['events'])==len(r['steps'])
                pair.append(obj['events'])
                scores.append(dict(features(k,r,[x['action'] for x in pair[-1]],r['median']),role=role))
            data.append((r,*pair))
    assert h['index'].is_unique and [r['schedule'] for r,_,_ in data]==h.schedule.tolist()
    jobs=defaultdict(list)
    for role,f in ([('human',h)] if size=='8' else [])+list(pd.DataFrame(scores).groupby('role')):
        d=f[f.eligible]
        agg=d.groupby('schedule',as_index=False).mean(numeric_only=True).dropna(subset=['gap'])
        unique=d[~d.schedule.duplicated(False)].dropna(subset=['gap'])
        cell=unique[unique.duplicated(['hits','n'],keep=False)]
        for metric,v in [('gap',agg),('loadSlope',cell)]:
            if len(v):jobs[len(v)].append((('effects',k,'human' if role=='human' else size,role,metric),v))
    for ep,loss in [('choiceNLL',next_choice(k,data,loss_only=True)),('lateMAE',later(h,data,loss_only=True))]:
        if not isinstance(loss,pd.DataFrame):continue
        for a,b in [('parent','adapted'),('history','augmented')]:
            jobs[len(loss)].append((('gains',k,size,a+'-'+b,ep),(loss[a]-loss[b]).to_numpy()))
    return jobs

def key(name,r):
    return (name,r.stream,str(r['size']),r.role if name=='effects' else r.pair,r.metric if name=='effects' else r.endpoint)

def calculate(n,jobs,old):
    rng=np.random.default_rng(SEED)
    vals={k:np.empty(B) for k,_ in jobs}
    for i in range(0,B,2000):
        w=rng.multinomial(n,np.full(n,1/n),size=2000)
        for k,x in jobs:
            if k[0]=='effects':
                z=estimate(x,k[-1],weights=np.vstack([np.ones(n),w]),return_draws=True)
                point=z[0];vals[k][i:i+2000]=z[1:]
            else:
                point=x.mean();vals[k][i:i+2000]=w@x/n
            if not i:
                first=inference(point,vals[k][:2000],n)
                if k[0]=='gains':first['benefit']=np.mean(x>0)
                for field in ['n','effect','lo','hi','p','draws','se']+(['benefit'] if k[0]=='gains' else []):
                    if not np.isclose(old[k][field],first.get(field,np.nan),atol=1e-10,rtol=1e-9,equal_nan=True):
                        raise ValueError((k,field,old[k][field],first.get(field)))
    return [dict(key=k,**inference(old[k].effect,vals[k],n)) for k,_ in jobs]

def update(tables,results):
    lookup={tuple(x['key']):x for x in results}
    assert len(lookup)==len(results)
    for name,slots in [('effects',160),('gains',128)]:
        df=tables[name]
        mask=df.family.eq('HA2') if name=='effects' else df.index==df.index
        for i,row in df[mask].iterrows():
            if not row.n:continue
            x=lookup.pop(key(name,row))
            assert x['n']==row.n
            for col in ['p','draws','lo','hi','se']:df.loc[i,col]=x.get(col,np.nan)
        df.loc[mask,'holm']=holm(df[mask],slots).holm
    assert not lookup
    return tables
