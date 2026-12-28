"""Matched frozen-pair comparisons. Restricted histories never leave the site."""
import gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
from .ha_measures import features,summarize
from .ha_prediction import later,next_choice,gain
from .external import SERIES,stem,inference

def pair(k,tape,hfile,dirs,out):
    rows=[];models=[];tests=[];scores=[];descript=[]
    h=pd.read_csv(hfile)
    assert h['index'].is_unique
    with gzip.open(tape) as g:
        for line in g:
            r=json.loads(line)
            pair=[]
            for role in ['parent','adapted']:
                j=json.loads((Path(dirs[role])/(str(r['index'])+'.json')).read_text())
                assert j['schedule']==r['schedule'] and len(j['events'])==len(r['steps'])
                pair.append(j['events'])
                z=features(k,r,[x['action'] for x in j['events']],r['median'])
                scores.append(dict(z,role=role))
                p=np.asarray([x['A'] for x in j['events'] if 'A' in x])
                descript.append(dict(role=role,schedule=r['schedule'],resets=len(j['resets']),
                   entropy=-(p*np.log(p.clip(1e-300))).sum(1).mean() if len(p) else np.nan,
                   invalid=sum(x.get('invalid',False) for x in j['events']),events=len(j['events'])))
            rows.append((r,*pair))
    source=SERIES[stem(k)]
    assert [r['schedule'] for r,_,_ in rows]==h.schedule.tolist()
    f=pd.DataFrame(scores)
    common=[];costs={}
    for role,b in [('human',h),*list(f.groupby('role'))]:
        common.extend(dict(role=role,**x) for x in summarize(k,b))
        costs[role]=b[b.eligible].groupby('schedule').gap.mean()
    w=pd.DataFrame(costs).dropna()
    comp=dict(stream=k,series=source,n=len(w))
    if len(w):
        a,b,c=[w[x].mean() for x in ('human','parent','adapted')]
        calc=lambda x:abs(x[:,1]-x[:,0])-abs(x[:,2]-x[:,0])
        boot=np.random.default_rng(20261221).multinomial(len(w),np.full(len(w),1/len(w)),size=2000)@w[['human','parent','adapted']].to_numpy()/len(w)
        comp.update(inference(abs(b-a)-abs(c-a),calc(boot),len(w)),human=a,parent=b,adapted=c)
    for table,contrasts in [next_choice(k,rows),later(h,rows)]:
        models.extend(table);tests.extend(contrasts)
    for title,data in [('effects',common),('comparison',[comp]),('prediction',models),('gain',tests)]:
        pd.DataFrame(data).assign(stream=k,series=source).to_csv(out/(title+'.csv'),index=False)
    pd.DataFrame(descript).groupby(['role','schedule']).mean().groupby('role').mean().assign(stream=k).to_csv(out/'decoding.csv')

def holm(z,slots):
    z=z.copy()
    order=z.p.fillna(1).sort_values().index
    assert slots>=len(order)
    z.loc[order,'holm']=np.minimum(1,np.maximum.accumulate(z.loc[order,'p'].fillna(1).to_numpy()*(slots-np.arange(len(order)))))
    z.loc[z.p.isna(),'holm']=np.nan
    return z

def association(x,y):
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return np.nan
    return np.corrcoef(x,y)[0,1]

def pool(dirs,meta,out):
    def cat(s):
        return pd.concat([pd.read_csv(Path(p)/(s+'.csv')) for p in dirs.values()],ignore_index=True)
    e=cat('effects');w=cat('comparison');p=cat('prediction');g=cat('gain')
    m=meta.set_index('stream').stratum
    for z in [e,w,p,g]:z['stratum']=z.stream.map(m);assert z.stratum.notna().all()
    for block,keys,slots in [('HA1',['matched'],len(meta)*5),('HA2',['gap','loadSlope'],2*len(meta)*5),('HA3',['cost','previous','sequence','posterror'],4*4*5)]:
        ix=e.metric.isin(keys)
        e.loc[ix,'family']=block
        # Use full prespecified family size until both pairs are available.
        e.loc[ix,'holm']=holm(e[ix],slots).holm
    g=holm(g,2*2*2*len(meta))
    ha4=[];loo=[]
    for metric in ['gap','matched','cost','sequence','posterror','loadSlope']:
        if metric=='gap':v=w.copy()
        else:v=e[e.metric==metric].pivot(index=['stream','series','stratum'],columns='role',values='effect').reset_index()
        v=v.dropna(subset=['human','parent','adapted'])
        for group in ['A','B','C','D','pooled']:
            a=v.copy() if group=='pooled' else v[v.stratum==group].copy()
            if not len(a):continue
            a['delta']=(a.parent-a.human).abs()-(a.adapted-a.human).abs()
            b=a.groupby('series').delta.mean()
            row=dict(metric=metric,stratum=group,experiments=len(a),**gain(b))
            series=list(b.index)
            ids=np.random.default_rng(20261221).integers(len(b),size=(2000,len(b)))
            groups=[np.where(a.series.to_numpy()==s)[0] for s in series]
            for model in ['parent','adapted']:
                x=a.human.to_numpy();y=a[model].to_numpy()
                rho=association(x,y)
                dif=y-x
                row.update({model+'_rho':rho,model+'_sign':np.mean(np.sign(x)==np.sign(y)),
                     model+'_signed':np.mean(dif),model+'_absolute':np.mean(abs(dif))})
                if np.isfinite(rho):
                    sims=[]
                    for ii in ids:
                        j=np.concatenate([groups[i] for i in ii])
                        sims.append(association(x[j],y[j]))
                    if np.isfinite(sims).sum()>1:
                        row[model+'_rhoLo'],row[model+'_rhoHi']=np.nanpercentile(sims,[2.5,97.5])
            ha4.append(row)
            for s in b.index:loo.append(dict(metric=metric,stratum=group,omitted=s,held=b[s],remaining=b.drop(s).mean()))
    summary=pd.DataFrame(ha4)
    main=(summary.metric=='gap')&(summary.stratum=='C')
    if 'p' in summary:summary.loc[main,'holm']=holm(summary[main],2).holm
    for label,z in [('effects',e),('costs',w),('predictions',p),('gains',g),('transport',summary),('leave_out',pd.DataFrame(loo)),('decoding',cat('decoding'))]:
        z.to_csv(out/(label+'.csv'),index=False)
