"""Seed clusters, paired contrasts, partial support, out-of-sample readouts."""
from pathlib import Path
import numpy as np,pandas as pd
from functools import lru_cache
from statsmodels.stats.multitest import multipletests
W=[8,16,32,64,128,256]
PAIRS=list(zip(W,W[1:]))+[(8,32)]

@lru_cache(None)
def draws(n):
    return np.random.default_rng(20260610).integers(0,n,(2000,n))
def stat(x,test=False):
    x=np.array(x,float);x=x[np.isfinite(x)]
    n=len(x);d=dict(n=n,mean=np.mean(x) if n else np.nan,lo=np.nan,hi=np.nan)
    if n>=2:
        d['lo'],d['hi']=np.quantile(x[draws(n)].mean(1),[.025,.975])
        if test:
            z=np.zeros(1)
            for v in x:z=np.r_[z+v,z-v]
            d.update(dz=x.mean()/x.std(ddof=1) if x.std(ddof=1)>0 else np.nan,p=np.mean(abs(z)>=abs(x.sum())-1e-12))
    return d
def summary(data,keys,cols):
    x=data.groupby(keys+['seed'],dropna=False)[cols].mean().reset_index()
    rows=[]
    for k,g in x.groupby(keys,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        for col in cols:rows.append(dict(zip(keys,k),measure=col,**stat(g[col])))
    return pd.DataFrame(rows)
def finish(rows):
    tab=pd.DataFrame(rows)
    if 'p' not in tab:tab['p']=np.nan
    for family,g in tab.groupby('family'):
        tab.loc[g.index,'holm']=multipletests(g.p.fillna(1),method='holm')[1]
    tab.loc[tab.p.isna(),'holm']=np.nan
    return tab
def slope(g):
    h=g.set_index('width').reindex(W)
    return (h.T@np.arange(-2.5,3,1))/17.5
def interactions(df,pairs):
    rows=[];unit=[]
    for (design,site,dose),g in df.query("task=='nback' and load>0").groupby(['design','site','dose']):
        fields=['L0','D','B','R']
        for arch in ['all',*sorted(g.arch.unique())]:
            f=g if arch=='all' else g[g.arch==arch]
            q=f.groupby(['seed','load','width'])[fields].mean().reset_index()
            a=q.groupby(['seed','load'])[fields+['width']].apply(slope)
            b=q.groupby(['seed','load'])[fields].mean()
            for field in fields:
                for tag,r in [('slope',a),('level',b)]:
                    y=r[field].unstack().reindex(columns=[1,2,3])
                    for label,x in [('average',y.mean(1,skipna=False)),('load',y[3]-y[1]),('lag1',y[1]),('lag2',y[2]),('lag3',y[3])]:
                        for seed,v in x.items():unit.append(dict(design=design,site=site,dose=dose,arch=arch,term=field+'_'+tag+'_'+label,seed=seed,value=v))
    units=pd.DataFrame(unit)
    f=units.query("arch=='all' and design=='mixed' and dose==.16")
    q=f[f.site=='internal'].pivot(index='seed',columns='term',values='value')
    q['D_site']=q.D_slope_average-f.query("site=='output' and term=='D_slope_average'").set_index('seed').value
    for k in ['L0_slope_average','D_slope_average','B_slope_average','L0_slope_load','D_slope_load','B_slope_load','D_site','D_level_load','B_level_load']:
        rows.append(dict(family='primary',contrast=k,**stat(q[k],True)))
    j=pairs.query("design=='mixed' and site=='internal' and dose==.16 and task=='nback' and rule=='calibrated' and joint and load>0")
    j=j[j.high==2*j.low]
    y=j.pivot(index=['seed','arch','low'],columns='load',values='B').reindex(columns=[1,2,3])
    for k,x in [('joint_B',y.mean(1)),('joint_B_load',y[3]-y[1])]:
        rows.append(dict(family='conditional',contrast=k,cells=x.notna().sum(),**stat(x.groupby(level=0).mean(),True)))
    return units,finish(rows)
def execute(k,ip,out,t):
    panel=Path(ip['panel'])
    import json,hashlib
    item=json.loads(Path(ip["pilot"]).read_text());q=Path(item["path"])
    for name,h in item["hashes"].items():assert hashlib.file_digest((q/name).open("rb"),"sha256").hexdigest()==h
    ip["cell_pilot"]=str(q)
    read=lambda name:pd.concat([pd.read_csv(Path(v)/(name+'.csv')) for key,v in ip.items() if key.startswith('cell_')],ignore_index=True)
    for name in ['withdrawal','support','timecourse','calibration']:
        d=read(name);d.to_parquet(out/(name+'.parquet'),index=False)
    r=pd.read_parquet(out/'withdrawal.parquet')
    p=pd.read_parquet(out/'support.parquet')
    a=r[r['update']==1000].copy()
    keys=['design','task','load','site','dose','width']
    assert len({Path(v).resolve() for k,v in ip.items() if k.startswith('cell_')})==120
    assert a.groupby(keys).seed.nunique().eq(10).all()
    assert not a.duplicated(keys+['seed','arch']).any()
    a['F_supported']=a.F.where(a.supported)
    a['F_supported_n']=a.supported.astype(float)
    z=summary(a,keys,['L0','Lon','Loff','D','B','R','F_supported','F_supported_n','AUC','accuracy_B','balanced_accuracy_B','signal_ratio'])
    z.to_csv(out/'recovery.csv',index=False)
    strat=a.assign(cohort=np.where(a.seed.isin([11,23,37]),'first3','additional7'))
    for by in ('arch','cohort'):
        summary(strat,keys+[by],['D','B','R','L0','signal_ratio','balanced_accuracy_B']).to_csv(out/('recovery-'+by+'.csv'),index=False)
    g=a.groupby(keys)
    q=g[['B','D']].mean();q['aggregate_ratio']=q.B/q.D.replace(0,np.nan)
    q['mean_individual']=g.F_supported.mean();q['n_supported']=g.supported.sum();q['n_models']=g.size()
    q.to_csv(out/'ratios.csv')
    for field in ['L0','D','B','R']:
        assert np.allclose(p[field],p['high_'+field]-p['low_'+field])
    p=p[p['update']==1000]
    units,tests=interactions(a,p)
    units.to_csv(out/'unit-effects.csv',index=False);tests.to_csv(out/'tests.csv',index=False)
    summary(units,['design','site','dose','arch','term'],['value']).to_csv(out/'interactions.csv',index=False)
    counts=[];adjust=[]
    for key,g in p.groupby(['design','task','load','site','dose','rule','low','high']):
        meta=dict(zip(['design','task','load','site','dose','rule','low','high'],key))
        for name in ['all','accuracy_match','base_match','damage_match','joint']:
            h=g if name=='all' else g[g[name]]
            for metric in ['B','D','R','L0']:
                counts.append(dict(**meta,screen=name,metric=metric,candidates=len(g),retained=len(h),**stat(h.groupby('seed')[metric].mean())))
    pd.DataFrame(counts).to_csv(out/'matched.csv',index=False)
    for key,g in p.query("rule=='same' and high==2*low").groupby(['design','task','load','site','dose','seed']):
        x=np.c_[np.ones(len(g)),g.base_gap,g.damage_gap]
        adjust.append(dict(zip(['design','task','load','site','dose','seed'],key),B=np.linalg.lstsq(x,g.B,rcond=None)[0][0] if np.linalg.matrix_rank(x)==3 else np.nan))
    summary(pd.DataFrame(adjust,columns=keys[:-1]+["seed","B"]),keys[:-1],['B']).to_csv(out/'adjusted.csv',index=False)
    m=pd.read_parquet(panel/'metrics.parquet').query("condition=='baseline' and period=='all'")
    summary(m,['design','arch','task','load','update','width'],['balanced_accuracy','accuracy','nll','majority','positive_rate']).to_csv(out/'performance.csv',index=False)
    v=pd.read_parquet(panel/'validation.parquet')
    sets=[]
    for key,g in v.groupby(['design','arch','task','seed']):
        g=g.set_index(['width','update']).sort_index()
        assert g.index.is_unique
        for lo,hi in PAIRS:
            if lo not in g.index.levels[0] or hi not in g.index.levels[0]:continue
            for step in [50,200,500,1000]:
                if (lo,step) not in g.index:continue
                z=g.loc[hi].nll-g.loc[(lo,step),'nll']
                if z.min()<=0<=z.max():
                    sets.append(dict(zip(['design','arch','task','seed'],key),low=lo,high=hi,lower_step=step,higher_step=z.abs().idxmin(),gap=z.abs().min()))
    if sets:
        h=pd.DataFrame(sets)
        for side in ['low','high']:
            data=r[['seed','arch','task','design','width','update','load','dose','site','B','D','L0']]
            h=h.merge(data.rename(columns={'width':side,'update':'lower_step' if side=='low' else 'higher_step',**{c:side+'_'+c for c in ['B','D','L0']}}))
        h['B']=h.high_B-h.low_B
        h.to_csv(out/'learning-support.csv',index=False)
    for name,cols in [('classification',['ba']),('axis',['rho','cross','gain','mae'])]:
        d=pd.concat([pd.read_csv(Path(ip[k])/(name+'.csv')) for k in ['mixed','single']])
        summary(d,['design','task','fold','block']+(['axis'] if name=='axis' else []),cols).to_csv(out/(name+'.csv'),index=False)
    t.heartbeat(dict(final_cells=len(a)))
