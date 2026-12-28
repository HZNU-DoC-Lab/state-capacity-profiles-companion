"""Grouped performance curves, held-out transfer, intervention and width decoding."""
from pathlib import Path
import pandas as pd,numpy as np,json
from state_profiles.analysis.generalization import fit_transform,BLOCKS,D,P,BASE,n
from state_profiles.analysis.injury import PAIRS,W
from state_profiles.persistence import file_digest
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from state_profiles.analysis.evidence_io import measurements
def assemble(ip,out):
    allrows=[];features=[];models=[];valid=[];curves=[]
    for cell,items in json.loads(Path(ip['index']).read_text()).items():
        src,arch,s=cell.split(':')
        meta=dict(design='mixed' if src=='mixed' else 'single',arch=arch,seed=int(s))
        for width,info in items.items():
            w=int(width);p=Path(info['path'])
            def read(key):
                fn=key+'.csv'
                assert file_digest(p/fn)==info['files'][fn]
                d=measurements(p/fn)
                return d[d.width==w].assign(**meta)
            m=read('metrics');f=read('features')
            assert set(m['update'])=={50,200,500,1000}
            a=read('learning')
            assert len(a)==1000 and np.isfinite(a.loss).all()
            v=read('validation');gates={'gru':3,'vanilla_rnn':1,'lstm':4}[arch]
            mac=gates*w*(w+n.INPUT_DIM)+w
            params=mac+2*gates*w+1
            models.append(dict(cell=cell,**meta,width=w,params=params,mac=mac,updates=1000,**{k:info.get(k) for k in ('task','attempt','producer','stream','seconds','rss')},hash=info['files']['paired1000.pt']))
            curves.append(a[['width','update','loss','gradient']].assign(**meta,source=src))
            valid.append(v);allrows.append(m.assign(params=params,mac=mac))
            features.append(f)
    assert len(models)==720 and len({(x['cell'],x['width']) for x in models})==720
    for name,ls in [('models',models),('validation',valid),('training',curves),('metrics',allrows),('features',features)]:
        d=pd.DataFrame(ls) if name=='models' else pd.concat(ls,ignore_index=True)
        d.to_parquet(out/(name+'.parquet'),index=False)
        if name=='models':d.to_csv(out/'models.csv',index=False)
    z=pd.concat(allrows,ignore_index=True).query("period=='all' and load==0").merge(pd.concat(features,ignore_index=True),on=BASE+['width','arm','condition'],validate='1:1')
    z.to_parquet(out/'profiles.parquet',index=False)
def make_pairs(frame):
    rows=[]
    for lo,hi in PAIRS:
        for w,v in [(lo,hi),(hi,lo)]:
            a=frame[(frame.width==w)&frame.condition.str.startswith('state_')].copy()
            a['recipe']=a.condition
            b=frame[(frame.width==v)&frame.condition.eq('baseline')].copy()
            z=a[BASE+['recipe','accuracy']].rename(columns={'accuracy':'acc_a'}).merge(b[BASE+['accuracy']].rename(columns={'accuracy':'acc_b'}),on=BASE,validate='m:1')
            z['gap']=z.acc_a-z.acc_b
            for label,g in [(1,a.merge(z,on=BASE+['recipe'],validate='1:1')),(0,b.merge(z,on=BASE,validate='1:m'))]:
                rows.append(g.assign(low=lo,high=hi,direction=int(w==hi),label=label))
    return pd.concat(rows,ignore_index=True)
def folds(g,design,pair):
    for s in sorted(g.seed.unique()):
        tr=g.seed!=s;te=~tr
        yield 'seed',0,tr,te
        for a in n.MODEL_FAMILIES:yield 'arch',a,tr&(g.arch!=a),te&(g.arch==a)
        if design=='single':
            for task in n.TASKS:yield 'task',task,tr&(g.task!=task),te&(g.task==task)
        for h in W:
            mask=((g.low==h)|(g.high==h)) if pair else g.width==h
            yield 'width',h,tr&~mask,te&mask
        if pair:
            for side in [0,1]:yield 'reverse',side,tr&(g.direction!=side),te&(g.direction==side)
def readout(ip,out,t,design):
    d=pd.read_parquet(Path(ip['panel'])/'profiles.parquet')
    d=d[(d.design==design)&(d['update']==1000)]
    p=make_pairs(d)
    p['match']=p.gap.abs()<=.20
    p[p.label==1][BASE+['low','high','direction','recipe','gap','match']].to_csv(out/'matching.csv',index=False)
    p=p[p.match].copy()
    v=d[d.condition.isin(['step_clean','internal_mild','internal_strong'])].copy()
    v['state']=v.condition.map(dict(step_clean=0.,internal_mild=.375,internal_strong=1.))
    v['capacity']=(np.log2(v.width)-3)/5
    for pair,g,blocks,name in [(True,p,dict(**BLOCKS,strict=['error_transition','predicted_positive','volatility','entropy','confidence_sd','brier']),'classification'),(False,v,{'indirect':D,'indirect_prob':D+P},'axis')]:
        results=[]
        for j,(fold,held,train,test) in enumerate(folds(g,design,pair)):
            a,b=g[train],g[test]
            if not len(b) or not len(a):continue
            assert not set(a.seed)&set(b.seed)
            for block,cols in blocks.items():
                x,y=fit_transform(a,b,cols)
                alg=(n.clf_pipe() if pair else n.reg_pipe()).set_params(imputer=SimpleImputer(strategy='median',keep_empty_features=True))
                pred=alg.fit(x,a.label if pair else a[['state','capacity']]).predict(y)
                z=b[BASE+['width']+(['low','high','label','direction','recipe'] if pair else ['state','capacity'])].copy()
                if pair:z['correct']=pred==b.label
                else:
                    for i,axis in enumerate(['state','capacity']):
                        z['pred_'+axis]=pred[:,i];z['null_'+axis]=a[axis].mean()
                results.append(z.assign(block=block,fold=fold,held=str(held)))
            if j%20==0:t.heartbeat(dict(branch=name,fold=j))
        z=pd.concat(results,ignore_index=True)
        z.to_parquet(out/(name+'.parquet'),index=False)
        keys=['design','seed','task','arch','fold','held','block']
        if pair:
            q=z.groupby(keys).agg(ba=('correct','mean'),n=('label','size'),ones=('label','sum')).reset_index()
            assert (q.ones*2==q.n).all()
        else:
            rows=[]
            for key,h in z.groupby(keys):
                for axis,other in [('state','capacity'),('capacity','state')]:
                    x=h[axis];y=h['pred_'+axis];null=h['null_'+axis]
                    rho=lambda a,b:spearmanr(a,b).statistic if a.nunique()>1 and b.nunique()>1 else np.nan
                    rows.append(dict(zip(keys,key),axis=axis,rho=rho(x,y),cross=rho(h[other],y),mae=abs(x-y).mean(),gain=abs(x-null).mean()-abs(x-y).mean(),n=len(x)))
            q=pd.DataFrame(rows)
        q.to_csv(out/(name+'.csv'),index=False)
def curves(ip,out):
    m=pd.read_parquet(Path(ip['panel'])/'metrics.parquet')
    d=m.query("period=='all' and condition=='baseline'")
    rows=[]
    for key,g in d.groupby(['design','arch','task','load','update']):
        for field in ['balanced_accuracy','nll','accuracy']:
            g0=g
            g=g0.loc[np.isfinite(g0[field])].copy()
            if g.width.nunique()<4:
                g=g0
                continue
            y=g[field].to_numpy()
            for axis in ['width','params','mac']:
                x=np.log2(g[axis].to_numpy())
                for fn,v in [('linear',x[:,None]),('saturation',np.exp2(-x[:,None])),('quadratic',np.c_[x,x*x])]:
                    for split in ['seed','width']:
                        for held in g[split].unique():
                            test=(g[split]==held).to_numpy()
                            if g.width[~test].nunique()<3:continue
                            b=LinearRegression().fit(v[~test],y[~test])
                            pred=b.predict(v[test])
                            rows.append(dict(zip(['design','arch','task','load','update'],key),metric=field,axis=axis,model=fn,split=split,held=held,n=test.sum(),mse=np.mean((pred-y[test])**2)))
            g=g0
    f=pd.DataFrame(rows);f.to_csv(out/'held.csv',index=False)
    x=f.groupby(['design','arch','task','load','update','metric','axis','model','split']).mse.mean().pow(.5).rename('rmse').reset_index()
    x.to_csv(out/'curves.csv',index=False)
def execute(k,ip,out,t):
    if k=='panel':return assemble(ip,out)
    if k=='curves':return curves(ip,out)
    return readout(ip,out,t,k)
