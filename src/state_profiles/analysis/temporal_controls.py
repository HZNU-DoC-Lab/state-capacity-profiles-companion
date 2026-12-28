"""Fixed temporal prediction sensitivities. Only held-out errors enter the comparisons."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from state_profiles.forecast import RECENT,STATE,CAPACITY,fit_fold,summarize
from state_profiles.fold_models import prior_capacity
from state_profiles.io import table,events,sha256,write_table,atomic_json
from state_profiles.statistics import stable_slope
N=Path(__file__).resolve().parents[3]/'native'
names={'recent_behavior_only':'R','state_plus_recent_behavior':'S','capacity_plus_recent_behavior':'C','state_capacity_plus_recent_behavior':'J'}
def traits(raw,w,timeline):
    orders=timeline.set_index(['subject','session'])
    by={k:g for k,g in events(raw).groupby(['subject','session_id','task'])}
    rows=[]
    for r in w.itertuples():
        key=(r.subject,r.session,r.task)
        a=by[key].iloc[:int(r.early_n_trials)].copy().reset_index(drop=True)
        assert int(a.trial_index.max())==r.early_last_trial<r.late_first_trial
        order=list(map(int,orders.loc[key[:2],'task_order'].split(',')))
        seq=[5-i for i in order if i in [3,4,5]]
        is_n=r.task=='nback'
        if is_n:assert list(a.load_level.drop_duplicates())==seq[:a.load_level.nunique()]
        code=1 if r.task=='pvt' else 2 if r.task=='flanker' else 5-seq[0]
        rank=int(r.session[-1])
        h=[orders.loc[(r.subject,'ses-S'+str(i)),'interrupted'] for i in range(1,rank)]
        features=dict(row_id=r.row_id,visit=rank,position=order.index(code)+1,prior_interrupt=max(h),rt_complete=np.isfinite(a.rt).mean(),load_order=''.join(map(str,seq)) if is_n else 'NA_task',early_hits=a.target.eq('button_press').mean())
        for i in range(3):features['prop'+str(i)]=float((a.load_level==i).mean()) if is_n else 0.
        if is_n:
            for i in [3,4,5]:features['place'+str(i)]=order.index(i)+1
        rng=np.random.default_rng(int(hashlib.sha256(('20260611'+r.row_id).encode()).hexdigest()[:16],16))
        y=a.correct_numeric.to_numpy(float).copy()
        movable=0
        for ix in a.groupby(['block','condition','load_level','target'],dropna=False).indices.values():
            if np.unique(y[ix]).size>1:movable+=len(ix)
            y[ix]=rng.permutation(y[ix])
        features['exchangeable']=movable
        a['correct_numeric']=y
        sh=summarize(a,'early_')
        for col in STATE:features['perm_'+col]=sh[col]
        rows.append(features)
    z=pd.DataFrame(rows).fillna(0)
    return w.merge(z,on='row_id',validate='1:1')
def scaled(a,b):
    im=SimpleImputer(strategy='median',keep_empty_features=True)
    x=im.fit_transform(a);y=im.transform(b)
    scale=StandardScaler().fit(x)
    return scale.transform(x),scale.transform(y)
def combine(*items):return [np.column_stack(q) for q in zip(*items)]
def residual(a,t):
    X=np.column_stack([np.ones(len(a[0])),a[0]])
    beta=np.linalg.lstsq(X,t[0],rcond=None)[0]
    z=[y-np.column_stack([np.ones(len(x)),x])@beta for x,y in zip(a,t)]
    exact=np.linalg.norm(z[0],axis=0)<=np.finfo(float).eps*max(X.shape)*np.maximum(1,np.linalg.norm(t[0],axis=0))
    for q in z:q[:,exact]=0
    return z
def predict(fold,w,caps,mode,out):
    q=w.merge(caps,on=['dataset','subject','session'],validate='many_to_one')
    assert len(q)==len(w) and (q.prior_sessions==q.source_sessions).all()
    result=[];diagnostics=[]
    for frac,g in q.groupby('fraction'):
        tr=g[g.participant_id.isin(fold['train_people'])]
        te=g[g.participant_id.isin(fold['test_people'])]
        assert set(tr.subject).isdisjoint(te.subject) and len(tr)+len(te)==len(g)
        factors=['task','load_order']
        add=['early_n_trials','visit','position','prior_interrupt','rt_complete','early_hits','prop0','prop1','prop2','place3','place4','place5']
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[factors])
        A=scaled(*[np.column_stack([d[RECENT+add],enc.transform(d[factors])]) for d in [tr,te]])
        R=scaled(tr[RECENT],te[RECENT])
        S=scaled(tr[STATE],te[STATE]);C=scaled(tr[CAPACITY],te[CAPACITY])
        sh=['perm_'+k for k in STATE];P=scaled(tr[sh],te[sh])
        res=residual(A,S);r0=residual(R,S)
        poly=PolynomialFeatures(2,include_bias=False).fit(A[0])
        Q=scaled(*[poly.transform(x) for x in A])
        B=combine(A,S);D=combine(A,res)
        y=tr.late_accuracy.to_numpy(float)
        def ols(x):
            a,b=[np.column_stack([np.ones(len(r)),r]) for r in x]
            return b@np.linalg.lstsq(a,y,rcond=None)[0]
        models={'E':A,'ES':B,'EC':combine(A,C),'EJ':combine(A,S,C),'ER':D,'Q':Q,'QS':combine(Q,S),'EP':combine(A,P)}
        pred={k:Ridge(alpha=1.).fit(x,y).predict(z) for k,(x,z) in models.items()}
        for i,col in enumerate(STATE):
            diagnostics.append(dict(mode=mode,fold=fold['id'],fraction=frac,axis=col,rank=int(np.linalg.matrix_rank(A[0])),columns=A[0].shape[1],rank_with_state=int(np.linalg.matrix_rank(B[0])),train_residual_sd=res[0][:,i].std(),sse_recent=np.sum(r0[1][:,i]**2),sse_enhanced=np.sum(res[1][:,i]**2),sst=np.sum(S[1][:,i]**2),ols_max_difference=np.max(abs(ols(B)-ols(D))),ridge_max_difference=np.max(abs(pred['ES']-pred['ER'])),n=len(te)))
        for model,yp in pred.items():
            result.append(te[['subject','task','session','row_id','fraction','load_order','exchangeable']].assign(observed=te.late_accuracy,prediction=yp,model=model,fold=fold['id'],mode=mode,outcome='accuracy'))
    return pd.concat(result),pd.DataFrame(diagnostics)
def execute(k,ip,out,ctx):
    if k=='report':return report(ip,out)
    fold=json.loads(Path(ip['folds']).read_text())['folds'][int(k)]
    tag=fold['id']
    allw=table(ip['windows']);allw=allw[allw.prior_sessions!='[]'].copy()
    data=table(ip['ordered'])
    timeline=table(ip['timeline'])
    w=traits(data,allw,timeline)
    if int(k)==0:
        write_table(w,out/'features.parquet')
    two=w[w.task!='pvt'].copy()
    paths={h:dict(path=ip['h'+k+'_'+str(h)],sha256=sha256(ip['h'+k+'_'+str(h)])) for h in (1,2,3,4,6,8)}
    cap,proof=prior_capacity(data[data.task!='pvt'],two,fold,paths,N)
    write_table(cap,out/'capacity.parquet');atomic_json(out/'proof.json',proof)
    orig=table(ip['matched']);orig=orig[orig.fold==tag].copy()
    orig['model']=orig.model.map(names);orig['mode']='frozen'
    refit,rec=fit_fold(two,fold,cap,proof,models=list(names))
    refit['model']=refit.model.map(names);refit['mode']='refit'
    atomic_json(out/'refit.json',rec)
    base=pd.concat([orig,refit],ignore_index=True).merge(w[['row_id','load_order','exchangeable']],on='row_id',validate='many_to_one')
    full,da=predict(fold,w,table(ip['prior'+k]), 'frozen',out)
    non,db=predict(fold,two,cap,'refit',out)
    z=pd.concat([base,full,non],ignore_index=True)
    assert z.model.notna().all() and not z.duplicated(['row_id','outcome','mode','model']).any()
    write_table(z,out/'paired.parquet');write_table(pd.concat([da,db]),out/'overlap.csv')

def report(ip,out):
    from statsmodels.stats.multitest import multipletests
    w=table(Path(ip['f0'])/'features.parquet')
    def gather(f):return pd.concat([table(Path(ip['f'+str(i)])/f) for i in range(5)],ignore_index=True)
    z=gather('paired.parquet');a=gather('overlap.csv')
    write_table(a,out/'overlap.csv')
    assert not z.duplicated(['row_id','model','outcome','mode']).any()
    rec=[];individual=[];scores=[]
    basic=['R:S','R:C','R:J','C:J','S:J']
    more=['E:ES','E:EC','E:EJ','EC:EJ','ES:EJ','E:ER','Q:QS','EP:ES']
    for (mode,frac,target),g in z.groupby(['mode','fraction','outcome']):
        wide=g.pivot(index=['subject','task','session','load_order','row_id','observed'],columns='model',values='prediction').reset_index()
        models=sorted(g.model.unique())
        assert wide[models].notna().all().all()
        scopes={'all':wide,'noPVT':wide[wide.task!='pvt'],**dict(list(wide.groupby('task')))}
        if mode=='refit':del scopes['all']
        if target=='accuracy' and frac==.5:
            scopes.update({'order'+str(k):v for k,v in wide[wide.task=='nback'].groupby('load_order')})
        for scope,h in scopes.items():
            for visit,d in [('both',h),*list(h.groupby('session'))]:
                x=d[models].sub(d.observed,axis=0)**2
                x.index=d.subject
                counts=x.groupby(level=0).size().to_numpy()
                e=x.groupby(level=0).sum()
                rmse=np.sqrt(x.mean())
                unit=np.sqrt(e.div(counts,axis=0))
                n=len(e)
                idx=np.random.default_rng(20260610).integers(n,size=(2000,n))
                boot=np.sqrt(e.to_numpy()[idx].sum(1)/counts[idx].sum(1)[:,None])
                key=dict(mode=mode,fraction=frac,outcome=target,scope=scope,visit=visit,n=len(d),people=n)
                for j,m in enumerate(models):
                    lo,hi=np.quantile(boot[:,j],[.025,.975])
                    scores.append(dict(**key,model=m,rmse=rmse[m],lo=lo,hi=hi,mean=d.observed.mean(),sd=d.observed.std(),min=d.observed.min(),max=d.observed.max(),unique=d.observed.nunique(),pred_mean=d[m].mean(),pred_sd=d[m].std()))
                for pair in basic+(more if target=='accuracy' else []):
                    l,r=pair.split(':')
                    delta=rmse[l]-rmse[r];diff=unit[l]-unit[r]
                    bs=boot[:,models.index(l)]-boot[:,models.index(r)]
                    lo,hi=np.quantile(bs,[.025,.975])
                    fam=''
                    if target=='accuracy' and frac==.5 and visit=='both':
                        if scope=='noPVT' and pair in basic:fam='P1'
                        if (mode,scope) in [('frozen','all'),('refit','noPVT')] and pair in more:fam='P2'
                        if not scope.startswith('order'):
                            for s,v in diff.items():individual.append(dict(**key,pair=pair,person=sorted(w.subject.unique()).index(s)+1,gain_pp=v*100))
                    tail=min(1,max(1/2001,2*min(np.mean(bs<=0),np.mean(bs>=0))))
                    rec.append(dict(**key,pair=pair,baseline=rmse[l],augmented=rmse[r],gain=delta,gain_pp=100*delta if target in ('accuracy','lapse') else np.nan,relative_pct=100*delta/rmse[l] if rmse[l] else np.nan,lo=lo,hi=hi,better=(diff>0).sum(),tied=(diff==0).sum(),worse=(diff<0).sum(),family=fam,tail=tail if fam else np.nan))
    t=pd.DataFrame(rec)
    for fam,n in [('P1',10),('P2',16)]:
        mask=t.family==fam
        assert mask.sum()==n
        t.loc[mask,'holm']=multipletests(t.loc[mask,'tail'],method='holm')[1]
    for f,df in [('gains',t),('scores',pd.DataFrame(scores)),('participants',pd.DataFrame(individual))]:write_table(df,out/(f+'.csv'))
    u=w[w.fraction==.5].copy()
    u['changed']=(u[STATE].to_numpy()!=u[['perm_'+x for x in STATE]].to_numpy()).any(axis=1)
    u['movable']=u.exchangeable.gt(0)
    for key in ['task','load_order']:
        u.groupby([key,'visit'])[STATE+['early_accuracy','late_accuracy','changed','movable','early_n_trials']].agg(['size','mean','std']).to_csv(out/(key+'.csv'))
    cor=[]
    for scope,d in [('all',u),('noPVT',u[u.task!='pvt']),*list(u.groupby('task'))]:
        for axis in STATE:
            for col in RECENT:
                p=d[[axis,col]].dropna()
                cor.append(dict(scope=scope,axis=axis,feature=col,n=len(p),pearson=p[axis].corr(p[col]),spearman=p[axis].corr(p[col],method='spearman')))
    write_table(pd.DataFrame(cor),out/'correlations.csv')
    h=a.groupby(['mode','fraction','axis'])[['sse_recent','sse_enhanced','sst']].sum().reset_index()
    for c in ['recent','enhanced']:h['q2_'+c]=1-h['sse_'+c]/h.sst
    write_table(h,out/'reconstruction.csv')
