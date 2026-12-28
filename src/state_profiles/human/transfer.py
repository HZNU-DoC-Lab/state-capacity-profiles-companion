"""Enkavi SRO supplemental validation. Private inputs and participant products."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ['adaptive_n_back','digit_span','go_nogo','recent_probes']
def inputs():
    return [str(i)+k for i in (1,2) for k in TASKS+['span']]

def prepare(ip,out):
    flows, summaries, exposures, probe_rows, traces = [],[],[],[],{}
    for v in [1,2]:
        span=pd.read_csv(ip[str(v)+'span'],index_col='worker_id')
        assert span.index.is_unique
        x=span.copy()
        x['C']=x[['forward','reverse']].mean(axis=1,skipna=False)
        for k in TASKS:
            d=pd.read_csv(ip[str(v)+k],low_memory=False)
            d=d[d.exp_stage.isin(['adaptive','test'])].copy()
            g=d.groupby('worker_id')
            assert g.finishtime.nunique().max()==1 and g.time_elapsed.apply(lambda a:a.is_monotonic_increasing).all()
            x[k]=pd.to_datetime(g.finishtime.first())
            flows.append(dict(visit=v,task=k,n=g.ngroups,trials=len(d),missing_correct=d.correct.isna().sum(),min_count=g.size().min(),max_count=g.size().max()))
            for w,h in g:
                cols=['rt','correct']+(['key_press'] if 'key_press' in h else ['num_digits'])
                seq=pd.util.hash_pandas_object(h[cols],index=False).to_numpy()
                # Sliding windows detect any shared half-length stretch (including shifted copies).
                size={'adaptive_n_back':210,'digit_span':14,'go_nogo':175,'recent_probes':36}[k]
                for j in range(0,len(seq)-size+1):
                    key=(k,__import__('hashlib').sha256(seq[j:j+size].tobytes()).digest())
                    if key in traces and traces[key]!=w:raise ValueError('linked records require grouped validation')
                    traces[key]=w
            d['ok']=d.correct.astype(float)
            d['speed']=d.rt.where((d.rt>0)&(d.ok==1))
            if k=='adaptive_n_back':
                keys=['worker_id','block_num']
                q=d[d.groupby(keys).cumcount()>=d.load].copy()
                assert (q.groupby(keys).size()==20).all()
                b=q.groupby(keys).agg(acc=('ok','mean'),load=('load','first')).reset_index()
                assert b.groupby('worker_id').size().eq(20).all()
                mistakes=(20*(1-b.acc)).round()
                expected=(b.load+(mistakes<3).astype(int)-(mistakes>5).astype(int)).clip(lower=1)
                nxt=b.groupby('worker_id').load.shift(-1)
                flows[-1].update(transitions=nxt.count(),mismatch=((nxt!=expected)&nxt.notna()).sum())
                x['base']=b.groupby('worker_id').acc.first().round(2)
                x['last']=b.groupby('worker_id').acc.last()
                x['lastload']=b.groupby('worker_id').load.last()
                x['meanload']=b.groupby('worker_id').load.mean()
                x['peak']=b.groupby('worker_id').load.max()
                q=q[q.block_num>0].copy()
                q['visit']=v
                q['error']=1-q.ok
                q['late']=q.block_num>=10
                # Match status follows the case-insensitive target rule.
                q['match']=q.stim.str.lower()==q.target.str.lower()
                for load,h in q.groupby('load'):
                    a=h.groupby('worker_id')
                    l=str(int(load))
                    x['acc'+l]=a.ok.mean()
                    x['pos'+l]=a.block_num.mean()
                    x['rt'+l]=a.speed.mean()
                    exposures.append(pd.DataFrame(dict(visit=v,load=load,accuracy=a.ok.mean(),rt=a.speed.mean(),blocks=a.block_num.nunique())).reset_index())
                    if load==3:
                        x['cv3']=a.speed.std()/a.speed.mean()
                        for lab,mask in [('miss',h.match),('false',~h.match),('early',~h.late),('late',h.late)]:
                            x[lab]=h[mask].groupby('worker_id').error.mean()
            if k=='go_nogo':
                q=d[d.condition=='go'].copy()
                def state(h):
                    a=h.groupby('worker_id').speed
                    return -a.std()/a.mean()
                x['S']=state(q)
                x['ng']=q.groupby('worker_id').speed.count()
                x['omit']=(q.rt<=0).groupby(q.worker_id).mean()
                for i in range(2):x['half'+str(i)]=state(q[q.groupby('worker_id').cumcount()%2==i])
            if k=='recent_probes':
                neg=d.probeType.isin(['xrec_neg','rec_neg'])
                a=d[neg].groupby(['worker_id','probeType']).ok.mean().unstack()
                x['cost']=a.xrec_neg-a.rec_neg
                x['probe']=a.rec_neg
                x['nonrecent']=a.xrec_neg
                if v==1:
                    prev=d.groupby('worker_id')[['probeType','ok','probe_letter','time_elapsed','rt','trial_num']].shift()
                    d['gap']=d.time_elapsed-prev.time_elapsed-d.rt.where(d.rt>0,0)
                    d['repeat']=d.probe_letter==prev.probe_letter
                    d['prior']=(prev.probeType=='rec_neg').astype(int)
                    d['current']=(d.probeType=='rec_neg').astype(int)
                    d['priorRT']=prev.rt
                    use=neg&prev.probeType.isin(['xrec_neg','rec_neg'])&(prev.ok==1)&(d.trial_num-prev.trial_num==1)
                    d.loc[use,['worker_id','prior','current','speed','ok','repeat','trial_num','gap','priorRT']].to_csv(out/'sequences.csv',index=False)
                    d[neg].groupby(['worker_id','probeType'])[['speed','ok']].mean().to_csv(out/'immediate.csv')
                    flows[-1].update(adjacent=use.sum(),possible=(neg&prev.probeType.isin(['xrec_neg','rec_neg'])).sum())
        x['order']=(x.digit_span<x.adaptive_n_back).astype(float)
        x['visit']=v
        summaries.append(x)
    a,b=summaries
    audit=[]
    for k in TASKS:
        days=(b[k]-a[k]).dt.total_seconds()/86400
        assert days.dropna().gt(0).all()
        audit.append(dict(task=k,pairs=days.count(),min_days=days.min(),median_days=days.median(),max_days=days.max(),lost=a[k].count()-days.count(),unpaired_retest=b[k].count()-days.count()))
    pd.DataFrame(audit).to_csv(out/'overlap.csv',index=False)
    pd.DataFrame(flows).to_csv(out/'flow.csv',index=False)
    pd.concat(exposures).to_csv(out/'loads.csv',index=False)
    pd.concat(summaries).rename_axis('worker_id').to_csv(out/'people.csv')

def execute(name,ip,out,ctx=None):
    if name=='prepare':return prepare(ip,out)
    if name=='pool':return pool(ip,out)
    root=Path(ip['prepare'])
    x=pd.read_csv(root/'people.csv',index_col='worker_id',parse_dates=TASKS)
    a=x[x.visit==1].copy()
    b=x[x.visit==2].copy()
    for k in TASKS:
        a['days_'+k]=(b[k]-a[k]).dt.total_seconds()/86400
    a['after']=(b.adaptive_n_back.reindex(a.index)>a[['go_nogo','adaptive_n_back','digit_span']].max(axis=1))
    a['later']=b.base.where(b.adaptive_n_back>a[['go_nogo','adaptive_n_back','digit_span']].max(axis=1).reindex(b.index))
    a['transfer']=b.probe.where(b.recent_probes>a[['go_nogo','adaptive_n_back','digit_span']].max(axis=1).reindex(b.index))
    rng=np.random.default_rng(20261221)
    rows=[]
    def estimate(label,data,fn,primary=False):
        t=data.replace([np.inf,-np.inf],np.nan).dropna().values.astype(float)
        def safe(z):
            try:return float(fn(z.T))
            except (ValueError,ZeroDivisionError,np.linalg.LinAlgError,FloatingPointError):return np.nan
        val=safe(t) if len(t)>2 else np.nan
        boot=[]
        if np.isfinite(val):
            for _ in range(2000):boot.append(safe(t[rng.integers(len(t),size=len(t))]))
        boot=np.array(boot);boot=boot[np.isfinite(boot)]
        lo,hi=np.quantile(boot,[.025,.975]) if len(boot) else [np.nan]*2
        p=(1+(np.abs(boot-val)>=abs(val)).sum())/(1+len(boot)) if len(boot) else np.nan
        rows.append(dict(family=name,contrast=label,n=len(t),estimate=val,lower=lo,upper=hi,p=p,valid=len(boot),primary=primary))
    def slope(label,df,y,keys,primary=False,exact=False):
        def fit(t):
            Y=t[0];X=t[1:].T
            if exact:X=X[:,:-1]
            X=(X-X.mean(0))/X.std(0)
            if exact:
                _,g=np.unique(t[-1],return_inverse=True)
                z=np.c_[Y,X]
                z-=np.array([np.bincount(g,w)/np.bincount(g) for w in z.T]).T[g]
                Y,X=z[:,0],z[:,1:]
            if len(X)<=X.shape[1]+1 or not np.isfinite(X).all() or np.linalg.matrix_rank(X)<X.shape[1]:return np.nan
            return np.linalg.lstsq(X,Y-Y.mean(),rcond=None)[0][0]
        estimate(label,df[[y]+keys],fit,primary)
    def corr(t):return np.corrcoef(t[0],t[1])[0,1]
    if name=='E1':
        for l in [3,2]:
            a['gap']=a['acc'+str(l)]-a.acc1
            a['position']=a['pos'+str(l)]-a.pos1
            slope('load'+str(l)+'-1',a,'gap',['C','base','order','position'],l==3)
        slope('common start',a,'base',['C','order'])
        slope('achieved',a,'meanload',['C','base','order'])
        for k in ['forward','reverse']:slope(k,a,'base',[k,'order'])
        l=pd.read_csv(root/'loads.csv')
        l=l[l.visit==1].join(a[['C','order','base']],on='worker_id')
        for load,h in l.groupby('load'):
            if len(h)>=10:
                for y in ['accuracy','rt']:slope(y+str(int(load)),h,y,['C','base','order'])
        l['error']=1-l.accuracy
        l.groupby('load').agg(n=('C','size'),accuracy=('accuracy','mean'),error=('error','mean'),rt=('rt','mean'),rt_n=('rt','count'),blocks=('blocks','sum'),Cmin=('C','min'),Cmax=('C','max')).to_csv(out/'support.csv')
    if name=='E2':
        def icc(t):
            n=t.shape[1];m=t.mean(0);u=t.mean(1)
            ms=2*m.var(ddof=1);vs=n*u.var(ddof=1)
            er=((t-m-u[:,None]+t.mean())**2).sum()/(n-1)
            return (ms-er)/(ms+er+2*(vs-er)/n)
        for k in ['C','S','ng','base','omit']:
            a[k+'2']=b[k]
            a['d'+k]=a[k+'2']-a[k]
            estimate(k+' change',a[['d'+k]],np.mean)
        estimate('C minus S correlation',a[['C','C2','S','S2']],lambda t:corr(t[:2])-corr(t[2:]),True)
        for k in ['C','S','omit']:
            estimate(k+' r',a[[k,k+'2']],corr)
            estimate(k+' ICC',a[[k,k+'2']],icc)
        for i,x in enumerate([a,b]):
            estimate('go halves '+str(i+1),x[['half0','half1']],corr)
            estimate('span directions '+str(i+1),x[['forward','reverse']],corr)
        slope('C later',a,'later',['C','base','S','days_adaptive_n_back'])
        slope('within S',a,'dbase',['dS','dC','dng','days_adaptive_n_back'])
        slope('within C',a,'dbase',['dC','dS','dng','days_adaptive_n_back'])
        for k in ['C','S','base']:
            a['returned']=a.later.notna().astype(float)
            estimate('return difference '+k,a[[k,'returned']],lambda t:t[0,t[1]==1].mean()-t[0,t[1]==0].mean())
        a[['C','C2','S','S2','base','base2','ng','ng2']].to_csv(out/'changes.csv')
    if name=='E3':
        m=[]
        a['errorTrend']=a.late-a.early
        for y in ['acc3','cv3','miss','false','errorTrend','cost','later']:
            h=a.dropna(subset=['C','S','base',y])
            f=h[h.groupby('base').base.transform('size')>1]
            for x in ['C','S']:
                keys=[x,'S' if x=='C' else 'C','base']
                slope(y+' '+x,f,y,keys,y=='acc3' and x=='C',True)
                slope(y+' linear '+x,h,y,keys)
            for stage,z in [('before',h),('exact',f)]:
                high=z.C>h.C.median()
                m.append(dict(target=y,phase=stage,n=len(z),eligible=len(a),ess=len(z),strata=z.base.nunique(),low=z.base.min(),high=z.base.max(),base_gap=z.base[high].mean()-z.base[~high].mean(),state_gap=z.S[high].mean()-z.S[~high].mean()))
            if y=='acc3':
                f.groupby('base').size().to_csv(out/'strata.csv')
                f[['base','C','S',y]].to_csv(out/'conditional.csv')
        pd.DataFrame(m).to_csv(out/'balance.csv',index=False)
    if name=='E4':
        results=[]
        for target in ['later','transfer']:
            h=a[['base','last','lastload','meanload','order','S','C',target]].dropna().sort_index()
            if len(h)<10:continue
            y=h[target].values
            X=h.iloc[:,:-1].to_numpy()
            for seed in [20261221,20261222]:
                random=np.random.default_rng(seed)
                folds=random.permutation(len(y))%5
                pred=np.zeros((len(y),7))
                for j in range(5):
                    test=folds==j;train=~test
                    scale=X[train].std(0)
                    Z=(X-X[train].mean(0))/np.where(scale>0,scale,1)
                    Z=np.c_[np.ones(len(y)),Z,Z[:,2,None]*Z[:,5:7]]
                    for i,col in enumerate([[0],list(range(6)),list(range(7)),[*range(6),7],list(range(8)),list(range(10)),list(range(8))]):
                        tr=Z[train][:,col].copy()
                        if i==6:tr[:,-2:]=tr[random.permutation(len(tr)),-2:]
                        pred[test,i]=Z[test][:,col]@np.linalg.lstsq(tr,y[train],rcond=None)[0]
                loss=(pred-y[:,None])**2
                rm=np.sqrt(loss.mean(0))
                for i in range(7):
                    g=loss[:,1]-loss[:,i]
                    results.append(dict(target=target,seed=seed,model='B'+str(i) if i<6 else 'shuffle',n=len(y),rmse=rm[i],gain=rm[1]-rm[i],relative=1-rm[i]/rm[1],wins=(g>0).sum(),losses=(g<0).sum(),ties=(g==0).sum()))
                if seed==20261221:
                    pd.DataFrame(np.c_[folds,y,pred,loss[:,1]-loss[:,4]],index=h.index,columns=['fold','observed','B0','B1','B2','B3','B4','B5','shuffle','delta_squared_error']).to_csv(out/(target+'.csv'))
                    for i,j in [(1,2),(1,3),(1,4),(1,5),(2,4),(3,4),(1,6)]:
                        estimate(target+' '+str(i)+'-'+str(j),pd.DataFrame(loss[:,[i,j]]),lambda t:np.sqrt(t[0].mean())-np.sqrt(t[1].mean()),target=='later' and (i,j)==(1,4))
        pd.DataFrame(results).to_csv(out/'prediction.csv',index=False)
    if name=='E5':
        d=pd.read_csv(root/'sequences.csv')
        immed=pd.read_csv(root/'immediate.csv')
        support=[]
        for y in ['speed','ok']:
            i=immed.pivot(index='worker_id',columns='probeType',values=y)
            estimate(y+' immediate',(i.rec_neg-i.xrec_neg).to_frame(),np.mean)
            for key,h in [('all',d),('noRepeat',d[~d.repeat])]:
                t=h.pivot_table(index='worker_id',columns=['prior','current'],values=y).reindex(columns=pd.MultiIndex.from_product([[0,1],[0,1]]))
                for col in t:
                    support.append(dict(metric=y,sample=key,prior=col[0],current=col[1],n=t[col].count(),mean=t[col].mean(),trials=h.loc[(h.prior==col[0])&(h.current==col[1]),y].count()))
                t=t.dropna()
                for k,z in [('interaction',t[0,1]-t[0,0]-t[1,1]+t[1,0]),('sustained',t[1,1]-t[0,1]),('residual',t[1,0]-t[0,0])]:
                    estimate(y+' '+key+' '+k,z.to_frame(),np.mean,y=='speed' and key=='all' and k=='interaction')
                    if k=='interaction' and key=='all':
                        slope(y+' moderation',a[['C']].join(z.rename('z')),'z',['C'])
                if key=='all':
                    t.to_csv(out/(y+'-pairs.csv'))
            co=[]
            for w,h in d.dropna(subset=[y]).groupby('worker_id'):
                X=np.c_[np.ones(len(h)),h.prior,h.current,h.current*h.prior,h.trial_num,h.gap,h.priorRT]
                if len(h)>7 and np.linalg.matrix_rank(X)==7:co.append(-np.linalg.lstsq(X,h[y],rcond=None)[0][3])
            estimate(y+' adjusted',pd.DataFrame({'x':co}),np.mean)
        pd.DataFrame(support).to_csv(out/'transitions.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'effects.csv',index=False)

def pool(ip,out):
    df=pd.concat([pd.read_csv(Path(ip[k])/'effects.csv') for k in sorted(ip) if k.startswith('E')],ignore_index=True)
    main=df[df.primary].copy()
    assert main.family.is_unique
    p=main.p.fillna(1).sort_values()
    df.loc[p.index,'holm']=(p*np.arange(5,5-len(p),-1)).cummax().clip(upper=1)
    df.loc[df.p.isna(),'holm']=np.nan
    df.to_csv(out/'contrasts.csv',index=False)
    main=df[df.primary].copy()
    main['grade']=np.select([main.holm.isna(),main.family.isin(['E1','E5']),main.holm<.05,(main.family=='E4')&(main.estimate<=0)],['E','D',np.where(main.estimate>0,'A','B'),'B'],default='C')
    main.to_csv(out/'primary.csv',index=False)
