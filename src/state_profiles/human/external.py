import json,os,hashlib,re,gzip
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,chi2
SEED=20261221
B=2000
STUDIES={'busch2024_stroop':'Stroop','busch2024_navon':'Navon','haridi2024memory':'List','haridi2024memorySemanticContext':'Semantic','haridi2024memoryVisualContext':'Visual','hellmann_unpublished_brightness':'Contrast','marshall_2022_brightness':'Brightness','pirrone_2018_dots':'Dots','phaneuf-hadd_2025_cogeff':'Switch','wu2023chunking':'Keys','levering2020revisiting':'Category','badham2017deficits':'Rules','speekenbrink2008learning':'Weather'}
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def label(s,e):
    k=STUDIES.get(s,'')
    if k in ('Switch','Keys','Category'):k+=re.search(r'(\d+)\.csv',e)[1]
    return k
def ingest(ip,out):
    import pyarrow.parquet as pq
    hist=Counter()
    old=Counter()
    with gzip.open(ip['original']) as g:
        for line in g:
            e,h=json.loads(line);hist[h]+=1
    with gzip.open(ip['archive']) as g:
        for line in g:
            j=json.loads(line)
            if 'catalog' in j:
                for s,e,_,n in j['catalog']:old[s,e]+=n
    catalog=Counter();same=Counter();records=defaultdict(list)
    for f in sorted(x for x in ip if x.startswith('train')):
        for batch in pq.ParquetFile(ip[f]).iter_batches(128,columns=['study','experiment','participant','text','is_psych101','in_eval','is_psych101_test','age','RTs'],use_threads=False):
            for x in batch.to_pylist():
                if x['in_eval']!=False or x['is_psych101_test']!=False:continue
                s=x['study'];e=x['experiment'];catalog[s,e]+=1
                h=digest(x['text'])
                if x['is_psych101'] and hist[h]:same[s,e]+=1;hist[h]-=1
                k=label(s,e)
                if k:records[k].append(x)
    pd.DataFrame([dict(study=s,experiment=e,old=old[s,e],current=catalog[s,e],exact101=same[s,e],stream=label(s,e)) for s,e in sorted(set(catalog)|set(old))]).to_csv(out/'inventory.csv',index=False)
    for k,x in records.items():
        with gzip.open(out/(k+'.gz'),'wt') as g:json.dump(x,g)
    (out/'coverage.json').write_text(json.dumps(dict(unmatched101=sum(hist.values()),counts={k:len(a) for k,a in records.items()})))

def trials(k,x,raw):
    t=x['text'];a=[];letter=np.nan
    def add(y,d=1,r=np.nan,s='',b='',key=''):
        a.append((float(y),float(d),float(r),s,b,key))
    if k.startswith('Switch'):
        w=raw[int(x['participant'])].sort_values('trial_num')
        assert list(w.trial_num)==list(range(1,241))
        assert list(w['keyTrial.keys'].fillna('nothing').str.upper())==re.findall(r'You press (?:<<)?(\w+)(?:>>)? to make',t)
        assert set(w.difficulty)=={'Easy','Hard'}
        for y,d,r in zip(w.correct.fillna(0),w.difficulty,w['keyTrial.rt']):add(y,d=='Hard',r)
    if k in ('Navon','Stroop'):
        for line in t.splitlines():
            if 'You press ' not in line:continue
            key,r,ans=re.search(r'You press (?:<<)?(.*?)(?:>>)? after (\S+) milliseconds. The correct answer was pressing (\w+)',line).groups()
            if k=='Navon':
                b,s=re.search(r'large letter (\w+) that is comprised of small letters (\w+)',line).groups()
                assert s.upper()==ans.upper()
            else:
                b,s=re.search(r'trial is the word (\w+), the letters of the word are colored in (\w+)',line).groups()
                assert {'red':'left','green':'down','blue':'right'}[s.lower()]==ans.lower()
            add(key==ans,b!=s,r,s,b,key)
        assert len(a)==len(x['RTs'])
    if k.startswith('Keys'):
        prev=None
        for s,key,r in re.findall(r'instruction is to press (\w+), you press <<(\w+)>> in ([\d.]+) ms',t):
            if prev is not None:add(key==s,prev!=s,r)
            prev=s
    if k=='Brightness':
        for line in t.splitlines():
            if 'You press <<' not in line:continue
            q=re.findall(r'value of ([\d.]+) is the brightest press (\w)',line)
            if len(q)!=3:continue
            key,r=re.search(r'You press <<(.)>> in ([\d.]+) seconds',line).groups()
            rank=sorted((float(v),z) for v,z in q)
            if rank[-1][0]==rank[-2][0]:add(np.nan,0)
            else:add(key==rank[-1][1],round(rank[-1][0]-rank[-2][0],6),float(r)*1000)
    if k=='Contrast':
        for line in t.splitlines():
            if 'Left disc' not in line:continue
            l,h,r=re.search(r'brightness ([\d.]+), right disc has brightness ([\d.]+)\. You press .*? after ([\d.]+)ms',line).groups()
            if float(l)==float(h):add(np.nan,0)
            else:add('"Error"' not in line,round(abs(float(l)-float(h)),6),r)
    if k=='Dots':
        for u,l,v,h,key,ans in re.findall(r'Press (\w) for (\d+) dots and (\w) for (\d+) dots. You press <<(.)>>[,\.] [tT]he correct response was (\w)',t):
            if l==h:add(np.nan,0)
            else:
                assert ans==(u if int(l)>int(h) else v)
                add(key==ans,abs(int(l)-int(h)))
    if k in ('List','Visual','Semantic'):
        for i,z in enumerate(re.split(r'Block \d+:\n',t)[1:]):
            learn,test=z.split('you have to remeber')
            pairs=re.findall(r'You see the word pair (\S+) - ([^.\s]+)',learn)
            mapping={u:v for p in pairs for u,v in [p,p[::-1]]}
            pairs=set(pairs)
            ambig={u for u in mapping if sum(u in p for p in pairs)>1}
            if not i:
                marks=re.findall(r'You responded with .*?\.\nThat was (incorrect|correct)',learn)
                if marks:letter=100*np.mean([m=='correct' for m in marks])
            queries=re.findall(r'You see the word ([^\s.]+)(?: on top of the image of (.*?))?\.\nYou respond with <<(.*?)>>',test)
            assert len(queries)==test.count('You see the word ')
            freq=Counter(v for _,v,_ in queries)
            for w,v,resp in queries:
                if w in ambig:continue
                score=resp.strip().lower()[:3]==mapping[w].lower()[:3]
                add(score,len(pairs) if k=='List' else (freq[v] if v else np.nan),s=i)
    if k=='Rules':
        for i,(key,target) in enumerate(re.findall(r'You press <<(.)>>. The correct category is (.)',t)):
            add(key==target,r=x['RTs'][i])
        assert len(a)==len(x['RTs'])
    if k.startswith('Category'):
        for y in re.findall(r'press <<.>> and get ([01]) points',t):add(int(y))
    if k=='Weather':
        for c in re.findall(r'You are (wrong|correct), the weather',t):add(c=='correct')
    return pd.DataFrame(a,columns=['y','d','rt','target','foil','key']),letter

CLOCK=dict(Navon=21,Stroop=28,Brightness=33,Contrast=216,Switch=80,Keys=333,Rules=100,Category=50,Weather=66,Dots=300)
SERIES=dict(Navon='Busch',Stroop='Busch',Visual='Haridi',Semantic='Haridi',List='Haridi',Switch='Phaneuf',Keys='Wu',Brightness='Marshall',Contrast='Hellmann',Dots='Pirrone',Rules='Badham',Category='Levering',Weather='Speekenbrink')
def stem(k):return k.rstrip('12')
def serial(q):
    y=q.y.to_numpy();rt=q.rt.to_numpy();d=q.d.to_numpy()
    valid=(y==1)&(rt>0)
    cost=lambda z:np.mean(z[d==1])-np.mean(z[d==0]) if len(set(d))==2 else np.nan
    def avg(mask):return np.mean(rt[mask]) if mask.any() else np.nan
    lag=lambda a:np.roll(np.asarray(a),1)
    keep=valid.copy();keep[0]=False
    ok=keep&(lag(y)==1)
    g=[ok&(lag(d)==j)&(d==i) for j in (0,1) for i in (0,1)]
    ll,lh,hl,hh=map(avg,g)
    u=np.linspace(0,1,len(d))
    X=np.column_stack([np.ones(len(d)),d,lag(d),d*lag(d),u,u*u,lag(y)]+[lag(q[a])==q[a] for a in ['target','foil','key']])[keep]
    z=X[:,3];w=np.delete(X,3,1)
    r=z-w@np.linalg.lstsq(w,z,rcond=None)[0]
    return dict(sequence=lh-ll-hh+hl,cost=avg(valid&(d==1))-avg(valid&(d==0)),accuracyCost=100*cost(y),sustained=hh-lh,residual=hl-ll,posterror=avg(keep&(lag(y)==0))-avg(ok),adjusted=-r@rt[keep]/(r@r) if r@r>1e-8 else np.nan,**{'cell'+str(i):v.sum() for i,v in enumerate(g)})
def person(k,q,letter,age,med):
    f=stem(k);memory=f not in CLOCK
    early=(q.target==0) if memory else (q.index<CLOCK[f])
    a=q[early&q.y.notna()].copy();b=q[(~early)&q.y.notna()].copy()
    if len(a)<(4 if memory else 8):return 'early'
    if len(b)<4:return 'late'
    if f in ('Brightness','Contrast','Dots'):
        m=a.d.median()
        for g in [a,b]:g['d']=(g.d<=m).astype(float)
    if memory:
        for g in [a,b]:g['d']=(g.d>med).where(g.d.notna(),np.nan).astype(float)
    rt=a.rt[(a.rt>0)&(a.y==1)]
    if f in ('Switch','Navon','Stroop','Brightness','Contrast','Keys','Rules'):
        if len(rt)<4:return 'latency'
        stability=-np.std(rt)/rt.mean();speed=np.log(rt.mean())
    else:
        stability=-np.std([s.mean() for s in np.array_split(a.y.to_numpy(),4)]);speed=0.
    hard=b.y[b.d==1];easy=b.y[b.d==0]
    last=a.y.iloc[-max(1,len(a)//4):].mean()
    return dict(S=stability,letter=letter,age=pd.to_numeric(age,errors='coerce'),n=len(a),hits=a.y.sum(),early=a.y.mean(),speed=speed,mix=a.d.mean() if a.d.notna().any() else 0.,recent=last,odd=a.y.iloc[::2].mean(),even=a.y.iloc[1::2].mean(),trend=np.polyfit(np.linspace(0,1,len(a)),a.y,1)[0],priorHard=a.y[a.d==1].mean() if (a.d==1).any() else a.y.mean(),high=100*hard.mean() if len(hard)>=4 else np.nan,low=100*easy.mean() if len(easy)>=4 else np.nan,allLate=100*b.y.mean(),exposure=len(hard)/len(b),nt=len(b),nh=len(hard),nl=len(easy),clock=digest(a.to_csv(index=False)))
def features(k,ip,out):
    raw=dict(list(pd.read_csv(ip['study'+k[-1]]).groupby('participant'))) if k.startswith('Switch') else {}
    rows=json.load(gzip.open(Path(ip['source'])/(k+'.gz')))
    ids=Counter(str(x['participant']) for x in rows);texts=Counter(digest(x['text']) for x in rows)
    reasons=Counter();features=[];seq=[];frames=[]
    for x in sorted(rows,key=lambda a:str(a['participant'])):
        if ids[str(x['participant'])]>1 or texts[digest(x['text'])]>1:
            reasons['duplicate']+=1;continue
        q,m=trials(k,x,raw)
        if k in ('Navon','Stroop'):seq.append(serial(q))
        frames.append((q,m,x['age']))
    med=np.median(sorted({v for q,_,_ in frames for v in q.d.dropna()}))
    for q,m,age in frames:
        f=person(k,q,m,age,med)
        if isinstance(f,str):reasons[f]+=1
        else:features.append(f)
    df=pd.DataFrame(features)
    df['gap']=df.high-df.low
    df['square']=df.early**2
    df['unique']=~df.clock.duplicated(keep=False) if stem(k) not in ('Category','Weather','List','Visual','Semantic','Dots') else True
    meta=dict(stream=k,input_rows=len(rows),eligible=len(df),hard=df.high.count(),both=df.gap.count(),earlyMissing=reasons['early'],lateMissing=reasons['late'],insufficientRT=reasons['latency'],duplicates=reasons['duplicate'],medianDesign=med,clockRepeated=df.clock.duplicated(keep=False).sum(),meanN=df.n.mean(),hardTrials=df.nh.mean(),easyTrials=df.nl.mean(),earlyExposed=df.early[df.high.notna()].mean(),earlyUnexposed=df.early[df.high.isna()].mean(),letter=df.letter.count())
    if raw:
        q=pd.concat([raw[int(x['participant'])] for x in rows])
        meta.update(switchRate=q.do_switch.mean(),reward=q.reward.mean())
    return df,pd.DataFrame(seq),meta

def inference(point,boot,n):
    b=boot[np.isfinite(boot)]
    d=dict(n=n,effect=point,draws=len(b))
    if len(b)>1 and np.isfinite(point) and b.std()>1e-10:
        d.update(lo=np.percentile(b,2.5),hi=np.percentile(b,97.5),se=b.std(ddof=1),p=(1+sum(abs(b-point)>=abs(point)))/(1+len(b)))
    return d
def weights(n):
    rng=np.random.default_rng(SEED)
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),B)])
def slope(q,y,controls,match=False):
    n=len(q)
    if n<3 or q.S.std()<1e-10:return dict(n=n,effect=np.nan)
    x=np.column_stack([(q.S-q.S.mean())/q.S.std(ddof=0),q[controls],q[y]])
    x-=x.mean(0)
    scale=x.std(0);x[:,:-1]/=np.where(scale[:-1]>1e-10,scale[:-1],1)
    w=weights(n)
    gram=(w@np.einsum('ij,ik->ijk',x,x).reshape(n,-1)).reshape(len(w),x.shape[1],-1)
    groups=q.groupby(['hits','n']).indices.values() if match else [np.arange(n)]
    for idx in groups:
        a=w[:,idx];m=a@x[idx]
        gram-=np.einsum('ij,ik->ijk',m,m)/np.maximum(a.sum(1),1)[:,None,None]
    inv=np.linalg.pinv(gram[:,1:-1,1:-1],rcond=1e-9,hermitian=True)
    coef=np.einsum('bi,bij->bj',gram[:,0,1:-1],inv)
    r=gram[:,0,:]-np.einsum('bi,bij->bj',coef,gram[:,1:-1,:])
    ok=r[:,0]>1e-7
    if n<=len(groups)+np.linalg.matrix_rank(gram[0,:-1,:-1],tol=1e-7):ok[:]=False
    beta=np.divide(r[:,-1],r[:,0],where=ok,out=np.full(len(w),np.nan))
    return inference(beta[0],beta[1:],n)
def fit(a,b,f,y):
    X=a[f].to_numpy(float);Z=b[f].to_numpy(float)
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1
    X=np.c_[np.ones(len(X)),(X-mu)/sd]
    if len(a)<=np.linalg.matrix_rank(X):return np.full(len(b),np.nan)
    return np.c_[np.ones(len(Z)),(Z-mu)/sd]@np.linalg.lstsq(X,a[y],rcond=1e-10)[0]
BASE=['mix','early','speed','n','recent','trend','priorHard']
def forecast(q,training=None):
    fields=['mix']+(['age'] if training is None and q.age.notna().all() else [])
    plus=['S']+(['letter'] if training is None and q.letter.notna().all() else [])
    groups=[fields,fields+['early'],fields+BASE[1:],fields+BASE[1:]+plus]
    q=q[q.unique].reset_index(drop=True);n=len(q)
    if n<10:return dict(n=n,effect=np.nan),[]
    pred=np.zeros((4,n))
    for idx in np.array_split(np.random.default_rng(SEED).permutation(n),5) if training is None else [np.arange(n)]:
        a=q.drop(idx) if training is None else training
        for i,f in enumerate(groups):pred[i,idx]=fit(a,q.iloc[idx],f,'high')
    y=q.high.to_numpy();err=(pred-y)**2;models=[]
    for name,z,e,cols in zip('ABCD',pred,err,groups):
        if z.std()>1e-10:sl,ic=np.polyfit(z,y,1)
        else:sl=ic=np.nan
        models.append(dict(model=name,n=n,rmse=np.sqrt(e.mean()),bias=(z-y).mean(),slope=sl,intercept=ic,predictors='|'.join(cols)))
    c,d=np.sqrt(err[2:]@weights(n).T/n)
    u=inference(c[0]-d[0],c[1:]-d[1:],n)
    u.update(relative=100*u['effect']/c[0] if c[0] else np.nan,win=(err[3]<err[2]-1e-10).mean(),tie=(abs(err[3]-err[2])<=1e-10).mean())
    return u,models
def analyse(k,ip,out):
    df,seq,meta=features(k,ip,out)
    series=SERIES[stem(k)]
    rows=[];pred=[]
    def add(name,measure,result,primary=False):
        rows.append(dict(stream=k,series=series,test=name,measure=measure,primary=primary,**result))
    q=df.dropna(subset=['high'])
    skill=stem(k) in ('Rules','Category','Weather')
    basic=['speed','mix'];controls=basic+['early','square','n']
    m=q[q.duplicated(['hits','n'],keep=False)].copy()
    meta.update(matched=len(m),strata=m.groupby(['hits','n']).ngroups,hardMean=q.high.mean(),easyMean=df.dropna(subset=['gap']).low.mean(),pairedHard=df.dropna(subset=['gap']).high.mean(),rtProxy=(df.speed!=0).any())
    if len(m):
        med=m.groupby(['hits','n']).S.transform('median')
        for tag,j in [('upper',m[m.S>med]),('lower',m[m.S<=med])]:
            for col in ['early','speed','high','nh','mix']:meta[tag+col]=j[col].mean()
            meta[tag+'N']=len(j)
    add('V1','equal',slope(m,'high',basic,True),not skill)
    for label_,z,cols in [('continuous',q,controls),('offCeiling',q[q.early<1],controls),('precision',q,controls+['odd','even','recent']),('exposure',q,controls+['nt','exposure'])]:
        add('V1',label_,slope(z,'high',cols))
    add('V1','allLate',slope(df,'allLate',controls))
    if not skill:add('V2','gap',slope(df.dropna(subset=['gap']),'gap',controls),True)
    if len(seq):
        for col in seq:
            if col.startswith('cell'):
                meta[col]=seq[col].mean();continue
            z=seq[col].dropna().to_numpy();n=len(z)
            add('V3',col,inference(z.mean(),weights(n)[1:]@z/n,n) if n else dict(n=0,effect=np.nan),col=='sequence')
    fc,pred=forecast(q)
    add('V5','rmse',fc,True)
    for name,table in [('flow',[meta]),('effects',rows),('models',pred),('private',df)]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)

def pool(ip,out):
    def read(k,name):
        return pd.read_csv(Path(ip[k])/(name+'.csv'))
    def concat(name):
        tables=[]
        for k in sorted(ip):
            try:t1=read(k,name)
            except pd.errors.EmptyDataError:continue
            t1['stream']=k;tables.append(t1)
        return pd.concat(tables,ignore_index=True)
    f=concat('flow');e=concat('effects');models=concat('models')
    rt=f[f.rtProxy&~f.stream.isin(['Rules'])].stream.tolist()
    meta=[];sensitivity=[];transfer=[]
    for test in ['V1','V2']:
        z=e[e.stream.isin(rt)&e.primary&(e.test==test)].dropna(subset=['effect','se'])
        a=z.groupby('series').agg({'effect':'mean','se':'mean'})
        m=len(a);d=dict(test='V4',measure=test,stream='Pooled',series='RT',n=m,primary=True)
        if m>=3:
            z0=a.effect;mu=z0.mean();err=z0.sem();w=a.se**-2
            Q=(w*(z0-np.average(z0,weights=w))**2).sum()
            d.update(effect=mu,lo=mu-t.ppf(.975,m-1)*err,hi=mu+t.ppf(.975,m-1)*err,p=2*t.sf(abs(mu/err),m-1),se=err,Q=Q,I2=max(0,1-(m-1)/Q) if Q else 0,heterogeneity=chi2.sf(Q,m-1),positive=sum(z0>0))
            for s in a.index:sensitivity.append(dict(omitted=s,test=test,mean=z0.drop(s).mean(),held=z0[s]))
        meta.append(d)
    q={k:read(k,'private').dropna(subset=['high']) for k in rt}
    for k,b in q.items():
        train=pd.concat([v[v.unique] for j,v in q.items() if SERIES[stem(j)]!=SERIES[stem(k)]])
        stat,preds=forecast(b,train)
        transfer.append(dict(stream=k,trainN=len(train),**stat,**{x['model']:x['rmse'] for x in preds}))
    e=pd.concat([e,pd.DataFrame(meta)],ignore_index=True)
    idx=e[e.primary].p.fillna(1).sort_values().index
    e.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(e.loc[idx,'p'].fillna(1).to_numpy()*np.arange(len(idx),0,-1)))
    e.loc[e.p.isna(),'holm']=np.nan
    for name,table in [('flow',f),('effects',e),('models',models),('transfer',pd.DataFrame(transfer)),('omissions',pd.DataFrame(sensitivity))]:
        table.to_csv(out/(name+'.csv'),index=False)
    verify(out)
def verify(out):
    tables={s:pd.read_csv(out/(s+'.csv')) for s in ['effects','flow','models','transfer','omissions']}
    f=tables['flow'];e=tables['effects'];m=tables['models']
    assert (f.input_rows==f.eligible+f.earlyMissing+f.lateMissing+f.insufficientRT+f.duplicates).all()
    assert (f.eligible>=f.hard).all() and (f.hard>=f.matched).all()
    assert not e.duplicated(['stream','test','measure']).any()
    pv=e[e.primary].sort_values('p')
    for j,x in enumerate(pv.itertuples()):
        if np.isfinite(x.p):assert np.isclose(x.holm,min(1,max((len(pv)-i)*p for i,p in enumerate(pv.p.iloc[:j+1]))))
    for k,z in m.groupby('stream'):
        q=z.set_index('model').rmse
        assert np.isclose(q.C-q.D,e[(e.stream==k)&(e.test=='V5')].effect.item(),equal_nan=True)
    (out/'audit.json').write_text(json.dumps({'rows':{k:len(z) for k,z in tables.items()},'slots':len(pv),'estimable':int(pv.p.count()),'digests':{s:hashlib.sha256((out/(s+'.csv')).read_bytes()).hexdigest() for s in tables}}))
def execute(name,ip,out,ctx=None):
    out=Path(out)
    if name=='source':ingest(ip,out)
    elif name=='pool':pool(ip,out)
    else:analyse(name,ip,out)
