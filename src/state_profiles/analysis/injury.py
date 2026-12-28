"""Development-only joint support followed by independent frozen withdrawal."""
from pathlib import Path
import numpy as np,pandas as pd, torch,json,itertools
from state_profiles import artificial as n
from state_profiles.training.width import batches,block
from state_profiles.persistence import atomic,file_digest
from state_profiles.interventions.recurrent import metrics
W=[8,16,32,64,128,256]
PAIRS=list(zip(W,W[1:]))+[(8,32)]
GRID=[.06,.16,.02,.04,.08,.10,.12,.14]
def se(z):
    return np.std(z,ddof=1)/np.sqrt(len(z)) if len(z)>1 else np.nan
def close(z):
    return bool(abs(z.mean())<=1.96*se(z))
def support(z):
    return bool(z.mean()>1.96*se(z))
def decision(a,b,x,y):
    da=x-a;db=y-b
    return dict(base_match=close(b-a),damage_match=close(db-da),positive=support(da) and support(db),
                base_gap=(b-a).mean(),damage_gap=(db-da).mean(),se_base=se(b-a),se_damage=se(db-da))
def model(meta,arch,w,i):
    info=meta[str(w)];p=Path(info['path'])/f'paired{i}.pt'
    assert file_digest(p)==info['files'][p.name]
    z=torch.load(p,map_location='cpu',weights_only=False)
    assert z['task']==info['task'] and z['step']==i and z['budget']==1000
    assert all(int(v['step'])==i for v in z[w]['optimizer']['state'].values())
    m=n.ArtificialRNN(arch,w);m.load_state_dict(z[w]['model']);m.eval()
    return m
def slices(data,source):
    x,y,mask,tasks,loads=data
    for task in n.TASKS:
        if source not in ('mixed',task):continue
        for load in ([0,1,2,3] if task=='nback' else [0]):
            idx=np.flatnonzero((tasks==task)&((loads==load) if load else True))
            yield task,load,idx
def calc(m,data,seed,site,doses,dev,source,trajectory):
    x,y,mask,_,_=data
    eps=torch.randn((len(x),36,m.hidden_size),generator=torch.Generator().manual_seed(seed))
    h=m.rnn(x)[0]
    def trace(sd,stop):
        if site=='output':
            return h+eps*sd*(torch.arange(36)<stop)[None,:,None]
        state=None;seq=[]
        for j in range(36):
            z,state=m.rnn(x[:,j:j+1],state)
            u=z[:,0]+eps[:,j]*(sd if j<stop else 0)
            state=(u[None],state[1]) if isinstance(state,tuple) else u[None]
            seq.append(u)
        return torch.stack(seq,1)
    base=trace(0,36) if site=='internal' else h
    def measure(z):
        p=torch.sigmoid(m.out(z).squeeze(-1)).numpy().astype(float).clip(1e-6,1-1e-6)
        loss=-np.where(y.numpy(),np.log(p),np.log1p(-p))
        return p,loss
    p0,l0=measure(base);mask=mask.numpy()
    out={}
    for sd in doses:
        on=trace(sd,36);po,lo=measure(on)
        if not dev:
            off=trace(sd,18);pf,lf=measure(off)
            assert torch.equal(on[:,:18],off[:,:18])
            delta=((off-base)**2).mean(2).sqrt().numpy()
            if site=='output':assert np.array_equal(pf[:,18:],p0[:,18:])
        for task,load,ix in slices(data,source):
            valid=mask[ix].copy();valid[:,:18]=False
            assert (valid.sum(1)>0).all()
            avg=lambda arr:(arr[ix]*valid).sum(1)/valid.sum(1)
            if dev:
                out[task,load,sd]=(avg(l0),avg(lo));continue
            a,b,c=[float(arr[ix][valid].mean()) for arr in (l0,lo,lf)]
            d=b-a;gain=b-c;diff=avg(lo)-avg(l0)
            row=dict(L0=a,Lon=b,Loff=c,D=d,B=gain,R=c-a,F=gain/d if d else np.nan,
                     supported=support(diff),D_se=se(diff),injury_class='nonpositive' if d<=0 else ('supported' if support(diff) else 'uncertain'),
                     nseq=len(ix),ntarget=int(valid.sum()),hidden_rms=float(base[ix].square().mean().sqrt()),
                     signal_ratio=sd/float(base[ix].square().mean().sqrt()) if base[ix].square().any() else np.nan)
            for label,v in [('clean',p0),('on',po),('off',pf)]:
                z=metrics(v[ix][valid],y.numpy()[ix][valid],1/6 if task=='nback' else .5)
                row.update({label+'_'+k:z[k] for k in ['accuracy','balanced_accuracy','brier']})
            for metric in ['accuracy','balanced_accuracy','brier']:
                ca,co,cf=[row[j+'_'+metric] for j in ['clean','on','off']]
                sign=1 if metric=='brier' else -1
                row.update({metric+'_D':sign*(co-ca),metric+'_B':sign*(co-cf),metric+'_R':sign*(cf-ca)})
            if sd in (.06,.16):
                auc=0
                for j in range(36):
                    ids=ix[mask[ix,j]]
                    val=lambda v:v[ids,j].mean() if len(ids) else np.nan
                    residual=val(lf)-val(l0)
                    if j>=18 and len(ids):auc+=residual
                    trajectory.append(dict(task=task,load=load,dose=sd,step=j+1,n=len(ids),
                        residual=residual,damage=val(lo)-val(l0),hidden_distance=delta[ix,j].mean() if site=='internal' else 0.,
                        readout_distance=delta[ix,j].mean()))
                row['AUC']=auc
            out[task,load,sd]=row
    return out
def choose(dev,task,load,a,b,sd):
    def candidate(i,j):
        x,u=dev[a][task,load,i];y,v=dev[b][task,load,j]
        return dict(low_dose=i,high_dose=j,**decision(x,y,u,v))
    fixed=candidate(sd,sd)
    if sd==.16 and fixed['base_match'] and not fixed['damage_match']:
        for grid in (GRID[:2],GRID):
            opts=[candidate(i,j) for i,j in itertools.product(grid,repeat=2) if (task,load,i) in dev[a] and (task,load,j) in dev[b]]
            ok=[x for x in opts if x['positive'] and x['damage_match']]
            if ok:return min(ok,key=lambda x:abs(x['damage_gap']))
    return fixed
@torch.no_grad()
def execute(k,ip,out,t):
    torch.set_num_threads(1)
    source,arch,s=k.split(':');s=int(s)
    meta=json.loads(Path(ip['index']).read_text())[k]
    devdata=block(batches(s+4000,8));test=block(batches(s+1000,8))
    rows=[];pairs=[];trajectory=[];cal=[]
    tasks=[(task,l) for task,l,_ in slices(test,source)]
    for step in [1000,50,200,500]:
        models={w:model(meta,arch,w,step) for w in W}
        for site in ['internal','output']:
            common=dict(arch=arch,seed=s,design='mixed' if source=='mixed' else 'single',update=step,site=site)
            dev={w:calc(m,devdata,s+5000,site,GRID[:2],True,source,None) for w,m in models.items()}
            more=set()
            for task,l in tasks:
                for a,b in PAIRS:
                    r=choose(dev,task,l,a,b,.16)
                    if r['base_match'] and not r['damage_match']:more.update([a,b])
            for w in more:dev[w].update(calc(models[w],devdata,s+5000,site,GRID[2:],True,source,None))
            chosen=[]
            for w in W:
                for (task,l,sd),(a,b) in dev[w].items():
                    cal.append(dict(**common,width=w,task=task,load=l,dose=sd,clean=a.mean(),injury=(b-a).mean(),se=se(b-a)))
            for task,l in tasks:
                for a,b in PAIRS:
                    for sd in GRID[:2]:
                        x,u=dev[a][task,l,sd];y,v=dev[b][task,l,sd]
                        fixed=dict(low_dose=sd,high_dose=sd,**decision(x,y,u,v))
                        for rule,z in [('same',fixed),('calibrated',choose(dev,task,l,a,b,sd))]:
                            chosen.append(dict(**common,task=task,load=l,low=a,high=b,dose=sd,rule=rule,**z))
            atomic(out/f'locked-{site}-{step}.json',chosen)
            cells={}
            for w,m in models.items():
                doses=sorted(set(GRID[:2]+[z[side+'_dose'] for z in chosen for side in ['low','high'] if z[side]==w]))
                tr=[];cells[w]=calc(m,test,s+3000,site,doses,False,source,tr)
                trajectory.extend(dict(**common,width=w,**v) for v in tr)
                for (task,l,sd),v in cells[w].items():
                    if sd in GRID[:2]:rows.append(dict(**common,task=task,load=l,width=w,dose=sd,**v))
            for z in chosen:
                task,l=z['task'],z['load']
                for side in ['low','high']:
                    v=cells[z[side]][task,l,z[side+'_dose']]
                    z.update({side+'_'+name:val for name,val in v.items()})
                z['joint']=z['base_match'] and z['damage_match'] and z['positive']
                z['accuracy_match']=abs(z['high_on_accuracy']-z['low_on_accuracy'])<=.20
                for field in ['L0','D','B','R','F','balanced_accuracy_B']:
                    z[field]=z['high_'+field]-z['low_'+field]
                pairs.append(z)
            t.heartbeat(common)
    for name,data in [('withdrawal',rows),('support',pairs),('timecourse',trajectory),('calibration',cal)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
