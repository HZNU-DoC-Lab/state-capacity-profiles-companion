"""Seed-cluster summaries, leakage-controlled transfer and joint readout."""
from state_profiles.analysis.evidence_io import measurements
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from state_profiles import artificial as n
from state_profiles.gates import FoldResidualizer

B=['error_transition','predicted_positive']
D=B+['hidden_variability','mean_hidden_abs']
P=['entropy','volatility','confidence_sd','brier']
BLOCKS={'behaviour':B,'indirect':D,'probability':P,'width':['width'],
        'full':D+P+['participation','width']}
BASE=['design','arch','seed','task','update']
def save(df,out,name):
    df.to_csv(out/(name+'.csv'),index=False)

def assemble(ip,out,cfg):
    inventory=json.loads(Path(ip['inventory']).read_text())
    assert len(inventory)==120
    frames={x:[] for x in ('metrics','features','validation')}
    rows=[]; hashes={}
    for cell,origin in inventory.items():
        source,arch,ss=cell.split(':');seed=int(ss)
        info=dict(design='mixed' if source=='mixed' else 'single',arch=arch,seed=seed,
                  cohort='original' if seed in n.SEEDS else 'added')
        curve=measurements(ip[cell+'/learning'])
        stream=curve.pivot(index='update',columns='width',values='stimuli_sha256')
        assert list(stream.index)==list(range(1,1001)) and (stream[8]==stream[32]).all()
        assert np.isfinite(curve.loss).all()
        key=source,seed
        assert hashes.setdefault(key,stream[8]).equals(stream[8])
        for x in frames:
            df=measurements(ip[cell+'/'+x])
            assert set(df.task)==(set(n.TASKS) if source=='mixed' else {source})
            assert set(df['update'])==set(cfg['marks'])
            frames[x].append(df.assign(**info))
        rows.append(dict(cell=cell,matched_steps=len(stream),**origin))
    save(pd.DataFrame(rows),out,'identity')
    for name,groups in frames.items():
        x=pd.concat(groups,ignore_index=True)
        assert set(x.seed)==set(cfg['seeds'])
        assert not x.duplicated(BASE+['width']+([k for k in ['load','period','condition'] if k in x])).any()
        save(x,out,name)
    d=measurements(out/'metrics.csv').query("period=='all' and load==0")
    x=d.merge(measurements(out/'features.csv'),on=BASE+['width','condition','cohort','arm'],validate='1:1')
    assert len(x)==len(d)
    save(x,out,'fingerprints')

def summary(df,by,cols,cfg):
    # Conditional percentile intervals, equal seed weight across intact validation blocks.
    rng=np.random.default_rng(cfg['bootstrap_seed']);rows=[]
    for key,g in df.groupby(by,sort=True,dropna=False):
        a=g.groupby('seed')[cols].mean()
        idx=rng.integers(0,len(a),(cfg['seed_bootstrap'],len(a)))
        for col in cols:
            v=a[col].to_numpy();ok=np.isfinite(v)
            if ok.sum()>1:
                boot=v[idx];den=np.isfinite(boot).sum(axis=1)
                lo,hi=np.quantile(np.nansum(boot,axis=1)[den>0]/den[den>0],[.025,.975])
            else:lo=hi=np.nan
            rows.append(dict(zip(by,key),metric=col,mean=v[ok].mean() if ok.any() else np.nan,
                             low=lo,high=hi,seeds=int(ok.sum()),rows=len(g)))
    return pd.DataFrame(rows)

def functional(base,out,cfg):
    m=measurements(base/'metrics.csv')
    v=measurements(base/'validation.csv')
    b=m.query("period=='all' and condition=='baseline'").copy()
    b['gain_prior']=b.prior_nll-b.nll
    b['gain_majority']=b.accuracy-b.majority
    measures=['balanced_accuracy','nll','gain_prior','gain_majority','predicted_positive','positive_rate']
    save(summary(b,['design','task','load','update','width'],measures,cfg),out,'performance')
    save(b.groupby(['design','arch','task','load','cohort','update','width'])[measures].mean().reset_index(),out,'cohorts')
    v['gain_prior']=v.prior_nll-v.nll
    save(v.groupby(['design','arch','task','width','update'])[['balanced_accuracy','gain_prior']].mean().reset_index(),out,'learning')
    k=BASE+['load']; late=m[m.period=='late'].pivot(index=k+['width'],columns='condition',values='nll')
    frames=[]
    for site in ['internal','output']:
        for level in ['mild','strong']:
            on=late[('internal_' if site=='internal' else 'state_noise_')+level]
            off=late[site+'_'+level+'_off']
            clean=late['step_clean' if site=='internal' else 'baseline']
            z=pd.DataFrame(dict(clean=clean,on=on,off=off,benefit=on-off,residual=off-clean)).unstack('width')
            z.columns=[c+str(w) for c,w in z.columns]
            frames.append(z.assign(site=site,level=level,interaction=z.benefit32-z.benefit8,
                                  clean_width=z.clean8-z.clean32,on_width=z.on8-z.on32,
                                  off_width=z.off8-z.off32).reset_index())
    q=pd.concat(frames,ignore_index=True)
    save(q,out,'cell_effects')
    cols=[c for c in q if c not in k+['site','level']]
    save(summary(q,['design','task','load','update','site','level'],cols,cfg),out,'effects')
    save(q.groupby(['design','task','arch','load','update','site','level'])[cols].mean().reset_index(),out,'architecture_effects')

def splits(frame):
    # No shared seeds, weights or matched appearances across train and evaluation.
    for seed in sorted(frame.seed.unique()):
        train=frame.seed.ne(seed);test=~train
        yield 'seed',train,test
        for task in n.TASKS:
            tr=train & frame.task.ne(task);te=test & frame.task.eq(task)
            yield 'transfer',tr,te
            for arch in n.MODEL_FAMILIES:
                yield 'joint_holdout',tr & frame.arch.ne(arch),te & frame.arch.eq(arch)

def fit_transform(tr,te,cols):
    hidden=[c for c in cols if c!='width']
    if not hidden:return tr[cols].values,te[cols].values
    trans=FoldResidualizer(hidden,['accuracy','nll']).fit(tr)
    def mat(g):
        u=trans.transform(g)
        if 'width' in cols:u['width']=g.width
        return u[cols].values
    return mat(tr),mat(te)

def build_pairs(d,cfg):
    state=d[d.condition.str.startswith('state_')].copy()
    base=d[d.condition=='baseline'].copy()
    pairs=[]
    for contrast in ['opposite','same']:
        a=state.copy();a['source_width']=a.width
        ref=base.copy();ref['source_width']=40-ref.width if contrast=='opposite' else ref.width
        key=BASE+['source_width']
        candidates=a[key+['condition','accuracy']].rename(columns={'condition':'recipe','accuracy':'state_acc'})
        ref=candidates.merge(ref,on=key,validate='m:1')
        ref['gap']=(ref.accuracy-ref.state_acc).abs()
        ref['difference']=ref.state_acc-ref.accuracy
        a['recipe']=a.condition
        a=a.merge(ref[key+['recipe','gap','difference']],on=key+['recipe'],validate='1:1')
        pairs.extend([x.assign(label=i,contrast=contrast) for i,x in enumerate([ref,a])])
    g=pd.concat(pairs,ignore_index=True)
    g['matched']=g.gap.le(cfg['match_accuracy'])
    return g

def shortcut(d,out,cfg,t):
    allpairs=build_pairs(d,cfg)
    keys=['design','task','source_width','contrast']
    den=allpairs[allpairs.label.eq(1)]
    total=den.groupby(keys).size().rename('candidate')
    kept=den[den.matched].groupby(keys).agg(retained=('gap','size'),mean_abs_gap=('gap','mean'),
        max_gap=('gap','max'),signed_gap=('difference','mean'),seeds=('seed','nunique'))
    save(total.to_frame().join(kept).reset_index(),out,'matching')
    save(den[BASE+['source_width','contrast','recipe','gap','difference','matched']],out,'pairs')
    rows=[]
    for (design,contrast),g in allpairs.groupby(['design','contrast']):
        for fold,tr,te in splits(g):
            train=g[tr & g.matched]; test=g[te & g.matched]
            rules=[('balanced',train,test)] if contrast=='opposite' else [('same',train,test)]
            if fold=='transfer' and contrast=='opposite':
                for w in (8,32):
                    for target in (8,32):
                        rules.append((f'{w}to{target}',train[train.source_width==w],test[test.source_width==target]))
            for rule,a,b in rules:
                if not len(a) or not len(b):continue
                assert set(a.seed).isdisjoint(b.seed)
                for block,cols in BLOCKS.items():
                    x,y=fit_transform(a,b,cols)
                    clf=n.clf_pipe().set_params(imputer=SimpleImputer(strategy='median',keep_empty_features=True))
                    pred=clf.fit(x,a.label).predict(y)
                    z=b[['seed','task','arch','label','source_width','recipe']].copy()
                    z['correct']=pred==b.label
                    rows.append(z.assign(design=design,fold=fold,rule=rule,block=block))
            if fold=='seed':t.heartbeat(dict(design=design,contrast=contrast,seed=int(g[te].seed.iloc[0])))
    preds=pd.concat(rows,ignore_index=True)
    key=['design','fold','rule','block','task']
    agr=preds.groupby(key+['seed','arch']).agg(ba=('correct','mean'),positives=('label','sum'),n=('label','size')).reset_index()
    assert (agr.positives*2==agr.n).all()
    save(agr,out,'held_scores')
    save(summary(agr,key,['ba'],cfg),out,'classification')
    save(agr.groupby(key+['arch']).ba.agg(['mean','count']).reset_index(),out,'class_by_arch')

def recovery(d,out,cfg):
    vals={'step_clean':0.,'internal_mild':.06/.16,'internal_strong':1.}
    grid=d[d.condition.isin(vals)].copy()
    grid['state']=grid.condition.map(vals);grid['capacity']=(grid.width-8)/24
    assert grid.groupby(BASE).size().eq(6).all()
    rows=[]
    for design,g in grid.groupby('design'):
        for fold,tr,te in splits(g):
            a,b=g[tr],g[te]
            for block,cols in [('indirect',D),('indirect_prob',D+P)]:
                x,y=fit_transform(a,b,cols)
                reg=n.reg_pipe().set_params(imputer=SimpleImputer(strategy='median',keep_empty_features=True))
                preds=reg.fit(x,a[['state','capacity']]).predict(y)
                z=b[BASE+['state','capacity']].copy()
                z['estimate_state'],z['estimate_capacity']=preds.T
                rows.append(z.assign(block=block,fold=fold))
    pred=pd.concat(rows,ignore_index=True)
    save(pred,out,'predictions')
    keys=['design','fold','block','task','arch','seed'];rows=[]
    def rho(x,y):
        return spearmanr(x,y).statistic if np.ptp(x) and np.ptp(y) else np.nan
    for k,g in pred.groupby(keys):
        for axis,other in [('state','capacity'),('capacity','state')]:
            x=g[axis].values;y=g['estimate_'+axis].values
            rows.append(dict(zip(keys,k),axis=axis,rho=rho(x,y),cross=rho(g[other].values,y),
                             mae=np.mean(abs(y-x)),baseline_mae=np.mean(abs(x-x.mean()))))
    h=pd.DataFrame(rows)
    save(h,out,'cell_recovery')
    save(summary(h,['design','task','fold','block','axis'],['rho','cross','mae','baseline_mae'],cfg),out,'recovery')
    save(h.groupby(['design','task','arch','fold','block','axis'])[['rho','cross','mae']].mean().reset_index(),out,'axis_by_arch')

def execute(k,ip,out,t):
    cfg=json.loads(Path(ip['design']).read_text())
    if k=='assemble':return assemble(ip,out,cfg)
    root=Path(ip['source'])
    if k=='function':return functional(root,out,cfg)
    d=measurements(root/'fingerprints.csv').query('update == 1000')
    if k=='shortcut':return shortcut(d,out,cfg,t)
    if k=='joint':return recovery(d,out,cfg)
    raise ValueError(k)
