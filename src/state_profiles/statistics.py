"""C02/C03 numerical definitions and participant-level uncertainty."""
from __future__ import annotations
import itertools, math
import numpy as np
import pandas as pd
from scipy import stats
from .io import InputContractError,identity

def stable_slope(x,y,floor=1e-9):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    if len(x)<3 or np.ptp(x)==0: return np.nan
    if np.all(y==y[0]): return 0.0
    x=(x-x.min())/max(float(np.ptp(x)),floor);xc=x-x.mean();yc=y-y.mean()
    sx=np.max(np.abs(xc));sy=np.max(np.abs(yc))
    return float((np.dot(xc/sx,yc/sy)/np.dot(xc/sx,xc/sx))*(sy/sx))

def stable_norm(value):
    v=np.asarray(value,dtype=np.float64);v=v[np.isfinite(v)]
    if not len(v):return np.nan
    scale=np.max(np.abs(v))
    return 0. if scale==0 else float(scale*np.linalg.norm(v/scale))

def stable_cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);ok=np.isfinite(a)&np.isfinite(b);a=a[ok];b=b[ok]
    if len(a)<2: return np.nan
    sa=np.max(np.abs(a));sb=np.max(np.abs(b))
    if sa==0 or sb==0: return np.nan
    # Scaling cancels algebraically, preventing under/overflow without an epsilon.
    a=a/sa;b=b/sb
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def rank_diagnostics(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    constant=len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0
    rho,p=(np.nan,np.nan) if constant else stats.spearmanr(stats.rankdata(x,method='average'),stats.rankdata(y,method='average'))
    return dict(rho=float(rho),p_value=float(p),n_pairs=len(x),ties_x=len(x)-len(np.unique(x)),ties_y=len(y)-len(np.unique(y)),constant=constant)

def cluster_bootstrap(frame,estimator,n_boot=2000,seed=20260610,unit=None):
    d=frame.copy();d['_independent_unit']=identity(d) if unit is None else d[unit].astype(str)
    groups=[g.copy() for _,g in d.groupby('_independent_unit',sort=True)];observed=np.atleast_1d(estimator(d)).astype(float)
    if len(groups)<2: return dict(estimate=observed,ci_low=np.full_like(observed,np.nan),ci_high=np.full_like(observed,np.nan),std_error=np.full_like(observed,np.nan),bootstrap_p=np.full_like(observed,np.nan),n_units=len(groups),n_rows=len(d),n_boot_requested=n_boot,n_boot_valid=0,status='not_estimable_fewer_than_two_independent_units')
    rng=np.random.default_rng(seed);values=[]
    for _ in range(n_boot):
        draw=rng.integers(0,len(groups),len(groups));parts=[]
        for replica,i in enumerate(draw):
            part=groups[i].copy();part['_bootstrap_replica']=replica;parts.append(part)
        value=np.atleast_1d(estimator(pd.concat(parts,ignore_index=True))).astype(float)
        if value.shape!=observed.shape: raise InputContractError('Estimator dimension changed within bootstrap')
        values.append(value)
    values=np.asarray(values);valid=np.isfinite(values).sum(axis=0)
    with np.errstate(invalid='ignore'):
        lo,hi=np.nanquantile(values,[.025,.975],axis=0);se=np.nanstd(values,axis=0,ddof=1)
        p=np.minimum(1.,2*np.minimum(np.divide((values<=0).sum(0),valid,out=np.full_like(observed,np.nan),where=valid>0),np.divide((values>=0).sum(0),valid,out=np.full_like(observed,np.nan),where=valid>0)))
        p=np.maximum(p,1/(valid+1)) # finite bootstrap precision, as in NHB33
    return dict(estimate=observed,ci_low=lo,ci_high=hi,std_error=se,bootstrap_p=p,n_units=len(groups),n_rows=len(d),n_boot_requested=n_boot,n_boot_valid=valid,status='computed')

def design(frame,predictors,categorical=(),fit_columns=None):
    pieces=[pd.Series(1.,index=frame.index,name='intercept')]
    for col in predictors:
        if col in categorical: pieces.append(pd.get_dummies(frame[col].astype(str),prefix=col,drop_first=True,dtype=float))
        else: pieces.append(pd.to_numeric(frame[col],errors='raise').rename(col))
    x=pd.concat(pieces,axis=1)
    return x if fit_columns is None else x.reindex(columns=fit_columns,fill_value=0.)

def clustered_ols(frame,outcome,predictors,target,categorical=(),n_boot=2000,seed=20260610):
    needed=[outcome,*predictors];d=frame.replace([np.inf,-np.inf],np.nan).dropna(subset=needed).copy()
    if not len(d): return dict(n=0,n_units=0,estimate=np.nan,std_error=np.nan,p_value=np.nan,ci_low=np.nan,ci_high=np.nan,status='not_estimable_no_complete_cases')
    x=design(d,predictors,categorical);names=list(x);column=names.index(target)
    def estimate(sample):
        xx=design(sample,predictors,categorical,names).to_numpy(float);yy=sample[outcome].to_numpy(float)
        return np.linalg.lstsq(xx,yy,rcond=None)[0][column]
    b=cluster_bootstrap(d,estimate,n_boot,seed);beta=np.linalg.lstsq(x.to_numpy(float),d[outcome].to_numpy(float),rcond=None)[0];res=d[outcome].to_numpy(float)-x.to_numpy(float)@beta;tot=np.sum((d[outcome]-d[outcome].mean())**2)
    # Keep the original OLS point estimator; infer only at the independent unit.
    return dict(n=len(d),n_units=b['n_units'],estimate=float(beta[column]),std_error=float(b['std_error'][0]),p_value=float(b['bootstrap_p'][0]),ci_low=float(b['ci_low'][0]),ci_high=float(b['ci_high'][0]),r2=float(1-res@res/tot) if tot>0 else np.nan,n_boot=n_boot,n_boot_valid=int(np.atleast_1d(b['n_boot_valid'])[0]),status=b['status'],inference='participant_cluster_bootstrap')

def bh_q(values):
    p=np.asarray(values,dtype=float);q=np.full(len(p),np.nan);valid=np.flatnonzero(np.isfinite(p));order=valid[np.argsort(p[valid])]
    if len(order): q[order]=np.minimum(1.,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return q

def trajectory_permutation(frame,x_col,y_col,blocks=('session','task','load_level'),n_perm=200,seed=20260611):
    """Exchange full subject trajectories only within exactly matching patterns."""
    d=frame.copy();d['_unit']=identity(d);d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=[x_col,y_col]).reset_index(drop=True)
    block_cols=[c for c in blocks if c in d];pattern_groups={}
    for unit,g in d.groupby('_unit',sort=True):
        # Stable duplicate occurrence index is part of the complete pattern.
        g=g.sort_values(block_cols,kind='stable') if block_cols else g
        pattern=(str(g.dataset.iloc[0]),tuple(map(tuple,g[block_cols].astype(str).to_numpy())) if block_cols else tuple(range(len(g))))
        pattern_groups.setdefault(pattern,[]).append(g.index.to_numpy())
    exchange=[g for g in pattern_groups.values() if len(g)>1];fixed=sum(len(v[0]) for v in pattern_groups.values() if len(v)==1)
    observed=rank_diagnostics(d[x_col],d[y_col]);base=dict(observed,n_subjects=d['_unit'].nunique(),n_exchangeable_subjects=sum(map(len,exchange)),n_unexchangeable_rows=fixed,pattern_strata=len(pattern_groups),permutations=n_perm)
    if len(d)<20 or d[x_col].nunique()<3 or d[y_col].nunique()<3 or not exchange: return dict(base,status='not_estimable_nonexchangeable_or_original_minimum',permutation_p=np.nan,null_abs95=np.nan)
    rng=np.random.default_rng(seed);x=d[x_col].to_numpy(float);y=d[y_col].to_numpy(float);null=[]
    for _ in range(n_perm):
        xp=x.copy()
        for trajectories in exchange:
            for destination,source in zip(trajectories,rng.permutation(len(trajectories))): xp[destination]=x[trajectories[source]]
        null.append(abs(rank_diagnostics(xp,y)['rho']))
    p=(1+np.sum(np.asarray(null)>=abs(observed['rho'])))/(len(null)+1)
    return dict(base,status='computed',permutation_p=float(p),null_abs95=float(np.quantile(null,.95)))

def exact_seed_swaps(seed_values,max_permutations=300):
    """Binary within-pair swaps shared by each seed, not generic label permutations."""
    seeds=sorted(set(seed_values));size=2**len(seeds)
    if size>max_permutations: raise InputContractError('Exact swap group exceeds frozen permutation upper bound')
    return seeds,list(itertools.product((False,True),repeat=len(seeds)))
