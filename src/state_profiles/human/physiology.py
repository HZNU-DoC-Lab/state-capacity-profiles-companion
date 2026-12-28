from pathlib import Path
import numpy as np
import pandas as pd
from state_profiles import statistics as st
from state_profiles.io import identity, InputContractError

def unit_frame(frame,default_dataset=None):
    d=frame.copy()
    if 'dataset' not in d:
        if default_dataset: d['dataset']=default_dataset
        elif 'participant_id' in d and d.participant_id.astype(str).str.contains(':').all(): d['dataset']=d.participant_id.astype(str).str.split(':').str[0]
        else: raise InputContractError('Independent-unit source identity absent; cannot bootstrap unnamed rows')
    identity(d)
    return d

def z_residualize_by_blocks(values: pd.Series, blocks: pd.DataFrame) -> pd.Series:
    y = pd.to_numeric(values, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=y.index, dtype=float)
    block_cols = [c for c in blocks.columns if c in blocks and blocks[c].notna().any()]
    if not block_cols:
        return y
    keys = blocks[block_cols].astype(str).agg("::".join, axis=1)
    for _, idx in keys.groupby(keys).groups.items():
        idx = list(idx)
        vals = y.loc[idx]
        if vals.notna().sum() == 0:
            continue
        out.loc[idx] = vals - vals.mean(skipna=True)
    return out


def layout(frame,x_col,y_col,blocks=('session','task','load_level'),n_perm=200,seed=20260611):
    """Exchange full subject trajectories only within exactly matching patterns."""
    d=frame.copy();d['_unit']=identity(d);d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=[x_col,y_col]).reset_index(drop=True)
    block_cols=[c for c in blocks if c in d];pattern_groups={}
    for unit,g in d.groupby('_unit',sort=True):
        # Stable duplicate occurrence index is part of the complete pattern.
        g=g.sort_values(block_cols,kind='stable') if block_cols else g
        pattern=(str(g.dataset.iloc[0]),tuple(map(tuple,g[block_cols].astype(str).to_numpy())) if block_cols else tuple(range(len(g))))
        pattern_groups.setdefault(pattern,[]).append(g.index.to_numpy())
    exchange=[g for g in pattern_groups.values() if len(g)>1];fixed=sum(len(v[0]) for v in pattern_groups.values() if len(v)==1)
    observed=st.rank_diagnostics(d[x_col],d[y_col]);base=dict(observed,n_subjects=d['_unit'].nunique(),n_exchangeable_subjects=sum(map(len,exchange)),n_unexchangeable_rows=fixed,pattern_strata=len(pattern_groups),permutations=n_perm)
    if len(d)<20 or d[x_col].nunique()<3 or d[y_col].nunique()<3 or not exchange: return dict(base,status='not_estimable_nonexchangeable_or_original_minimum',permutation_p=np.nan,null_abs95=np.nan)
    return d,exchange,observed

def run(src,dest):
 base=Path(__file__).resolve().parents[3]/'data/figures/human'
 z=pd.read_csv(base/'trajectory.csv')
 files=[]

 cache={};ps=[]
 for ds,q in z.groupby('dataset',sort=False):
  f=src/({'ds007554':'ds007554_neurophys_features','tu_berlin_eeg_nirs':'tu_berlin_eeg_nirs_features','cog_bci':'cog_bci_coordinates'}[ds]+'.csv')
  files.append(f);d=unit_frame(pd.read_csv(f),ds);blocks=d[[k for k in ['task','session','load_level'] if k in d]]
  for row in q.itertuples():
   v=d.copy()
   for k,col in [('_x',row.predictor),('_y',row.feature)]:v[k]=z_residualize_by_blocks(d[col],blocks)
   t,g,obs=layout(v,'_x','_y')
   assert abs(obs['rho']-row.rho)<1e-12,(ds,row.Index,obs['rho'],row.rho)
   key=(ds,len(t),str([[i.tolist() for i in h] for h in g]))
   if key not in cache:
    rng=np.random.default_rng(20260611+sum(map(ord,ds)))
    idx=np.tile(np.arange(len(t),dtype=np.int32),(10000,1))
    for h in g:assert np.asarray(h).ndim==2
    groups=list(map(np.asarray,g))
    for ii in idx:
     for h in groups:ii[h]=h[rng.permutation(len(h))]
    cache[key]=idx
   x,y=[st.stats.rankdata(t[k]) for k in ['_x','_y']]
   def perm_rho(ii): return abs(np.corrcoef(x[ii],y)[1,0])
   prefix=np.array([perm_rho(ii) for ii in cache[key][:200]])
   if abs((1+(prefix>=abs(obs['rho'])).sum())/201-row.permutation_p)>=1e-12:
    original=st.trajectory_permutation(v,'_x','_y',n_perm=200,seed=20260611+sum(map(ord,ds)))
    raise AssertionError((row.Index,original,row.permutation_p))
   null=np.concatenate([prefix,[perm_rho(ii) for ii in cache[key][200:]]])
   assert np.isfinite(null).all()
   hits=null>=abs(obs['rho'])
   assert abs((1+hits[:200].sum())/201-row.permutation_p)<1e-12,(row.Index,hits[:200].sum(),row.permutation_p)
   ps.append((row.Index,(1+hits.sum())/10001))
   print(ds,row.Index,flush=True)
 z['p10000']=pd.Series(dict(ps));assert z.p10000.count()==len(z)==74
 z['q10000']=st.bh_q(z.p10000);z['delta_p']=z.p10000-z.permutation_p;z['delta_q']=z.q10000-z.q74;z['valid']=10000
 z.to_csv(dest/'precision.csv',index=False)
 ref=pd.read_csv(base/'physiology.csv')
 pd.testing.assert_frame_equal(z[['dataset','predictor','feature']],ref[['dataset','predictor','feature']])
 np.testing.assert_allclose(z[['rho','p10000','q10000']],ref[['rho','p10000','q10000']],rtol=1e-10,atol=1e-12)
