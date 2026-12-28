"""C04: seed-held-out gates, fold-only transforms and finite exchange group."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from .io import InputContractError
from .statistics import exact_seed_swaps,rank_diagnostics

class FoldResidualizer:
    def __init__(self,features,confounds,residualized=True):
        self.features=list(features);self.confounds=list(confounds);self.residualized=residualized
    def fit(self,frame):
        self.imputer=SimpleImputer(strategy='median',keep_empty_features=True)
        conf=self.imputer.fit_transform(frame[self.confounds]);self.models={}
        if self.residualized:
            for c in self.features:
                y=pd.to_numeric(frame[c],errors='coerce').to_numpy(float);ok=np.isfinite(y)
                self.models[c]=LinearRegression().fit(conf[ok],y[ok]) if ok.sum()>=3 else None
        return self
    def transform(self,frame):
        result=frame[self.features].apply(pd.to_numeric,errors='coerce').copy()
        if self.residualized:
            conf=self.imputer.transform(frame[self.confounds])
            for c,model in self.models.items(): result[c]=result[c]-model.predict(conf) if model is not None else np.nan
        return result

def seed_score(frame,labels,native,residualized):
    y=np.asarray(labels,dtype=int);groups=frame.seed.to_numpy();pred=np.full(len(y),-1);prob=np.full(len(y),np.nan);folds=[]
    if len(np.unique(groups))!=3: raise InputContractError('Frozen gate requires three independent seeds, not three rows')
    for fold,(tr,te) in enumerate(GroupKFold(3).split(frame,y,groups)):
        transform=FoldResidualizer(native.BASE_FEATURES,native.CONFOUNDS,residualized).fit(frame.iloc[tr])
        model=native.clf_pipe();model.set_params(imputer=SimpleImputer(strategy='median',keep_empty_features=True))
        model.fit(transform.transform(frame.iloc[tr]),y[tr]);pred[te]=model.predict(transform.transform(frame.iloc[te]));prob[te]=model.predict_proba(transform.transform(frame.iloc[te]))[:,1]
        folds.append(dict(fold=fold,train_seeds=sorted(set(groups[tr].tolist())),test_seeds=sorted(set(groups[te].tolist())),transform_fit_scope='training_seed_groups_only'))
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),auc=float(roc_auc_score(y,prob)),pred=pred,prob=prob,folds=folds)

def gates(matched,native):
    if set(matched.seed.astype(int))!={11,23,37}: raise InputContractError('Inputs are not the frozen 11/23/37 seed scope')
    rows=[];null_rows=[];fold_rows=[]
    scopes=['overall',*native.TASKS]
    for arch,g in [('all_architectures',matched),*list(matched.groupby('model_family',sort=True))]:
        for scope in scopes:
            data=(g if scope=='overall' else g.dropna(subset=['accuracy_'+scope])).reset_index(drop=True)
            if len(data)<20: continue  # existing source criterion
            if not all(len(p)==2 and set(p.label)=={0,1} for _,p in data.groupby('match_id')): raise InputContractError('Binary matched pairs are incomplete')
            seeds,swaps=exact_seed_swaps(data.seed,300)
            for residualized in [False,True]:
                fs='residualized_fingerprint' if residualized else 'raw_fingerprint';y=data.label.to_numpy(int);observed=seed_score(data,y,native,residualized);null=[]
                for index,flip in enumerate(swaps):
                    yp=y.copy()
                    for seed,swap in zip(seeds,flip):
                        if swap: yp[data.seed.to_numpy()==seed]=1-yp[data.seed.to_numpy()==seed]
                    value=seed_score(data,yp,native,residualized)['balanced_accuracy'];null.append(value)
                    null_rows.append(dict(model_family=arch,task_family=scope,feature_set=fs,permutation_index=index,seed_flips=dict(zip(seeds,flip)),balanced_accuracy=value,exchange_group='binary_pair_labels_shared_within_seed'))
                p=float(np.mean(np.asarray(null)>=observed['balanced_accuracy']))
                rows.append(dict(model_family=arch,task_family=scope,feature_set=fs,n_rows=len(data),n_independent_seeds=3,balanced_accuracy=observed['balanced_accuracy'],auc=observed['auc'],permutation_p=p,null_95th_percentile=float(np.quantile(null,.95)),n_distinct_exchanges=len(swaps),permutation_budget_upper_bound=300,control_status='control_passed' if p<.05 else 'control_failed',claim_strength='strong' if p<.05 and observed['balanced_accuracy']>.75 else 'negative',inference_scope='three_seed_exploratory_review; no stronger confirmation claim'))
                fold_rows.extend(dict(model_family=arch,task_family=scope,feature_set=fs,**f) for f in observed['folds'])
    return pd.DataFrame(rows),pd.DataFrame(null_rows),pd.DataFrame(fold_rows)

def hybrid_recovery(agents,native):
    rows=[]
    for arch,g in agents[agents.perturbation_class=='hybrid'].groupby('model_family'):
        for residualized in [False,True]:
            for analysis,target in [('hybrid_state_axis','state_severity'),('hybrid_capacity_axis','capacity_level')]:
                d=g.dropna(subset=[target]).reset_index(drop=True);y=d[target].to_numpy(float);pred=np.full(len(d),np.nan)
                if d.seed.nunique()<2: raise InputContractError('Hybrid scalar recovery has fewer than two seeds')
                for tr,te in GroupKFold(min(3,d.seed.nunique())).split(d,y,d.seed):
                    transform=FoldResidualizer(native.BASE_FEATURES,native.CONFOUNDS,residualized).fit(d.iloc[tr]);model=native.reg_pipe();model.set_params(imputer=SimpleImputer(strategy='median',keep_empty_features=True));model.fit(transform.transform(d.iloc[tr]),y[tr]);pred[te]=model.predict(transform.transform(d.iloc[te]))
                result=rank_diagnostics(pred,y);passed=np.isfinite(result['rho']) and abs(result['rho'])>.40 and result['p_value']<.05
                rows.append(dict(model_family=arch,analysis_type=analysis,target_axis=target,feature_set='residualized_fingerprint' if residualized else 'raw_fingerprint',spearman_rho=result['rho'],nominal_p_value=result['p_value'],pass_gate=bool(passed),claim_strength='exploratory_passed_original_gate' if passed else 'failed_gate',n_hybrid_agents=len(d),n_independent_seeds=d.seed.nunique()))
    return pd.DataFrame(rows)
