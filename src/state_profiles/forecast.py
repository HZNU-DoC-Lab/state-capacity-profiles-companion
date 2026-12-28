"""C01: temporally isolated predictors and participant-held-out forecast models."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from .io import InputContractError,events,identity
from .statistics import stable_slope,cluster_bootstrap

STATE=['early_state_lapse_axis','early_state_drift_axis','early_state_variability_axis','early_state_reliability_axis']
RECENT=['early_accuracy','early_lapse','early_rt_cv','early_rt_iqr','early_mean_rt','early_log_rt_variance']
CAPACITY=['capacity_hidden_size_axis','capacity_selection_confidence','capacity_complexity_preference_axis','capacity_high_capacity_nll_advantage','capacity_load_robustness_axis','capacity_cross_task_consistency_axis']

def timeline_table(timeline):
    t=timeline.copy();needed={'dataset','subject','session','session_start','session_end','timebase','source'}
    if not needed<=set(t): raise InputContractError('Session chronology requires '+str(sorted(needed-set(t))))
    if t[list(needed)].isna().any().any() or t.duplicated(['dataset','subject','session']).any(): raise InputContractError('Chronology must identify each session once, with sourced time semantics')
    t['session']=t.session.astype(str);t['_unit']=identity(t)
    for name in ['session_start','session_end']:
        t[name]=pd.to_numeric(t[name],errors='raise')
    if (t.session_end<t.session_start).any(): raise InputContractError('Invalid session interval')
    if t.groupby('_unit').timebase.nunique().max()>1: raise InputContractError('Cross-session timebases are not comparable')
    return t

def summarize(d,prefix):
    c=d.correct_numeric.to_numpy(np.float64);rt=d.rt.to_numpy(np.float64);rt=rt[np.isfinite(rt)];acc=float(np.mean(c));errors=1-c
    cv=float(np.std(rt)/max(np.mean(rt),1e-6)) if len(rt)>2 else np.nan
    transition=float(np.mean((errors[:-1]==1)&(errors[1:]==1))) if len(errors)>2 else np.nan
    return {prefix+'accuracy':acc,prefix+'lapse':1-acc,prefix+'rt_cv':cv,prefix+'rt_iqr':float(np.quantile(rt,.75)-np.quantile(rt,.25)) if len(rt)>2 else np.nan,prefix+'mean_rt':float(np.mean(rt)) if len(rt) else np.nan,prefix+'log_rt_variance':float(np.var(np.log(np.clip(rt,1e-6,None)))) if len(rt)>2 else np.nan,prefix+'state_lapse_axis':1-acc,prefix+'state_drift_axis':-stable_slope(d.trial_index,c),prefix+'state_variability_axis':(cv if np.isfinite(cv) else 0)+np.sqrt(max(acc*(1-acc),0)),prefix+'state_reliability_axis':acc-(transition if np.isfinite(transition) else 0),prefix+'n_trials':len(d)}

def make_windows(frame,timeline=None):
    d=events(frame);t=timeline_table(timeline) if timeline is not None else None;rows=[]
    for (dataset,subject,session,task),g in d.groupby(['dataset','subject','session_id','task'],sort=True):
        g=g.sort_values('trial_index',kind='stable')
        if len(g)<30: continue  # source NHB04 criterion remains unchanged
        unit=str(dataset)+'::'+str(subject);current=t[(t._unit==unit)&(t.session==str(session))] if t is not None else None
        prior=[]
        if current is not None and len(current)==1:
            prior=t[(t._unit==unit)&(t.session_end<current.session_start.iloc[0])].session.astype(str).tolist()
        for fraction in [.30,.40,.50]:
            cut=max(5,int(np.floor(len(g)*fraction)));early=g.iloc[:cut];late=g.iloc[cut:]
            if len(late)<5: continue
            key=dict(dataset=dataset,subject=subject,session=str(session),task=task,fraction=fraction)
            row=dict(key,participant_id=unit,row_id=hashlib.sha256(json.dumps(key,sort_keys=True,default=str).encode()).hexdigest(),primary=fraction==.5,exploratory_reconstructed_labels=str(dataset)=='ds007554',early_last_trial=float(early.trial_index.max()),late_first_trial=float(late.trial_index.min()),prior_sessions=json.dumps(prior),capacity_status='eligible_prior_session' if prior else 'state_only_no_verified_prior_session',**summarize(early,'early_'),**summarize(late,'late_'))
            if row['early_last_trial']>=row['late_first_trial']: raise InputContractError('Repeated/overlapping trial indices make early/late order ambiguous')
            rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['dataset','subject','participant_id','session','task','fraction','row_id','prior_sessions',*STATE,*RECENT,*['late_'+c for c in ['accuracy','lapse','rt_cv','rt_iqr','mean_rt','log_rt_variance']]])

def split_plan(rows):
    if not len(rows): return dict(status='not_estimable_no_eligible_windows',folds=[],capacity_model_folds=[],n_people=0,n_rows=0)
    groups=identity(rows);n=groups.nunique()
    if n<2: return dict(status='not_estimable_fewer_than_two_people',folds=[],capacity_model_folds=[],n_people=n,n_rows=len(rows))
    folds=[]
    # Keep NHB04 primary fitting within dataset and its original task controls.
    for dataset,scope in rows.groupby('dataset',sort=True):
        local=identity(scope)
        if local.nunique()<2:continue
        label=hashlib.sha256(str(dataset).encode()).hexdigest()[:10]
        for i,(tr,te) in enumerate(GroupKFold(min(5,local.nunique())).split(scope,groups=local)):
            folds.append(dict(id='participant-'+label+'-'+str(i),kind='participant',dataset_scope=str(dataset),train_people=sorted(set(local.iloc[tr])),test_people=sorted(set(local.iloc[te]))))
    if rows.dataset.nunique()>1:
        for i,(tr,te) in enumerate(LeaveOneGroupOut().split(rows,groups=rows.dataset)):
            folds.append(dict(id='dataset-'+str(i),kind='leave_one_dataset_secondary',train_people=sorted(set(groups.iloc[tr])),test_people=sorted(set(groups.iloc[te]))))
    has_prior=rows.prior_sessions.astype(str).ne('[]')
    capacity_folds=[f for f in folds if (has_prior&groups.isin(f['train_people'])).any() and (has_prior&groups.isin(f['test_people'])).any()]
    return dict(status='planned',folds=folds,capacity_model_folds=capacity_folds,n_people=n,n_rows=len(rows),capacity_eligible_rows=int(has_prior.sum()))

def check_capacity_provenance(frame,fold,records):
    """Only earlier-session summaries from models fitted outside held-out people."""
    if frame.duplicated(['fold','dataset','subject','session']).any(): raise InputContractError('Capacity must be unique per target session/fold')
    need={'fold','dataset','subject','session','source_sessions','fit_manifest',*CAPACITY}
    if not need<=set(frame): raise InputContractError('Capacity provenance columns missing '+str(sorted(need-set(frame))))
    for _,row in frame.iterrows():
        if row['fold']!=fold['id']: continue
        proof=records[row.fit_manifest]
        if set(proof['fit_people']) & set(fold['test_people']): raise InputContractError('Fold checkpoint saw held-out participants')
        if proof.get('fold')!=fold['id'] or proof.get('purpose')!='earlier_session_capacity': raise InputContractError('Capacity fit role differs')

def fit_fold(rows,fold,capacity=None,provenance=None,models=None):
    groups=identity(rows);tr=rows[groups.isin(fold['train_people'])].copy();te=rows[groups.isin(fold['test_people'])].copy()
    if set(fold['train_people'])&set(fold['test_people']): raise InputContractError('Fold groups overlap')
    if not len(tr) or not len(te): return pd.DataFrame(),dict(status='not_estimable_empty_fold',fold=fold['id'])
    merged=[]
    if capacity is not None:
        check_capacity_provenance(capacity,fold,provenance or {})
        c=capacity[capacity.fold==fold['id']].copy();c['session']=c.session.astype(str)
        for split in [tr,te]:
            got=split.merge(c.drop(columns=['fold']),on=['dataset','subject','session'],how='left',validate='many_to_one')
            for _,r in got[got.source_sessions.notna()].iterrows():
                if not set(json.loads(r.source_sessions))<=set(json.loads(r.prior_sessions)): raise InputContractError('Capacity contains current/future/unverified sessions')
            merged.append(got)
        tr,te=merged
    predictions=[];fit_records=[]
    specs={'baseline_controls':(['early_n_trials'],['task']),'recent_behavior_only':(RECENT,[]),'state_only':(STATE,[]),'state_plus_controls':(STATE+['early_n_trials'],['task']),'state_plus_recent_behavior':(STATE+RECENT,[]),'shuffled_state_control':(['shuffled_'+c for c in STATE],[]),'state_capacity_plus_recent_behavior':(STATE+CAPACITY+RECENT,[])}
    if models and 'capacity_plus_recent_behavior' in models:
        specs['capacity_plus_recent_behavior']=(CAPACITY+RECENT,[])
    for fraction in [.30,.40,.50]:
        for outcome in ['accuracy','lapse','rt_cv','rt_iqr','mean_rt','log_rt_variance']:
            target='late_'+outcome
            for model_name,(numeric,categorical) in specs.items():
                if models is not None and model_name not in models:continue
                a=tr[(tr.fraction==fraction)&tr[target].notna()].copy();b=te[(te.fraction==fraction)&te[target].notna()].copy()
                if any(c in CAPACITY for c in numeric):
                    if capacity is None: continue
                    a=a[a.source_sessions.notna()];b=b[b.source_sessions.notna()]
                # Original NHB04 minimum 25 rows / three distinct targets;
                # outcome-dependent fitting checks now use training data only.
                if len(a)+len(b)<25 or a[target].nunique()<3 or not len(b): continue
                if model_name=='shuffled_state_control':
                    rng=np.random.default_rng(20260611+len(outcome)+len(model_name))
                    for c in STATE:
                        a['shuffled_'+c]=rng.permutation(a[c].to_numpy());b['shuffled_'+c]=rng.permutation(b[c].to_numpy())
                pre=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),numeric),('category',OneHotEncoder(handle_unknown='ignore'),categorical)],remainder='drop')
                model=Pipeline([('pre',pre),('reg',Ridge(alpha=1.))]);model.fit(a[numeric+categorical],a[target]);values=model.predict(b[numeric+categorical])
                for (_,r),value in zip(b.iterrows(),values):
                    predictions.append(dict(row_id=r.row_id,fold=fold['id'],cv_kind=fold['kind'],dataset=r.dataset,subject=r.subject,participant_id=r.participant_id,session=r.session,task=r.task,fraction=fraction,primary=fraction==.5 and outcome=='accuracy',outcome=outcome,model=model_name,observed=r[target],prediction=float(value),exploratory_reconstructed_labels=r.exploratory_reconstructed_labels,capacity_status=r.capacity_status))
                fit_records.append(dict(fold=fold['id'],fraction=fraction,outcome=outcome,model=model_name,fit_people=sorted(set(a.participant_id)),test_people=sorted(set(b.participant_id)),n_fit=len(a),n_test=len(b),transform_fit='training_fold_only'))
    result=pd.DataFrame(predictions) if predictions else pd.DataFrame(columns=['row_id','fold','cv_kind','dataset','subject','participant_id','session','task','fraction','primary','outcome','model','observed','prediction','exploratory_reconstructed_labels','capacity_status'])
    return result,dict(status='computed' if predictions else 'not_estimable_no_eligible_model_rows',fold=fold['id'],fits=fit_records,n_train_windows=len(tr),n_test_windows=len(te),capacity_branch='computed' if capacity is not None else 'not_estimable_without_independent_prior_capacity; state-only computed')

def summarize_predictions(predictions,n_boot=2000):
    if predictions.empty:return pd.DataFrame(columns=['cv_kind','fraction','outcome','model','exploratory_reconstructed_labels','rmse','rmse_ci_low','rmse_ci_high','n_rows','n_subjects'])
    rows=[]
    for key,g in predictions.groupby(['cv_kind','fraction','outcome','model','exploratory_reconstructed_labels'],dropna=False):
        estimate=lambda d:np.sqrt(np.mean((d.observed.to_numpy(float)-d.prediction.to_numpy(float))**2))
        b=cluster_bootstrap(g,estimate,n_boot=n_boot,seed=20260610)
        rows.append(dict(zip(['cv_kind','fraction','outcome','model','exploratory_reconstructed_labels'],key),rmse=float(estimate(g)),mae=float(np.mean(abs(g.observed-g.prediction))),r2=float(r2_score(g.observed,g.prediction)) if len(g)>1 else np.nan,rmse_ci_low=float(b['ci_low'][0]),rmse_ci_high=float(b['ci_high'][0]),n_rows=len(g),n_subjects=b['n_units'],inference='participant_cluster_bootstrap',n_boot=n_boot))
    return pd.DataFrame(rows)

def compare_predictions(predictions,n_boot=2000):
    rows=[];keys=['row_id','fold','cv_kind','dataset','subject','fraction','outcome','exploratory_reconstructed_labels']
    comparisons=[('state_plus_recent_behavior','recent_behavior_only'),('state_capacity_plus_recent_behavior','state_plus_recent_behavior'),('state_capacity_plus_recent_behavior','recent_behavior_only'),('state_only','recent_behavior_only')]
    if predictions.empty:return pd.DataFrame(columns=['model','baseline','delta_rmse','n_rows','n_subjects'])
    for model,baseline in comparisons:
        left=predictions[predictions.model==model];right=predictions[predictions.model==baseline];paired=left.merge(right[keys+['prediction']],on=keys,suffixes=('','_baseline'),validate='one_to_one')
        for group,g in paired.groupby(['cv_kind','fraction','outcome','exploratory_reconstructed_labels'],dropna=False):
            def effect(d):
                y=d.observed.to_numpy(float);return np.sqrt(np.mean((y-d.prediction)**2))-np.sqrt(np.mean((y-d.prediction_baseline)**2))
            b=cluster_bootstrap(g,effect,n_boot,20260610)
            rows.append(dict(zip(['cv_kind','fraction','outcome','exploratory_reconstructed_labels'],group),model=model,baseline=baseline,delta_rmse=float(effect(g)),ci_low=b['ci_low'][0],ci_high=b['ci_high'][0],n_rows=len(g),n_subjects=b['n_units'],comparison_scope='identical held-out rows only',n_boot=n_boot))
    return pd.DataFrame(rows)
