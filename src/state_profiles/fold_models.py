"""Original GRU loss/budget inside C01 outer folds; prior-session capacity readout."""
from __future__ import annotations
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .io import InputContractError,atomic_json,events,native_module,sha256,identity
from .forecast import CAPACITY,timeline_table

class EventFeatures:
    """Original feature family, with population parameters fitted in training fold."""
    numeric=['trial_norm','time_norm','load_norm','is_tu','is_cog']
    def fit(self,frame):
        self.load_max=max(float(frame.load_level.max()),1.)
        self.categories={c:sorted(frame[c].fillna('missing').astype(str).unique()) for c in ['dataset','task','condition']}
        self.columns=self.numeric+[c+'_'+v for c,values in self.categories.items() for v in values]
        return self
    def transform(self,frame):
        d=frame.copy();keys=['dataset','subject','session_id','task']
        for source,dest in [('trial_index','trial_norm'),('time_on_task','time_norm')]:
            d[dest]=d.groupby(keys,dropna=False)[source].transform(lambda v:(v-v.min())/max(float(v.max()-v.min()),1.))
        d['load_norm']=d.load_level/self.load_max;d['is_tu']=(d.dataset=='tu_berlin_eeg_nirs').astype(float);d['is_cog']=(d.dataset=='cog_bci').astype(float)
        for c,values in self.categories.items():
            for v in values: d[c+'_'+v]=(d[c].fillna('missing').astype(str)==v).astype(float)
        d[self.columns]=d[self.columns].astype(float)
        return d
    def state(self): return dict(load_max=self.load_max,categories=self.categories,columns=self.columns)
    @classmethod
    def from_state(cls,state):
        o=cls()
        for k,v in state.items(): setattr(o,k,v)
        return o

def model_events(frame):
    d=events(frame)
    needed={'condition','load_level','time_on_task','timestamp'}
    if not needed<=set(d): raise InputContractError('Native human model inputs need '+str(sorted(needed-set(d))))
    d['condition']=d.condition.fillna('missing').astype(str)
    for col in ['load_level','time_on_task']: d[col]=pd.to_numeric(d[col],errors='coerce').fillna(0.) # original missing-value rule
    if 'original_trial_index' in d:
        # Native build_sequences sorts timestamp first. Within-block clocks reset.
        # Only the temporary sort key changes; time_norm still uses time_on_task.
        if set(d.dataset)!={'cog_bci'}: raise InputContractError('Unexpected chronology scope')
        d['timestamp']=d.trial_index
    return d

def verified_sequences(t,frame,columns):
    result=t.build_sequences(frame,columns)
    if 'original_trial_index' in frame:
        for _,g in result[3].groupby(['participant_id','session','task']):
            if not np.array_equal(g.trial_index.to_numpy(),np.arange(1,len(g)+1)):
                raise InputContractError('Trial order changed during tensorization')
    return result

def train_fold(frame,fold,hidden,native,out,device='cpu'):
    """Called only by the separately authorized formal model-fit Task."""
    import torch
    from state_profiles.training.recovery import instrument,Recovery
    if hidden not in [1,2,3,4,6,8]: raise InputContractError('Hidden size outside original frozen model grid')
    d=model_events(frame);fit=d[identity(d).isin(fold['train_people'])].copy()
    if set(identity(fit))&set(fold['test_people']): raise InputContractError('Outer-fold contamination')
    if not len(fit): raise InputContractError('No supervised outer-fold training events')
    features=EventFeatures().fit(fit);fit=features.transform(fit)
    t=native_module(native,'scripts/07_train_tinyrnn/train_all.py','train_all');tensors=verified_sequences(t,fit,features.columns)[:3]
    # Original producer is fixed-budget and never selects on this diagnostic.
    out=Path(out);out.mkdir(parents=True,exist_ok=True);os.environ['SCP_TRAINING_STATE_ROOT']=str(out/'training-state');os.environ['SCP_DEVICE']=device
    path=Path(native)/'scripts/07_train_tinyrnn/train_all.py';code,adaptation=instrument(path)
    import types
    module=types.ModuleType('_fold_native_training')
    sys.modules[module.__name__]=module
    namespace=vars(module);namespace.update(__file__=str(path),__scp_Recovery=Recovery);exec(code,namespace)
    model,metrics,_=namespace['train_model']('participant_level',hidden,tensors,tensors,len(features.columns))
    proof=dict(schema='fold-human-model/1',fold=fold['id'],fit_people=sorted(set(identity(fit))),excluded_people=fold['test_people'],feature_state=features.state(),native_source_sha256=sha256(path),hidden_size=hidden,seed=20260529,torch_seed=20260529+hidden,epochs=24,optimizer='AdamW',lr=.003,weight_decay=.0001,sequence_length=64,batch_size=64,gradient_clip=1.,diagnostic_role='training_diagnostic_only; no budget/hyperparameter selection',metrics=metrics,producer_release=os.environ.get('SCP_RELEASE'),producer_attempt=os.environ.get('RESEARCH_ATTEMPT_ID'),device=device)
    from state_profiles.training.recovery import atomic_save
    atomic_save(out/'model.pt',dict(model_state_dict=model.state_dict(),**proof));atomic_json(out/'model.json',proof)
    return proof

def prior_capacity(frame,windows,fold,model_paths,native):
    """Evaluate frozen outer-fold models only on sourced earlier independent sessions."""
    import torch
    d=model_events(frame);t=native_module(native,'scripts/07_train_tinyrnn/train_all.py','train_all');predictions=[];proofs={}
    for hidden,item in sorted((int(k),v) for k,v in model_paths.items()):
        if not isinstance(item,dict) or not item.get('sha256'):raise InputContractError('Checkpoint content identity must come from the completed model Task')
        path=Path(item['path'])
        if sha256(path)!=item['sha256']:raise InputContractError('Fold-model checkpoint content changed')
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if payload.get('schema')!='fold-human-model/1' or payload['fold']!=fold['id'] or set(payload['fit_people'])&set(fold['test_people']): raise InputContractError('Human checkpoint has wrong fold or saw held-out people')
        features=EventFeatures.from_state(payload['feature_state']);model=t.HumanGRU(len(features.columns),hidden);model.load_state_dict(payload['model_state_dict']);model.eval()
        proofs[str(path)]=dict(purpose='earlier_session_capacity',fold=fold['id'],fit_people=payload['fit_people'],checkpoint_sha256=sha256(path))
        for (dataset,subject,session),w in windows.groupby(['dataset','subject','session'],sort=True):
            prior=json.loads(w.prior_sessions.iloc[0])
            if not prior: continue
            p=d[(d.dataset.astype(str)==str(dataset))&(d.subject.astype(str)==str(subject))&d.session_id.isin(prior)].copy()
            if not len(p): continue
            p=features.transform(p);x,y,mask,meta=verified_sequences(t,p,features.columns)
            with torch.no_grad(): prob=torch.sigmoid(model(x)).numpy()
            pred=t.flatten_predictions(meta,prob,hidden,'odd_even_miniblock')
            # Capacity selection uses the original odd validation trials, all in prior sessions.
            pred=pred[pred.trial_index%2==1]
            if not len(pred): continue
            metric=t.subject_metrics(pred);metric['target_session']=str(session);metric['source_sessions']=json.dumps(prior);metric['fit_manifest']=str(path)
            predictions.append(metric)
    if not predictions: return pd.DataFrame(columns=['fold','dataset','subject','session','source_sessions','fit_manifest',*CAPACITY]),proofs
    metrics=pd.concat(predictions,ignore_index=True);out=[]
    for (participant,target_session),g in metrics.groupby(['participant_id','target_session'],sort=True):
        g=g.sort_values(['val_nll','hidden_size'],kind='stable');best=g.iloc[0];selection=best.to_dict();selection.update(selected_hidden_size=int(best.hidden_size),nll_margin_to_next_best=float(g.iloc[1].val_nll-best.val_nll) if len(g)>1 else np.nan)
        prior=json.loads(best.source_sessions);past=d[(d.participant_id==participant)&d.session_id.isin(prior)]
        _,coordinates=t.build_capacity_coordinates(pd.DataFrame([selection]),past,g)
        row=coordinates.iloc[0].to_dict();out.append({k:row[k] for k in ['dataset','subject',*CAPACITY]}|dict(session=str(target_session),fold=fold['id'],source_sessions=best.source_sessions,fit_manifest=best.fit_manifest))
    return pd.DataFrame(out),proofs
