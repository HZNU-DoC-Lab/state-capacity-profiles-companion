"""C01 paired participant-held-out predictions and acquisition-order audit."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from state_profiles.io import table,write_table,atomic_json
from state_profiles.forecast import fit_fold,make_windows,CAPACITY

R='recent_behavior_only'
S='state_plus_recent_behavior'
C='capacity_plus_recent_behavior'
J='state_capacity_plus_recent_behavior'

def losses(pred):
    if pred.duplicated(['row_id','model']).any():raise ValueError('Repeated held-out row')
    return pred.assign(err=(pred.observed-pred.prediction)**2).pivot(index=['subject','task','session','row_id'],columns='model',values='err').reset_index()

def estimates(e,comparisons):
    # Sufficient statistics yield the same draws as 2,000 whole-person resamples.
    for scope in ['all',*sorted(e.task.unique())]:
        v=e if scope=='all' else e[e.task==scope]
        for model,base in comparisons:
            if not {model,base}<=set(v.columns):continue
            g=v.dropna(subset=[model,base])
            if g.empty:continue
            a=g.groupby('subject',sort=True).agg(n=('row_id','size'),a=(model,'sum'),b=(base,'sum')).to_numpy()
            def metric(sums):
                n,x,y=sums.T
                return np.sqrt(x/n),np.sqrt(y/n)
            x,y=metric(a.sum(0))
            draws=np.random.default_rng(20260610).integers(len(a),size=(2000,len(a)))
            dx,dy=metric(a[draws].sum(1))
            lo,hi=np.quantile(dy-dx,[.025,.975]) if len(a)>1 else (np.nan,np.nan)
            yield dict(scope=scope,model=model,base=base,n=len(g),people=len(a),rmse=x,baseline_rmse=y,gain=y-x,low=lo,high=hi,improved_people=int((a[:,1]<a[:,2]).sum()))

def execute(k,ip,out,context):
    root=Path(ip['c01_windows'])
    plan=json.loads((root/'splits.json').read_text())
    w=table(root/'windows.parquet')
    assert len(plan['folds'])==5 and plan['n_people']==29
    if k=='order':
        assert plan==json.loads(Path(ip['fold_plan']).read_text())
        raw=table(ip['events'])
        raw['trial_index']=raw.original_trial_index
        wrong=make_windows(raw,table(ip['timeline']))
        history=table(ip['historical'])
        h=history[(history.dataset=='cog_bci')&(history.cv_kind=='participant')&history.primary&history.model.isin([S,R])]
        assert set(h.task)=={'flanker','pvt'} and len(h)==348
        runs=[]
        for tag,frame in [('legacy_eligible',w[w.task!='nback']),('alphabetical',wrong),('corrected',w)]:
            for fold in plan['folds']:
                pred,_=fit_fold(frame[frame.primary],fold,models=[R,S])
                runs.append(pred[pred.primary].assign(version=tag))
        z=pd.concat(runs,ignore_index=True)
        check=z[z.version=='legacy_eligible'].merge(h,on=['row_id','fold','model'],validate='one_to_one')
        assert len(check)==348 and np.array_equal(check.observed_x,check.observed_y)
        atomic_json(out/'old-check.json',dict(rows=len(check),max_prediction_delta=float(abs(check.prediction_x-check.prediction_y).max())))
        write_table(z,out/'order_predictions.parquet')
        z['model']=z.version+'_'+z.model
        contrasts=[(t+'_'+S,t+'_'+R) for t in ['legacy_eligible','alphabetical','corrected']]
        contrasts.extend([('corrected_'+m,'alphabetical_'+m) for m in [R,S]])
        write_table(pd.DataFrame(estimates(losses(z),contrasts)),out/'order.csv')
        return
    j=Path(ip['c01_joint_predict'])
    w=w[w.prior_sessions!='[]']
    assert len(w)==522
    res=[]
    for fold in plan['folds']:
        tag=fold['id']
        caps=table(j/('capacity-'+tag+'.parquet'))
        proof=json.loads((j/('capacity-'+tag+'-provenance.json')).read_text())
        assert len(proof)==6 and len(caps)==58 and all(set(i['fit_people'])==set(fold['train_people']) for i in proof.values())
        assert all(json.loads(x.source_sessions)==(['ses-S1'] if x.session=='ses-S2' else ['ses-S1','ses-S2']) for x in caps.itertuples())
        pred,record=fit_fold(w,fold,caps,proof,models=[R,S,C,J])
        atomic_json(out/(tag+'.json'),record)
        res.append(pred)
    z=pd.concat(res,ignore_index=True)
    write_table(z,out/'matched.parquet')
    rows=[]
    for (frac,outcome),g in z.groupby(['fraction','outcome']):
        e=losses(g)
        for r in estimates(e,[(S,R),(J,S),(J,C),(C,R),(J,R)]):
            rows.append(dict(fraction=frac,outcome=outcome,**r))
    t=pd.DataFrame(rows)
    write_table(t,out/'estimates.csv')
    main=t[(t.fraction==.5)&(t.outcome=='accuracy')&(t.scope=='all')]
    assert len(main)==5 and (main.n==174).all() and (main.people==29).all()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.8,3.6),layout='constrained')
    ax.axvline(0,c='0.5',ls='--',lw=1)
    labels=['State | recent','Capacity | recent + State','State | recent + Capacity','Capacity | recent','Joint | recent']
    for i,r in enumerate(main.itertuples()):
        ax.plot([100*r.low,100*r.high],[i,i],c='#305c84',lw=2)
        ax.scatter(100*r.gain,i,c='#932e21',zorder=3)
    ax.set_yticks(range(5),labels);ax.invert_yaxis()
    ax.set_xlabel('Reduction in held-out RMSE (percentage points)')
    ax.set_title('COG-BCI   /   29 participants, visits 2 and 3',loc='left')
    ax.spines[['top','right']].set_visible(False)
    for ext in ['svg','pdf','png']:fig.savefig(out/('effects.'+ext),dpi=190)
