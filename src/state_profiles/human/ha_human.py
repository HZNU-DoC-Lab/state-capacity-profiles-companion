"""Frozen r03 inputs => causal tapes, common endpoints and feedback audit."""
import gzip,json
from pathlib import Path
import pandas as pd
import numpy as np
from . import external
from .replay import records,digest
from .ha_measures import features,summarize

def execute(k,ip,out,ctx):
    if k=='pool':
        for key in ['common','audit']:
            data=pd.concat([pd.read_csv(Path(p)/(key+'.csv')) for p in ip.values()],ignore_index=True)
            data.to_csv(out/(key+'.csv'),index=False)
        return
    if k=='repair':
        # Correct only confirmed incomplete final Error markers in a derived tape.
        src=Path(ip.pop('Contrast'))
        items=json.load(gzip.open(src));n=0
        for row in items:
            if row['text'].rstrip().endswith('"Error'):
                row['text']=row['text'].rstrip()+'"'
                n+=1
        assert n>0
        with gzip.open(out/'Contrast.gz','wt') as f:json.dump(items,f)
        external.analyse('Contrast',{'source':out},out)
        pool=out/'corrected';pool.mkdir(exist_ok=True)
        external.pool({**{k.removeprefix('prev_'):Path(x).parent for k,x in ip.items() if not k.startswith('hash_')},'Contrast':out},pool)
        return
    raw=json.load(gzip.open(ip[k]))
    original={json.loads(line)[1] for line in gzip.open(ip['original'])}
    hist=sum(digest(x['text']) in original for x in raw)
    assert hist==sum(x['is_psych101'] for x in raw)
    med=pd.read_csv(ip['flow_'+k]).medianDesign.iloc[0]
    scores=[];err=invalid=trials=0
    with gzip.open(out/'tape.gz','wt') as f:
        for r in records(k,ip[k],ip.get('study'+k[-1])):
            r['median']=float(med) if np.isfinite(med) else None
            scores.append(features(k,r,median=med))
            for a in r['steps']:
                trials+=1
                invalid+=int(bool(a['options']) and a['observed'] not in a['options'])
                err+=int(a.get('truncated_feedback',False))
            f.write(json.dumps(r,allow_nan=False)+'\n')
    table=pd.DataFrame(scores)
    table.to_csv(out/'features.csv',index=False)
    pd.DataFrame(summarize(k,table)).to_csv(out/'common.csv',index=False)
    pd.DataFrame([dict(stream=k,total=len(raw),retained=len(scores),uniqueSchedules=table.schedule.nunique(),
                       exact101=hist,eligible=int(table.eligible.sum()),events=trials,invalid=invalid,truncated=err)]).to_csv(out/'audit.csv',index=False)
