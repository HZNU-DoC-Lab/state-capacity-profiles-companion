"""Offline replay with locally authorized training inputs only."""
import argparse
from pathlib import Path
import gzip, json, hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from state_profiles.human import external
from state_profiles.human.external import digest,execute
def main():
    parser=argparse.ArgumentParser()
    for name in ['train','original','studies','output']:parser.add_argument(name,type=Path)
    a=parser.parse_args()
    spec=json.loads(Path(__file__).with_name('sources.json').read_text())
    for path in [a.original,*[a.train/f for f in spec['train']],*[a.studies/f for f in spec['studies']]]:
        with path.open('rb') as g:
            h=hashlib.file_digest(g,'sha256').hexdigest()
        if h!=spec['digests'][path.name]:raise ValueError(path.name)
    out=a.output
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with a.original.open(encoding='utf8') as f,gzip.open(out/'original.gz','wt') as g:
        for row in f:
            x=json.loads(row)
            print(json.dumps([x['experiment'],digest(x['text'])]),file=g)
    paths={f'train{i}':a.train/s for i,s in enumerate(spec['train'])}
    with gzip.open(out/'archive.gz','wt') as g:
        print(json.dumps({'catalog':[]}),file=g)
    source=out/'source';source.mkdir()
    execute('source',dict(paths,archive=out/'archive.gz',original=out/'original.gz'),source)
    streams=json.loads((source/'coverage.json').read_text())
    assert not streams['unmatched101']
    # Restore the three truncated final feedback markers before estimating contrasts.
    contrast=source/'Contrast.gz'
    data=json.load(gzip.open(contrast))
    changes=0
    for record in data:
        if record['text'].rstrip().endswith('"Error'):
            record['text']=record['text'].rstrip()+'"'
            changes+=1
    if changes!=3 or len(data)!=42:raise ValueError('Unexpected Contrast snapshot')
    repaired=out/'corrected'
    repaired.mkdir()
    with gzip.open(repaired/'Contrast.gz','wt') as out_file:json.dump(data,out_file)
    paths={}
    for k in sorted(streams['counts']):
        paths[k]=out/k;paths[k].mkdir()
        execute(k,dict(source=repaired if k=='Contrast' else source,**{Path(s).stem:a.studies/s for s in spec['studies']}),paths[k])
    final=out/'pool';final.mkdir()
    execute('pool',paths,final)
    import numpy as np
    import pandas as pd
    # The precision extension affects only primary, estimable bootstrap tests.
    pooled=pd.read_csv(final/'effects.csv',float_precision='round_trip')
    primary=pooled[pooled.primary].copy()
    external.B=100000
    for i,row in primary.dropna(subset=['draws']).iterrows():
        df,seq,_=external.features(row.stream,dict(source=repaired if row.stream=='Contrast' else source,**{Path(s).stem:a.studies/s for s in spec['studies']}),paths[row.stream])
        q=df.dropna(subset=['high'])
        if row.test=='V1':
            res=external.slope(q[q.duplicated(['hits','n'],keep=False)],'high',['speed','mix'],True)
        elif row.test=='V2':
            res=external.slope(df.dropna(subset=['gap']),'gap',['speed','mix','early','square','n'])
        elif row.test=='V3':
            x=seq[row.measure].dropna().to_numpy()
            res=external.inference(x.mean(),external.weights(len(x))[1:]@x/len(x),len(x))
        elif row.test=='V5':
            res=external.forecast(q)[0]
        else:raise ValueError(row.test)
        np.testing.assert_allclose(res['effect'],row.effect,atol=1e-9,rtol=1e-8)
        for field in ['draws','se','p','lo','hi']:primary.loc[i,field]=res[field]
    idx=primary.p.fillna(1).sort_values().index
    if len(idx)!=44:raise ValueError('Family size')
    primary.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(primary.loc[idx,'p'].fillna(1).to_numpy()*np.arange(44,0,-1)))
    primary.loc[primary.p.isna(),'holm']=np.nan
    primary=primary.drop(columns=['Q','I2','heterogeneity'],errors='ignore')
    primary.to_csv(out/'precision.csv',index=False)
    ref=pd.read_csv(Path(__file__).resolve().parents[2]/'data/figures/human/external.csv')
    keys=['stream','test','measure']
    fields=['effect','n','p','lo','hi','draws','holm']
    np.testing.assert_allclose(primary.set_index(keys).sort_index()[fields],ref.set_index(keys).sort_index()[fields],atol=1e-9,rtol=1e-8,equal_nan=True)
    print((final/'audit.json').read_text())
if __name__=='__main__':main()
