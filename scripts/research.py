"""Single-stage offline adapters. Inputs and outputs must remain in private storage."""
import sys, argparse, json, hashlib
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))

def run(name,x,out):
    if name=='cog-fit':
        from state_profiles.fold_models import train_fold
        from state_profiles.io import table
        fold=json.loads(Path(x['folds']).read_text())['folds'][int(x['fold'])]
        return train_fold(table(x['ordered']),fold,x['width'],root/'native',out)
    if name=='cog-controls':
        from state_profiles.analysis.temporal_controls import execute
        return execute(str(x['fold']),x['inputs'],out,None)
    if name=='cog-visit':
        from state_profiles.analysis.visit_prediction import execute
        return execute(x['mode'],x['inputs'],out,None)
    if name=='physiology':
        from state_profiles.human.physiology import run
        return run(Path(x['source']),out)
    if name.startswith('ha-'):
        import pandas as pd
        from state_profiles.human import ha_comparison as hc, ha_human, ha_inference, ha_joint, ha_precision as hp
        if name=='ha-human':return ha_human.execute(x['stream'],x['inputs'],out,None)
        if name=='ha-inference':
            models=json.loads((root/'configs/models.json').read_text())
            ids={'8':('u8','min'),'70':('u70','cen')}[str(x['size'])]
            for role,ident in zip(('parent','adapter'),ids):
                if role=='adapter' and not x.get(role):continue
                for file,digest in models[ident]['weights'].items():
                    with (Path(x[role])/file).open('rb') as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError(file)
            return ha_inference.run(x['stream'],Path(x['tape']),out,Path(x['parent']),Path(x['adapter']) if x.get('adapter') else None)
        if name=='ha-pair':return hc.pair(x['stream'],Path(x['tape']),Path(x['features']),x['dirs'],out)
        meta=pd.read_csv(x['overlap'])
        if name=='ha-pool':return hc.pool(x['dirs'],meta,out)
        tables=ha_joint.correct_joint(x['dirs'],meta)
        old={hp.key(k,r):r for k in ['effects','gains'] for _,r in tables[k].iterrows()}
        results=[]
        for job in x['jobs']:
            jobs=hp.prepare(job['stream'],str(job['size']),Path(job['tape']),Path(job['features']),job['dirs'])
            for n,items in jobs.items():results.extend(hp.calculate(n,items,old))
        for label,d in hp.update(tables,results).items():d.to_csv(out/(label+'.csv'),index=False)
        return
    from state_profiles.analysis import injury, panel_readout, panel_statistics
    from state_profiles.training import paired, scale_panel, width, duration
    entry={'baseline':width,'extend':duration,'paired':paired,'width':scale_panel,'withdraw':injury,'statistics':panel_statistics,'readout':panel_readout}[name]
    inputs=x.get('inputs',{}).copy()
    if name=='statistics' and 'pilot' not in inputs:
        raise ValueError('Include the verified pilot cell plus the other 119 cells')
    if name in ('paired','width'):inputs['design']=root/'configs/paired-generalization.json'
    task=SimpleNamespace(root=out,id=x['task'],attempt=x['attempt'],heartbeat=lambda d:print(d,flush=True))
    entry.execute(x['cell'],inputs,out,task)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices='cog-visit cog-fit cog-controls physiology baseline extend paired width withdraw statistics readout ha-human ha-inference ha-pair ha-pool ha-precision'.split())
    parser.add_argument('config',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    if not __debug__ or a.output.resolve().is_relative_to(root):raise ValueError('Use normal Python and external output')
    x=json.loads(a.config.read_text(encoding='utf8'))
    for path,digest in x['sha256'].items():
        with open(path,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(path)
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    run(a.stage,x,a.output)
