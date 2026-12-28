"""Native tables, source identity, atomic artifacts and explicit input semantics."""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys, uuid
from pathlib import Path
import numpy as np
import pandas as pd

class InputContractError(ValueError):
    pass

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(x) for x in value]
    if isinstance(value,np.ndarray): return clean(value.tolist())
    if isinstance(value,np.generic): return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,Path): return str(value)
    return value

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        with tmp.open('w',encoding='utf-8') as f:
            json.dump(clean(value),f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()

def write_table(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+'.'+uuid.uuid4().hex+path.suffix)
    try:
        if path.suffix=='.parquet': frame.to_parquet(tmp,index=False)
        elif path.suffix in ('.csv','.tsv'): frame.to_csv(tmp,index=False,sep='\t' if path.suffix=='.tsv' else ',')
        else: raise InputContractError('Output format must be CSV/TSV/Parquet: '+str(path))
        with tmp.open('rb') as f: os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()

def table(path,required=()):
    path=Path(path)
    if path.suffix=='.parquet': d=pd.read_parquet(path)
    elif path.suffix in ('.csv','.tsv'): d=pd.read_csv(path,sep='\t' if path.suffix=='.tsv' else ',',dtype={c:'string' for c in ['subject','subject_id','participant_id','session','session_id','dataset']})
    elif path.suffix=='.json': d=pd.DataFrame(json.loads(path.read_text()))
    else: raise InputContractError('No implicit native format conversion: '+str(path))
    missing=set(required)-set(d.columns)
    if missing: raise InputContractError('Missing columns '+str(sorted(missing))+' in '+str(path))
    return d

def identity(d):
    if 'dataset' not in d: raise InputContractError('dataset/source identity is required')
    p='subject' if 'subject' in d else 'participant_id' if 'participant_id' in d else None
    if p is None: raise InputContractError('subject or participant_id is required')
    if d[['dataset',p]].isna().any().any(): raise InputContractError('Missing independent-unit identity')
    return d['dataset'].astype(str)+'::'+d[p].astype(str)

def native_module(native,relative,name=None):
    path=Path(native)/relative
    sys.path[:0]=[str(Path(native)/'src'),str(Path(native)/'scripts'),str(Path(native)/'scripts/07_train_tinyrnn'),str(Path(native)/'scripts/nhb_revision')]
    name=name or '_scp_'+hashlib.sha256(str(path).encode()).hexdigest()[:14]
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def events(d):
    """Adapt the deposited unified schema; never infer absent correctness/time units."""
    d=d.copy()
    for a,b in [('session','session_id'),('block','block_id')]:
        if b not in d and a in d: d[b]=d[a]
    needed={'dataset','subject','session_id','task','trial_index','correct','rt'}
    if not needed<=set(d): raise InputContractError('Unified event schema missing '+str(sorted(needed-set(d))))
    if 'event_included' in d:
        if not d.event_included.dropna().isin([True,False,0,1]).all(): raise InputContractError('event_included must be boolean, not string truthiness')
        d=d[d.event_included.fillna(False).astype(bool)].copy()
    # Correctness may be a nullable native boolean or numeric 0/1 only.
    c=pd.to_numeric(d.correct,errors='coerce')
    if not c.dropna().isin([0,1]).all(): raise InputContractError('Correctness is not binary in source dictionary')
    d['correct_numeric']=c;d=d[c.notna()].copy();d['participant_id']=identity(d)
    d['session_id']=d.session_id.fillna('no_session').astype(str);d['block_id']=d.get('block_id',pd.Series('no_block',index=d.index)).fillna('no_block').astype(str)
    d['trial_index']=pd.to_numeric(d.trial_index,errors='raise');d['rt']=pd.to_numeric(d.rt,errors='coerce')
    d['task']=d.task.astype(str)
    return d.sort_values(['dataset','subject','session_id','task','trial_index'],kind='stable').reset_index(drop=True)

def input_manifest(path,verify=True):
    manifest=json.loads(Path(path).read_text())
    for name,item in manifest['inputs'].items():
        if item.get('role') in ('protected','test','sealed'): raise PermissionError('Protected input remains sealed: '+name)
        if item.get('role') not in ('public_original','development','engineering_fixture','approved_derivative','private_manuscript'): raise InputContractError('Explicit source role required: '+name)
        p=Path(item['path'])
        if not p.is_file(): raise FileNotFoundError(str(p))
        if verify and sha256(p)!=item['sha256']: raise InputContractError('Input identity differs: '+name)
    return manifest

def bound_json(path,path_map):
    """Resolve named physical references without rewriting source manifests."""
    def bind(value,key=None):
        if isinstance(value,list):return [bind(x) for x in value]
        if isinstance(value,dict):return {k:bind(v,k) for k,v in value.items()}
        if isinstance(value,str) and key in {'path','root','target','checkpoint_path'}:
            p=Path(value)
            if not p.exists():
                for old,new in path_map.items():
                    if p.is_relative_to(Path(old)):return str(Path(new)/p.relative_to(Path(old)))
        return value
    return bind(json.loads(Path(path).read_text()))
