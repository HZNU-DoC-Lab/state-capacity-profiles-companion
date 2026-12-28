"""Prepare development-only human tapes after the r03 external replay."""
from pathlib import Path
import argparse,json,hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from state_profiles.human.ha_human import execute
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('r03',type=Path)
    p.add_argument('studies',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    spec=json.loads((Path(__file__).parents[1]/'external/sources.json').read_text())
    inp=a.r03;out=a.out
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    meta=pd.DataFrame(json.loads(Path(__file__).with_name('exposure.json').read_text())['experiments'])
    dirs={}
    for k in meta.stream:
        ip={k:inp/'source'/(k+'.gz'),'flow_'+k:inp/k/'flow.csv','original':inp/'original.gz'}
        if k.startswith('Switch'):
            name='study'+k[-1]
            f=a.studies/(name+'.csv')
            assert hashlib.sha256(f.read_bytes()).hexdigest() ==spec['digests'][f.name]
            ip[name]=f
        d=out/k;d.mkdir()
        execute(k,ip,d,None);dirs[k]=d
    execute('pool',dirs,out,None)

    meta.to_csv(out/'overlap.csv',index=False)
if __name__=='__main__':main()
