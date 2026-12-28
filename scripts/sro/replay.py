"""Private replay. Run on the approved station with the source release mounted."""
from pathlib import Path
import argparse, sys, os
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from state_profiles.human import transfer,transfer_check
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('private_destination',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    out=a.private_destination
    out.mkdir(parents=True,exist_ok=False)
    ip={}
    for v,label in enumerate(['Complete','Retest'],1):
        d=a.data/(label+'_02-16-2019')
        for k in transfer.TASKS:ip[str(v)+k]=d/'Individual_Measures'/(k+'.csv.gz')
        table=d/'variables_exhaustive.csv'
        names=pd.read_csv(table,nrows=0).columns
        fields=[names[0],'digit_span.forward_span','digit_span.reverse_span']
        sub=pd.read_csv(table,usecols=fields)[fields]
        sub.columns=['worker_id','forward','reverse']
        ip[str(v)+'span']=out/(label+'.csv')
        sub.to_csv(ip[str(v)+'span'],index=False)
    for name in ['prepare','E1','E2','E3','E4','E5','pool','check']:
        dest=out/name
        dest.mkdir()
        if name=='check':
            files={k:out/n/(k+'.csv') for n,ks in [('prepare','people sequences'),('E1','support'),('E3','effects conditional'),('E4','later transfer'),('pool','primary contrasts')] for k in ks.split()}
            transfer_check.execute(name,dict(files,raw=ip['1recent_probes']),dest)
        else:
            args=ip if name=='prepare' else ({k.name:k for k in out.glob('E?')} if name=='pool' else dict(prepare=out/'prepare'))
            transfer.execute(name,args,dest)
    expected=pd.read_csv(root/'data/figures/human/primary.csv')
    actual=pd.read_csv(out/'pool/primary.csv')
    pd.testing.assert_frame_equal(actual[expected.columns],expected,check_exact=False,rtol=1e-10,atol=1e-12)
if __name__=='__main__':main()
