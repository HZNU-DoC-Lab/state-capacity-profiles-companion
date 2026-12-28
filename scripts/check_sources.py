"""Recompute source-level t inference and recover P from recorded tail counts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify import read, adjust, require
from scipy.stats import t
from statistics import mean, stdev
from math import isclose, sqrt

def check():
    rows=read("human/external")
    keys=lambda x:(x["stream"],x["test"],x["measure"])
    tails={keys(x):int(x["tail"]) for x in read("human/tails")}
    groups=[["Brightness"],["Contrast"],["Keys1","Keys2"],["Stroop","Navon"],["Switch1","Switch2"]]
    ps=[]
    for x in rows:
        if x["method"]=="source t":
            values={i["stream"]:float(i["effect"]) for i in rows if i["test"]==x["measure"] and i["effect"]}
            means=[mean(values[k] for k in g) for g in groups]
            m=mean(means)
            se=stdev(means)/sqrt(len(means))
            p=2*t.sf(abs(m/se),len(means)-1)
            half=se*t.ppf(.975,len(means)-1)
            for field,y in zip(["effect","lo","hi"],[m,m-half,m+half]):
                require(isclose(y,float(x[field]),abs_tol=1e-10),field)
            print("Source t",x["measure"],m,m-half,m+half,p)
        elif x["method"]=="reserved":
            require(x["stream"]=="Dots" and not x["p"],"Dots")
            ps.append(1.)
            continue
        else:
            n=int(float(x["draws"]))
            tail=tails.pop(keys(x))
            require(0<=tail<=n,"Tail count")
            p=(tail+1)/(n+1)
        require(isclose(p,float(x["p"]),abs_tol=1e-11),"Raw P")
        ps.append(p)
    require(not tails and len(ps)==44,"Unused tails or slots")
    for row,p in zip(rows,adjust(ps,44)):
        require(isclose(float(row["holm"] or 1),p,abs_tol=1e-11),"Adjusted P")
    print("Holm family checked",len(ps))

if __name__=="__main__":check()
