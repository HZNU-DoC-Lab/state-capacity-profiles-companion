"""Regenerate percentile intervals and exact seed tests from network summaries."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in ("","src")]
from state_profiles.analysis.panel_statistics import stat, finish
from verify import ROOT,read,checked,require
import numpy as np

def check():
    seeds=read("networks/seeds")
    require(len({x["seed"] for x in seeds})==len(seeds)==10,"Seed identity")
    ref=read("networks/contrasts")
    def calc(k,test=True):
        return stat([float(r[k] or "nan") for r in seeds],test)
    results=finish([dict(family=r["family"],contrast=r["contrast"],**calc(r["contrast"])) for r in ref])
    for col in ["n","mean","lo","hi","dz","p","holm"]:
        np.testing.assert_allclose(results[col],[float(r[col] or "nan") for r in ref],rtol=1e-10,atol=1e-12,equal_nan=True)
    for item in checked(ROOT/"paper_figures/SourceData/Fig3h.csv"):
        est=calc({"Matched":"joint_B","Regression":"intercept"}[item["label"]],False)
        for a,b in zip(["value","low","high"],["mean","lo","hi"]):
            np.testing.assert_allclose(float(item[a]),1000*est[b],rtol=1e-10,atol=1e-12)
    print(results.to_string(index=False))
    print("Fixed dose",calc("intercept",False))
if __name__=="__main__":check()
