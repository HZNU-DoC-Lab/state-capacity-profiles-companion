"""Verify the frozen training cell grid before decoding or intervention."""
import json, hashlib, sys, argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))

def grid():
    from state_profiles.protocol import TASKS,MODEL_FAMILIES
    seeds=json.loads((root/"configs/paired-generalization.json").read_text())["seeds"]
    return {f"{stream}:{arch}:{seed}" for arch in MODEL_FAMILIES for seed in seeds for stream in ["mixed",*TASKS]}

def build(data):
    if set(data)!=grid():raise ValueError("Missing or unexpected stream, architecture or seed")
    files=["metrics.csv","features.csv","learning.csv","validation.csv",*[f"paired{i}.pt" for i in (50,200,500,1000)]]
    for k,widths in data.items():
        if set(widths)!=set("8 16 32 64 128 256".split()):raise ValueError(k)
        for width,info in widths.items():
            folder=Path(info["path"]).resolve()
            if folder.is_relative_to(root):raise ValueError(folder)
            info["path"]=str(folder)
            for name in files:
                with (folder/name).open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=info["files"][name]:
                        raise ValueError((k,width,name))
    return data

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("registry",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    verified=build(json.loads(args.registry.read_text()))
    if args.output.resolve().is_relative_to(root):raise ValueError("Use external storage")
    with args.output.open("x") as f:json.dump(verified,f)
