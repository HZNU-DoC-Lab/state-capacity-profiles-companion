from pathlib import Path
import hashlib,os,json,tempfile
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def file_digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def _replace(path,write):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.partial-',delete=False) as f:
        try:
            write(f);f.flush();os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True);raise
    os.replace(f.name,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def atomic(path,value):
    _replace(path,lambda f:f.write(json.dumps(value,indent=2,ensure_ascii=False).encode()))
def atomic_save(path,value):
    import torch
    _replace(path,lambda f:torch.save(value,f))
