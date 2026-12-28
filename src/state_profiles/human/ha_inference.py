"""Frozen parent/adapted inference. No raw transcript is tokenized."""
import gzip, json, time, hashlib, os
from pathlib import Path
import numpy as np
from .replay import correct,digest

def feedback(a,key):
    kind=a['feedback'];t=a['target']
    if not t:return '.'
    ok=correct(a,key)
    if kind=='answer':return '. The correct answer was pressing '+t+'.'
    if kind=='weather':return '. You are '+('correct' if ok else 'wrong')+', the weather is '+('rainy' if t==a['options'][0] else 'fine')+'.'
    if kind=='category':return '. The correct category is '+t+'.'
    if kind=='points':return f' and get {ok} points.'
    if kind=='error':return '.' if ok else '. You see the word "Error".'
    if kind in ('word','letters','correct'):return '. That was '+('correct' if ok else 'incorrect')+'.'
    return '.'

def sample(p,u):
    return min(len(p)-1,int(np.searchsorted(np.cumsum(p),u,side='right')))

def uniforms(k,r,i):
    return np.random.default_rng(int(digest(f"20261221:{k}:{r['schedule']}:{i}")[:16],16)).random(12)

def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    os.replace(tmp,path)

def load(parent,adapter):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.device_count()==1
    torch.manual_seed(20261221)
    tok=AutoTokenizer.from_pretrained(parent,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(parent,local_files_only=True,device_map={'':0},
            dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
    assert m.is_loaded_in_4bit
    if adapter:
        from peft import PeftModel
        m=PeftModel.from_pretrained(m,adapter,is_trainable=False,local_files_only=True,autocast_adapter_dtype=False)
        assert m.active_adapters
    m.requires_grad_(False);m.eval()
    assert not any(p.requires_grad or p.device.type!='cuda' for p in m.parameters())
    return m,tok

class Batch:
    """One cache per paired A/B record, never mixed across people."""
    def __init__(self,m,tok):
        import torch
        self.t=torch;self.m=m;self.tok=tok
        self.cache=None;self.mask=None;self.width=0;self.tokens=0
    def forward(self,seq,keep=1):
        t=self.t;n=max(map(len,seq))
        ids=t.tensor([[self.tok.eos_token_id]*(n-len(x))+x for x in seq],device='cuda')
        mask=t.tensor([[0]*(n-len(x))+[1]*len(x) for x in seq],device='cuda')
        self.mask=mask if self.mask is None else t.cat([self.mask,mask],1)
        positions=(self.mask.cumsum(1)-1).clamp_min(0)[:,-n:]
        self.width+=n;self.tokens+=sum(map(len,seq))
        assert self.width<=32768
        out=self.m(input_ids=ids,attention_mask=self.mask,position_ids=positions,
                   past_key_values=self.cache,use_cache=True,logits_to_keep=keep)
        self.cache=out.past_key_values
        return out.logits.float()
    def restore(self,w):
        self.cache.crop(w);self.width=w;self.mask=self.mask[:,:w]
    def choices(self,logits,opts):
        t=self.t
        ids=[self.tok.encode(x,add_special_tokens=False) for x in opts]
        prefix=self.tok.encode(' <<',add_special_tokens=False)
        for x,part in zip(opts,ids):
            assert part and self.tok.encode(' <<'+x,add_special_tokens=False)==prefix+part
        if all(len(x)==1 for x in ids):
            scores=logits[:,[x[0] for x in ids]]
        else:
            scores=[];w=self.width
            for part in ids:
                score=logits.log_softmax(-1)[:,part[0]]
                if len(part)>1:
                    rest=self.forward([part[:-1]]*len(logits),len(part)-1)
                    score=score+rest.log_softmax(-1)[:,range(len(part)-1),part[1:]].sum(1)
                    self.restore(w)
                scores.append(score)
            scores=t.stack(scores,1)
        p=scores.double().softmax(-1).cpu().numpy()
        assert np.all(np.isfinite(p)) and np.allclose(p.sum(1),1)
        return p

def replay_chunks(pieces):
    """Keep the original boundaries on supported inputs and both final cues together."""
    width=max(map(len,pieces))
    if not min(map(len,pieces)):
        raise ValueError("Missing response cue")
    if width-min(map(len,pieces))>=1024:
        # Slice a single left-padded batch. Batch.forward supplies the leading
        # masked positions. Prefix-only logits are discarded, including pads.
        for start in range(0,width,1024):
            stop=min(width,start+1024)
            yield [x[max(0,start+len(x)-width):max(0,stop+len(x)-width)] for x in pieces]
        return
    while width>1024:
        n=min(1024,min(map(len,pieces))-1)
        yield [x[:n] for x in pieces]
        pieces=[x[n:] for x in pieces]
        width-=n
    yield pieces

def run_record(model,tok,k,r,pilot=False):
    import torch
    b=Batch(model,tok)
    def encode(s):return tok.encode(s,add_special_tokens=False)
    head=tok.encode(r['head']+'\n',add_special_tokens=True)
    planned=len(head);history=[];pending=[head,head];events=[];resets=[];max_width=0
    for i,a in enumerate(r['steps']):
        cue=encode('\n'+a['prompt']+' <<')
        if planned+len(cue)+48>32768:
            b.restore(0)
            size=0;tail=[]
            for h in reversed(history):
                size+=h[2]
                if size+len(head)>24576:break
                tail.append(h)
            planned=len(head)+sum(x[2] for x in tail)
            pending=[head+sum((x[j] for x in reversed(tail)),[]) for j in range(2)]
            resets.append([i,len(tail)])
        pieces=[x+cue for x in pending]
        # Chunk long prefix replays without crossing the response boundary.
        for chunk in replay_chunks(pieces):
            logits=b.forward(chunk)[:,-1,:]
        opts=a['options'];u=uniforms(k,r,i)
        if opts:
            p=b.choices(logits,opts)
            if pilot:assert np.allclose(p,b.choices(logits,opts[::-1])[:,::-1])
            key=opts[sample(p[0],u[0])]
            event=dict(action=key,A=p[0].tolist(),B=p[1].tolist())
        else:
            initial=logits;w=b.width;gen=[];key='';ended=False
            for j,v in enumerate(u):
                assert torch.isfinite(logits[0]).all()
                probs=logits[0].double().softmax(-1)
                ident=int(torch.searchsorted(probs.cumsum(0),v).clamp_max(len(probs)-1))
                if ident==tok.eos_token_id:ended=True;break
                gen.append(ident);key=tok.decode(gen)
                if '>>' in key or '\n' in key:
                    ended=True;key=key.split('>>')[0].split('\n')[0];break
                logits=b.forward([[ident],[tok.eos_token_id]])[:,-1,:]
            b.restore(w)
            key=key.strip()
            if not ended:key=''
            # B: joint likelihood of the observed, non-enumerated free response.
            obs=encode(a['observed'])
            if obs and len(obs)<=12:
                # The current-response distribution precedes every observed token.
                score=initial.log_softmax(-1)[1,obs[0]]
                if len(obs)>1:
                    rest=b.forward([obs[:-1],obs[:-1]],len(obs)-1)
                    score+=rest.log_softmax(-1)[1,range(len(obs)-1),obs[1:]].sum()
                    b.restore(w)
                loss=-float(score)
            else:loss=None
            event=dict(action=key,invalid=not key,open_nll=loss)
        events.append(event)
        pending=[encode(x+'>>'+feedback(a,x)) for x in (key,a['observed'])]
        assert max(map(len,pending))<=32
        planned+=len(cue)+32
        history.append([cue+x for x in pending]+[len(cue)+32]);max_width=max(max_width,b.width)
    return dict(index=r['index'],schedule=r['schedule'],events=events,resets=resets,
                tokens=b.tokens,max_width=max_width)

def run(k,path,out,parent,adapter,pilot=False,progress=None):
    import torch
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    with torch.inference_mode():
        model,tok=load(parent,adapter)
        with gzip.open(path) as f:items=[json.loads(line) for line in f]
        if pilot:items=items[:1]
        begin=time.monotonic()
        for n,r in enumerate(items):
            file=out/(str(r['index'])+'.json')
            if not file.exists():
                result=run_record(model,tok,k,r,pilot)
                save(file,result)
            receipt=json.loads(file.read_text())
            assert receipt['schedule']==r['schedule'] and len(receipt['events'])==len(r['steps'])
            if pilot:
                repeat=run_record(model,tok,k,r,True)
                assert [x['action'] for x in repeat['events']]==[x['action'] for x in receipt['events']]
                for a,b in zip(repeat['events'],receipt['events']):
                    for mode in ['A','B']:assert np.allclose(a[mode],b[mode])
            if progress:progress(dict(stream=k,records=n+1,total=len(items)))
        seconds=time.monotonic()-begin
        save(out/'receipt.json',dict(records=len(items),events=sum(len(x['steps']) for x in items),
            inference_seconds=seconds,load_seconds=begin-t,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),pilot=pilot,device=torch.cuda.get_device_name()))
