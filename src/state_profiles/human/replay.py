"""Development only. Keep observations separate from the causal prompt tape."""
import re, json, gzip, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from .external import trials, stem, CLOCK, digest

MEM={'List','Visual','Semantic'}
def parse(k,x,raw):
    t=x['text']
    q,_=trials(k,x,raw)
    z=[]
    def put(prompt,options,actual,target,fb='',score=True,stim='',change=None):
        assert '<<' not in prompt and '>>' not in prompt
        assert not options or target in options or not target
        z.append(dict(prompt=prompt.strip(),options=list(options),observed=actual,target=target,
                      feedback=fb,score=score,stim=stim,change=change))
    if k in MEM:
        head=t.split('Block 1:')[0].split('You see the word pair')[0]
        for i,part in enumerate(re.split(r'Block \d+:\n',t)[1:]):
            learn,test=part.split('you have to remeber')
            pairs=set(re.findall(r'You see the word pair (\S+) - ([^.\s]+)',learn))
            lookup={u:v for p in pairs for u,v in (p,p[::-1])}
            start=0
            for m in re.finditer(r'<<(.*?)>>\.\nThat was (?:incorrect|correct)\.',learn):
                pre=learn[start:m.start()].strip()
                letters=re.findall(r'You see the letter (\w)',pre)
                if letters:target=''.join(letters)
                else:
                    w=re.findall(r'You see the word ([^.\s]+)',pre)[-1]
                    pair=re.findall(r'You see the word pair (\S+) - ([^.\s]+)',pre)
                    target=next(v for p in reversed(pair) for u,v in (p,p[::-1]) if u==w) if pair else lookup[w]
                put((f'Block {i+1}:\n' if not start else '')+pre,[],m[1],target,'letters' if letters else 'word',False)
                start=m.end()
            start=0
            for m in re.finditer(r'You see the word ([^\s.]+)(?: on top of the image of (.*?))?\.\nYou respond with <<(.*?)>>',test):
                w=m[1]
                put(('Recall the pairs from this block. ' if not start else '')+test[start:test.index('<<',m.start())].strip('.\n '),[],m[3],lookup[w],'',sum(w in p for p in pairs)==1,w)
                start=m.end()
    elif k.startswith('Switch'):
        head=t[:t.index('This is a ')] if 'This is a ' in t else t[:t.index("The alien's body")]
        w=raw[int(x['participant'])].sort_values('trial_num')
        lines=[l for l in t.splitlines() if ' to make' in l and 'You press' in l]
        assert len(lines)==len(w)
        for l,(_,a) in zip(lines,w.iterrows()):
            cue=a.trial_type
            c=a.alien_body_color;pat=a.alien_stomach_pattern
            assert c in l and pat in l and cue in l
            key='F' if (c=='blue' if cue=='color' else pat=='striped') else 'J'
            act=str(a['keyTrial.keys']).upper()
            put(l.split('You press')[0]+'You press','FJ',act,key,'',True,c+pat,int(a.do_switch))
    elif k in ('Stroop','Navon'):
        head=t.split('The stimulus on the next trial')[0] if k=='Stroop' else t.split('After an inter-stimulus')[0]
        for a in q.itertuples():
            if k=='Stroop':
                cue=f'The stimulus on the next trial is the word {a.foil}, the letters of the word are colored in {a.target}. You press'
                put(cue,['left','down','right'],a.key,dict(red='left',green='down',blue='right')[a.target.lower()],'answer',True,a.foil+a.target)
            else:
                put(f'You see a large letter {a.foil} that is comprised of small letters {a.target}. You press','SH',a.key,a.target.upper(),'answer',True,a.foil+a.target)
    elif k.startswith('Keys'):
        head=t.split('The instruction is')[0]
        for s,key in re.findall(r'instruction is to press (\w+), you press <<(\w+)>> in [\d.]+ ms',t):
            put(f'The instruction is to press {s}, you press','DFJK',key,s,'correct',bool(z),s)
    elif k=='Brightness':
        head='Choose the brightest option. Press the indicated key.'
        for l in t.splitlines():
            rank=sorted((float(v),s) for v,s in re.findall(r'value of ([\d.]+) is the brightest press (\w)',l))
            if len(rank)==3 and 'You press <<' in l:
                put(l.split('<<')[0],re.findall(r'is the brightest press (\w)',l),re.search(r'<<(.)>>',l)[1],rank[-1][1] if rank[-1][0]!=rank[-2][0] else '')
    elif k=='Contrast':
        head=t.split('After your response')[0]
        for l in t.splitlines():
            if 'Left disc' not in l:continue
            a,b,key=re.search(r'brightness ([\d.]+), right disc has brightness ([\d.]+)\. You press <<(.*?)>>',l).groups()
            put(l.split('<<')[0],['left','right'],key,'' if float(a)==float(b) else ('left' if float(a)>float(b) else 'right'),'error')
    elif k=='Dots':
        head='Choose the array with more dots by pressing the indicated key.'
        for u,l,v,h,key,ans in re.findall(r'Press (\w) for (\d+) dots and (\w) for (\d+) dots. You press <<(.)>>[,\.] [tT]he correct response was (\w)',t):
            put(f'Press {u} for {l} dots and {v} for {h} dots. You press',[u,v],key,ans if l!=h else '','answer')
    elif k=='Rules':
        head=t.split('You encounter a new problem')[0]
        for pre,key,ans in re.findall(r'((?:You encounter a new problem[^:]*:\s*)?You see a [^<]+?)<<(.?)>>. The correct category is (.)',t):
            put(pre,re.search(r'belongs to the (\w) or (\w) category',head).groups(),key,ans,'category')
    elif k.startswith('Category'):
        head=t.split('You see the image')[0]
        opts=re.search(r'two categories, (\w) or (\w)',head).groups()
        for pre,key,y in re.findall(r'(You see the image \d+, press) <<(.)>> and get ([01]) points',t):
            put(pre,opts,key,key if y=='1' else next(v for v in opts if v!=key),'points')
    elif k=='Weather':
        head=t.split('You are seeing')[0]
        rain,fine=re.findall(r'by pressing (\w)',head)[:2]
        for pre,key,ans in re.findall(r'(You are seeing [^<]+?)<<(.)>>. You are (?:wrong|correct), the weather is (?:indeed )?(\w+)',t):
            put(pre,[rain,fine],key,rain if ans=='rainy' else fine,'weather')
    else:raise ValueError(k)
    assert '<<' not in head and '>>' not in head
    scored=[a for a in z if a['score']]
    assert len(scored)==len(q)>0,(len(scored),len(q))
    for j,(a,b) in enumerate(zip(scored,q.itertuples())):
        valid=np.isfinite(b.y)
        a.update(valid=bool(valid),d=float(b.d) if np.isfinite(b.d) else None,
                 early=bool(b.target==0 if k in MEM else j<CLOCK[stem(k)]))
        if valid:
            if correct(a,a['observed'])!=b.y:
                assert k=='Contrast' and j==len(q)-1 and t.rstrip().endswith('"Error'),(j,'scoring discrepancy')
                a['truncated_feedback']=True
    h=digest(json.dumps([head,[{key:value for key,value in a.items() if key!='observed'} for a in z]],sort_keys=True))
    return dict(head=head.strip(),steps=z,schedule=h)

def correct(a,key):
    if a['options']:return int(key==a['target'])
    n=None if a['feedback']=='letters' else 3
    return int(key.strip().lower()[:n]==a['target'].lower()[:n])

def records(k,path,study=None):
    raw=dict(list(pd.read_csv(study).groupby('participant'))) if study else {}
    rows=json.load(gzip.open(path))
    ids=Counter(str(x['participant']) for x in rows);texts=Counter(digest(x['text']) for x in rows)
    for i,x in enumerate(rows):
        assert x['in_eval']==False and x['is_psych101_test']==False
        if ids[str(x['participant'])]>1 or texts[digest(x['text'])]>1:continue
        try:yield dict(parse(k,x,raw),index=i)
        except Exception as e:raise RuntimeError((k,i,type(e).__name__,str(e)[:55])) from e
