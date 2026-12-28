"""HA-01 joint multiplicity correction and bilingual aggregate evidence ledger."""
from pathlib import Path
import numpy as np
import pandas as pd
from .ha_comparison import holm

def correct_joint(dirs,meta):
    def stack(name):
        return pd.concat([pd.read_csv(Path(path)/(name+'.csv')).assign(size=str(size)) for size,path in dirs.items()],ignore_index=True)
    effects=stack('effects')
    assert set(effects.stream)==set(meta.stream)
    human=effects[effects.role=='human'].copy()
    keys=['stream','metric']
    for _,q in human.groupby(keys):
        if len(q)!=len(dirs) or not np.allclose(q.effect,q.effect.iloc[0],equal_nan=True):
            raise ValueError('Human estimand differs between pairs')
    human=human.drop_duplicates(keys).assign(size='human')
    e=pd.concat([human,effects[effects.role!='human']],ignore_index=True)
    assert not e.duplicated(['stream','metric','role','size']).any()
    e['holm']=np.nan
    seq=meta.stream.str.match('^(Stroop|Navon|Switch[12])$').sum()
    for fam,slots in [('HA1',len(meta)*5),('HA2',len(meta)*10),('HA3',seq*4*5)]:
        ix=e.family==fam
        if ix.any():e.loc[ix,'holm']=holm(e[ix],slots).holm
    t=stack('transport');t['holm']=np.nan
    ix=(t.metric=='gap')&(t.stratum=='C')
    if ix.any() and 'p' in t:t.loc[ix,'holm']=holm(t[ix],2).holm
    g=stack('gains')
    if g.duplicated(['stream','size','endpoint','pair']).any():raise ValueError('Duplicate contrast')
    g=holm(g,len(meta)*8)
    return dict(effects=e,transport=t,gains=g,**{k:stack(k) for k in ['costs','predictions','leave_out','decoding']})

def fmt(v):
    return f'{v:.4g}' if pd.notna(v) else '—'

def ledger(tables,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    for name,table in tables.items():table.to_csv(out/(name+'.csv'),index=False)
    for zh in (False,True):
        def tr(en,cn):return cn if zh else en
        lines=[tr('# Human and model trajectories','# 人类与模型的行为轨迹'),'',
        tr('Inference is conditional on the tested schedules and the two frozen weight families. A schedule can recur across participants. The matched slopes exclude repeated schedules. Values in percentage points refer to accuracy. Prediction gain is the reduction in error. Dashes indicate unavailable estimates.',
           '推断限于实际测试的刺激序列及两组冻结权重。同一序列可能分配给多人，同分斜率排除重复序列。正确率差以百分点计，预测增益为误差降低量。破折号代表不可估。'),'']
        for key,subset,cols,title in [
          ('effects',lambda x:x.family.notna(),['family','stream','size','role','metric'],'HA1–HA3'),
          ('transport',lambda x:x.metric.eq('gap')&x.stratum.eq('C'),['size','metric','stratum','experiments'],'HA4'),
          ('gains',lambda x:x.endpoint.notna(),['size','stream','endpoint','pair'],'HA5')]:
            z=tables[key];z=z[subset(z)]
            lines.extend(['## '+title,'',tr('Unit counts use independent schedules for HA1–HA3 and HA5, and source series for HA4. Intervals are percentile bootstrap estimates. Multiplicity control includes unavailable slots.',
            'HA1–HA3 和 HA5 按独立序列计数，HA4 按研究来源计数。区间为百分位自助法估计。多重校正保留不可估位置。'),''])
            stats=['n','effect','lo','hi','p','holm']
            lines.extend(['| '+' | '.join(cols+stats)+' |','|'+'---|'*(len(cols)+len(stats))])
            for _,r in z.iterrows():
                lines.append('| '+' | '.join([str(r[c]) for c in cols]+[fmt(r.get(c)) for c in stats])+' |')
            lines.append('')
        lines.append(tr('A positive association alone cannot establish predictive utility or a common internal mechanism. The exposure codes refer only to cognitive adaptation. See the provenance ledger for pretraining uncertainty.',
            '正关联本身不足以证明预测获益或相同的内部机制。暴露编码只针对认知适配，通用预训练的不确定性见来源表。'))
        (out/('ledger.zh-CN.md' if zh else 'ledger.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
def execute(name,ip,out,ctx):
    if name!='joint':raise ValueError(name)
    meta=pd.read_csv(ip['overlap'])
    dirs={}
    for size in ('8','70'):
        files=[Path(x) for k,x in ip.items() if k.startswith('size'+size+'_')]
        if len(files)!=7 or len({x.parent for x in files})!=1:raise ValueError('Incomplete aggregate inputs')
        dirs[size]=files[0].parent
    tables=correct_joint(dirs,meta)
    ledger(tables,out)
