import os,sys,json, pandas as pd, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
research=root.parent/'research_v2'
sys.path.insert(0,str(research))
from benchmark import simulate
r=research/'results'
def rows(path):
    return json.loads(pd.read_csv(path,keep_default_na=False).to_json(orient='records'))
d,ops=simulate(1200,42,'single')
# Pick a conspicuous A cohort in test period, preserving the actual generator data.
a=d['A'].groupby('cohort').ttt.mean(); s=int(a.loc[850:1000].idxmax()); start=s-3;end=s+4
visits={}
for k,frame in d.items():
    f=frame[frame.cohort.between(start,end)].copy();f['id']=[f'{k}-{i+1:03}' for i in range(len(f))];f[['gate_in','gate_out','ttt']]=f[['gate_in','gate_out','ttt']].round(4);visits[k]=json.loads(f.to_json(orient='records'))
D={'benchmark':rows(r/'benchmark_all.csv'),'architecture':rows(r/'architecture.csv'),'maturity':rows(r/'maturity.csv'),'audit':rows(r/'audit_fixture/terminal_quality.csv'),'visits':visits,'replay':{'start':start,'end':end,'focus':s,'seed':42,'case':'single'},'ops':json.loads(ops.iloc[start:end+1].reset_index(names='cohort').to_json(orient='records'))}
(root/'data.json').write_text(json.dumps(D,separators=(',',':')),encoding='utf-8')
print(s,start,end,len(D['benchmark']),len(visits['A']))
