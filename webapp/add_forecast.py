"""Export a trace for one archived benchmark run with the identical model settings."""
import os, sys, json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
root=Path(__file__).resolve().parent;research=root.parent/'research_v2';sys.path.insert(0,str(research))
from benchmark import simulate,features,maturity_masks,LAGS
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np, pandas as pd
T=1200;seed=42;case='single';dfs,ops=simulate(T,seed,case);blocks={};final={};avail={}
for k,d in dfs.items(): blocks[k],final[k],avail[k]=features(d,ops,k,T)
base=np.concatenate([ops.shift(l).to_numpy() for l in LAGS]+[blocks['B']['cohort'].reshape(T,-1),blocks['C']['cohort'].reshape(T,-1)],axis=1)
y=np.roll(final['B'],-1);maturity=np.roll(avail['B'],-1);t=np.arange(T);train,test=maturity_masks(t,maturity,int(T*.7),T)
def predict(x):
    m=HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,max_iter=60,learning_rate=.07,random_state=17,early_stopping=False,min_samples_leaf=20)
    return m.fit(x[train],y[train]).predict(x[test])
trace=pd.DataFrame({'target_hour':t[test]+1,'actual':y[test],'base':predict(base)})
ref=pd.read_csv(research/'results/benchmark_all.csv',keep_default_na=False);ref=ref[(ref.case==case)&(ref.seed==seed)]
for name,a in blocks['A'].items():
    trace[name]=predict(np.concatenate([base,a.reshape(T,-1)],axis=1));mae=np.abs(trace.actual-trace[name]).mean();expected=float(ref.loc[ref.method==name,'mae'].iloc[0]);print(name,mae,expected);assert abs(mae-expected)<1e-5
D=json.loads((root/'data.json').read_text(encoding='utf-8'));D['forecast']=json.loads(trace.round(5).to_json(orient='records'));(root/'data.json').write_text(json.dumps(D,separators=(',',':')),encoding='utf-8')
trace.to_csv(research/'results/forecast_single_seed42.csv',index=False)
