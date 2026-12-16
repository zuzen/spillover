"""Cohort reconstruction diagnostic. Full TTT only used after simulation for scoring."""
from benchmark import *
def run(job):
    case,seed,T=job; d,ops=simulate(T,seed,case); f,cm,available=features(d['A'],ops,'A',T)
    rows=[]
    for lag in LAGS:
        t=np.arange(int(.7*T),T); truth=cm[t-lag]; v=f['cohort'][t,lag,:]; a=f['aft'][t,lag,-1]
        rows.append(dict(case=case,seed=seed,lag=lag,completion=v[:,2].mean(),lower_mae=np.abs(v[:,0]-truth).mean(),aft_mae=np.abs(a-truth).mean(),lower_bias=(v[:,0]-truth).mean(),aft_bias=(a-truth).mean()))
    return rows
if __name__=='__main__':
    jobs=[(c,s,1200) for c in CASES for s in range(42,46)]; rows=[]
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(run,jobs): rows+=r
    pd.DataFrame(rows).to_csv('results/maturity.csv',index=False)
