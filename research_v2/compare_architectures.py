"""Corrected secondary comparison: no chronological OOF label leakage.
Not a confirmatory model-selection experiment: common fixed hyperparameters.
"""
from benchmark import *
from sklearn.metrics import mean_absolute_error

def compare(job):
    case,seed,T=job; dfs,ops=simulate(T,seed,case); features_by_terminal={}; labels={}; avail={}
    for k in 'ABC': features_by_terminal[k],labels[k],avail[k]=features(dfs[k],ops,k,T)
    base=np.concatenate([ops.shift(l).to_numpy() for l in LAGS]+[features_by_terminal['B']['cohort'].reshape(T,-1),features_by_terminal['C']['cohort'].reshape(T,-1)],axis=1)
    src=features_by_terminal['A']['cohort'].reshape(T,-1); X=np.column_stack([base,src]); R=ops.B_regime.to_numpy(); y=np.roll(labels['B'],-1); mat=np.roll(avail['B'],-1); t=np.arange(T); cutoff=int(T*.7); train,test=maturity_masks(t,mat,cutoff,T)
    def model(depth=3,iters=60): return HistGradientBoostingRegressor(loss='absolute_error',max_depth=depth,max_iter=iters,learning_rate=.07,early_stopping=False,min_samples_leaf=20,random_state=17)
    predictions={}; predictions['unrestricted']=model(iters=100).fit(X[train],y[train]).predict(X[test]); predictions['base']=model().fit(base[train],y[train]).predict(base[test]); rows=[]
    for variant,depth,iters in [('two_stage',3,60),('two_stage_underfit',1,25)]:
        residual=np.full(T,np.nan)
        for start,end in zip(np.linspace(320,cutoff,5,dtype=int)[:-1],np.linspace(320,cutoff,5,dtype=int)[1:]):
            fit=(t>=160)&(t<start)&(mat<=start); validation=train&(t>=start)&(t<end)
            assert (mat[fit]<=start).all()
            if validation.any(): residual[validation]=y[validation]-model(depth,iters).fit(base[fit],y[fit]).predict(base[validation])
        b=model(depth,iters).fit(base[train],y[train]).predict(base[test]); corrected=b.copy(); empty=b.copy(); regtest=R[test]
        for regime in [0,1]:
            ok=np.isfinite(residual)&(R==regime); out=regtest==regime
            if ok.sum()<20 or not out.any(): continue
            corrected[out]+=model(2,40).fit(src[ok],residual[ok]).predict(src[test][out]); empty[out]+=np.median(residual[ok])
        predictions[variant]=corrected;predictions[variant+'_no_source']=empty
    for name,p in predictions.items():
        for regime,mask in [('overall',np.ones(test.sum(),bool)),('high',R[test]==1),('normal',R[test]==0)]:
            if mask.any(): rows.append(dict(case=case,seed=seed,model=name,regime=regime,mae=mean_absolute_error(y[test][mask],p[mask]),n=mask.sum()))
    return rows
if __name__=='__main__':
    jobs=[(c,s,1200) for c in ['single','null','persistent','continuous','interaction'] for s in range(42,46)]; rows=[]
    with ProcessPoolExecutor(2) as pool:
        for j,result in enumerate(pool.map(compare,jobs)):
            rows+=result;pd.DataFrame(rows).to_csv('results/architecture.csv',index=False);print(j+1,len(jobs),flush=True)
