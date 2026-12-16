"""Leakage-safe synthetic benchmark. Clock t+1; source cohort t-lag; target cohort t+1.
AFT is a standard lognormal right-censored survival baseline, not a novelty claim.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
LAGS=range(4)
CASES=['single','null','persistent','multi','continuous','interaction','long_tail','redundant','common_hidden','post_entry']
def simulate(T,seed,case):
    r=np.random.default_rng(seed); h=np.arange(T)%24; day=np.sin(2*np.pi*h/24)
    w=r.gamma(1.2,.4,T)*(r.random(T)<.25); gate=r.integers(4,9,(T,3)); vol=np.maximum(5,np.rint(20+5*day[:,None]+3*w[:,None]+r.normal(0,3,(T,3)))).astype(int)
    load=vol/gate; z=(load-3.5)/1.5; yor=np.clip(60+8*day[:,None]+r.normal(0,4,(T,3)),30,95)
    hidden=np.zeros(T)
    for t in range(1,T): hidden[t]=.65*hidden[t-1]+r.choice([0.,1.8],p=[.9,.1])
    R=(load[:,1]>4).astype(int); x=np.zeros((T,3)); shock=r.choice([0.,2.,3.4],(T,3),p=[.84,.10,.06]); rho=.8 if case=='persistent' else .15
    for t in range(4,T):
        x[t,0]=max(0,rho*x[t-1,0]+.18*z[t,0]+.15*w[t]+shock[t,0]+r.normal(0,.15))
        x[t,2]=max(0,.2*x[t-1,2]+.18*z[t,2]+.15*w[t]+shock[t,2]+r.normal(0,.15))
        f=(.10+.85*R[t-1])*x[t-2,0]
        if case=='null': f=0
        if case=='multi': f=.65*x[t-2,0]+.6*x[t-4,0]
        if case=='continuous': f=(.1+.25*max(0,z[t-1,1]+1))*x[t-2,0]
        if case=='interaction': f=.65*x[t-2,0]*(1+.7*np.sin(z[t-1,1]*2))+.3*x[t-3,0]*x[t-2,2]
        if case=='redundant': x[t,2]=max(0,.95*x[t,0]+r.normal(0,.1)); f=.8*x[t-2,0]
        if case=='common_hidden': x[t,0]+=hidden[t]; f=.8*hidden[t-2] # no direct A->B, but predictive dependence can exist
        x[t,1]=max(0,.35*x[t-1,1]+.22*z[t,1]+.15*w[t]+f+r.normal(0,.15))
    ops=pd.DataFrame({'hour_sin':day,'hour_cos':np.cos(2*np.pi*h/24),'weather':w,'B_regime':R}); frames={}
    for j,k in enumerate('ABC'):
        ops[k+'_load']=load[:,j];ops[k+'_yor']=yor[:,j];ops[k+'_gates']=gate[:,j];ops[k+'_vol']=vol[:,j]
        s=np.repeat(np.arange(T),vol[:,j]); gi=s+r.random(len(s)); dual=r.binomial(1,.25,len(s)); mu=np.array([45,28,38])[j]+np.array([55,24,24])[j]*x[s,j]+20*dual
        if case=='post_entry': mu=mu+12*x[np.minimum(s+1,T-1),j] # synthetic future-service perturbation, not a feature
        sigma=.75 if case=='long_tail' and k=='A' else .35
        dur=r.lognormal(np.log(mu)-sigma*sigma/2,sigma); frames[k]=pd.DataFrame({'cohort':s,'gate_in':gi,'gate_out':gi+dur/60,'ttt':dur,'dual':dual})
    return frames,ops

def snapshot(df,clock):
    d=df.loc[df.gate_in<clock,['cohort','gate_in','dual','gate_out']].copy()
    d['done']=d.gate_out<=clock; d['obs']=np.minimum(d.gate_out,clock).sub(d.gate_in)*60
    return d.drop(columns='gate_out')
def covariates(s,dual,ops,k):
    return np.column_stack([np.ones(len(s)), (ops[k+'_load'].to_numpy()[s]-3.5)/1.5,(ops[k+'_yor'].to_numpy()[s]-60)/10,dual,ops.weather.to_numpy()[s]])
def fit_aft(df,ops,k,cutoff):
    d=snapshot(df,cutoff); X=covariates(d.cohort.to_numpy(),d.dual.to_numpy(),ops,k); logy=np.log(np.maximum(d.obs.to_numpy(),1e-5)); ev=d.done.to_numpy()
    def obj(p):
        sd=np.exp(p[-1]); z=(logy-X@p[:-1])/sd
        return np.mean(np.where(ev,.5*z*z+np.log(sd),-log_ndtr(-z)))+1e-5*np.sum(p[1:-1]**2)
    start=np.zeros(X.shape[1]+1);start[0]=np.median(logy[ev]);start[-1]=-.5
    fit=minimize(obj,start,method='L-BFGS-B',bounds=[(None,None)]*X.shape[1]+[(-3,1.5)])
    if not fit.success: raise RuntimeError(f'AFT fit failed {fit.message}')
    return fit.x

def residual_moments(mu,sd,e):
    z=(np.log(np.maximum(e,1e-9))-mu)/sd; logden=log_ndtr(-z)
    mean=np.exp(mu+.5*sd**2+log_ndtr(sd-z)-logden)
    second=np.exp(2*mu+2*sd**2+log_ndtr(2*sd-z)-logden)
    return np.maximum(mean,e),np.maximum(second-mean**2,0)

def features(df,ops,k,T,first=160,refit=160):
    # Refit survival on censored snapshot at block start; each training vintage uses historical fit.
    vint=np.full((T,4,4),np.nan); aft=np.full((T,4,2),np.nan); oracle=np.full((T,4),np.nan); raw=np.full((T,4),np.nan)
    s=df.cohort.to_numpy();gi=df.gate_in.to_numpy();go=df.gate_out.to_numpy(); dual=df.dual.to_numpy(); dur=(go-gi)*60
    groups=[np.flatnonzero(s==i) for i in range(T)]; cm=np.array([dur[ix].mean() for ix in groups]); available=np.array([go[ix].max() for ix in groups]); out=np.floor(go).astype(int)
    gout=pd.Series(dur).groupby(out).mean().reindex(range(T)).ffill().to_numpy()
    for t in range(T):
        now=t+1; ix=(gi<now)&(go>now); elapsed=(now-gi[ix])*60
        raw[t]=[gout[t],elapsed.mean() if len(elapsed) else 0,np.quantile(elapsed,.9) if len(elapsed) else 0,ix.sum()]
    for t in range(first,T):
        if (t-first)%refit==0: p=fit_aft(df,ops,k,t)
        now=t+1
        for l in LAGS:
            ix=groups[t-l]; e=(now-gi[ix])*60; done=go[ix]<=now; obs=np.minimum(e,dur[ix]);
            vint[t,l]=[obs.mean(),np.quantile(obs,.9),done.mean(),obs[done].mean() if done.any() else np.nan]
            pred=obs.copy(); var=np.zeros(len(ix)); mask=~done
            if mask.any():
                X=covariates(s[ix][mask],dual[ix][mask],ops,k); pred[mask],var[mask]=residual_moments(X@p[:-1],np.exp(p[-1]),e[mask])
            aft[t,l]=[pred.mean(),np.sqrt(var.sum())/len(ix)] # independence approximation, not calibrated CI
            oracle[t,l]=cm[t-l]
    rawlag=np.stack([pd.DataFrame(raw).shift(l).to_numpy() for l in LAGS],axis=1)
    return {'gateout':rawlag[:,:,:1],'gateout_active':rawlag,'cohort':vint,'aft':np.concatenate([vint,aft[:,:,:1]],axis=2),'aft_uncertainty':np.concatenate([vint,aft],axis=2),'oracle':oracle[:,:,None]},cm,available

def maturity_masks(t,maturity,cutoff,T):
    train=(t>=160)&(t<cutoff)&(maturity<=cutoff)
    test=(t>=cutoff)&(t<T-1)
    assert np.all(maturity[train]<=cutoff) and not np.any(train&test)
    return train,test

def block_diagnostic(diffs,gain,seed,block=24,reps=399):
    # Conditional fixed-model diagnostic, paired circular blocks; not unconditional inference.
    n=len(gain); rng=np.random.default_rng(seed+917); b=int(np.ceil(n/block))
    ix=(rng.integers(n,size=(reps,b,1))+np.arange(block))%n
    ix=ix.reshape(reps,-1)[:,:n]
    m=diffs.mean(0); boot=diffs[ix].mean(1); bg=gain[ix].mean(1)
    q=np.quantile(np.max(np.abs(boot-m),axis=1),.95)
    lo,hi=m-q,m+q; gl=float(np.quantile(bg,.025)); gu=float(np.quantile(bg,.975))
    candidate=np.flatnonzero((hi>=lo.max())&(hi>0)) if gl>0 else np.array([],dtype=int)
    return gl,gu,q,','.join(map(str,candidate)),len(candidate)

def evaluate(job):
    case,seed,T=job; dfs,ops=simulate(T,seed,case); blocks={}; final={}; avail={}
    for k,d in dfs.items(): blocks[k],final[k],avail[k]=features(d,ops,k,T)
    base=np.concatenate([ops.shift(l).to_numpy() for l in LAGS]+[blocks['B']['cohort'].reshape(T,-1),blocks['C']['cohort'].reshape(T,-1)],axis=1)
    y=np.roll(final['B'],-1); maturity=np.roll(avail['B'],-1); cutoff=int(.7*T); t=np.arange(T)
    train,test=maturity_masks(t,maturity,cutoff,T)
    def loss(x):
        m=HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,max_iter=60,learning_rate=.07,random_state=17,early_stopping=False,min_samples_leaf=20)
        return np.abs(y[test]-m.fit(x[train],y[train]).predict(x[test]))
    base_loss=loss(base); rows=[]
    for method,a in blocks['A'].items():
        def get(ls): return np.concatenate([base,a[:,ls,:].reshape(T,-1)],axis=1)
        full=loss(get(list(LAGS))); diffs=np.column_stack([loss(get([k for k in LAGS if k!=l]))-full for l in LAGS]); d=diffs.mean(0); gl,gu,q,ls,sz=block_diagnostic(diffs,base_loss-full,seed)
        rows.append(dict(case=case,seed=seed,T=T,method=method,n_train=int(train.sum()),n_test=int(test.sum()),mae=full.mean(),gain=(base_loss-full).mean(),lag0=d[0],lag1=d[1],lag2=d[2],lag3=d[3],top_lag=int(np.argmax(d)),p95_A=dfs['A'].ttt.quantile(.95),gain_lo=gl,gain_hi=gu,lag_band_halfwidth=q,lag_set=ls,lag_set_size=sz))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=6);p.add_argument('--seed-start',type=int,default=42);p.add_argument('--T',type=int,default=1200);p.add_argument('--workers',type=int,default=4);p.add_argument('--cases',nargs='+',default=CASES);p.add_argument('--output',default='results/benchmark.csv');a=p.parse_args()
    jobs=[(c,seed,a.T) for c in a.cases for seed in range(a.seed_start,a.seed_start+a.seeds)]; rows=[];Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for j,rs in enumerate(pool.map(evaluate,jobs)):
            rows+=rs;pd.DataFrame(rows).to_csv(a.output,index=False);print(f'{j+1}/{len(jobs)} {jobs[j]}',flush=True)
if __name__=='__main__': main()
