"""Summarize completed benchmark; preserve scenario name 'null' when reading CSV."""
import argparse
import pandas as pd
import numpy as np
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+');p.add_argument('--out',default='results/summary.csv');a=p.parse_args()
    x=pd.concat([pd.read_csv(f,keep_default_na=False) for f in a.inputs],ignore_index=True)
    assert not x.duplicated(['case','seed','T','method']).any()
    refs=x[x.method=='oracle'][['case','seed','T','top_lag','lag0','lag1','lag2','lag3']].rename(columns={c:'ret_'+c for c in ['top_lag','lag0','lag1','lag2','lag3']});x=x.merge(refs,on=['case','seed','T']);x['match_ref']=x.top_lag==x.ret_top_lag;x['top1']=x.top_lag==1;x['selected']=x.lag_set_size>0;x['unique']=x.lag_set_size==1;x['ref_in_set']=[str(v) in str(s).split(',') for v,s in zip(x.ret_top_lag,x.lag_set)];x['profile_abs_error']=np.abs(x[['lag0','lag1','lag2','lag3']].to_numpy()-x[['ret_lag0','ret_lag1','ret_lag2','ret_lag3']].to_numpy()).mean(axis=1);x['lag1_in_set']=['1' in str(s).split(',') for s in x.lag_set];x['lag3_in_set']=['3' in str(s).split(',') for s in x.lag_set];x['multi_set']=x.lag1_in_set & x.lag3_in_set
    summary=x.groupby(['case','method']).agg(n=('seed','size'),mae=('mae','mean'),gain=('gain','mean'),match_ref=('match_ref','sum'),top1=('top1','sum'),selected=('selected','sum'),unique=('unique','sum'),ref_in_set=('ref_in_set','sum'),profile_abs_error=('profile_abs_error','mean'),multi_set=('multi_set','sum')).reset_index();summary.to_csv(a.out,index=False);print(summary.round(3).to_string(index=False))
