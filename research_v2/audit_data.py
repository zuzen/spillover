"""Preliminary audit of de-identified visit extracts; no raw data written to results.
CSV: terminal, visit_id, gate_in, gate_out, transaction_type,
optional gate_in_recorded, gate_out_recorded. Times ISO 8601; naive times are Asia/Jakarta.
--cutoff must be known extraction time; missing exit remains open, not zero TTT.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
REQUIRED=['terminal','visit_id','gate_in','gate_out','transaction_type']
OPTIONAL=['gate_in_recorded','gate_out_recorded']
def clock(s):
    def one(v):
        if pd.isna(v) or str(v).strip()=='': return pd.NaT
        try:
            x=pd.Timestamp(v)
            return x.tz_localize('Asia/Jakarta').tz_convert('UTC') if x.tzinfo is None else x.tz_convert('UTC')
        except (TypeError,ValueError): return pd.NaT
    return pd.to_datetime(s.map(one),utc=True)
def audit(path,cutoff,out):
    d=pd.read_csv(path,dtype={'terminal':str,'visit_id':str,'transaction_type':str}); missing=set(REQUIRED)-set(d.columns)
    if missing: raise ValueError('Missing fields: '+str(sorted(missing)))
    cut=clock(pd.Series([cutoff])).iloc[0]
    if pd.isna(cut): raise ValueError('Invalid cutoff')
    for k in ['gate_in','gate_out']+OPTIONAL:
        if k in d:
            d[k+'_invalid']=d[k].notna()&clock(d[k]).isna(); d[k]=clock(d[k])
    d['dup']=d.duplicated(['terminal','visit_id'],keep=False)
    d['valid_key']=d.terminal.notna()&d.visit_id.notna()&~d.dup
    d['negative']=(d.gate_out<d.gate_in).fillna(False)
    d['future_exit']=(d.gate_out>cut).fillna(False)
    d['eligible']=d.valid_key&d.gate_in.notna()&(d.gate_in<cut)&~d.negative&~d.gate_out_invalid
    d['complete']=d.eligible&d.gate_out.notna()&(d.gate_out<=cut)
    d['duration']=np.where(d.complete,(d.gate_out-d.gate_in).dt.total_seconds()/60,np.nan)
    d['observed_age']=np.where(d.eligible,(d.gate_out.where(d.complete,cut)-d.gate_in).dt.total_seconds()/60,np.nan)
    rows=[]; maturity=[]; spans=[]; cohort=[]
    for k,g in d.groupby('terminal',dropna=False):
        ok=g[g.eligible]; comp=g[g.complete]; v=comp.duration
        row=dict(terminal=k,rows=len(g),duplicate_rows=int(g.dup.sum()),missing_id=int(g.visit_id.isna().sum()),invalid_gate_in=int(g.gate_in_invalid.sum()),invalid_gate_out=int(g.gate_out_invalid.sum()),negative_duration=int(g.negative.sum()),future_exit=int(g.future_exit.sum()),eligible=len(ok),completed=len(comp),open=len(ok)-len(comp),missing_transaction=int(g.transaction_type.isna().sum()),mean_ttt=v.mean(),**{f'p{int(q*100)}':v.quantile(q) for q in [.5,.9,.95,.99]})
        for event in ['gate_in','gate_out']:
            rec=event+'_recorded'; row[rec+'_available']=int(g[rec].notna().sum()) if rec in g else 0
            if rec in g:
                delay=(g[rec]-g[event]).dt.total_seconds()/60
                row[rec+'_negative']=int((delay<0).sum());row[rec+'_p95_delay_min']=delay.quantile(.95)
        rows.append(row)
        # Eligible age >= horizon permits a simple completion fraction without early-cutoff selection.
        for h in [30,60,120,240,480]:
            old=ok[(cut-ok.gate_in).dt.total_seconds()/60>=h]
            maturity.append(dict(terminal=k,horizon_min=h,n=len(old),fraction_completed_by_h=float((old.complete&(old.duration<=h)).mean()) if len(old) else np.nan))
        for typ,gg in comp.groupby('transaction_type',dropna=False):
            spans.append(dict(terminal=k,transaction_type=typ,n=len(gg),mean=gg.duration.mean(),p50=gg.duration.median(),p95=gg.duration.quantile(.95)))
        for t,gg in ok.groupby(ok.gate_in.dt.floor('h')):
            cohort.append(dict(terminal=k,cohort_utc=t,n=len(gg),completed=int(gg.complete.sum()),all_complete=bool(gg.complete.all()),latest_exit=gg.gate_out.max() if gg.complete.all() else pd.NaT))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for name,data in [('terminal_quality',rows),('maturity',maturity),('transaction_mix',spans),('cohort_coverage',cohort)]: pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    # Overlap of observed nonempty cohorts; absence is not proof of missing vs zero arrivals.
    c=pd.DataFrame(cohort)
    overlap=c.groupby('cohort_utc').terminal.nunique() if len(c) else pd.Series(dtype=int)
    print(pd.DataFrame(rows).to_string(index=False));print('Hours with nonempty cohorts in every named terminal:',int((overlap==d.terminal.nunique()).sum()))
    print('This is a quality report, not a data-access or feasibility certification.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--cutoff',required=True);p.add_argument('--out',default='audit_results');a=p.parse_args();audit(a.csv,a.cutoff,a.out)
