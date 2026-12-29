"""Real historical descriptive ONLY: all X coverage gates failed; no confirmatory Alpha."""
from pathlib import Path
import pandas as pd,numpy as np,json,math,sys,hashlib
import argparse
parser=argparse.ArgumentParser(description="Local descriptive matched-event research, no confirmatory claim")
parser.add_argument("--input-root",type=Path,required=True)
R=parser.parse_args().input_root.resolve()
sys.path.insert(0,str(Path(__file__).resolve().parent))
from execution_costs_unit_2032 import regular_limit,Costs,entry_order,exit_order,fee
assert not (R/'STOP_CONTINUOUS').exists()
x=json.loads((R/'event_coverage_X_only_2108.json').read_text())
assert not any(z['min_events_and_days'] for z in x['counts'])
pair_file=R/'frozen_matched_events_X_only_2108.csv'
assert hashlib.sha256(pair_file.read_bytes()).hexdigest()==x['pair_sha256']
pairs=pd.read_csv(pair_file,dtype={'event':str,'control':str})
assert len(pairs)==231
cal=pd.Index(pd.to_datetime((R/'calendar.txt').read_text().splitlines()))
benchmark=pd.read_csv(R/'benchmark_baostock_000852.csv')
assert pd.to_datetime(benchmark.date).tolist()==cal.tolist()
benchmark_open=benchmark.open.to_numpy()
market={}
for c in set(pairs.event)|set(pairs.control.dropna()):
 s=c.split('.')[-1]
 r=pd.read_parquet(R/'raw'/f'{s}.parquet').set_index('trade_date').reindex(cal)
 q=pd.read_parquet(R/'qfq'/f'{s}.parquet').set_index('trade_date').reindex(cal)
 # ADV is formed using only sessions strictly before execution open.
 a=r.amount.where(r.tradestatus.eq(1),0).rolling(20,min_periods=20).median().shift(1)
 market[c]=(r,q,a)
# Independently audited local point-in-time exclusion intervals. The exact original
# notice dataset is not bundled. Require it; never infer risk flags from future outcomes.
notice_intervals=pd.read_csv(R/'notice_blackouts.csv',dtype={'code':str})
assert set(notice_intervals.columns)=={'code','start_inclusive','end_exclusive'}
notice_intervals['start_inclusive']=pd.to_datetime(notice_intervals.start_inclusive)
notice_intervals['end_exclusive']=pd.to_datetime(notice_intervals.end_exclusive)
assert (notice_intervals.start_inclusive<notice_intervals.end_exclusive).all()
def notice_allowed(code,day,st,conservative=True):
 blackouts=notice_intervals[notice_intervals.code.eq(code)]
 if ((blackouts.start_inclusive<=day)&(day<blackouts.end_exclusive)).any():return False
 return not st or not conservative
def one(code,t,h,mul,conservative=True,transfer=.00001):
 entry=t+1;ex=entry+h;year=cal[t].year
 if ex>=len(cal) or cal[ex].year!=year:return {'status':'censored','net':np.nan,'gross':np.nan,'pressure':np.nan}
 r,q,a=market[code];en=r.iloc[entry];z=r.iloc[ex];cost=Costs(transfer=transfer)
 open1,open2=float(en.open),float(z.open)
 adj1,adj2=float(q.open.iloc[entry]),float(q.open.iloc[ex])
 if en.tradestatus!=1 or not notice_allowed(code,cal[entry],bool(en.isST),conservative):
  return {'status':'no_fill_st_or_suspend','net':0.,'gross':0.,'pressure':0.}
 le=regular_limit(code,cal[entry].date(),float(en.preclose),bool(en.isST))
 order=entry_order(open1,le,True,True,float(a.iloc[entry]),cost,mul)
 if order['status']=='no_fill':return {'status':'no_fill_limit_capacity','net':0.,'gross':0.,'pressure':0.}
 if order['status']!='candidate_fill_not_proven':return {'status':order['status'],'net':np.nan,'gross':np.nan,'pressure':np.nan}
 # Actual all-session turnover is only a necessary upper bound (not an opening quote quantity).
 if not math.isfinite(en.amount) or order['shares']*order['price']>cost.participation*en.amount:
  return {'status':'no_fill_actual_day_upper_bound','net':0.,'gross':0.,'pressure':0.}
 lz=regular_limit(code,cal[ex].date(),float(z.preclose),bool(z.isST))
 if z.tradestatus!=1:return {'status':'exit_suspended','net':np.nan,'gross':np.nan,'pressure':-order['outlay']/cost.allocated}
 result=exit_order(open2,lz,True,True,float(a.iloc[ex]),order,adj1,adj2,cost,mul)
 if result['status']!='candidate_fill_not_proven':
  return {'status':result['status'],'net':np.nan,'gross':np.nan,'pressure':-order['outlay']/cost.allocated}
 approx_exit_proceeds=order['shares']*open1*(adj2/adj1)*(1-mul*cost.slip)
 if not math.isfinite(z.amount) or approx_exit_proceeds>cost.participation*z.amount:
  return {'status':'exit_actual_day_upper_bound','net':np.nan,'gross':np.nan,'pressure':-order['outlay']/cost.allocated}
 return {'status':'candidate_fill_not_proven','net':result['net_allocated'],'gross':result['gross_allocated'],'pressure':result['net_allocated']}
out=[]
for a in pairs.itertuples(index=False):
 if not a.match:continue
 for h in [5,10,20]:
  for m in [1,2]:
   for variant,conservative,trans in [('main',True,.00001),('allow_other_st',False,.00001),('historical_transfer_sensitivity',True,.00002)]:
    if (R/'STOP_CONTINUOUS').exists():raise SystemExit('USER_STOP')
    t=int(a.t);e=one(a.event,t,h,m,conservative,trans);c=one(a.control,t,h,m,conservative,trans)
    b=benchmark_open[t+1+h]/benchmark_open[t+1]-1 if t+1+h<len(cal) and cal[t+1+h].year==a.year else np.nan
    out.append(dict(year=a.year,date=a.date,event=a.event,control=a.control,comparison=a.comparison,industry_exact=a.industry_exact,hold=h,multiplier=m,variant=variant,benchmark_return=b,event_status=e['status'],control_status=c['status'],event_net=e['net'],control_net=c['net'],event_gross=e['gross'],control_gross=c['gross'],event_pressure=e['pressure'],control_pressure=c['pressure'],event_market_excess=e['net']-b,control_market_excess=c['net']-b,pair_net=e['net']-c['net'],pair_gross=e['gross']-c['gross'],pair_pressure=e['pressure']-c['pressure']))
df=pd.DataFrame(out);O=R/'descriptive_event_research_2108';O.mkdir(exist_ok=False)
df.to_csv(O/'event_labels.csv',index=False)
results=[]
for (year,k,h,m,var),d in df.groupby(['year','comparison','hold','multiplier','variant'],sort=True):
 for metric in ['pair_net','pair_gross','pair_pressure']:
  v=d.groupby('date')[metric].mean().dropna()
  calendar=cal[cal.year==year]
  xx=v.copy();xx.index=pd.to_datetime(xx.index);xx=xx.reindex(calendar).to_numpy(float)
  n=len(xx); n_valid=int(np.isfinite(xx).sum())
  ci=[np.nan,np.nan];ns=0
  if n_valid>=2:
   rng=np.random.default_rng(20261229)
   starts=rng.integers(0,n,size=(10000,(n+19)//20))
   ix=((starts[:,:,None]+np.arange(20))%n).reshape(10000,-1)[:,:n]
   sampled=xx[ix];valid=np.isfinite(sampled).sum(axis=1);good=valid>0
   boot=np.nansum(sampled[good],axis=1)/valid[good]
   ci=np.quantile(boot,[.025,.975]).tolist();ns=int(good.sum())
  results.append(dict(year=year,comparison=k,hold=h,multiplier=m,variant=var,metric=metric,n_pairs=int(d[metric].notna().sum()),n_dates=n_valid,mean_day_equal=float(v.mean()) if len(v) else np.nan,ci_low=ci[0],ci_high=ci[1],bootstrap_valid=ns,signal_gate_pass=False))
z=pd.DataFrame(results);z.to_csv(O/'descriptive_summary.csv',index=False)
print(z[(z.comparison=='non_event')&(z.hold==10)&(z.variant=='main')].to_string(index=False))
print('status counts',df[(df.comparison=='non_event')&(df.hold==10)&(df.multiplier==1)&(df.variant=='main')].groupby(['year','event_status']).size().to_dict())
print('DESCRIPTIVE_ONLY; all X sample gates failed; no alpha validation',flush=True)
