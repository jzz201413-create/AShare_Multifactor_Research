from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, sys
import argparse
parser=argparse.ArgumentParser(description="Local feature-only coverage and matching for the frozen event design")
parser.add_argument("--input-root",type=Path,required=True)
R=parser.parse_args().input_root.resolve()
sys.path.insert(0,str(Path(__file__).resolve().parent))
from breakout_forward_unit_1902 import Bar,signal
from matched_event_unit_1932 import Formation,forward_states,contemporaneous_match
assert not (R/'STOP_CONTINUOUS').exists()
assert json.loads((R/'data_full_audit_2032.json').read_text())['strict_clean_time_data']
qa=pd.read_csv(R/'qfq_truncation_audit_2032.csv')
assert len(qa)==8 and qa.passed.all()
assert len(pd.read_csv(R/'limit_exceptions_audit_2102.csv'))==0
assert (R/'RISK_NOTICE_AUDIT_2108.md').exists()
pool=pd.read_csv(R/'frozen_pool_200.csv')
cal=pd.Index(pd.to_datetime((R/'calendar.txt').read_text().splitlines()))
assert len(cal)==791 and len(pool)==200
formation={}
states={}
for r in pool.itertuples(index=False):
 c=r.code; s=c.split('.')[-1]; formation[c]=Formation(c,r.size,r.liq,r.industry,r.float_cap_proxy,r.median_amount)
 q=pd.read_parquet(R/'qfq'/f'{s}.parquet').set_index('trade_date').reindex(cal)
 bars=[Bar(float(x.close),float(x.high),float(x.low),float(x.volume),bool(x.tradestatus==1)) for x in q.itertuples()]
 state=forward_states(bars)
 forward=signal(bars)
 assert {i for i,x in enumerate(state) if x=='pullback'}=={x[0] for x in forward if x[1]=='pullback'}
 states[c]=state
assert (R/'STOP_CONTINUOUS').exists()==False
pairs=[]; counts=[]
for t,dt in enumerate(cal):
 if dt.year not in (2018,2019,2020):continue
 daily={c:states[c][t] for c in formation}
 for c,state in sorted(daily.items()):
  if state!='pullback':continue
  fit=t+11<len(cal) and cal[t+11].year==dt.year
  primary=contemporaneous_match(c,daily,formation,'non_event')
  for comparison in ['non_event','breakout_only','consolidation']:
   match=primary if comparison=='non_event' else contemporaneous_match(c,daily,formation,comparison)
   pairs.append({'date':dt.strftime('%Y-%m-%d'),'year':dt.year,'t':t,'event':c,'comparison':comparison,'control':match['control'] if match else '', 'industry_exact':bool(match and match['industry_exact']),'complete_10d_within_year':bool(fit),'match':bool(match)})
assert len(pairs)%3==0
out=pd.DataFrame(pairs,columns=['date','year','t','event','comparison','control','industry_exact','complete_10d_within_year','match'])
for y in (2018,2019,2020):
 for k in ['non_event','breakout_only','consolidation']:
  z=out[(out.year==y)&(out.comparison==k)]
  valid=z[z.match & z.complete_10d_within_year]
  counts.append({'year':y,'comparison':k,'signal_events':len(z),'signal_days':int(z.date.nunique()),'within_year_matched':len(valid),'within_year_days':int(valid.date.nunique()),'exact_industry':int(valid.industry_exact.sum()),'min_events_and_days':bool(len(valid)>=200 and valid.date.nunique()>=100)})
out.to_csv(R/'frozen_matched_events_X_only_2108.csv',index=False)
summary={'stage':'coverage and matching only; no return/label calculation','counts':counts,'pair_sha256':hashlib.sha256((R/'frozen_matched_events_X_only_2108.csv').read_bytes()).hexdigest()}
(R/'event_coverage_X_only_2108.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
