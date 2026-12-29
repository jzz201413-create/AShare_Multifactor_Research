from pathlib import Path
import hashlib,json,pandas as pd,numpy as np
from quant_strategy.config import load,Policy
from quant_strategy.data import load_market,load_scores
from quant_strategy.engine import backtest
from quant_strategy.metrics import metrics,passes
import argparse
parser=argparse.ArgumentParser(description="Reproduce fixed historical NNLS paired-frequency experiment using authorized local inputs; never publish output trade/holding records.")
parser.add_argument("--input-root",type=Path,required=True)
parser.add_argument("--platform-run",type=Path,required=True)
args=parser.parse_args()
R=args.input_root.resolve()
RUN=args.platform_run.resolve()
frozen=json.loads((R/'profile_frozen.json').read_text())
scores,m,_=load_scores(RUN/'model')
assert m['segments']==frozen['segments'] and set(scores.columns)=={'nnls'} and not m['test_used_in_fit']
u=pd.read_csv(R/'frozen_pool_200.csv').code.str.upper().str.replace('.','',regex=False).tolist()
assert len(u)==200 and set(scores.index.get_level_values('instrument')).issubset(set(u))
cfg=load(RUN/'configs/strategy.json')
assert cfg.top_ks==[20] or tuple(cfg.top_ks)==(20,)
market=load_market(cfg,u)
O=R/'frequency_pair';O.mkdir(exist_ok=False)
results=[];daily={}
for split in ['valid','test']:
 for mul in [1.,2.]:
  for days in [10,20]:
   if (R/'STOP_CONTINUOUS').exists():raise SystemExit('USER_STOP')
   a,z=m['segments'][split]
   x=backtest(market,scores.nnls,Policy('nnls',20,days,'equal',3,.12,None),a,z,cfg.costs,1000000,50,mul,details=True)
   d=x.daily.copy(); t=x.trades.copy(); hold=x.holdings.copy()
   d.date=pd.to_datetime(d.date);terminal=hold.loc[hold.date.eq(d.date.iloc[-1])] if len(hold) else hold
   # Conservative pressure: entire residual holding value zeroed, not only missing quotes.
   residual=float(terminal.value.sum()) if len(terminal) else 0.
   d['zero_residual_return']=d.net_return
   d.loc[d.index[-1],'zero_residual_return']-=residual/float(d.nav.iloc[-2])
   label=f'{split}_{days}d_{int(mul)}x'
   d.to_csv(O/f'{label}_daily.csv',index=False);t.to_csv(O/f'{label}_trades.csv',index=False);hold.to_parquet(O/f'{label}_holdings.parquet',index=False)
   daily[(split,mul,days)]=d.set_index('date')
   met=metrics(d,1000000,50)
   results.append(dict(split=split,multiplier=mul,frequency=days,**met,terminal_residual=residual,zero_residual_net=(float(d.nav.iloc[-1])-residual)/1000000-1,gate_pass=not passes(met,cfg.criteria),rejection=';'.join(passes(met,cfg.criteria))))
   print(label,met['net_return'],residual,flush=True)
pd.DataFrame(results).to_csv(O/'metrics.csv',index=False)
res=[]
for split in ['valid','test']:
 for mul in [1.,2.]:
  for col in ['net_return','zero_residual_return']:
   x=daily[(split,mul,20)][col]-daily[(split,mul,10)][col]
   assert x.notna().all() and len(x)>=100
   n=len(x);v=x.to_numpy();rng=np.random.default_rng(20261229)
   starts=rng.integers(0,n,size=(10000,(n+19)//20))
   ix=(starts[:,:,None]+np.arange(20))%n
   boot=v[ix.reshape(10000,-1)[:,:n]].mean(axis=1)*252
   lo,hi=np.quantile(boot,[.025,.975])
   res.append(dict(split=split,multiplier=mul,metric=col,n=n,annual_mean_diff=float(v.mean()*252),ci_low=float(lo),ci_high=float(hi)))
   x.to_csv(O/f'diff_{split}_{int(mul)}x_{col}.csv')
pd.DataFrame(res).to_csv(O/'paired_block_bootstrap.csv',index=False)
print('FREQUENCY_PAIR_DONE; diagnostic, NO alpha claim until independent execution and delisting audit',flush=True)
