"""Synthetic-only matched event design; no real forming/post-formation prices read."""
from dataclasses import dataclass
from math import log,isfinite
from statistics import median
from breakout_forward_unit_1902 import Bar, complete

@dataclass(frozen=True)
class Formation:
    code:str
    size:str
    liquidity:str
    industry:str
    cap:float
    median_amount:float

def forward_states(bars):
    """Calendar-aligned inputs. Every status at t uses data <= t.
    Categories: pullback, breakout_only (active as-of t), consolidation, other.
    Never classify a breakout by whether a future event eventually occurs.
    """
    active=None
    last=-10000
    out=[]
    for t,b in enumerate(bars):
        if active is not None:
            bt,B,M,v=active
            if t-bt>10:
                active=None
            elif complete(b):
                M=max(M,b.close)
                active=(bt,B,M,v)
                r=(M-b.close)/(M-B) if M>B else -1
                if b.close<=B:
                    active=None
                elif 1<=t-bt<=10 and .40-1e-10<=r<=.50+1e-10 and b.volume<=.8*v and t-last>=20:
                    out.append('pullback');last=t;active=None;continue
        if not complete(b):
            out.append('unobservable');continue
        if active is not None:
            out.append('breakout_only');continue
        if t<60 or t-last<20:
            out.append('other');continue
        prev=bars[t-60:t]
        if not all(complete(x) for x in prev):
            out.append('unobservable');continue
        B=max(x.close for x in prev)
        if max(x.high for x in prev)/min(x.low for x in prev)>1.25:
            out.append('other');continue
        if b.close>=B*1.02-1e-10 and b.volume>=1.5*median(x.volume for x in prev[-20:]):
            active=(t,B,b.close,b.volume);out.append('breakout_only')
        else:
            out.append('consolidation')
    assert len(out)==len(bars)
    return out

def contemporaneous_match(event, states, pool, comparison='non_event'):
    """pool/statistics frozen at formation; states are t-only.
    Exact same size/liquidity first, exact industry where possible.
    Never examines next-day executability or outcomes; stable lexical tiebreak.
    """
    allowed={'non_event':{'breakout_only','consolidation','other'},'breakout_only':{'breakout_only'},'consolidation':{'consolidation'}}[comparison]
    assert states[event]=='pullback'
    e=pool[event]
    valid=[]
    for c,v in pool.items():
        if c==event or states.get(c) not in allowed or (v.size,v.liquidity)!=(e.size,e.liquidity):
            continue
        if min(v.cap,v.median_amount,e.cap,e.median_amount)<=0:
            continue
        distance=abs(log(v.cap/e.cap))+abs(log(v.median_amount/e.median_amount))
        valid.append((v.industry!=e.industry, distance,c))
    if not valid:
        return None
    fallback,_,c=min(valid)
    return {'event':event,'control':c,'industry_exact':not fallback,'comparison':comparison}

@dataclass(frozen=True)
class ExecutionBar:
    raw_open:float
    adjusted_open:float
    lower_limit:float
    upper_limit:float
    traded:bool
    buy_blocked:bool=False # point-in-time notice/suspension restriction supplied upstream
    capacity_ok:bool=True # conservative independently audited capacity, not future returns

def trade_label(path, signal_t, hold, buy_cost, sell_cost):
    """Predeclared next SESSION open, not next available day. If buy blocked,
    return no_fill rather than looking forward. If scheduled exit blocked,
    report unresolved and do not invent liquidation; separate pressure scenario.
    adjusted opens evaluate returns, raw opens evaluate directional limits.
    All limit prices/event flags come from independently verified inputs.
    """
    entry=signal_t+1
    exit=entry+hold
    if exit>=len(path):return {'status':'censored','entry':entry,'exit':exit}
    a,z=path[entry],path[exit]
    def valid(x):
        return all(isfinite(v) and v>0 for v in (x.raw_open,x.adjusted_open,x.lower_limit,x.upper_limit)) and x.lower_limit<x.upper_limit
    if not valid(a):return {'status':'missing_entry','entry':entry,'exit':exit}
    if not a.traded or a.buy_blocked or not a.capacity_ok or a.raw_open>=a.upper_limit-1e-8:return {'status':'no_fill','entry':entry,'exit':exit,'net':0.0}
    if not valid(z):return {'status':'missing_exit','entry':entry,'exit':exit}
    if not z.traded or not z.capacity_ok or z.raw_open<=z.lower_limit+1e-8:return {'status':'exit_blocked','entry':entry,'exit':exit}
    if hold<1:raise ValueError('T+1 and positive holding required')
    return {'status':'filled','entry':entry,'exit':exit,'gross':z.adjusted_open/a.adjusted_open-1,'net':(z.adjusted_open*(1-sell_cost))/(a.adjusted_open*(1+buy_cost))-1}

if __name__=='__main__':
    import unittest
    def b(c,v=100,traded=True):return Bar(c,c*1.005,c*.995,v,traded)
    def ex(o=10,adj=10,traded=True,buy_blocked=False,capacity=True):return ExecutionBar(o,adj,9,11,traded,buy_blocked,capacity)
    def stock(code,ind,cap,amount=1000,sz='micro',liq='high'):return Formation(code,sz,liq,ind,cap,amount)
    class Test(unittest.TestCase):
        def test_states_realtime(self):
            a=[b(10)]*60+[b(10.2,200),b(11.2,160),b(10.66,120)]
            self.assertEqual(forward_states(a)[59:],['other','breakout_only','breakout_only','pullback'])
            self.assertEqual(forward_states(a),forward_states(a+[b(30),b(4)])[:len(a)])
        def test_future_pullback_not_control_exclusion(self):
            a=[b(10)]*60+[b(10.2,200),b(11.2,160),b(10.66,120)]
            self.assertEqual(forward_states(a[:62])[-1],'breakout_only')
        def test_sector_priority(self):
            pool={'e':stock('e','A',100),'a':stock('a','B',101),'z':stock('z','A',110),'x':stock('x','A',100,sz='small')}
            states={'e':'pullback','a':'other','z':'other','x':'consolidation'}
            self.assertEqual(contemporaneous_match('e',states,pool)['control'],'z')
        def test_same_day_non_event_only(self):
            pool={'e':stock('e','A',100),'a':stock('a','A',100),'b':stock('b','B',101)}
            states={'e':'pullback','a':'pullback','b':'breakout_only'}
            self.assertEqual(contemporaneous_match('e',states,pool)['control'],'b')
            self.assertIsNone(contemporaneous_match('e',states,pool,'consolidation'))
        def test_tie_stable(self):
            pool={k:stock(k,'A',100) for k in ('e','b','a')}
            states={'e':'pullback','a':'other','b':'other'}
            self.assertEqual(contemporaneous_match('e',states,pool)['control'],'a')
        def test_entry_tplusone(self):
            p=[ex(),ex(adj=10),ex(adj=10.5),ex(adj=10.8)]
            q=trade_label(p,0,2,.001,.002)
            self.assertEqual((q['entry'],q['exit']),(1,3))
            self.assertLess(q['net'],q['gross'])
        def test_open_limit_no_fill(self):
            p=[ex(),ex(o=11),ex(),ex(adj=10.6)]
            self.assertEqual(trade_label(p,0,2,.001,.002)['status'],'no_fill')
        def test_announced_delist_no_fill(self):
            p=[ex(),ex(buy_blocked=True),ex(),ex()]
            self.assertEqual(trade_label(p,0,2,.001,.002)['status'],'no_fill')
        def test_limit_exit_unresolved(self):
            p=[ex(),ex(),ex(),ex(o=9)]
            self.assertEqual(trade_label(p,0,2,.001,.002)['status'],'exit_blocked')
        def test_censor(self):
            self.assertEqual(trade_label([ex(),ex()],0,2,.001,.002)['status'],'censored')
    unittest.main(verbosity=2)
