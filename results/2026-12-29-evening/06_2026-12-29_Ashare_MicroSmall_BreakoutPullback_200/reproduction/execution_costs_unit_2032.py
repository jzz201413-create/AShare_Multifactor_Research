"""Synthetic execution safety checks for batch06; no historical price access."""
from decimal import Decimal, ROUND_HALF_UP
from dataclasses import dataclass
from math import floor,isfinite
from datetime import date

D=Decimal
CENT=D("0.01")
def tick(x):
    return D(str(x)).quantize(CENT,rounding=ROUND_HALF_UP)

def regular_limit(code,day,preclose,st,exception=False):
    """Regular daily price limits only; special/relisting/delisting episodes unknown => None."""
    if exception or not isfinite(preclose) or preclose<=0: return None
    c=code.split('.')[-1]
    # Existing IPOs only; formation listed 120+ calendar trading sessions does not prove no re-listing.
    if c.startswith('300') and day>=date(2020,8,24): rate=D('.20')
    elif c.startswith(('600','601','603','605','000','001','002','003','300')): rate=D('.05') if st else D('.10')
    else: return None
    p=D(str(preclose))
    hi=(p*(D(1)+rate)).quantize(CENT,rounding=ROUND_HALF_UP)
    lo=(p*(D(1)-rate)).quantize(CENT,rounding=ROUND_HALF_UP)
    if hi-p<CENT: hi=p+CENT
    if p-lo<CENT: lo=p-CENT
    if lo<=0: return None
    return float(lo),float(hi)

@dataclass(frozen=True)
class Costs:
    comm:float=.0003
    min_comm:float=5.
    transfer:float=.00001
    stamp:float=.001
    slip:float=.0015
    lot:int=100
    participation:float=.01
    allocated:float=50000.
def fee(value,sell,cost,mul=1):
    assert value>0 and mul in (1,2)
    return mul*(max(cost.min_comm,value*cost.comm)+value*(cost.transfer+(cost.stamp if sell else 0)))
def entry_order(rawopen,limit,traded,notice_ok,adv20,cost=Costs(),mul=1):
    """No fill if price cannot trade or order exceeds prior available capacity. No future volume used."""
    if limit is None or not all(isfinite(x) and x>0 for x in (rawopen,adv20)):return {'status':'unknown_entry'}
    lo,hi=limit
    if rawopen<lo-.005 or rawopen>hi+.005:return {'status':'outside_limit_unknown'}
    if not traded or not notice_ok or rawopen>=hi-.000001:return {'status':'no_fill'}
    execution=rawopen*(1+mul*cost.slip)
    if execution>hi:return {'status':'no_fill'}
    n=floor(cost.allocated/(execution*cost.lot))*cost.lot
    while n>0 and (n*execution+fee(n*execution,False,cost,mul)>cost.allocated):
        n-=cost.lot
    if n<=0 or n*execution>adv20*cost.participation:return {'status':'no_fill'}
    return {'status':'candidate_fill_not_proven','shares':n,'price':execution,'outlay':n*execution+fee(n*execution,False,cost,mul),'entry_fee':fee(n*execution,False,cost,mul)}
def exit_order(rawopen,limit,traded,notice_ok,adv20,entry,entry_adjusted_open,exit_adjusted_open,cost=Costs(),mul=1):
    """Adjusted price ratio approximately values corporate actions; if limit or volume blocked do not invent sale."""
    if entry['status']!='candidate_fill_not_proven':return {'status':'not_entered'}
    if limit is None or not all(isfinite(x) and x>0 for x in (rawopen,adv20,entry_adjusted_open,exit_adjusted_open)):
        return {'status':'unknown_exit'}
    lo,hi=limit
    if rawopen<lo-.005 or rawopen>hi+.005:return {'status':'outside_limit_unknown'}
    if not traded or not notice_ok or rawopen<=lo+.000001:return {'status':'blocked_exit'}
    execution=rawopen*(1-mul*cost.slip)
    if execution<lo:return {'status':'blocked_exit'}
    # Corporate-action adjusted return proxy; not exact share-based cash flow.
    gross_value=entry['shares']*(entry['price']/(1+mul*cost.slip))*(exit_adjusted_open/entry_adjusted_open)
    proceeds=gross_value*(1-mul*cost.slip)
    if proceeds>adv20*cost.participation:return {'status':'blocked_exit'}
    net=(proceeds-fee(proceeds,True,cost,mul)-entry['outlay'])/cost.allocated
    return {'status':'candidate_fill_not_proven','net_allocated':net,'gross_allocated':(gross_value-entry['shares']*entry['price']/(1+mul*cost.slip))/cost.allocated}

if __name__=='__main__':
 import unittest
 class T(unittest.TestCase):
    def test_half_up(self): self.assertEqual(regular_limit('sz.000001',date(2019,1,2),10.05,False),(9.05,11.06))
    def test_st(self): self.assertEqual(regular_limit('sz.000001',date(2019,1,2),10.,True),(9.5,10.5))
    def test_chinext_transition(self):
        self.assertEqual(regular_limit('sz.300001',date(2020,8,21),10.,False),(9.,11.))
        self.assertEqual(regular_limit('sz.300001',date(2020,8,24),10.,True),(8.,12.))
    def test_exception(self): self.assertIsNone(regular_limit('sh.600001',date(2020,1,1),10,False,True))
    def test_lot_budget(self):
        a=entry_order(10,(9,11),True,True,10_000_000);self.assertEqual(a['status'],'candidate_fill_not_proven');self.assertEqual(a['shares']%100,0);self.assertLessEqual(a['outlay'],50000)
    def test_limit(self): self.assertEqual(entry_order(11,(9,11),True,True,10_000_000)['status'],'no_fill')
    def test_adv(self): self.assertEqual(entry_order(10,(9,11),True,True,1_000_000)['status'],'no_fill')
    def test_exit_blocked(self):
        a=entry_order(10,(9,11),True,True,10_000_000)
        self.assertEqual(exit_order(9,(9,11),True,True,10_000_000,a,10,9)['status'],'blocked_exit')
    def test_cost(self):
        a=entry_order(10,(9,11),True,True,10_000_000)
        z=exit_order(10.5,(9,11),True,True,10_000_000,a,10,10.5)
        self.assertLess(z['net_allocated'],z['gross_allocated'])
    def test_unknown(self): self.assertEqual(entry_order(10,None,True,True,10_000_000)['status'],'unknown_entry')
 unittest.main(verbosity=2)
