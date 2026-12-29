"""Forward-only feature states. Synthetic unit tests, NOT strategy results."""
from dataclasses import dataclass
from statistics import median
from math import isfinite

@dataclass(frozen=True)
class Bar:
    close:float
    high:float
    low:float
    volume:float
    traded:bool=True

def complete(b):
    return b.traded and all(isfinite(x) and x>0 for x in (b.close,b.high,b.low,b.volume)) and b.low<=b.close<=b.high

def signal(bars):
    """Bars aligned to exchange calendar. No access past t; no future labels.
    Returns (t, state, breakout index or None). Each active setup expires after 10 sessions.
    Prior 60 days must all be complete. One event per 20 sessions per stock.
    """
    active=None
    last_event=-10000
    out=[]
    for t,b in enumerate(bars):
        if active is not None:
            bt,B,M,v=active
            age=t-bt
            if age>10:
                active=None
            elif complete(b):
                M=max(M,b.close)
                active=(bt,B,M,v)
                r=(M-b.close)/(M-B) if M>B else -1
                if b.close<=B:
                    active=None
                elif 1<=age<=10 and .40-1e-10<=r<=.50+1e-10 and b.volume<=.8*v and t-last_event>=20:
                    out.append((t,'pullback',bt));last_event=t;active=None
                    continue
        if active is not None or t<60 or t-last_event<20 or not complete(b):
            continue
        prev=bars[t-60:t]
        if not all(complete(x) for x in prev):
            continue
        B=max(x.close for x in prev)
        if max(x.high for x in prev)/min(x.low for x in prev)>1.25:
            continue
        if b.close>=B*1.02-1e-10 and b.volume>=1.5*median(x.volume for x in prev[-20:]):
            active=(t,B,b.close,b.volume)
            out.append((t,'breakout',t))
        else:
            out.append((t,'consolidation',None))
    return out

if __name__=='__main__':
    import unittest
    def b(c,v=100,trade=True):
        return Bar(c,c*1.005,c*.995,v,trade)
    def base():
        return [b(10) for _ in range(60)]
    def event(x):
        return [z for z in signal(x) if z[1]=='pullback']
    class TestSignal(unittest.TestCase):
        def test_confirm(self):
            self.assertEqual(event(base()+[b(10.2,200),b(11.2,150),b(10.66,120)]),[(62,'pullback',60)])
        def test_volume_fail(self):
            self.assertEqual(event(base()+[b(10.2,200),b(11.2,150),b(10.66,161)]),[])
        def test_no_breakout(self):
            self.assertEqual(event(base()+[b(10.1,200),b(10.0,120)]),[])
        def test_incomplete_window(self):
            a=base();a[9]=b(10,trade=False)
            self.assertFalse(any(z[1]=='breakout' for z in signal(a+[b(10.2,200)])))
        def test_range_reject(self):
            a=base();a[8]=b(8)
            self.assertFalse(any(z[1]=='breakout' for z in signal(a+[b(10.2,200)])))
        def test_boundary(self):
            for c in (10.60,10.72):
                self.assertEqual(len(event(base()+[b(10.2,200),b(11.2,150),b(c,160)])),1)
        def test_below_base(self):
            self.assertEqual(event(base()+[b(10.2,200),b(11.2,150),b(9.9,120)]),[])
        def test_prefix_invariance(self):
            a=base()+[b(10.2,200),b(11.2,150),b(10.66,120)]
            longer=a+[b(20,900),b(8,400),b(40,1000)]*30
            self.assertEqual(signal(a),[z for z in signal(longer) if z[0]<len(a)])
        def test_expiry_calendar(self):
            a=base()+[b(10.2,200),b(11.2,150)]+[b(11.2,150,False)]*9+[b(10.66,120)]
            self.assertEqual(event(a),[])
        def test_cooldown(self):
            a=base()+[b(10.2,200),b(11.2,150),b(10.66,120),b(11.5,250),b(12.2,200),b(11.842,120)]
            self.assertEqual(len(event(a)),1)
    unittest.main(verbosity=2)
