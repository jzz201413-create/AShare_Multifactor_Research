import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'strategy'))
import v03_turnover_experiment as engine

class V040Tests(unittest.TestCase):
    def test_common_sample_intersection(self):
        a={(pd.Timestamp('2025-01-02'),'000001'),(pd.Timestamp('2025-01-02'),'000002')}
        b={(pd.Timestamp('2025-01-02'),'000001'),(pd.Timestamp('2025-01-03'),'000002')}
        c={(pd.Timestamp('2025-01-02'),'000001'),(pd.Timestamp('2025-01-02'),'000003')}
        self.assertEqual(a & b & c,{(pd.Timestamp('2025-01-02'),'000001')})

    def test_backtest_ledger_and_turnover(self):
        dates=pd.date_range('2025-01-02',periods=5,freq='B')
        codes=['000001','000002','000003']
        qfq={}; raw={}
        for j,code in enumerate(codes):
            close=np.array([10+j,10.1+j,10.2+j,10.3+j,10.4+j],float)
            panel=pd.DataFrame({'open':close,'high':close+0.1,'low':close-0.1,'close':close,'change_pct':1.0},index=dates)
            qfq[code]=panel.copy(); raw[code]=panel.copy()
        pred=pd.DataFrame([
            {'date':dates[0],'symbol':c,'prediction':3-i} for i,c in enumerate(codes)
        ]+[
            {'date':dates[1],'symbol':c,'prediction':3-i} for i,c in enumerate(codes)
        ])
        benchmark=pd.Series([100,101,102,103,104],index=dates)
        cfg=engine.Config(str(dates[0].date()),str(dates[3].date()),initial_capital=100000,top_k=2)
        cfg.weekly_step=1; cfg.slippage_rate=0.0; cfg.commission_rate=0.0; cfg.minimum_commission=0.0; cfg.transfer_fee_rate=0.0; cfg.stamp_duty_rate=0.0
        metrics,daily,holdings,trades=engine.run_strategy('test','weekly',pred,raw,qfq,benchmark,cfg)
        self.assertTrue((daily.cash>=-1e-5).all())
        self.assertLess(metrics['max_abs_accounting_error'],1e-5)
        expected=cfg.initial_capital+daily.gross_pnl_before_cost.cumsum()
        np.testing.assert_allclose(daily.gross_nav,expected)
        pretrade_nav=daily.nav.shift(1).fillna(cfg.initial_capital)+daily.gross_pnl_before_cost
        expected_turnover=(daily.buy_notional+daily.sell_notional)/(2*np.maximum(1e-12,pretrade_nav))
        # The denominator is marked NAV immediately before orders execute.
        np.testing.assert_allclose(daily.turnover_one_way,expected_turnover,rtol=1e-6,atol=1e-8)

if __name__=='__main__': unittest.main()
