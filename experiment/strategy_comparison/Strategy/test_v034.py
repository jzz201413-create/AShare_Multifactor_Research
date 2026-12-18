import importlib.util, pathlib, sys
import numpy as np
import pandas as pd

root = pathlib.Path(__file__).parent
script = root / "strategy" / "v03_turnover_experiment.py"
sys.path.insert(0, str(script.parent))
spec = importlib.util.spec_from_file_location("v034", script)
mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

def test_fee_affordability_never_overdraws_cash():
    cfg = mod.Config("2025-01-01", "2025-12-31")
    q = mod._max_affordable_buy_quantity(1000.0, 1000.0, 10.0, cfg)
    fee = mod._fee_components(q * 10.0, "BUY", cfg)["total"]
    assert q * 10.0 + fee <= 1000.0 + 1e-5

def test_self_financing_reconciliation_synthetic():
    dates = pd.bdate_range("2025-01-02", periods=12)
    symbols = ["A", "B", "C", "D"]
    pred_rows = []
    for d in dates[:-1]:
        for i, s in enumerate(symbols):
            pred_rows.append({"date": d, "symbol": s, "prediction": 4-i})
    predictions = pd.DataFrame(pred_rows)
    qfq, raw = {}, {}
    for i, s in enumerate(symbols):
        px = 10.0 + i + np.arange(len(dates))*0.08
        qfq[s] = pd.DataFrame({"close": px}, index=dates)
        raw[s] = pd.DataFrame({"open": px, "high": px+0.1, "low": px-0.1,
                               "close": px, "change_pct": np.zeros(len(dates))}, index=dates)
    benchmark = pd.Series(100 + np.arange(len(dates))*0.2, index=dates)
    cfg = mod.Config(str(dates[0].date()), str(dates[-3].date()),
                     initial_capital=100000, top_k=2, weekly_step=2,
                     commission_rate=0.0003, minimum_commission=5,
                     transfer_fee_rate=0.00001, stamp_duty_rate=0.0005,
                     slippage_rate=0.001)
    metrics, daily, holdings, trades = mod.run_strategy(
        "synthetic", "weekly", predictions, raw, qfq, benchmark, cfg)
    assert metrics["cash_never_negative"]
    assert metrics["portfolio_weight_never_over_one"]
    assert metrics["max_abs_accounting_error"] < 1e-7
    assert np.all(daily.cash >= -1e-5)
    filled = trades[trades.status == "FILLED"]
    assert np.isclose(filled.total.sum(), daily.estimated_cost.sum(), atol=1e-5)

def test_dynamic_factor_allocator_has_no_label_leakage():
    from strategy.dynamic_factor_allocator import estimate_factor_weights
    rows = []
    days = pd.bdate_range("2025-01-01", periods=35)
    for d in days:
        label = d + pd.Timedelta(days=1)
        for j in range(20):
            rows.append({"signal_date": d, "label_date": label, "symbol": f"S{j}",
                         "factor": "f1", "prediction": j,
                         "forward_return": j/1000})
    hist = pd.DataFrame(rows)
    w = estimate_factor_weights(hist, days[-1], lookback_sessions=60, min_observations=20)
    assert not w.empty
    # A future label must not change weights as of an earlier date.
    hist2 = pd.concat([hist, pd.DataFrame([{
        "signal_date": days[-1], "label_date": days[-1] + pd.Timedelta(days=5),
        "symbol": f"S{j}", "factor": "f2", "prediction": j,
        "forward_return": -j/1000} for j in range(20)])], ignore_index=True)
    w2 = estimate_factor_weights(hist2, days[-1], lookback_sessions=60, min_observations=20)
    assert set(w.factor) == set(w2.factor)

if __name__ == "__main__":
    test_fee_affordability_never_overdraws_cash()
    test_self_financing_reconciliation_synthetic()
    test_dynamic_factor_allocator_has_no_label_leakage()
    print("v0.3.4 tests: PASS")
