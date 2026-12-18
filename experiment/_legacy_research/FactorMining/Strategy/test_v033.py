import importlib.util, pathlib, sys, numpy as np, pandas as pd
root = pathlib.Path(__file__).parent
script = root / "strategy" / "v03_turnover_experiment.py"
sys.path.insert(0, str(script.parent))
spec = importlib.util.spec_from_file_location("v033", script)
mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

def test_rank_linear_weights_sum_to_one():
    cfg = mod.Config("2025-01-01", "2025-12-31", top_k=4)
    w = mod._target_weights(["A","B","C","D","E"], {}, "top", cfg, "rank_linear")
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert w["A"] > w["B"] > w["C"] > w["D"]

def test_equal_weights_sum_to_one():
    cfg = mod.Config("2025-01-01", "2025-12-31", top_k=4)
    w = mod._target_weights(["A","B","C","D","E"], {}, "top", cfg, "equal")
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert len(set(round(v, 12) for v in w.values())) == 1

def test_hac_constant_series():
    se, t, n = mod.newey_west_mean([0.01] * 40, 5)
    assert n == 40 and se == 0 and np.isnan(t)

def test_signal_entry_is_next_session():
    dates = pd.bdate_range("2025-01-01", periods=8)
    pred = pd.DataFrame({"date":[dates[0]]*25, "symbol":[f"S{i:02d}" for i in range(25)],
                         "prediction":np.arange(25,0,-1)})
    panels = {}
    for i in range(25):
        panels[f"S{i:02d}"] = pd.DataFrame({"close":[100,101,102,103,104,105,106,107]},
                                            index=dates)
    daily, summary = mod.signal_portfolio_diagnostics(pred, panels, dates, horizons=(1,2))
    assert not daily.empty
    assert daily.iloc[0].entry_date == dates[1]
    assert daily.iloc[0].exit_date == dates[2]

if __name__ == "__main__":
    test_rank_linear_weights_sum_to_one()
    test_equal_weights_sum_to_one()
    test_hac_constant_series()
    test_signal_entry_is_next_session()
    print("v0.3.3 unit tests: PASS")
