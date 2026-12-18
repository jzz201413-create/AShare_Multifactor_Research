# Strategy v0.3.4 — Self-Financing Backtest & Dynamic Factor Allocation

## What changed
1. Replaced the prior weight-only portfolio ledger with explicit cash and adjusted-unit accounting.
2. Every fill records units, QFQ reference close, notional, fee components and cash flow.
3. Buy quantity is constrained by cash **including** minimum commission, transfer fee and slippage.
4. Costs are debited from cash once; NAV is recomputed as cash + marked position value.
5. Added accounting invariants and reconciliation metrics.
6. Added `dynamic_factor_allocator.py`, a lagged-IC dynamic factor weighting component.

## Price/accounting convention
The simulator uses QFQ closes consistently for execution reference and mark-to-market. Position quantities are therefore **synthetic adjusted units**, not literal exchange share lots. This avoids mixing raw prices with adjusted returns and keeps the ledger internally self-financing. It does not claim exchange-grade corporate-action cash accounting or lot-size execution. Raw OHLC/change_pct remains used only for the conservative limit-lock heuristic.

## Dynamic factor allocator data contract
The existing Ridge prediction file has one aggregate `prediction` per symbol/date. It does not contain factor-level forecasts, so dynamic factor allocation cannot be empirically run from that file alone.

To run the allocator, provide:
- `factor_predictions.csv`: `date,symbol,factor,prediction`
- `factor_history.csv`: `signal_date,label_date,symbol,factor,prediction,forward_return`

`label_date` is when the forward outcome became observable. The allocator only uses rows with `label_date < asof_date`. It estimates factor-specific rolling cross-sectional RankIC, shrinks noisy estimates, and produces signed factor weights. Output can be passed to the existing strategy runner as `date,symbol,prediction`.

Example:
```python
from strategy.dynamic_factor_allocator import build_dynamic_predictions
import pandas as pd

factor_predictions = pd.read_csv("factor_predictions.csv")
factor_history = pd.read_csv("factor_history.csv")
combined, factor_weight_log = build_dynamic_predictions(
    factor_predictions, factor_history,
    lookback_sessions=60, min_observations=20,
    max_weight=0.35, shrinkage=0.50
)
combined.to_csv("dynamic_factor_predictions.csv", index=False)
factor_weight_log.to_csv("dynamic_factor_weight_log.csv", index=False)
```

## Run the v0.3.3 research suite on the existing data
The CLI and existing output suite are retained. Example:
```powershell
python strategy/v03_turnover_experiment.py `
  --predictions Research/FactorMining/MultiFactor_Models/Ridge/ridge_test_predictions.csv `
  --universe representative_100.csv `
  --benchmark Data/Benchmark/Raw/SH000300.csv `
  --start 2025-01-03 --end 2026-11-27 `
  --raw-dir Data/Raw/Stock_Daily `
  --qfq-dir Data/QFQ/Stock_Daily `
  --output Research/PortfolioTurnover/v0.3.4
```

## Validation
Run:
```powershell
python test_v034.py
```
The tests cover fee-aware affordability, cash/NAV reconciliation, cost-log reconciliation, and strict label-date anti-lookahead behavior.

## Interpretation
The dynamic allocator is an experimental extension, not an automatic improvement. It requires genuinely factor-level forecasts and realized forward labels. It must be compared against the frozen Ridge baseline on identical dates, universe, costs and execution rules, with a walk-forward or untouched out-of-sample period.
