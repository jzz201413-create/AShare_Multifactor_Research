# AQCM Strategy Experiment v0.4.0 — Four-model comparison

This is an additive release. It retains the v0.3.4 engine and adds a unified experiment for Ridge, ElasticNet, RandomForest and LightGBM. The original prediction files are read-only.

## 1. Files to install

Copy the files in this patch while preserving their relative paths into the existing `Strategy` directory:

- `strategy/v03_turnover_experiment.py` (updated accounting diagnostics)
- `strategy/v040_multimodel_experiment.py` (new runner)
- `test_v040.py` (new tests)

## 2. Run from the quant project root

PowerShell example (adjust prediction paths if your folders differ):

```powershell
python Research/FactorMining/Strategy/strategy/v040_multimodel_experiment.py `
  --ridge Research/FactorMining/MultiFactor_Models/Ridge/ridge_test_predictions.csv `
  --elasticnet Research/FactorMining/MultiFactor_Models/ElasticNet/elasticnet_test_predictions.csv `
  --randomforest Research/FactorMining/MultiFactor_Models/RandomForest/random_forest_test_predictions.csv `
  --lightgbm Research/FactorMining/MultiFactor_Models/LightGBM/lightgbm_test_predictions.csv `
  --universe representative_100.csv `
  --benchmark Data/Benchmark/Raw/SH000300.csv `
  --start 2025-01-02 --end 2026-11-25 `
  --output Research/FactorMining/Strategy/Results/v0.4.0
```

The four prediction path examples must be checked against the actual filenames in your repository. Each CSV must have `datetime`, `instrument`, `prediction` columns, as required by the existing loader.

Optional experiment controls:

```powershell
--top-ks 10,20,30,50 --horizons 1,2,3,5,10,15,20 `
--weightings equal,rank_linear --slippage-bps 0,2,5,10,15,20 `
--baseline-slippage-bps 10
```

`--save-all-details` writes daily returns, holdings and trade logs for every grid run and can create a large output tree. By default, all grid runs get daily return files, while the descriptive in-grid winner for each model gets daily returns, holdings and trade logs.

## 3. Fairness and interpretation

- Main comparison uses the exact intersection of `(date, symbol)` rows present in all four model prediction files, then removes securities without both Raw and QFQ price panels. This avoids comparing models on different coverage.
- Every model receives the same Top-K, holding horizon, weighting, baseline costs, benchmark and capital grid.
- Cost sensitivity is run at Top-20 (or the smallest configured Top-K if 20 is not in the grid), equal-weighted, across every configured horizon.
- `model_comparison.csv` is the maximum-Sharpe row within each model's tested grid. It is descriptive only and is not an unbiased out-of-sample estimate; use `strategy_comparison.csv` and `model_grid_robustness.csv` as the main cross-model evidence.
- Execution remains: signal after T close; rebalance at T+1 close; holding horizon measured in benchmark sessions after entry.
- Portfolio accounting remains synthetic QFQ adjusted units, not literal A-share board-lot execution or full corporate-action accounting.
- The gross NAV ledger is independently accumulated from gross P&L; net NAV includes estimated transaction costs. One-way turnover is `(buy_notional + sell_notional) / (2 * pre-trade marked NAV)`.

## 4. Outputs

- `common_sample_audit.csv`: shared sample coverage by model.
- `strategy_comparison.csv`: all Top-K × horizon × weighting portfolio results.
- `model_grid_robustness.csv`: median/grid-wide model performance.
- `model_comparison.csv`: descriptive in-grid winner per model.
- `cost_sensitivity.csv`: net performance across slippage assumptions.
- `signal_diagnostics_comparison.csv`: predictive RankIC and top-minus-bottom spread diagnostics.
- Per-model `grid_daily/` and `selected_grid_winner/` folders.
- `run_metadata.json`: sample, assumptions and configuration audit.

## 5. Tests

From the `Strategy` directory:

```powershell
python -m unittest test_v040.py -v
python -m py_compile strategy/*.py test_v040.py
```
