# AShare Multifactor Research

A Python research repository for empirical quantitative research on China A-share equities. The codebase is organized around market-data handling, factor research, multi-factor prediction models, portfolio construction, backtesting, and experiment evaluation.

> **Research code, not an investment product.** Results are dependent on data quality, universe construction, execution assumptions, transaction-cost settings, and sample period. Historical backtest performance does not establish future performance.

## Research scope

The repository currently contains research assets and code for:

- A-share market data processing and data-quality workflows.
- Alpha158 factor analysis, including cross-sectional IC / RankIC diagnostics.
- Multi-factor prediction models: Ridge, ElasticNet, Random Forest, and LightGBM.
- Portfolio strategy experiments, including top-K selection, holding-period comparisons, weighting schemes, turnover, and transaction-cost sensitivity.
- Comparative evaluation across models under shared experiment settings.

The presence of a script or result file does not imply that every experiment is production-ready or independently validated. Refer to each experiment's own documentation and metadata for its exact sample, assumptions, and status.

## Experimental Research Directions

Beyond conventional static multi-factor modeling, this project also explores adaptive and dynamic factor modeling.

Experimental research includes:

- **Adaptive Factor Selection:** Walk-forward selection based on previously realized forecasting errors.
- **Dynamic Factor Forecasting:** Evaluation of AR(1), momentum, and mean-reversion forecasting approaches.
- **Factor Timing:** Exploration of time-varying factor effectiveness and adaptive allocation mechanisms.
- **Model Comparison:** Evaluation of adaptive approaches against static benchmarks using out-of-sample forecasting metrics.

These components remain experimental. Preliminary results have not consistently demonstrated improvements over static benchmarks. Further investigation is required before considering them validated investment strategies.

## Latest research archive (2026-12-29)

**Evening close:** [Completed batches 05–06](results/2026-12-29-evening/README.md) — fixed NNLS rebalancing frequency and breakout/pullback matched-event studies; neither confirms alpha. Aggregate tables, frozen settings and portable research kernels are included. The morning archive below remains a historical checkpoint.

[Micro/small-cap A-share experiments — batches 03–05](results/2026-12-29/README.md): frozen 200-stock CSI1000 ETF lower-weight and industry-matched size/liquidity pools, factor and model comparisons, validation rejection and cost-sensitive out-of-sample diagnostics, plus an unfinished preregistered frequency study. **No robust alpha was confirmed.** The curated publication includes aggregate research outputs and reproducibility metadata only; raw market data remains local.

## Repository layout

```text
.
├── configs/                 # Research and universe configuration
├── docs/                    # Methodology, notes, and project documentation
├── experiment/
│   ├── alpha158_analysis/    # Single-factor / Alpha158 analysis
│   ├── multifactor_models/  # Multi-factor model experiments
│   └── strategy_comparison/ # Portfolio and strategy experiments
├── src/
│   ├── ashare_research/      # Core research package
│   ├── backtesting/          # Backtesting components
│   ├── data/                 # Data interfaces and processing
│   ├── evaluation/           # Evaluation utilities
│   ├── factors/              # Factor definitions and transformations
│   ├── models/               # Model implementations
│   └── portfolio/            # Portfolio construction and allocation
├── results/                  # Curated, reproducible result summaries
└── tests/                    # Automated tests
```

Some legacy research material may be retained under explicitly named legacy/archive directories. Such material is preserved for traceability and should not automatically be treated as part of the current research pipeline.

## Environment

- Python: **3.12**
- Recommended: a dedicated virtual environment.
- The Qlib-based Alpha158 workflow requires a separately prepared Qlib data provider. Market data and provider files are not bundled with this repository.

Create and activate an environment on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For editable installation:

```powershell
pip install -e ".[all]"
```

If Qlib installation fails on your platform, install and validate the core dependencies first, then configure Qlib separately according to the Qlib installation instructions and the local provider setup.

## Data and configuration

Large market-data files, local databases, trained model binaries, caches, and generated experiment outputs are intentionally excluded from ordinary Git commits by `.gitignore`.

Expected local data paths and provider locations should be configured through project configuration files or environment-specific settings. Do not commit credentials, personal absolute paths, API keys, or private data.

Before running an experiment, verify:

1. The configured stock universe and benchmark cover the intended sample.
2. The market-data adjustment convention is consistent across features, labels, and returns.
3. The Qlib provider (if used) is available and points to the intended dataset.
4. Training, validation, and test periods are time-ordered and leakage controls are applied.
5. Transaction costs, turnover, execution timing, and portfolio accounting assumptions are documented.

## Running tests

```powershell
pytest
```

Run a specific experiment test, for example:

```powershell
pytest experiment/strategy_comparison/Strategy/test_v040.py -q
```

Test paths may need adjustment if the experiment directory is reorganized during ongoing development.

## Reproducibility

For each published experiment, retain:

- A configuration snapshot.
- Data source and data-version information.
- Universe and benchmark definitions.
- Train / validation / test date ranges.
- Random seeds and model parameters.
- Transaction-cost and execution assumptions.
- A machine-readable run manifest and concise result tables.

Do not rely on a result CSV alone to establish reproducibility.

## License

The source code is released under the MIT License. This license does not grant rights to third-party datasets, vendor content, exchange data, or other materials that may have separate terms of use. See [LICENSE](LICENSE).

## Disclaimer

This repository is intended for academic and methodological research. It does not provide investment advice, a recommendation to trade, or a guarantee of profitability. The authors make no warranty regarding data completeness, code fitness, or research outcomes.

## Archived machine-learning experiments (2026-12-30)

[Research archive: JEPA, representation geometry, tutoring and SADL](results/2026-12-30-ml-archive/README.md). Experimental branch only; no validated trading alpha is claimed.
