# AShare Multifactor Research

### Machine Learning-Based Multifactor Modeling and Empirical Strategy Research in the Chinese A-Share Market

This project investigates the predictive power of machine learning-based multifactor models in the Chinese A-share equity market.

Using the Qlib Alpha158 factor library as the initial feature universe, the project implements and evaluates four machine learning approaches: Ridge Regression, ElasticNet, Random Forest, and LightGBM.

The research pipeline covers factor analysis, model training, cross-sectional prediction evaluation, portfolio construction, and transaction-cost-aware backtesting.

**Research status:** Empirical research and strategy validation in progress.

---

## 1. Research Objectives

The primary objective is to investigate whether machine learning models can extract economically meaningful cross-sectional return-predictive signals from technical and price-volume factors in the Chinese A-share market.

The project focuses on three questions:

1. How much predictive information is contained in the Alpha158 factor universe?
2. How do different machine learning models compare in extracting cross-sectional return signals?
3. Can the resulting predictions be translated into robust portfolio strategies after accounting for transaction costs and trading constraints?

Rather than assuming that predictive performance necessarily leads to profitable trading strategies, this project evaluates prediction quality and portfolio performance separately.

## 2. Research Framework

The research pipeline consists of five major stages:

```text
Market Data
    |
    v
Qlib Alpha158 Features
    |
    v
Factor Analysis
    |
    v
Machine Learning Models
    |
    v
Cross-sectional Predictions
    |
    v
Portfolio Construction
    |
    v
Backtesting and Evaluation
```

## 3. Factor Universe

The initial feature universe is based on Qlib Alpha158, which contains 158 technical factors derived primarily from historical price and volume information.

Factor evaluation includes:

- Information Coefficient (IC)
- Rank Information Coefficient (RankIC)
- Factor correlation analysis
- Cross-sectional predictive performance
- Factor stability analysis

## 4. Machine Learning Models

Four models are implemented and evaluated under a common research framework.

| Model | Methodological Focus |
|---|---|
| Ridge Regression | Linear multifactor modeling with L2 regularization |
| ElasticNet | Sparse factor selection with combined L1 and L2 regularization |
| Random Forest | Nonlinear relationships and feature interactions |
| LightGBM | Gradient boosting and nonlinear feature modeling |

The models are evaluated using common prediction samples to improve the comparability of experimental results.

## 5. Prediction Evaluation

Model evaluation focuses on cross-sectional predictive performance.

The main evaluation metrics include:

- Mean RankIC
- RankIC Information Ratio
- RankIC Positive Ratio
- Quantile Portfolio Returns
- Long-Short Spread

Prediction performance is analyzed separately from realized portfolio performance.

## 6. Portfolio Construction and Backtesting

Model predictions are converted into portfolio signals and evaluated under a unified backtesting framework.

The experiments investigate:

- Top-K stock selection
- Different holding periods
- Equal-weight and rank-based weighting
- Transaction costs and slippage
- Portfolio turnover
- Cumulative returns
- Sharpe ratio
- Maximum drawdown

The backtesting framework also records daily portfolio holdings, transactions, cash balances, and NAV changes.

## 7. Preliminary Findings

The initial model comparison indicates differences in predictive performance across the four approaches.

Ridge Regression currently exhibits relatively stronger RankIC performance among the tested models, while ElasticNet, Random Forest, and LightGBM show weaker or less consistent results under the current feature and modeling setup.

The first round of portfolio experiments also indicates that stronger predictive performance does not necessarily translate into consistently profitable strategies.

These findings are preliminary and remain subject to further validation, including missing-price valuation audits, transaction accounting checks, and out-of-sample robustness analysis.

No claim of a consistently profitable trading strategy is made at this stage.

## 8. Data and Reproducibility

The research uses historical Chinese A-share market data and Qlib-compatible factor datasets.

Raw market data and large intermediate datasets are not included in this repository.

To reproduce the experiments, users need to:

1. Obtain the required market data.
2. Prepare the corresponding Qlib-compatible dataset.
3. Configure the data paths and experiment parameters.
4. Execute the factor analysis and model training scripts.
5. Run the portfolio backtesting experiments.

Data schemas, configuration examples, and experiment protocols are documented separately.

## 9. Repository Structure

```text
configs/       Experiment configurations
docs/          Research methodology and documentation
src/           Reusable research modules
experiments/   Model and strategy experiments
results/       Selected empirical results
tests/         Automated tests
```

## 10. Limitations

The current research has several limitations:

- Alpha158 primarily captures price-volume information.
- The predictive performance of the tested models remains limited.
- Financial market non-stationarity may affect model generalization.
- Backtesting results are sensitive to transaction costs and portfolio construction.
- Further validation is required to establish robust out-of-sample performance.

Future research may investigate alternative information sources, including liquidity, capital flows, market sentiment, institutional behavior, and market microstructure.

## 11. Future Research Directions

Potential extensions include:

- Alternative factor engineering beyond Alpha158
- Rolling-window model training
- Market regime-dependent prediction
- Factor interaction and nonlinear modeling
- Liquidity and transaction-cost-aware portfolio construction
- Incremental predictive information from alternative data sources
- Factor crowding and alpha decay analysis

## 12. Disclaimer

This repository is intended for academic and quantitative research purposes only.

The experimental results do not constitute investment advice or a recommendation to trade any security.

---

**Author:** Jiang Zizhou

**Research Area:** Quantitative Finance, Machine Learning, Empirical Asset Pricing

**License:** MIT
