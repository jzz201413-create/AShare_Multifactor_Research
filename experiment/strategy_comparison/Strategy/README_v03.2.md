# AQCM Portfolio Turnover & Alpha Decay v0.3.2

本版基于 v0.3.1 的固定股票池和交易执行框架，针对上一轮实证审查发现的问题进行修订。

## v0.3.2 修订
1. **基准起点对齐**：策略与沪深300基准均从首个执行日收盘开始计量；首个组合观察日基准收益设为0，不再计入建仓前的基准收益。
2. **换手率口径修正**：单边换手率定义为 `max(实际买入权重, 实际卖出权重)`，等价于包含现金腿的半 L1 口径。首次由100%现金转为100%股票时，换手率为100%，不再错误记为50%。
3. **D策略阈值敏感性**：默认运行10%、20%、30%、40%、50%、60%六档阈值，输出六组独立结果，不再只测试单一20%阈值。
4. **Alpha Decay HAC推断**：按期限计算 Newey-West HAC 标准误、t统计量和95%置信区间。HAC滞后阶数至少为 `horizon-1`，以应对远期收益重叠。
5. **衰减拟合诊断**：输出 log(IC) 对 horizon 的斜率、截距、R²、拟合期限数量；若斜率非负，明确标记 `no_decay_slope`，不再只输出一个 NaN 半衰期。

## 运行

```powershell
python Research/FactorMining/Strategy/strategy/v03_turnover_experiment.py `
  --predictions Research/FactorMining/MultiFactor_Models/Ridge/ridge_test_predictions.csv `
  --universe representative_100.csv `
  --benchmark Data/Benchmark/Raw/SH000300.csv `
  --start 2025-01-02 `
  --end 2026-11-25
```

默认输出：
`Research/PortfolioTurnover/v0.3.2/`

如果只想运行单一阈值：
```powershell
--turnover-thresholds "" --turnover-trigger 0.20
```

## 输出
- 每个策略目录：`daily_returns.csv`、`daily_holdings.csv`、`trade_log.csv`、`performance_metrics.csv`
- 根目录：`strategy_comparison.csv`、`alpha_decay_daily.csv`、`alpha_decay_summary.csv`、`run_metadata.json`

## 研究口径
- 信号 T 收盘后形成，T+1 收盘执行；持仓收益按相邻市场交易日 QFQ close-to-close 计算。
- Raw close 是执行参考价；费用按权重变化估算。
- 涨跌停判断是 OHLC 平盘与涨跌幅阈值启发式，不是交易所级撮合模拟。
- 仍为权重级近似模型，不包含整手、精确股数、盘口成交和完整公司行为现金账本。
- Newey-West HAC 处理 IC 时间序列自相关及重叠期限问题，但不替代更完整的稳健性检验；建议另做区块 bootstrap、子样本和不同市场状态检验。
