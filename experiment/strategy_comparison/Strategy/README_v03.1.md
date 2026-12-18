# AQCM Portfolio Turnover & Alpha Decay v0.3.1

本版是独立于 v0.1 的实验脚本修订，不覆盖 v0.1 回测模块。

## 修订内容
- 股票池唯一来源为 `representative_100.csv`；Ridge 预测仅作为信号。
- 交易日历仅采用沪深300基准交易日历，不再对行情日期取并集。
- 周频再平衡按市场交易日计数。
- 卖单先执行；受阻卖单保留原仓并占用资金；买单只使用实际剩余现金。
- 删除隐式权重归一化，输出组合权重和、现金权重、受阻订单审计。
- Alpha Decay 对所有股票使用共同市场交易日 horizon；停牌/缺失观测按 horizon 排除，并输出截面数量。
- 交易成本与 v0.1 `config.py` 默认值保持一致：佣金 3 bps、最低佣金 5 元、过户费 0.1 bps、印花税 5 bps（卖出）、滑点 10 bps。
- 元数据记录股票池覆盖、行情覆盖、成本、日历和会计模型边界。

## 运行
从项目根目录运行：

```powershell
python Research/FactorMining/Strategy/strategy/v03_turnover_experiment.py `
  --predictions Research/FactorMining/MultiFactor_Models/Ridge/ridge_test_predictions.csv `
  --universe representative_100.csv `
  --benchmark Data/Benchmark/Raw/SH000300.csv `
  --start 2025-01-02 `
  --end 2026-11-25
```

如脚本作为 package 模块执行，也支持相对导入。

## 重要口径
- T 日收盘后信号，T+1 日收盘调仓。
- 持仓收益按相邻基准交易日 QFQ close-to-close 计算。
- 成交参考价为 Raw close，费用按权重变化估算。
- 涨跌停限制仅为 OHLC 平盘与涨跌幅阈值启发式识别。
- 仍然是权重级近似模型，不是逐笔股数、整手、盘口撮合或公司行为现金账本。
- 回测结果需先审计 `run_metadata.json`、`trade_log.csv`、`daily_returns.csv` 的权重和、成本及缺失覆盖，再作策略结论。
