# Strategy Research Package

Latest research engine: **v0.3.4**. See `README_v03.4.md` for the self-financing ledger and dynamic factor allocation data contract.

# AQCM Portfolio Turnover & Alpha Monetization v0.3.3

## 研究目标
将三个问题分开：
1. **信号层**：Ridge 预测在扣除组合约束前，是否对未来收益有横截面预测能力？
2. **组合层**：不同持有期限、权重构造方式如何改变毛收益与换手？
3. **成本层**：在佣金、印花税、过户费不变时，滑点变化如何影响净收益和盈亏平衡点？

## 新增实验

### A. Signal diagnostics
- 信号在 T 收盘形成。
- 假设在 T+1 收盘进入。
- 持有 h 个基准交易日后退出。
- 输出各期限 RankIC、Top/Bottom Quintile 收益、Top-minus-Bottom spread。
- 使用 Newey-West HAC 标准误、t 统计量和 95% 置信区间。
- Top-minus-Bottom 是预测能力诊断，不代表可直接做空的 A 股策略。

### B. Holding horizon
默认测试 H = 1, 2, 3, 5, 10, 15, 20 个交易日。
每个 H 都按相同 Top-K 等权组合规则、相同基准成本参数回测，只改变再平衡间隔。

### C. Trading cost sensitivity
默认测试单边滑点 0、2、5、10、15、20 bps。
佣金、最低佣金、过户费、卖出印花税保持不变。
输出每个持有期限的净收益与成本盈亏平衡滑点。盈亏平衡滑点只有在测试网格两端跨越零收益时才进行线性插值。

### D. Portfolio construction
在可用的 H=1、5、10、20 中比较：
- Equal weight
- Rank-linear weight（预测排名越高，权重线性越大）

本版不提供市值加权，因为没有要求输入点时点市值数据；不使用事后市值或当前市值替代历史市值。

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
`Research/PortfolioTurnover/v0.3.3/`

可自定义：
```powershell
--horizons "1,3,5,10,20" --slippage-bps "0,5,10,15,20"
```

## 输出文件
- `signal_diagnostics_daily.csv`
- `signal_diagnostics_summary.csv`
- `holding_horizon_comparison.csv`
- `cost_sensitivity.csv`
- `break_even_slippage.csv`
- `portfolio_construction_comparison.csv`
- `run_metadata.json`
- `holding_horizon/` 与 `portfolio_construction/` 下的逐日收益、持仓和交易日志。

## 解释边界
- 回测信号和执行时点按 T 收盘信号、T+1 收盘成交。
- 远期信号诊断从 T+1 收盘开始，避免将无法在 T 收盘后成交的 T->T+1 收益归入策略。
- 滑点敏感性只改变滑点，不改变其他费用。
- 当前为权重级近似模型，不模拟整手、精确股数、盘口深度、冲击成本曲线和完整公司行为现金账本。
- HAC 处理重叠期限导致的部分时间序列相关性；仍建议在正式论文中增加 block bootstrap、多重检验校正、子样本和市场状态稳健性检验。
