# Qlib Data Parameters

由 AShare_Quant Pipeline 自动生成。

> 本文件只记录由实际数据决定、需要填写的参数。

## 1. Qlib 初始化

- URI: `C:\Users\却下水晶帘\Desktop\AKShare_Quant\Data\Qlib\pipeline\qfq\e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98`
- Region: `cn`

## 2. Qlib 数据获取

- 股票池: `custom_stock_pool`
- 股票数量: `100`
- 开始日期: `2016-12-01`
- 结束日期: `2026-12-01`
- 可用字段: `$amount, $amplitude, $change_amount, $change_pct, $close, $high, $low, $open, $turnover, $volume`

## 3. Qlib 数据处理器

- 股票池: `custom_stock_pool`
- 开始日期: `2016-12-01`
- 结束日期: `2026-12-01`

## 4. Qlib Dataset

| Segment | Start | End |
|---|---|---|
| Train | 2016-12-01 | 2020-03-27 |
| Valid | 2020-03-30 | 2023-07-27 |
| Test | 2023-07-28 | 2026-12-01 |

## 5. Alpha 因子

- 股票池: `custom_stock_pool`
- 数据开始: `2016-12-01`
- 数据结束: `2026-12-01`
- 拟合开始: `2016-12-01`
- 拟合结束: `2020-03-27`

## 6. Qlib 回测

- 开始日期: `2023-07-28`
- 结束日期: `2026-12-01`
- 基准指数: `SH000300`

## 7. 研究阶段划分

| 阶段 | 开始 | 结束 | 交易日 |
|---|---|---|---:|
| 因子挖掘 | 2016-12-01 | 2020-03-27 | 809 |
| 验证 | 2020-03-30 | 2023-07-27 | 809 |
| 样本外回测 | 2023-07-28 | 2026-12-01 | 810 |

## 8. 数据说明

- 数据层：`QFQ`
- 日历来源：`trading_calendar`
- Provider：`C:\Users\却下水晶帘\Desktop\AKShare_Quant\Data\Qlib\pipeline\qfq\e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98`
- 股票池代码数量：`100`

注意：自定义股票池需要在 Qlib 中建立对应的 instruments 定义。
本导出器只提供证券代码，不自动修改 Qlib Provider。
