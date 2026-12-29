# A-share micro/small-cap research — 2026-12-29 (morning checkpoint)

This is a curated archive of research batches 03–05, completed or stopped on 29 December 2026 (UTC+8). The historical experiments used the frozen local Quant_Platform engine, not a newly run version of this repository. **No robust, tradeable alpha has been established.** No live trades were placed.

## Batch index

| Batch | Design | Status | Main result |
|---|---|---|---|
| [03](03_2026-12-29_CSI1000_LowWeight_200/) | 200 fixed lower-weight CSI1000 ETF holdings | Completed, test rejected | Ridge: validation net +40.69%; frozen historical 2026 test net −33.01%, CSI1000 price index −20.14%; 2× costs net −37.79%. |
| [04](04_2026-12-29_Ashare_MicroSmall_Liquidity_200/) | 200 names, four industry-matched micro/small × high/low-liquidity groups | Completed, no validation candidate | 0/32 policies passed validation; fixed historical liquidity contrast inconclusive (main 2× cost / zero-recovery annualized spread +0.66 pp; 95% CI −25.60 to +26.67 pp). |
| [05](05_2026-12-29_Ashare_MicroSmall_Frequency_200/) | New point-in-time formation, preregistered 10- vs 20-session rebalancing contrast | Incomplete formation | 34/61 formation snapshots archived; 27 outstanding; no final stock pool, post-formation returns or model result. |

**中文摘要：** 第03批完成但样本外收益不达标；第04批32组策略验证均失败，固定四组对照的流动性效应置信区间跨零；第05批仅完成形成前数据的部分采集，尚未冻结股票池或运行模型。负结果及未完成实验一并保留，不把正IC、正毛收益或某次历史子组正收益视为可交易Alpha。

## 03 — independent fixed pool; lower ETF weights

The 512100 ETF annual report disclosed a full index investment list as of 2023-12-31, published 2024-03-30. Select ranks 501–1000 by *disclosed ETF investment value*, exclude batch 02 names, then draw 200 symbols from the eligible sorted list with the fixed Python random seed 20261229. This is a lower ETF-weight proxy, **not a direct float-cap or actual CSI1000 membership claim at later dates**. The original list is fingerprinted and the researcher-selected public identifiers are published. No retroactive replacement of suspended, delisted, or losing stocks is permitted. Batch 02 is the preceding CSI2000 ETF proxy experiment (28 December), not today's new result.

Daily raw and QFQ history spans 2023-12-01 to 2026-12-18. All 200 were collected; 147,257 rows each in raw and QFQ, 177 suspension-days and 2,448 ST-days. Three stocks had missing sessions. BaoStock was the underlying history source; the CSI1000 price index (000852) through AKShare is the benchmark (not a total-return benchmark).

Training 2024-04-01–2025-03-27; validation 2025-04-01–2025-12-26; test 2026-01-05–2026-12-16. Label is next executable close to following close, T+1 to T+2. Factor catalog requested 178, 177 supported (VWAP0 unavailable), 12 selected on training only, four models (Ridge, NNLS, Random Forest, LightGBM), 32 equal-weight policy configurations. See the published configuration for exact settings and time breaks.

- Validation: 8/32 passed basic criteria; 1 passed 2× stress. Frozen validation-selected Ridge top 20, 10-session rebalance, rank buffer 5, maximum weight 12%: +40.693% net; benchmark +21.504%; +19.189 pp excess. At 2× costs: +33.009% net, +11.505 pp excess.
- Test: 231 sessions; net −33.013%, benchmark −20.136%, excess −12.877 pp, maximum drawdown −41.018%. At 2×: −37.787%; even zero-cost −26.993% lost to benchmark. No post-test policy reselection. A descriptive, unadjusted circular-block bootstrap for annualized mean excess return gave a 95% interval [−60.915%, +26.746%].
- The NNLS test RankIC was 0.06219; this is a diagnostic prediction metric, not a validation-selected trading policy. Post-hoc Ridge RankIC and decile intervals cross zero.
- Execution audit: 9/637 validation fills and 14/751 test fills flagged at directional closing price limits. Daily prices cannot prove auction queue fill feasibility. One unliquidated test terminal position retained CNY 27,084 (4.0432% of ending capital); it was bought after public delisting decision and cannot be treated as realized cash. Zero full recovery is a separate conservative stress (test net −35.72%); the original simulation remains unchanged.

PIT fundamental event data were **not** used. A small profitability-field API pilot failed the historical revision/version standard, so broad collection was stopped rather than treating revised fundamentals as point-in-time information.

## 04 — pre-formation size/liquidity strata, matched industry quotas

Formation: 2020-12-31; 60 prior trading sessions, listing >=120 historical sessions, no ST on formation, eligible trading and positive price/volume/turn; require known liquidity on all 60 sessions and >=50 traded sessions. Proxy circulating-share market value = raw close × volume × 100 / turnover percentage. This is a vendor-derived tradable-share proxy, not total market cap or true free float. Define micro as lowest 10%, small 10–30%, split high/low at the median trailing amount within eligible industry. Deterministic largest-remainder quotas from common industry cell capacity; seed 20261229. Four groups of 50 with identical industry quotas across 20 represented industries. Four issuer-disclosure spot checks supported the inferred tradable-share quantity, not comprehensive proof of exact float capitalization.

Preflight: 61/61 historical dates; 4,139 exchange-code A shares, 3,649 listing/ST/trading-eligible, 3,647 liquidity-eligible, 3,646 with historical industry, common matched capacity 125/cell. Full daily history 2020-09-30 to 2023-11-30; 153,208 rows each raw/QFQ; two names with missing tail sessions retained. Training 2021-01-04–2021-12-24; validation 2022-01-04–2022-12-23; historical test 2023-01-03–2023-11-23. This is historical replication, not prospective validation.

- Full pool: four models, 12 selected training factors, 32 validation policies. All failed net return/drawdown criteria; formal policy test **not evaluated** (model prediction metrics on historical test still exist and are explicitly separated).
- Fixed group contrast (not a selected full-pool policy): the same full-pool Ridge scores, each fixed 50-name subgroup, top 10, 10-session rebalance, equal weights, buffer 2, 12% max weight, CNY 250,000 per subgroup, min 30 cross-section, 1×/2× costs. All four 2022 validation net returns were negative. The 2023 micro/high group's historical net +16.86% (2× +7.99%) is not stable alpha; it followed negative validation (−12.47%, 2× −19.54%). Micro/low net +18.43% (2× +9.58%) falls to +9.11% (2× +0.26%) when terminal stale holdings are written to zero.
- Main liquidity contrast = equal mean of micro and small high-minus-low **daily net-return spreads**, annualized mean (×252), after 2× costs and zero stale recovery. With 216 paired sessions, 20-session circular blocks, 10,000 replications, seed 20261229, annualized mean +0.656 pp; 95% CI [−25.605, +26.667] pp. The effect is not supported; not a tradeable long-short strategy or causal estimate.
- Validation-only diagnostics: average annual one-way turnover for 10/20-session configurations was 20.26/10.30×; average cost/initial capital 7.49/3.84%; average net return −21.53/−16.64%. These diagnostics motivated preregistration of the next batch, not retrospective selection of a winning strategy.
- Two historical delisting decisions were not reflected in the simulator's buy filters; late purchases and unliquidated marked holdings were retained. Stale terminal amounts in the historical test are explicitly treated only as pressure scenarios. Fixing point-in-time risk filters and exit accounting is separate work; neither the frozen engine nor archived results was changed for this publication.

## 05 — separate preregistered mechanism

Initial hypothesis: with identical NNLS predictions, universe, top 20, equal weighting, rank buffer 3, weight and participation constraints, lower rebalance frequency could reduce cost while preserving signal. Primary contrast = daily net return (20 sessions minus 10 sessions) at 2× costs, paired 20-session circular-block bootstrap, 10,000 replications, seed 20261229, positive lower confidence bound and direction consistency required. Retain delisting, limit/auction, stale marks and zero recovery audits.

Formation 2023-12-29. Only verified cache metadata through the 11:30 MYT stop window was published. Exactly 34 snapshots out of 61, no frozen universe or forward outcomes read, no fitted model, no result. 2026 was already observed in batch 03, so any later cross-pool historical rerun does not create a fresh unobserved time holdout. A prospective 2027 paper-tracking protocol is needed for genuine out-of-time confirmation.

## Reproduction, verification, and data rights

The original engine is [Quant_Platform](https://github.com/jzz201413-create/Quant_Platform). Both completed batch manifests record its three component upstream commit IDs, exact source hashes, original artifact DAG and content hashes; the archived profiles retain frozen parameters, with absolute private paths replaced by relative input paths. Source manifests and published table fingerprints are in SOURCE_PROVENANCE.json and SHA256SUMS.txt. A later version of the engine or vendor dataset may not reproduce the original results byte-for-byte; compare fingerprints and never relabel a different run as the original.

To reproduce the calculations with the matching engine, obtain **authorized** daily raw/QFQ prices, calendar and CSI1000 price benchmark separately, respecting vendor licensing and data-access limits. Use the provided frozen stock membership and dates, rerun the Data → Factor → Model → Strategy profile with your actual authorized paths, and compare validation and test tables without changing selection after examining the test. The four-group contrast uses the frozen Ridge specification above. The primary contrast bootstrap itself is exactly recomputable from the included simulated high-minus-low group returns, without a market-data connection. These tables contain simulated research outputs, not a redistribution of source quotes.

Run the local archive check (Python 3.12, NumPy required; no network or market data needed):

    python results/2026-12-29/verify_archive.py

It validates archive hashes, membership and group sizes, model/factor counts, rejection status, the frozen policy arithmetic, all 32 candidate rows, formation progress, and recomputes all 24 paired bootstrap summary rows. This is an archive-consistency check, **not** an independent rerun of source market data or a new validation of investment performance.

Data-provider and issuer references:
- 512100 2023 audited fund report: https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-03-30/512100_20240330_Y64O.pdf
- Historical price / turnover definition: https://www.baostock.com/mainContent?file=stockKData.md
- Historical industry metadata: https://www.baostock.com/mainContent?file=stockIndustry.md
- CSI reference index: https://www.csindex.com.cn/
- Batch 03 delisting disclosure: https://static.cninfo.com.cn/finalpage/2026-05-23/1225327652.PDF and https://static.cninfo.com.cn/finalpage/2026-06-23/1225381658.PDF
- Batch 04 exchange/issuer delisting disclosure: https://big5.sse.com.cn/site/cht/www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20230531_89787014.shtml and https://disc.static.szse.cn/disc/disk03/finalpage/2023-07-04/316a6a93-b5de-4f2c-9b67-a878ce140a0c.PDF

No underlying third-party price histories, original vendor responses, fund holdings reports, source market-value/financial observations, individual trade logs, predictions, trained binaries, credentials, private filesystem paths, or private research logs are included. Original inputs and full evidence remain in the local research archive. The source-code MIT license does not license third-party market data. Historical tests are affected by vendor history revisions, benchmark mismatch/dividends, model selection, execution approximation, liquidity, and unresolved delisting treatment; these are research results only, not investment advice.
