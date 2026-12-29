# A-share exploratory research — late checkpoint, 2026-12-29

This note extends the [morning archive](../2026-12-29/README.md) and [evening archive](../2026-12-29-evening/README.md) without revising their historical results. Batches 03–06 and the frequency/breakout results are already archived there. This update records subsequent mechanism tests and eligibility audits, including negative results.

**No strategy is confirmed to earn tradeable net alpha.** All historical association tests below use previously studied, frozen pools. A price-change label is not an executed return. Unless explicitly stated, a coverage or mechanism failure is a stopping rule, not a formal statistical rejection. There was no new market-data collection, no new fitted model, and no real order placement in these late experiments.

## 1. Frozen mechanism tests and stopping decisions

RankIC refers to a Spearman rank correlation. Partial rank IC additionally removes the pre-specified controls. The historical tests use non-overlapping ten-session labels and fixed formation strata. Exact label endpoints and eligibility rules differ across experiments, so their coefficients should not be compared as if they used a common estimand.

| Study | Mechanism / scope | Frozen result and decision |
|---|---|---|
| E01 | Idiosyncratic-risk share after conditioning on market beta, total volatility, trend and formation strata; 2018–2020 | All 69 planned dates covered. Annual partial rank IC −0.0278, +0.0118, −0.0408; directional criterion fails. Stop. |
| E02 | Overnight/intraday repair × turnover value per unit of amplitude; 2018–2020 | All 69 planned dates covered. Annual combination IC −0.0787, −0.0780, −0.0679, opposite to the pre-specified positive direction; incremental criterion also fails. Stop. |
| E03 | Downside vs upside price movement per unit of turnover value; 2024–2026 | 68/68 planned dates covered. Annual partial rank IC −0.0349, −0.0142, −0.0077; positive recovery hypothesis and incremental criterion fail. Stop. |
| E04 (LR03 v1) | Conditional low-range versus low-total-volatility test | 22/23, 15/18, 16/22 valid dates across the three fixed splits; middle and terminal splits fail the required 85% coverage threshold. No terminal confirmatory inference. Stop without loosening the collinearity gate. |
| E05 | Predictor structure audit only (six feature dimensions) | 143/143 dates and 572/572 cell-date observations covered. Evidence of overlapping exposures, not evidence of returns. No outcome labels evaluated. |
| E06 | Blind three-economic-block research interface and execution audit | Synthetic-only; 13 + 4 tests passed. Real execution remains disabled. |
| E07 | Cross-batch inventory of existing execution evidence | All six historical batches fail one or more mandatory real-execution evidence gates. No new outcome evaluation. |
| E08 | Industry information diffusion × short-term stock-specific pullback | Formation-industry audit and X/Y coverage pass. All 12 cell-years fail the fixed incremental criterion. Stop. |
| E09 | Formula overlap audit and future preregistration | RETMAX20 is a distinct candidate in the audited definition set. No market-data evaluation, outcome or model fit. High-price anchoring variant stopped due to construction overlap. |
| E10 | RETMAX20 predictor-overlap audit, X-only | 142/142 dates and 568/568 cell-date observations covered. The frozen cross-pool redundancy gate does not pass; retain E09 unchanged. No outcome evaluation or model fit. |

No sign reversal, better-performing subsample selection or post-result threshold change is proposed. E01–E03 tested economic mechanisms; they do not establish trader motives or causal price pressure from daily bars.

### Additional micro-cap experiment: turnover and quiet price range

The separate quiet-compression experiment used the two original complete micro-cap cells, 100 stocks in total, without replacing the incomplete full pool. At time t the score is the within-cell standardized log of mean turnover minus the standardized log of mean intraday amplitude over the prior 20 sessions. The two components are fixed, same-sample controls. The pre-specified criterion requires positive combination IC and strict improvement over both controls in every cell-year.

All 144 planned cell-periods passed the fixed coverage gate, with at least 47 out of 50 common observations. The combination fails in all six cell-years:

| Year | Liquidity cell | Combination | High turnover | Low amplitude |
|---|---|---:|---:|---:|
| 2021 | High | +0.0250 | −0.0976 | +0.1212 |
| 2021 | Low | −0.0317 | −0.1598 | +0.1292 |
| 2022 | High | +0.0477 | −0.0759 | +0.1322 |
| 2022 | Low | −0.0218 | −0.1267 | +0.1112 |
| 2023 | High | +0.0260 | −0.1303 | +0.1571 |
| 2023 | Low | +0.0370 | −0.1362 | +0.1716 |

There were 21 missing-end-price observations in the 2023 high-liquidity cell; missing outcomes were not imputed. Future trading-status information is not used to select the signal sample. These are historical gross adjusted-price associations, not realized fills. The low-amplitude control cannot be promoted to a validated strategy from these results.

### E08: industry information diffusion and individual pullback

The candidate uses a pre-formation historical industry snapshot; 200/200 frozen stocks matched with no missing or mismatched classification. This is fixed formation-time industry evidence, not a verified time-varying classification. The market proxy is the equal-weight mean of valid stocks within the original 200-stock pool. Industry peers exclude the stock itself and require at least five valid peers.

Define I as the 20-session mean peer price change minus the market proxy, and R as the 5-session mean peer price change minus the individual stock's change. The actual score is max(I,0) × max(R,0). The same-sample controls are I, R, negative trailing 20-session volatility and individual 20-session momentum. The unique primary comparison is equal-period mean within-cell rank IC, requiring the combination to be positive and at least 0.01 above the strongest control in each of the twelve cell-years.

The pre-outcome X test and subsequent Y coverage both accept 262/276 planned cell-periods (each cell-year 87.5–100%). The sole historical run then yields:

| Year | Size/liquidity cell | Combination | Low-volatility control | Combination minus best control |
|---|---|---:|---:|---:|
| 2021 | Micro/high | −0.02441 | +0.06915 | −0.09356 |
| 2021 | Micro/low | −0.00891 | +0.08534 | −0.09425 |
| 2021 | Small/high | −0.12411 | +0.09167 | −0.21578 |
| 2021 | Small/low | +0.00232 | +0.09062 | −0.08830 |
| 2022 | Micro/high | −0.01888 | +0.13558 | −0.15446 |
| 2022 | Micro/low | +0.00960 | +0.08426 | −0.07466 |
| 2022 | Small/high | +0.04944 | +0.08074 | −0.03130 |
| 2022 | Small/low | +0.02224 | +0.06586 | −0.04361 |
| 2023 | Micro/high | −0.06854 | +0.15301 | −0.22155 |
| 2023 | Micro/low | +0.01020 | +0.11092 | −0.09899 |
| 2023 | Small/high | +0.05864 | +0.10086 | −0.04994 |
| 2023 | Small/low | +0.05635 | +0.11235 | −0.05600 |

This is a mechanism/increment failure rather than a coverage-gate failure. All 12 increments are negative and five combination estimates are negative. No significance test was asserted. The forward label is the adjusted opening-price change from t+1 to t+11, without assuming an actual order could be filled; corporate actions and retrospective adjustment vintages are not fully authenticated. Missing forward prices are recorded instead of invented.

## 2. Predictor structure and synthetic-only execution checks

E05 changes neither the number nor the signs of selected predictors from observed returns. The audit finds strong overlap between effective 20-session intraday range and 60-session total volatility: average annual cell rank correlations 0.688–0.779. Turnover versus unsigned Amihud shows negative correlations of magnitude 0.535–0.643. Trailing trend is much less correlated with volatility (−0.050 to +0.059). The prescribed redundancy-deletion criterion does not pass, so the original feature set is retained. These are predictor-structure statistics; no Y or fitted model is involved.

For a genuinely unobserved future cohort the proposed benchmark comparison retains fixed economic blocks, each expressed as within-formation-cell ranks:

- Risk: equal average of negative intraday range and negative total volatility.
- Liquidity compensation: equal average of negative turnover and positive unsigned Amihud.
- Trend: positive trailing return.
- Compare equal-weighted three-block score against the same risk-only baseline. Directions and weights remain hypotheses, not observed performance.

E06 verifies only synthetic fixtures. Its 17 passing checks address temporal input boundaries, fixed formation quotas and weights, immutable signal-order binding, opening evidence, position/cash constraints, whole-lot rules, T+1, suspended positions, liquidation and corporate-action failure conditions. The synthetic prototype cannot authorize real execution, even with all artificial inputs populated. It lacks a validated complete transaction ledger, actual cash/net asset value reconciliation and independent corporate-action settlement evidence.

## 3. E07 execution evidence: data completeness is not executable liquidity

The inventory inspected historical date coverage and field availability across six previously frozen 200-stock pools (2,274 existing raw/adjusted files). It did not calculate new returns.

| Batch | Sessions | Existing paired stocks | Observed / expected stock-sessions per layer |
|---|---:|---:|---:|
| 02 | 739 | 200 | 147,325 / 147,800 |
| 03 | 739 | 200 | 147,257 / 147,800 |
| 04 | 767 | 200 | 153,208 / 153,400 |
| 05 | 779 | 200 | 155,669 / 155,800 |
| 06 | 791 | 200 | 158,200 / 158,200 |
| 07 | 1,096 | 137 | 147,841 / 219,200 |

For existing paired stocks, no internal calendar gaps, duplicate dates or cross-layer date mismatches were found in the inventory. Leading and terminal missing observations require independent issuer-event evidence, not automatic imputation. The incomplete 07 pool remains incomplete; no missing security is replaced.

All six batches remain blocked for real-execution claims. Daily opening prices and full-session volume do not establish opening-order availability or queue execution. The remaining evidence requirements include timestamped opening quantity, contemporaneous risk and actual price-limit rules, settlement of company actions and delisting recoveries, date-effective fees, and a reconciled cash/share/NAV ledger. Even 06's complete calendar does not satisfy these requirements. A daily-state flag is not proof of what was known at the opening auction. Until independent evidence clears these gates, the synthetic interface stays disabled for real use.

## 4. E09: future candidate only, not a result

RETMAX20 is the maximum of adjacent adjusted-close returns over the last 20 trading sessions. This is distinct from Alpha158's MAX20, which is the maximum intraday high divided by the current close. A long-window high-price anchoring ratio is instead a closely related construction; changing its lookback alone is not treated as a new hypothesis. The audit concerns a limited known formula catalog, not an assertion of literature novelty.

The frozen proposed future hypothesis is **negative** conditional rank association of RETMAX20 with the next ten-session price change. Possible attention or lottery-preference explanations compete with information-driven momentum; neither is established causally. The planned future evaluation requires an independently frozen 2027 cohort and verified point-in-time data, a fixed 20-session window with at least 18 valid adjacent returns, a non-overlapping schedule, fixed controls (risk, range, momentum, activity and formation strata/industry) and a minimum of 40 observations per cell with at least 90% X-to-Y coverage. The full-period gate is at least 18 valid dates and at least 85% of planned dates. The pre-specified three-observation circular-block bootstrap is 10,000 draws with a fixed seed; the negative mean and negative upper 95% bound are a required future predictive-evidence threshold. Failure stops the candidate.

No 2027 data, results, weights or models have been obtained or chosen. Further evaluation requires fresh authorization and evidence; a prediction result alone could not lift the E07 execution gate. No retrospective sign flip or historical retuning is permitted.

## 5. E10: RETMAX20 predictor-overlap audit (X-only)

Two already observed frozen cohorts (04 and 06) were used solely to examine predictor structure, not outcomes. All 142 planned dates and 568 cell-date observations passed the coverage gate. The audited annual mean within-cell rank correlations of RETMAX20 with fixed controls are:

| Control | Annual mean rank-correlation range |
|---|---:|
| Intraday amplitude | +0.692 to +0.761 |
| 60-session total volatility | +0.539 to +0.611 |
| Turnover value | +0.582 to +0.636 |
| Turnover rate | +0.547 to +0.601 |
| Trailing trend | +0.372 to +0.444 |
| Formation capitalization proxy | -0.048 to +0.062 |

After conditioning on the other six predictors and formation industry, median residual rank standard deviations range from 0.108 to 0.124, with median variance-inflation factors of 5.38 to 7.11. The share of observations with residual rank SD below 0.10 is 9.4–31.3%; none are below 0.03. Only 2019 meets the 80% high-risk-correlation marker. Thus the pre-specified criterion of stable high redundancy and weak residual variation across both pools does not pass.

The candidate is not deleted, but this is not proof of independent predictive information or alpha. The original E09 independent-future preregistration remains unchanged: no historical Y, market-data acquisition, fitted models or trading were used in E10. The aggregate evidence and frozen research files were checked locally (15/15 file-integrity checks passed). No source observations or private manifests are redistributed.

## Scope of this publication

Only the qualitative method summaries, run-level coverage, aggregated association estimates and stopping decisions above are published. Original frozen stock lists, raw/adjusted histories, stock- or date-level observations, event/label files, predictions, actual or simulated trades/holdings, model outputs and private source evidence are excluded. Historical inputs remain local and are not redistributed. The code license does not grant market-data redistribution rights. An exact raw-data reproduction is therefore not claimed from this note alone.

