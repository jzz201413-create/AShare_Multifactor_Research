# A-share micro/small-cap research — 2026-12-29 evening close

This archive completes [the morning checkpoint](../2026-12-29/README.md) without changing its historical record. Two additional research runs concluded today. **Neither confirms tradeable alpha.** No real orders were placed. All published tables are aggregate simulated outputs; vendor histories, stock-level lists/holdings, event labels and private audit evidence remain local.

| Batch | Experiment | Gate | Result |
|---|---|---|---|
| [05](05_2026-12-29_Ashare_MicroSmall_Frequency_200/) | 200-stock fixed NNLS, 10 vs 20-session rebalancing | Completed; historical test failed | All four validation variants pass, all four 2026 historical cross-pool replications fail. 2×-cost main paired contrast intervals cross zero in both splits. |
| [06](06_2026-12-29_Ashare_MicroSmall_BreakoutPullback_200/) | 200-stock forward-only breakout/pullback event, matched controls | Completed as descriptive only; coverage gate failed | 77 total signals, 2018/2019/2020 primary 10-session 1× net paired return differences −0.41%, +1.80%, +2.25%; all exploratory intervals cross zero. |

## 05 — frozen rebalance-frequency contrast

Formation fixed on 2023-12-29: 200 historical A-shares, four size/liquidity cells of 50, identical quotas across 22 sectors, 61/61 formation snapshots, 779-session known history calendar. Both raw/QFQ layers have 155,669 rows; 131 missing end-of-history marks were attributable to two delistings; no nonterminal missing observations. Eight cutoff-adjustment comparisons agreed, which is only a sample check and does not prove all vendor revisions are point-in-time. The circulation-value measure remains a proxy, not exact free float.

Frozen NNLS, 12 training-selected features, fit only on training observations (2024); 2025 validation; 2026 cross-pool retrospective replication rather than unseen future confirmation (2026 had already been observed in batch 03). Both rules use equal top 20, rank buffer 3, max weight 12%, 1% volume participation, CNY 1m initial capital and identical model/pool. The only deliberate change is 10 vs 20-session rebalance. Exact time splits/settings in profile_frozen.portable.json.

Cumulative simulated net returns (decimal fractions in source tables; percentages below):

| Split | 10-session 1× | 20-session 1× | 10-session 2× | 20-session 2× | CSI1000 price index |
|---|---:|---:|---:|---:|---:|
| 2025 validation | +87.10% | +71.49% | +76.64% | +65.70% | +29.49% |
| 2026 retrospective | −36.81% | −35.52% | −40.44% | −37.46% | −20.87% |

All validation variants pass; every 2026 variant fails the net return, relative return, drawdown and terminal liquidation gates. **Correction from archived CSV:** 10-session 1× test maximum drawdown is 49.39%, not 44.94% stated in the original local 18:38 report. Other test drawdowns are 45.72% (20-day 1×), 51.53% (10-day 2×), 46.97% (20-day 2×). This publication uses the source metrics CSV; the local report has not been overwritten. Prediction IC train/validation/historical test: 0.07459, 0.03258, −0.00460; test R² −0.08327. Gross P&L also negative on the historical replication. Thus transaction costs alone do not explain the failure.

The main paired measure is annualized daily return difference (20-session minus 10-session), 2× costs, 20-day circular-block bootstrap, 10,000 draws, seed 20261229:

| Split | Annualized mean | 95% CI |
|---|---:|---:|
| 2025 validation | −6.88 pp | [−22.37, +7.65] pp |
| 2026 retrospective | +4.39 pp | [−14.51, +22.91] pp |
| 2026, zero all residual holdings stress | +4.56 pp | [−14.24, +23.05] pp |

Lower frequency reduced average cost (1× validation 8.89% to 5.16% of initial capital, test 4.04% to 2.64%) but did not show a statistically supported, stable improvement. Four historical-test scenarios each simulated two post-announcement delisting purchases and retained about CNY 41,853–43,769 in unliquidated positions. Zero recovery remains negative. Cash/NAV, order caps, timing and basic fee checks passed, but closing-limit warnings remain; daily data do not prove queue fills. Delisting and execution defects are recorded rather than fixed retroactively in the frozen platform. The original aggregate bootstrap statistics were independently recomputed from the local simulated portfolio-return differences at publication, all eight rows agreed; those underlying daily series are not included in this archive.

## 06 — breakout/pullback, only historical descriptive evidence

Formation 2017-12-29; four historical matched cells of 50, 20 industries. Daily raw/QFQ layers cover 791 sessions, 158,200 rows each; no lead, internal or terminal missing records. Official benchmark comparison maximum OHLC discrepancy 0.005 index points, eight cutoff-adjustment spot checks agreed. Historical proxy and open-execution approximations remain limitations. 2018 development/descriptive, 2019 validation, 2020 historical holdout (not prospective).

The frozen forward-only state model requires 60 complete prior sessions and high/low ratio ≤1.25; base is maximum prior close; breakout close ≥1.02×base and volume ≥1.5×prior-20 median. In the next 1–10 sessions, a candidate requires first 40–50% close pullback from running peak above base, volume ≤0.8×breakout volume, 20-session cooldown. Entry next-session open, 10-session main period, 5/20-session sensitivity, 1×/2× costs. Matches are contemporaneous same size/liquidity, exact industry preferred; distance from frozen formation cap proxy and liquidity; compare non-event, breakout-only, consolidation separately. No matching on future outcomes or subsequent execution. Full frozen rules and execution assumptions are in batch 06's preregistration and execution protocol.

Minimum prespecified 200 events and 100 distinct dates were not met: 2018 13/13, 2019 29/25, 2020 35/29. Within-year matched primary pairs 12, 25, 35; exact industry 8, 16, 30. The subsequent descriptive calculations do not substitute for that failed coverage gate. Reported 10-session main non-event contrast (date-equal-weighted net paired difference):

| Year | Cost | Evaluable pairs / dates | Mean net difference | 95% exploratory interval |
|---|---:|---:|---:|---:|
| 2018 | 1× | 11 / 11 | −0.41% | [−4.49%, +4.24%] |
| 2018 | 2× | 11 / 11 | −0.41% | [−4.45%, +4.21%] |
| 2019 | 1× | 24 / 21 | +1.80% | [−2.44%, +6.25%] |
| 2019 | 2× | 24 / 21 | +1.83% | [−2.39%, +6.27%] |
| 2020 | 1× | 35 / 29 | +2.25% | [−0.91%, +5.32%] |
| 2020 | 2× | 35 / 29 | +2.20% | [−0.94%, +5.29%] |

20-session calendar-block, seed 20261229, 10,000 bootstrap draws; sparse years mean low information and no confirmatory inference, regardless of positive point estimates. An unresolved 2018 exit gives −11.42% primary zero-residual pressure; a 2019 blocked *control* exit inflates the stress contrast to +5.91%, not realized profit. 2020 event mean market-adjusted net return was −0.25% per final study report. Pair differences are not the same as market excess. Full 486 aggregate comparison rows including gross/net/pressure and sensitivity variants are preserved without event-level labels, and no threshold was changed to chase outcomes. L1 cannot identify trader identities or guarantee real opening orders. Candidate execution, price limits, previous-day capacity, point-in-time risk flags and approximate adjusted corporate-action valuation remain constraints, not real fill assertions.

## Reproduction and scope

Source fingerprints and transformation notes are in SOURCE_PROVENANCE.json. This publication keeps the same frozen engine metadata and exact summary outputs. The earlier [morning archive](../2026-12-29/README.md) retains 03/04 and the incomplete 05 state as a historical checkpoint.

- Batch 05: use matching [Quant_Platform](https://github.com/jzz201413-create/Quant_Platform) components and your authorized local inputs. Reconstruct the original frozen formation under the existing 4-cell quota rules (seed 20261229), compare frozen pool hash, profile, model fit/split metadata, and run the portable fixed-pair driver with --input-root and --platform-run pointing at the exact local evidence directory and corresponding platform run. Input files are profile_frozen.json and frozen_pool_200.csv, locally generated raw/QFQ, calendar and index; driver produces local daily, trades, holdings, aggregate metrics and bootstrap artifacts. The archive is not a raw-data bundle.
- Batch 06: reproduction/ contains the original three independently runnable synthetic feature/matching/execution unit scripts and portable copies of the historical coverage and descriptive drivers. The latter require --input-root containing locally prepared formation pool, calendar, raw/QFQ, audited benchmark, data/adjustment/limit/risk audit files, and frozen matched pairs. The descriptive driver additionally requires a locally audited notice_blackouts.csv (columns code,start_inclusive,end_exclusive; codes must match local pair codes; interval start inclusive/end exclusive, using only independently verified public information available by that date). The original exact instrument-specific notice evidence is intentionally not bundled. This optional input replaces a hardcoded notice gate from the source driver; full reproduction requires the original audited intervals and exact provider vintages. Never infer them from future results. The coverage driver must succeed on independent local evidence, then the descriptive driver verifies the frozen matched-pair hash; if the coverage threshold passes, it stops rather than silently treating results as sparse descriptive. Do not publish locally produced stock/event/trade detail.

Run the published archive's aggregate checks and all 30 synthetic unit tests from repository root:

    python results/2026-12-29-evening/verify_archive.py

This checks file fingerprints, validated table consistency, preservation of both null outcomes, 05 bootstrap intervals' recorded bounds, 06 result-grid/support and all synthetic tests. No authoritative raw-market rerun is claimed. No third-party market prices, underlying source datasets, per-stock/per-day or per-event details, model scores, trade/holding files, credentials or private paths are included or newly disclosed. The repository's research license does not confer rights to vendor data.
