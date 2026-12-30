# Machine-learning and representation-learning research archive (2026-12-30)

This branch freezes a completed exploration of latent predictive models for the A-share **research** expert. It is a record of hypotheses, controls, positive diagnostics, negative results and stopping decisions, not a production release or an investment product. The main branch and existing multifactor backtests are unchanged. No deployable trading recommendation is implied.

## Summary

The investigation started from an economic question: does preventing representation collapse add information relevant to financial risk, rather than merely improving the geometry of an embedding? We tested complex-space regularization, probabilistic regularizers, tutor supervision, predictive-information counterexamples, semantic pseudolabels, an isolated SADL-style mathematical adaptation, economic risk anchors, and finally raw-feature-plus-latent augmentation. Several geometric or synthetic hypotheses held; **no tested JEPA variant demonstrated sufficient incremental risk-prediction value against the strongest predeclared baselines**. We therefore retained the existing baseline and archived this research direction. A risk forecast is not a return forecast, realized net alpha, or transaction model.

### General representation experiments (synthetic or public benchmark)

| ID | Question and setup | Observed result | Decision |
|---|---|---|---|
| E31 | Complex-valued representations, 210 controlled training runs in two paired executions | Joint covariance constraints helped the effective rank; the joint real covariance form was mathematically equivalent, and a dense real baseline was stronger. | No uniquely complex advantage established. |
| E32 | LeJEPA-inspired probabilistic and complex alternatives, 48 runs | Fixed elliptic prior did not beat the paired reference across four scenarios; improvements were negative. | Keep simpler controls. |
| E33 | Rule-based/adaptive tutor, 120 training runs + 60 timing runs | Average OOD improvement over weak baseline, but not over the strongest static intervention or shuffled-dose control. | No demonstrated real-time tutor increment. |
| E34 | Real language-model tutor, four actual closed-loop stages, 54 training runs | Positive comparison with weak baseline, negative against strongest rule and static arm; real tutor latency also mattered. | No independent gain; stop repeated tuning. |
| E35 | Linear Gaussian AR counterexample, six seeds | A non-collapsed embedding captured an irrelevant highly predictable slow component. A correctly specified independent future observation reduced target MSE by 36.7% (paired median); an incorrect anchor did not help. | Conditional information matters; this is not a universal solution. |
| E36 | Multi-view, cross-lag constraints, 96 configurations | Shared nuisance case: paired target MSE improved by 36.4%; when the true target was the slow component, the new objective was substantially worse. | Preserve multiple scales; temporal bias is not general identification. |
| E37 | Actual AI-as-annotator, 48 publicly available 8×8 handwritten-digit examples, seven arms × four initializations | Blind labels 87.5% accurate (template: 50%). Median clean accuracy rose from 74.4% to 82.5%; translation/occlusion accuracy from 23.8% to 25.1%, missing the predeclared gate. PCA12 was stronger (89.4% clean, 31.1% shifted). | Semantic supervision can help a defined task; no general representation superiority. |

### Financial transfer (historical date-proxy experiments, not trading backtests)

The financial tests use frozen local A-share pools and index snapshots. Data-quality, time-purge and asset-holdout rules were fixed before each formal run; all experiments were isolated from live strategy execution. Historical datasets had been used in other research, so these results are **not prospective blind tests**.

| ID | Design | Result | Decision |
|---|---|---|---|
| E38 | Whole-pool market-state representation | Strict observation coverage: train 234/234, validation 31/178, test 0/226. No model training occurred. | STOP_COVERAGE; do not impute unknown market states. |
| E39 | CSI 1000 index risk, 24 runs, future five-day volatility proxy | Stress initialization: encoder excitation improved in all four seeds; effective rank 1.72 → 2.00. Test MSE SADL 0.214929 vs demand-only 0.208301 and a HAR-like daily-risk reference 0.170644. | Stability PASS, prediction FAIL; KEEP_BASELINE. |
| E40 | B04 fixed 200-stock size/liquidity-matched pool, train 160 + held out 40, 48 runs, risk label auxiliary head | Unseen-stock/year test MSE: SADL+anchor 0.285692, demand+anchor 0.285822, anchor-only 0.281804, raw16 0.273504. Paired median change vs raw16 −4.46%; vs demand+anchor +0.034%. | Stability PASS, prediction FAIL; KEEP_BASELINE. |
| E41 | B05 raw+latent augmentation | Preflight passed; formal run stopped at the benchmark calendar identity assertion. No training or output predictions. Date-only diagnosis showed the benchmark started 40 trading days after the stock calendars, with no internal gaps. | STOP_ERROR, retain original lock and error. |
| E42 | Separate technical correction: align dates without filling the leading 40 missing benchmark observations, unchanged main test and controls | Unseen-stock/year test MSE: raw+SADL+anchor 0.248582, raw16 0.247550, raw+random tanh 0.247536, raw+demand+anchor 0.248634. Relative paired median vs raw16 −0.417%, vs raw+demand+anchor +0.0173%. | Prediction gate FAIL; KEEP_BASELINE. |

For E40 and E42 the quoted test losses are date-balanced per-stock risk-proxy losses, not P&L. The four random seeds share the same historical data and are not independent markets. The synthetic experiments use independent simulated trajectories, and the digit experiment uses a single fixed split. Do not interpret paired-seed medians as statistical significance or automatically generalize these findings.

The original full run evidence, row-level market forecasts, data snapshots/identifiers, local model inputs, and private logs remain in the owner's local research environment. This public archive intentionally contains aggregate outcomes and portable data-free examples only. None of the financial variants is admitted to live expert decisions.

## Reproducing data-free examples

- E35 and E36 are original frozen standalone examples in [`repro/e35`](repro/e35) and [`repro/e36`](repro/e36). Python 3 with NumPy and SciPy is enough. Each script verifies its own local frozen input files and refuses to overwrite existing results.
- `repro/sadl_capacity.py` is a portable independent NumPy adaptation of a specific capacity-bridge mathematical mode from SADL; it is **not** the full upstream PyTorch training package. The finite-difference checks cover excitation, canonical capacity and the bridge, with maximum observed absolute discrepancy about 7.47e-11.
- Run from each respective directory in a fresh copy:
  ```sh
  python -B e35.py
  python -B e36.py
  python -B sadl_capacity.py
  ```
  The first two commands each run from their separate directory. They generate a new `RESULTS.json` locally. No market downloads, user accounts or API keys are required.

## Related prior art

- [I-JEPA](https://arxiv.org/abs/2301.08243), [LeJEPA](https://arxiv.org/abs/2511.08544), [T-JEPA](https://arxiv.org/abs/2410.05016), [P-JEPA: auxiliary tasks](https://arxiv.org/abs/2509.12249), [Market-Conditioned JEPA](https://arxiv.org/abs/2611.13572).
- [SADL](https://arxiv.org/abs/2611.21596) and its [official MIT implementation](https://github.com/zju3dv/SADL); [external T-JEPA benchmark discussion](https://github.com/zju3dv/SADL/issues/16).
- [FixMatch](https://arxiv.org/abs/2001.07685), [Label-Free Concept Bottleneck Models](https://arxiv.org/abs/2304.06129).
- [HAR-RV (Corsi, 2009)](https://doi.org/10.1093/jjfinec/nbp001), [HARd to Beat](https://arxiv.org/abs/2406.08041), [Wide & Deep](https://arxiv.org/abs/1606.07792), [VAMP](https://arxiv.org/abs/1707.04659).

These are relevant prior methods, not endorsement of this implementation or proof of novelty. The archive acknowledges that much of the underlying mathematics is established.

## Closing decision

The experiments show why preventing geometric collapse and preserving useful economic information should be evaluated separately. Direct explainable risk models remain the current baseline. Further expert-system development will concentrate on transparent mechanism rules, robust market-state assessment, calibration of uncertainty, evidence provenance, and refusal when the necessary observations are unavailable. This branch remains a frozen record; any later machine-learning proposal would require a separate predeclared test, not selection on these historical outcomes.

## 中文摘要

此次机器学习研究探索完整保留正面诊断与失败结果。SADL类约束在部分实验中改善了表征稳定性，但在固定股票池、时间及留出资产对照下，尚未观察到超过强传统风险模型的稳定增量，因此保持既有专家基线。原始行情、逐股预测及私人日志未公开；所附可运行程序只使用合成数据。该分支仅为科研归档，不用于真实交易或收益承诺。
