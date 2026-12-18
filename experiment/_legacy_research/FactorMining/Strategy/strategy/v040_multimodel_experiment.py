"""AQCM v0.4.0: fair, common-sample strategy comparison across four models."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .data_loader import load_universe, load_predictions, load_price_panels, load_benchmark
    from . import v03_turnover_experiment as engine
except ImportError:
    from data_loader import load_universe, load_predictions, load_price_panels, load_benchmark
    import v03_turnover_experiment as engine

MODEL_NAMES = ("Ridge", "ElasticNet", "RandomForest", "LightGBM")


def parse_ints(value, name, minimum=1):
    vals=sorted(set(int(x.strip()) for x in value.split(",") if x.strip()))
    if not vals or any(x < minimum for x in vals):
        raise ValueError(f"{name} 必须是 >= {minimum} 的整数列表")
    return vals


def parse_floats(value, name, minimum=0):
    vals=sorted(set(float(x.strip()) for x in value.split(",") if x.strip()))
    if not vals or any(not np.isfinite(x) or x < minimum for x in vals):
        raise ValueError(f"{name} 必须是 >= {minimum} 的有限数值列表")
    return vals


def metric_row(metrics, model, top_k, horizon, weighting, slippage):
    return {"model":model,"top_k":top_k,"holding_horizon_sessions":horizon,
            "weighting":weighting,"slippage_bps":slippage,**metrics}


def main():
    ap=argparse.ArgumentParser(description="AQCM v0.4.0 four-model common-sample strategy experiment")
    for model in MODEL_NAMES:
        ap.add_argument(f"--{model.lower()}",required=True,help=f"{model} prediction CSV")
    ap.add_argument("--universe",default="representative_100.csv")
    ap.add_argument("--benchmark",required=True)
    ap.add_argument("--start",required=True); ap.add_argument("--end",required=True)
    ap.add_argument("--raw-dir",default="Data/Raw/Stock_Daily")
    ap.add_argument("--qfq-dir",default="Data/QFQ/Stock_Daily")
    ap.add_argument("--output",default="Research/PortfolioTurnover/v0.4.0")
    ap.add_argument("--capital",type=float,default=1_000_000)
    ap.add_argument("--top-ks",default="10,20,30,50")
    ap.add_argument("--horizons",default="1,2,3,5,10,15,20")
    ap.add_argument("--weightings",default="equal,rank_linear")
    ap.add_argument("--slippage-bps",default="0,2,5,10,15,20")
    ap.add_argument("--baseline-slippage-bps",type=float,default=10.0)
    ap.add_argument("--min-cross-section",type=int,default=20)
    ap.add_argument("--save-all-details",action="store_true",help="保存全部网格组合的逐日收益、持仓和交易日志；文件量较大")
    a=ap.parse_args()

    top_ks=parse_ints(a.top_ks,"--top-ks",2)
    horizons=parse_ints(a.horizons,"--horizons",1)
    slips=parse_floats(a.slippage_bps,"--slippage-bps",0)
    weightings=[x.strip().lower() for x in a.weightings.split(",") if x.strip()]
    if not weightings or any(x not in ("equal","rank_linear") for x in weightings):
        raise ValueError("--weightings 仅支持 equal,rank_linear")
    if not np.isfinite(a.baseline_slippage_bps) or a.baseline_slippage_bps < 0:
        raise ValueError("baseline slippage 必须为非负有限值")
    if a.capital <= 0 or a.min_cross_section < 5:
        raise ValueError("capital 必须为正，min-cross-section 至少为5")

    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    universe=load_universe(a.universe)
    pred_paths={m:getattr(a,m.lower()) for m in MODEL_NAMES}
    predictions={m:load_predictions(pred_paths[m],universe,a.start,a.end) for m in MODEL_NAMES}
    for m,df in predictions.items():
        if df.empty: raise ValueError(f"{m} 在股票池和指定区间内没有有效预测")

    # Strict common sample: same date-symbol observations for every model.
    key_sets={m:set(zip(df.date,df.symbol)) for m,df in predictions.items()}
    common_keys=set.intersection(*key_sets.values())
    if not common_keys: raise ValueError("四模型没有共同的 date-symbol 样本")
    common_index=pd.MultiIndex.from_tuples(sorted(common_keys),names=["date","symbol"])
    common={}
    for m,df in predictions.items():
        x=df.set_index(["date","symbol"]).loc[common_index].reset_index()
        common[m]=x.sort_values(["date","symbol"]).reset_index(drop=True)
    common_symbols=sorted({s for _,s in common_keys})
    raw,qfq=load_price_panels(common_symbols,a.raw_dir,a.qfq_dir,a.start,a.end)
    eligible=sorted(set(raw)&set(qfq))
    if len(eligible)<max(top_ks):
        raise ValueError(f"共同样本且有 Raw/QFQ 行情的股票仅 {len(eligible)} 只，小于最大 Top-K={max(top_ks)}")
    eligible_set=set(eligible)
    common={m:df[df.symbol.isin(eligible_set)].copy() for m,df in common.items()}
    # Re-intersect after price availability filtering to preserve exact fairness.
    final_keys=set.intersection(*(set(zip(df.date,df.symbol)) for df in common.values()))
    for m,df in common.items():
        common[m]=df.set_index(["date","symbol"]).loc[pd.MultiIndex.from_tuples(sorted(final_keys),names=["date","symbol"])].reset_index()
    if not final_keys: raise ValueError("剔除缺少行情的证券后，共同样本为空")

    benchmark=load_benchmark(a.benchmark).sort_index()
    cal=benchmark.index[(benchmark.index>=pd.Timestamp(a.start)-pd.Timedelta(days=10)) &
                         (benchmark.index<=pd.Timestamp(a.end)+pd.Timedelta(days=45))]
    if len(cal)<max(horizons)+3: raise ValueError("基准交易日历不足以支持最长持有期限")
    benchmark_run=benchmark.loc[(benchmark.index>=pd.Timestamp(a.start)-pd.Timedelta(days=10)) &
                                (benchmark.index<=pd.Timestamp(a.end)+pd.Timedelta(days=45))]
    raw={k:v for k,v in raw.items() if k in eligible_set}; qfq={k:v for k,v in qfq.items() if k in eligible_set}

    sample_rows=[]
    for m,df in common.items():
        sample_rows.append({"model":m,"prediction_rows":len(df),"prediction_dates":df.date.nunique(),
                            "symbols":df.symbol.nunique(),"min_cross_section":df.groupby("date").size().min(),
                            "mean_cross_section":df.groupby("date").size().mean(),"max_cross_section":df.groupby("date").size().max()})
        df.to_csv(out/f"{m.lower()}_common_predictions.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sample_rows).to_csv(out/"common_sample_audit.csv",index=False,encoding="utf-8-sig")

    strategy_rows=[]; cost_rows=[]; signal_summaries=[]
    best_details={}
    total_runs=len(MODEL_NAMES)*len(top_ks)*len(horizons)*len(weightings)+len(MODEL_NAMES)*len(horizons)*len(slips)
    run_no=0
    for model in MODEL_NAMES:
        model_dir=out/model; model_dir.mkdir(exist_ok=True)
        print(f"\n[MODEL] {model}: {len(common[model])} common observations",flush=True)
        # Signal diagnostics use identical entry/exit timing and common observations.
        sig_daily,sig_summary=engine.signal_portfolio_diagnostics(common[model],qfq,cal,horizons,
                                                                    min_cross_section=a.min_cross_section)
        if not sig_summary.empty:
            sig_summary.insert(0,"model",model); sig_daily.insert(0,"model",model)
            sig_summary.to_csv(model_dir/"signal_diagnostics_summary.csv",index=False,encoding="utf-8-sig")
            sig_daily.to_csv(model_dir/"signal_diagnostics_daily.csv",index=False,encoding="utf-8-sig")
            signal_summaries.append(sig_summary)

        # Full strategy grid: top-K x horizon x weighting, identical baseline costs.
        for k in top_ks:
            for h in horizons:
                for weighting in weightings:
                    run_no+=1; print(f"[{run_no}/{total_runs}] {model} K={k} H={h} {weighting}",flush=True)
                    cfg=engine.Config(a.start,a.end,initial_capital=a.capital,top_k=k)
                    cfg.weekly_step=h; cfg.slippage_rate=a.baseline_slippage_bps/10000
                    name=f"K{k:02d}_H{h:02d}_{weighting}"
                    metrics,daily,holdings,trades=engine.run_strategy(name,"weekly",common[model],raw,qfq,benchmark_run,cfg,weighting)
                    strategy_rows.append(metric_row(metrics,model,k,h,weighting,a.baseline_slippage_bps))
                    if a.save_all_details:
                        folder=model_dir/"grid_details"/name; folder.mkdir(parents=True,exist_ok=True)
                        daily.to_csv(folder/"daily_returns.csv",index=False,encoding="utf-8-sig")
                        holdings.to_csv(folder/"daily_holdings.csv",index=False,encoding="utf-8-sig")
                        trades.to_csv(folder/"trade_log.csv",index=False,encoding="utf-8-sig")
                    else:
                        daily_dir=model_dir/"grid_daily"; daily_dir.mkdir(exist_ok=True)
                        daily.to_csv(daily_dir/f"{name}.csv",index=False,encoding="utf-8-sig")
                        score=metrics.get("sharpe",np.nan)
                        old=best_details.get(model)
                        if np.isfinite(score) and (old is None or score>old[0]):
                            best_details[model]=(score,name,daily.copy(),holdings.copy(),trades.copy())

        # Cost sensitivity at common reference portfolio K=20 (or smallest K) and equal weights.
        k_ref=20 if 20 in top_ks else top_ks[0]
        for h in horizons:
            for bps in slips:
                run_no+=1; print(f"[{run_no}/{total_runs}] {model} COST K={k_ref} H={h} {bps:g}bps",flush=True)
                cfg=engine.Config(a.start,a.end,initial_capital=a.capital,top_k=k_ref)
                cfg.weekly_step=h; cfg.slippage_rate=bps/10000
                metrics,_,_,_=engine.run_strategy(f"Cost_K{k_ref}_H{h}_S{bps:g}","weekly",common[model],raw,qfq,benchmark_run,cfg,"equal")
                cost_rows.append(metric_row(metrics,model,k_ref,h,"equal",bps))

    strategy_df=pd.DataFrame(strategy_rows); cost_df=pd.DataFrame(cost_rows)
    strategy_df.to_csv(out/"strategy_comparison.csv",index=False,encoding="utf-8-sig")
    cost_df.to_csv(out/"cost_sensitivity.csv",index=False,encoding="utf-8-sig")
    if signal_summaries:
        signal_comparison=pd.concat(signal_summaries,ignore_index=True)
        signal_comparison.to_csv(out/"signal_diagnostics_comparison.csv",index=False,encoding="utf-8-sig")
        signal_comparison.to_csv(out/"alpha_decay_comparison.csv",index=False,encoding="utf-8-sig")

    # Best rows are descriptive grid winners, not out-of-sample model selection.
    best_rows=[]
    for model, group in strategy_df.groupby("model"):
        valid=group[np.isfinite(group.sharpe)]
        if valid.empty:
            best_rows.append(group.iloc[0].to_dict())
            continue
        winner=valid.loc[valid.sharpe.idxmax()]
        best_rows.append(winner.to_dict())
        if model in best_details:
            _,name,daily,holdings,trades=best_details[model]
            folder=out/model/"selected_grid_winner"; folder.mkdir(parents=True,exist_ok=True)
            daily.to_csv(folder/"daily_returns.csv",index=False,encoding="utf-8-sig")
            holdings.to_csv(folder/"daily_holdings.csv",index=False,encoding="utf-8-sig")
            trades.to_csv(folder/"trade_log.csv",index=False,encoding="utf-8-sig")
            (folder/"selection.txt").write_text(f"Descriptive in-grid maximum Sharpe: {name}; not an out-of-sample selected strategy.\n",encoding="utf-8")
    best=pd.DataFrame(best_rows).sort_values("model")
    best.to_csv(out/"model_comparison.csv",index=False,encoding="utf-8-sig")
    # Robustness summary: each model's median and upper-quartile performance over the same grid.
    robustness=strategy_df.groupby("model").agg(
        grid_runs=("sharpe","count"),median_sharpe=("sharpe","median"),
        median_total_return=("total_return","median"),median_excess_return=("excess_total_return","median"),
        median_max_drawdown=("max_drawdown","median"),median_turnover=("mean_one_way_turnover","median"),
        positive_net_return_share=("total_return",lambda x:(x>0).mean())).reset_index()
    robustness.to_csv(out/"model_grid_robustness.csv",index=False,encoding="utf-8-sig")

    metadata={"version":"v0.4.0","models":list(MODEL_NAMES),"prediction_files":pred_paths,
      "common_sample_definition":"exact intersection of date-symbol keys across all four prediction files, then restricted to securities with both Raw and QFQ price panels",
      "common_observations":len(final_keys),"common_dates":len(set(d for d,_ in final_keys)),"common_symbols":len(eligible),
      "start":a.start,"end":a.end,"top_ks":top_ks,"horizons":horizons,"weightings":weightings,
      "baseline_slippage_bps":a.baseline_slippage_bps,"cost_sensitivity_slippage_bps":slips,
      "cost_sensitivity_top_k":20 if 20 in top_ks else top_ks[0],"capital":a.capital,
      "execution":"signal after T close; rebalance at T+1 close; horizon h measured in benchmark sessions after entry",
      "accounting":"self-financing synthetic QFQ adjusted units; no literal board-lot or corporate-action cash accounting",
      "gross_nav":"independent cumulative gross P&L ledger; excludes estimated transaction costs",
      "turnover":"one-way turnover = (buy notional + sell notional) / (2 * pre-trade marked NAV)",
      "selection_warning":"per-model maximum Sharpe is an in-grid descriptive winner, not an unbiased out-of-sample estimate; compare full grid and robustness summaries",
      "details_saved_for_all_grid_runs":bool(a.save_all_details)}
    (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"\n[DONE] Output: {out.resolve()}",flush=True)

if __name__=="__main__": main()
