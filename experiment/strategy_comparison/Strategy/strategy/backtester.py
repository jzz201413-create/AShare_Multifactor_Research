import numpy as np
import pandas as pd


def _is_locked(row, direction, cfg):
    """Conservative lock heuristic; this is not an exchange-grade limit-price engine."""
    if row is None or pd.isna(row.get("close", np.nan)):
        return True, "missing_or_suspended"
    vals = [row.get("open"), row.get("high"), row.get("low"), row.get("close")]
    if any(pd.isna(x) for x in vals):
        return True, "missing_price"
    flat = max(vals) - min(vals) <= max(0.01, abs(float(row["close"])) * 1e-5)
    pct = row.get("change_pct", np.nan)
    if flat and pd.notna(pct):
        for threshold in cfg.limit_thresholds_pct:
            if abs(abs(float(pct)) - threshold) <= cfg.limit_lock_tolerance_pct:
                if direction == "BUY" and float(pct) > 0:
                    return True, "suspected_limit_up_lock"
                if direction == "SELL" and float(pct) < 0:
                    return True, "suspected_limit_down_lock"
    return False, ""


def _fee_breakdown(notional, side, cfg):
    if notional <= 0:
        return {"commission": 0.0, "transfer_fee": 0.0,
                "stamp_duty": 0.0, "slippage": 0.0, "total": 0.0}
    commission = max(cfg.minimum_commission, notional * cfg.commission_rate)
    transfer = notional * cfg.transfer_fee_rate
    stamp = notional * cfg.stamp_duty_rate if side == "SELL" else 0.0
    slippage = notional * cfg.slippage_rate
    return {
        "commission": commission,
        "transfer_fee": transfer,
        "stamp_duty": stamp,
        "slippage": slippage,
        "total": commission + transfer + stamp + slippage,
    }


def _valid_execution_price(raw, code, date):
    panel = raw.get(code)
    if panel is None or date not in panel.index:
        return None
    px = panel.at[date, "close"]
    if pd.isna(px) or float(px) <= 0:
        return None
    return float(px)


def run_one_k(k, predictions, raw, qfq, benchmark, cfg):
    """
    Weight-based close-to-close backtest.

    A signal observed on T is executed at T+1 close. Its holding return is
    realized from T+1 close to T+2 close. The daily row dated T+2 records
    that return and any rebalance cost charged at T+2 close.
    """
    horizon_end = pd.Timestamp(cfg.end_date) + pd.Timedelta(days=10)

    # Use the benchmark trading calendar as the master calendar. Do not form
    # a calendar by unioning stock panels, which can admit non-session dates.
    dates = pd.DatetimeIndex(benchmark.index)
    dates = dates[(dates >= pd.Timestamp(cfg.start_date)) & (dates <= horizon_end)]
    dates = dates.sort_values().unique()
    if len(dates) < 3:
        raise ValueError("回测区间交易日不足")

    pred_by_date = {
        pd.Timestamp(d): g.set_index("symbol")["prediction"].sort_values(ascending=False)
        for d, g in predictions.groupby("date")
    }

    holdings = {}
    nav = float(cfg.initial_capital)
    previous_nav = nav
    previous_execution_date = None
    active_signal_date = None

    daily_rows, trade_rows, holding_rows = [], [], []

    for i in range(1, len(dates)):
        execution_date = pd.Timestamp(dates[i])
        rebalance_signal_date = pd.Timestamp(dates[i - 1])

        # 1) Mark the portfolio from the previous execution close to this close.
        gross_return = 0.0
        asset_returns = {}
        missing_marks = 0

        if previous_execution_date is not None:
            for code, weight in holdings.items():
                panel = qfq.get(code)
                if (panel is None or previous_execution_date not in panel.index
                        or execution_date not in panel.index):
                    # A missing bar is treated as a stale mark (0 return), and
                    # explicitly exposed in the daily diagnostics.
                    r = 0.0
                    missing_marks += 1
                else:
                    p0 = panel.at[previous_execution_date, "close"]
                    p1 = panel.at[execution_date, "close"]
                    if pd.isna(p0) or pd.isna(p1) or float(p0) <= 0:
                        r = 0.0
                        missing_marks += 1
                    else:
                        r = float(p1) / float(p0) - 1.0
                if not np.isfinite(r):
                    r = 0.0
                    missing_marks += 1
                asset_returns[code] = r
                gross_return += weight * r

            nav *= (1.0 + gross_return)
            denom = 1.0 + gross_return
            if denom > 0:
                holdings = {
                    code: weight * (1.0 + asset_returns.get(code, 0.0)) / denom
                    for code, weight in holdings.items() if weight > 1e-12
                }

        # 2) Generate the desired equal-weight portfolio from the T signal.
        costs = 0.0
        turnover_abs = 0.0
        blocked = []
        signal = pred_by_date.get(rebalance_signal_date)

        if signal is not None and not signal.empty:
            selected = [c for c in signal.index if c in raw and c in qfq][:k]
            if selected:
                target_weight = 1.0 / len(selected)
                desired = {c: target_weight for c in selected}
                current = dict(holdings)
                new_holdings = dict(holdings)

                # Execute reductions first. A blocked sell remains in the book
                # and therefore consumes capital; no hidden weight rescaling.
                reductions = sorted(
                    [c for c, old_w in current.items()
                     if desired.get(c, 0.0) < old_w - 1e-10]
                )
                for code in reductions:
                    old_w = current[code]
                    target_w = desired.get(code, 0.0)
                    side = "SELL"
                    px = _valid_execution_price(raw, code, execution_date)
                    row = raw[code].loc[execution_date] if px is not None else None
                    locked, reason = _is_locked(row, side, cfg)
                    if px is None:
                        locked, reason = True, "missing_execution_price"
                    if locked:
                        blocked.append((code, side, reason, old_w - target_w))
                        continue

                    delta = target_w - old_w
                    notional = nav * abs(delta)
                    fee = _fee_breakdown(notional, side, cfg)
                    costs += fee["total"]
                    turnover_abs += abs(delta)
                    if target_w > 1e-10:
                        new_holdings[code] = target_w
                    else:
                        new_holdings.pop(code, None)
                    trade_rows.append({
                        "date": execution_date, "signal_date": rebalance_signal_date,
                        "symbol": code, "side": side, "status": "FILLED",
                        "weight_delta": delta, "reference_close": px,
                        "estimated_notional": notional, **fee,
                        "estimated_cost": fee["total"], "blocked": False,
                    })

                # Remaining capital is allocated to increases/new positions in
                # prediction-rank order. A blocked sell cannot create leverage.
                used_weight = sum(new_holdings.values())
                available_weight = max(0.0, 1.0 - used_weight)
                increases = [c for c in selected
                             if desired[c] > current.get(c, 0.0) + 1e-10]
                for code in increases:
                    old_w = current.get(code, 0.0)
                    requested = desired[code] - old_w
                    side = "BUY"
                    px = _valid_execution_price(raw, code, execution_date)
                    row = raw[code].loc[execution_date] if px is not None else None
                    locked, reason = _is_locked(row, side, cfg)
                    if px is None:
                        locked, reason = True, "missing_execution_price"
                    if locked:
                        blocked.append((code, side, reason, requested))
                        continue

                    executable = min(requested, available_weight)
                    if executable <= 1e-10:
                        blocked.append((code, side, "insufficient_cash_weight", requested))
                        continue

                    new_w = old_w + executable
                    delta = executable
                    notional = nav * abs(delta)
                    fee = _fee_breakdown(notional, side, cfg)
                    costs += fee["total"]
                    turnover_abs += abs(delta)
                    new_holdings[code] = new_w
                    available_weight -= executable
                    trade_rows.append({
                        "date": execution_date, "signal_date": rebalance_signal_date,
                        "symbol": code, "side": side, "status": "FILLED",
                        "weight_delta": delta, "reference_close": px,
                        "estimated_notional": notional, **fee,
                        "estimated_cost": fee["total"], "blocked": False,
                    })

                # A desired holding already at target remains unchanged.
                holdings = {c: w for c, w in new_holdings.items() if w > 1e-10}

                for code, side, reason, requested_weight in blocked:
                    trade_rows.append({
                        "date": execution_date, "signal_date": rebalance_signal_date,
                        "symbol": code, "side": side, "status": "BLOCKED",
                        "weight_delta": np.nan, "requested_weight_delta": requested_weight,
                        "reference_close": np.nan, "estimated_notional": 0.0,
                        "commission": 0.0, "transfer_fee": 0.0,
                        "stamp_duty": 0.0, "slippage": 0.0, "total": 0.0,
                        "estimated_cost": 0.0, "blocked": True,
                        "block_reason": reason,
                    })

        # 3) Charge costs once, after gross mark-to-market and at the execution
        # close. The portfolio is a weight-level approximation, not share-lot
        # accounting; costs are an explicit NAV drag.
        nav -= costs
        if nav <= 0:
            raise RuntimeError("NAV 已小于或等于 0，回测停止")

        for code, weight in holdings.items():
            holding_rows.append({
                "date": execution_date,
                "signal_date": rebalance_signal_date,
                "symbol": code, "weight": weight, "top_k": k,
            })

        # Benchmark return uses the same interval as the portfolio gross return.
        bench_ret = 0.0
        if previous_execution_date is not None:
            if previous_execution_date in benchmark.index and execution_date in benchmark.index:
                b0 = benchmark.loc[previous_execution_date]
                b1 = benchmark.loc[execution_date]
                if pd.notna(b0) and pd.notna(b1) and float(b0) > 0:
                    bench_ret = float(b1) / float(b0) - 1.0

        # The return in this row was generated by the portfolio selected using
        # active_signal_date; current rebalance uses rebalance_signal_date.
        daily_rows.append({
            "date": execution_date,
            "execution_date": execution_date,
            "return_start_date": previous_execution_date,
            "return_end_date": execution_date if previous_execution_date is not None else pd.NaT,
            "return_signal_date": active_signal_date,
            "rebalance_signal_date": rebalance_signal_date,
            "signal_date": rebalance_signal_date,  # backward-compatible alias
            "gross_asset_return": gross_return,
            "nav": nav,
            "turnover_one_way": turnover_abs / 2.0,
            "estimated_cost": costs,
            "benchmark_return": bench_ret,
            "holding_count": len(holdings),
            "cash_weight": max(0.0, 1.0 - sum(holdings.values())),
            "blocked_orders": len(blocked),
            "missing_valuation_count": missing_marks,
            "top_k": k,
        })

        previous_execution_date = execution_date
        active_signal_date = rebalance_signal_date

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("没有生成有效日收益")

    daily["strategy_return"] = daily["nav"].pct_change()
    daily.loc[daily.index[0], "strategy_return"] = (
        daily.loc[daily.index[0], "nav"] / cfg.initial_capital - 1.0
    )
    daily["benchmark_nav"] = cfg.initial_capital * (
        1.0 + daily["benchmark_return"].fillna(0.0)
    ).cumprod()
    daily["strategy_nav"] = daily["nav"]
    daily["excess_return"] = (
        daily["strategy_return"].fillna(0.0) -
        daily["benchmark_return"].fillna(0.0)
    )

    r = daily["strategy_return"].dropna()
    total = daily["strategy_nav"].iloc[-1] / cfg.initial_capital - 1.0
    years = max(len(r) / 252.0, 1.0 / 252.0)
    annual = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1 else -1.0
    vol = r.std(ddof=1) * np.sqrt(252) if len(r) > 1 else np.nan
    sharpe = (
        r.mean() / r.std(ddof=1) * np.sqrt(252)
        if len(r) > 1 and r.std(ddof=1) > 0 else np.nan
    )
    peak = daily["strategy_nav"].cummax()
    max_dd = (daily["strategy_nav"] / peak - 1.0).min()
    calmar = annual / abs(max_dd) if max_dd < 0 else np.nan
    bench_total = daily["benchmark_nav"].iloc[-1] / cfg.initial_capital - 1.0

    trade_df = pd.DataFrame(trade_rows)
    daily_cost = float(daily["estimated_cost"].sum())
    trade_cost = float(trade_df.loc[~trade_df["blocked"], "total"].sum()) if not trade_df.empty else 0.0
    if not np.isclose(daily_cost, trade_cost, rtol=1e-8, atol=0.02):
        raise AssertionError(
            f"成本账本不一致: daily={daily_cost:.4f}, trades={trade_cost:.4f}"
        )

    metrics = {
        "strategy": f"Ridge_Top{k}_EqualWeight",
        "top_k": k,
        "start_date": str(daily["date"].min().date()),
        "end_date": str(daily["date"].max().date()),
        "trading_days": len(daily),
        "initial_capital": cfg.initial_capital,
        "final_nav": float(daily["strategy_nav"].iloc[-1]),
        "total_return": total,
        "annualized_return": annual,
        "annualized_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "benchmark_total_return": bench_total,
        "excess_total_return": total - bench_total,
        "mean_one_way_turnover": daily["turnover_one_way"].mean(),
        "sum_estimated_cost": daily_cost,
        "trade_log_cost": trade_cost,
        "cost_reconciliation_diff": daily_cost - trade_cost,
        "blocked_order_count": int(daily["blocked_orders"].sum()),
        "missing_valuation_count": int(daily["missing_valuation_count"].sum()),
        "average_holdings": daily["holding_count"].mean(),
    }
    return metrics, daily, pd.DataFrame(holding_rows), trade_df


def run_all(predictions, raw, qfq, benchmark, cfg):
    results = []
    cfg.results_path.mkdir(parents=True, exist_ok=True)
    for k in cfg.top_ks:
        metrics, daily, holdings, trades = run_one_k(
            k, predictions, raw, qfq, benchmark, cfg
        )
        out = cfg.results_path / f"Ridge_Top{k}"
        out.mkdir(parents=True, exist_ok=True)
        daily.to_csv(out / "daily_returns.csv", index=False, encoding="utf-8-sig")
        holdings.to_csv(out / "daily_holdings.csv", index=False, encoding="utf-8-sig")
        trades.to_csv(out / "trade_log.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([metrics]).to_csv(
            out / "performance_metrics.csv", index=False, encoding="utf-8-sig"
        )
        results.append(metrics)
    summary = pd.DataFrame(results)
    summary.to_csv(
        cfg.results_path / "strategy_comparison.csv",
        index=False, encoding="utf-8-sig"
    )
    return summary
