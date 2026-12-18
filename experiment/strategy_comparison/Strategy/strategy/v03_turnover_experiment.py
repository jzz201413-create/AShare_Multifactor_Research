"""
AQCM Portfolio Turnover & Alpha Decay Experiment v0.3.4
Fixed-universe, benchmark-calendar, cost-aligned research backtest.

Execution convention:
- Signal formed after close on T.
- Rebalance at T+1 close using T signal.
- Portfolio return is close(T+1) -> close(T+2).
- Weight-based approximation; not share-lot execution.
"""
from __future__ import annotations
import argparse, json, math, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .data_loader import load_universe, load_predictions, load_price_panels, load_benchmark
except ImportError:
    from data_loader import load_universe, load_predictions, load_price_panels, load_benchmark


@dataclass
class Config:
    start_date: str
    end_date: str
    initial_capital: float = 1_000_000.0
    top_k: int = 20
    buffer_k: int = 30
    weekly_step: int = 5
    turnover_trigger: float = 0.20
    commission_rate: float = 0.0003
    minimum_commission: float = 5.0
    transfer_fee_rate: float = 0.00001
    stamp_duty_rate: float = 0.0005
    slippage_rate: float = 0.001
    limit_thresholds_pct: tuple = (9.5, 19.5, 29.5)
    limit_lock_tolerance_pct: float = 0.35
    annualization: int = 252


def fee(notional, side, cfg):
    if notional <= 0:
        return 0.0
    commission = max(cfg.minimum_commission, notional * cfg.commission_rate)
    transfer = notional * cfg.transfer_fee_rate
    stamp = notional * cfg.stamp_duty_rate if side == "SELL" else 0.0
    return commission + transfer + stamp + notional * cfg.slippage_rate


def is_locked(row, side, cfg):
    if row is None:
        return True, "missing_or_suspended"
    close = row.get("close", np.nan)
    if pd.isna(close) or close <= 0:
        return True, "missing_or_suspended"
    vals = [row.get(c, np.nan) for c in ("open", "high", "low", "close")]
    if any(pd.isna(v) for v in vals):
        return True, "missing_ohlc"
    flat = max(vals) - min(vals) <= max(0.01, abs(float(close)) * 1e-5)
    pct = row.get("change_pct", np.nan)
    if flat and pd.notna(pct):
        for threshold in cfg.limit_thresholds_pct:
            if abs(abs(float(pct)) - threshold) <= cfg.limit_lock_tolerance_pct:
                if side == "BUY" and float(pct) > 0:
                    return True, "suspected_limit_up_lock"
                if side == "SELL" and float(pct) < 0:
                    return True, "suspected_limit_down_lock"
    return False, ""


def _ranked_signal(predictions):
    return {d: g.sort_values(["prediction", "symbol"], ascending=[False, True])["symbol"].tolist()
            for d, g in predictions.groupby("date", sort=True)}


def _target_weights(ranked, current, mode, cfg, weighting="equal"):
    if not ranked:
        return current.copy()
    if mode == "buffer":
        rank = {s: i + 1 for i, s in enumerate(ranked)}
        chosen = [s for s in current if rank.get(s, 10**9) <= cfg.buffer_k]
        for s in ranked:
            if len(chosen) >= cfg.top_k:
                break
            if s not in chosen:
                chosen.append(s)
        selected = chosen[:cfg.top_k]
    else:
        selected = ranked[:cfg.top_k]
    if not selected:
        return current.copy()
    if weighting == "rank_linear":
        # Higher-ranked names receive linearly larger weights; rank 1 gets n units.
        raw_w = {s: float(len(selected) - i) for i, s in enumerate(selected)}
        denom = sum(raw_w.values())
        return {s: w / denom for s, w in raw_w.items()}
    if weighting != "equal":
        raise ValueError(f"unsupported weighting scheme: {weighting}")
    return {s: 1.0 / len(selected) for s in selected}


def _price_row(raw, code, date):
    panel = raw.get(code)
    return panel.loc[date] if panel is not None and date in panel.index else None


def _metrics(daily, cfg, name):
    r = daily.strategy_return.dropna()
    total = daily.strategy_nav.iloc[-1] / cfg.initial_capital - 1
    gross_total = daily.gross_nav.iloc[-1] / cfg.initial_capital - 1 if "gross_nav" in daily else np.nan
    years = max(len(r) / cfg.annualization, 1 / cfg.annualization)
    annual = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    vol = r.std(ddof=1) * math.sqrt(cfg.annualization) if len(r) > 1 else np.nan
    sharpe = r.mean() / r.std(ddof=1) * math.sqrt(cfg.annualization) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan
    dd = (daily.strategy_nav / daily.strategy_nav.cummax() - 1).min()
    bret = daily.benchmark_nav.iloc[-1] / cfg.initial_capital - 1
    return {
        "strategy": name, "start_date": str(daily.date.min().date()), "end_date": str(daily.date.max().date()),
        "trading_days": len(daily), "final_nav": float(daily.strategy_nav.iloc[-1]),
        "total_return": total, "gross_total_return": gross_total,
        "cost_drag_return": gross_total-total if np.isfinite(gross_total) else np.nan,
        "annualized_return": annual, "annualized_volatility": vol,
        "sharpe": sharpe, "max_drawdown": dd, "benchmark_total_return": bret,
        "excess_total_return": total - bret, "mean_one_way_turnover": daily.turnover_one_way.mean(),
        "total_estimated_cost": daily.estimated_cost.sum(), "blocked_order_count": int(daily.blocked_orders.sum()),
        "average_holdings": daily.holding_count.mean(), "average_cash_weight": daily.cash_weight.mean()
    }



def _fee_components(notional, side, cfg):
    if notional <= 0:
        return {"commission": 0.0, "transfer_fee": 0.0,
                "stamp_duty": 0.0, "slippage": 0.0, "total": 0.0}
    commission = max(cfg.minimum_commission, notional * cfg.commission_rate)
    transfer = notional * cfg.transfer_fee_rate
    stamp = notional * cfg.stamp_duty_rate if side == "SELL" else 0.0
    slippage = notional * cfg.slippage_rate
    return {"commission": commission, "transfer_fee": transfer,
            "stamp_duty": stamp, "slippage": slippage,
            "total": commission + transfer + stamp + slippage}


def _execution_price(qfq, code, date):
    panel = qfq.get(code)
    if panel is None or date not in panel.index:
        return None
    value = panel.at[date, "close"]
    if pd.isna(value) or not np.isfinite(value) or float(value) <= 0:
        return None
    return float(value)


def _max_affordable_buy_quantity(cash, target_qty, price, cfg):
    """Continuous adjusted-unit quantity; solves cash >= notional + all buy fees."""
    if cash <= 0 or target_qty <= 0 or price <= 0:
        return 0.0
    def required(qty):
        notional = qty * price
        return notional + _fee_components(notional, "BUY", cfg)["total"]
    if required(target_qty) <= cash + 1e-8:
        return target_qty
    lo, hi = 0.0, target_qty
    for _ in range(70):
        mid = (lo + hi) / 2.0
        if required(mid) <= cash:
            lo = mid
        else:
            hi = mid
    return lo


def run_strategy(name, mode, predictions, raw, qfq, benchmark, cfg, weighting="equal"):
    """
    Self-financing adjusted-unit backtest.

    Signals formed after T close are executed at T+1 close. Existing positions
    are marked from the previous close to the execution close; trading then
    occurs at that close. Cash, adjusted units, transaction fees and NAV are
    explicitly reconciled. QFQ closes are used consistently as synthetic
    adjusted-unit prices; units are not literal exchange share lots.
    """
    signals = _ranked_signal(predictions)
    all_cal = pd.DatetimeIndex(benchmark.index.sort_values().unique())
    all_cal = all_cal[all_cal >= pd.Timestamp(cfg.start_date) - pd.Timedelta(days=10)]
    end_pos = all_cal.searchsorted(pd.Timestamp(cfg.end_date), side="right")
    cal = all_cal[:min(len(all_cal), end_pos + 2)]
    cal = pd.DatetimeIndex(cal[cal >= pd.Timestamp(cfg.start_date)])
    if len(cal) < 3:
        raise ValueError("基准交易日历不足；需覆盖回测区间并包含末日后的估值/执行日")

    cash = float(cfg.initial_capital)
    units = {}
    last_marks = {}
    daily_rows, holding_rows, trade_rows = [], [], []
    previous_nav = float(cfg.initial_capital)
    previous_date = None

    for i in range(1, len(cal)):
        exec_date, signal_date = pd.Timestamp(cal[i]), pd.Timestamp(cal[i-1])
        start_nav = cash + sum(qty * last_marks.get(code, 0.0)
                               for code, qty in units.items())
        missing_marks = 0
        gross_pnl = 0.0

        # Mark carried positions to the current close before trading.
        current_prices = {}
        for code, qty in list(units.items()):
            px = _execution_price(qfq, code, exec_date)
            if px is None:
                px = last_marks.get(code)
                missing_marks += 1
            if px is None:
                raise RuntimeError(f"{exec_date.date()} {code}: 无可用估值价格")
            old_px = last_marks.get(code, px)
            gross_pnl += qty * (px - old_px)
            current_prices[code] = px
            last_marks[code] = px
        marked_nav = cash + sum(qty * current_prices.get(code, last_marks.get(code, 0.0))
                                for code, qty in units.items())
        if marked_nav <= 0:
            raise RuntimeError(f"NAV <= 0 at {exec_date.date()}")

        costs = 0.0
        buy_notional = sell_notional = 0.0
        buy_turnover = sell_turnover = 0.0
        blocked = []
        ranked = signals.get(signal_date)
        do_rebalance = ranked is not None
        if do_rebalance and mode == "weekly":
            do_rebalance = ((i - 1) % max(int(cfg.weekly_step), 1) == 0)
        if do_rebalance:
            current_weights = {
                code: qty * current_prices.get(code, last_marks.get(code, 0.0)) / marked_nav
                for code, qty in units.items()
            }
            desired = _target_weights(ranked, current_weights,
                                      "buffer" if mode == "buffer" else "top",
                                      cfg, weighting)
            desired_turnover = sum(abs(desired.get(s, 0.0) - current_weights.get(s, 0.0))
                                   for s in set(desired) | set(current_weights)) / 2.0
            if mode == "threshold" and desired_turnover < cfg.turnover_trigger:
                do_rebalance = False

        if do_rebalance:
            # Sell reductions first. Blocked sells remain invested and are not
            # silently redistributed to other names.
            sell_codes = sorted(
                code for code in set(units) | set(desired)
                if units.get(code, 0.0) > 0 and
                desired.get(code, 0.0) * marked_nav <
                units.get(code, 0.0) * current_prices.get(code, last_marks.get(code, 0.0)) - 1e-8
            )
            for code in sell_codes:
                px = current_prices.get(code, _execution_price(qfq, code, exec_date))
                row = _price_row(raw, code, exec_date)
                locked, reason = is_locked(row, "SELL", cfg)
                if px is None:
                    locked, reason = True, "missing_execution_price"
                if locked:
                    blocked.append((code, "SELL", reason))
                    continue
                current_value = units[code] * px
                target_value = desired.get(code, 0.0) * marked_nav
                qty = min(units[code], max(0.0, (current_value - target_value) / px))
                if qty <= 1e-12:
                    continue
                notional = qty * px
                fees = _fee_components(notional, "SELL", cfg)
                proceeds = notional - fees["total"]
                cash += proceeds
                units[code] -= qty
                if units[code] <= 1e-10:
                    units.pop(code, None)
                    last_marks.pop(code, None)
                costs += fees["total"]
                sell_notional += notional
                sell_turnover += notional / marked_nav
                trade_rows.append({
                    "date": exec_date, "signal_date": signal_date, "symbol": code,
                    "side": "SELL", "status": "FILLED", "adjusted_units": qty,
                    "reference_close_qfq": px, "estimated_notional": notional,
                    **fees, "cash_flow": proceeds, "blocked": False
                })

            # Buy increases in descending target-weight order. Cash affordability
            # includes minimum commission and all variable fees.
            buy_codes = sorted(
                (code for code in set(units) | set(desired)
                 if desired.get(code, 0.0) * marked_nav >
                 units.get(code, 0.0) * current_prices.get(code, _execution_price(qfq, code, exec_date) or 0.0) + 1e-8),
                key=lambda code: desired.get(code, 0.0), reverse=True
            )
            for code in buy_codes:
                px = _execution_price(qfq, code, exec_date)
                row = _price_row(raw, code, exec_date)
                locked, reason = is_locked(row, "BUY", cfg)
                if px is None:
                    locked, reason = True, "missing_execution_price"
                if locked:
                    blocked.append((code, "BUY", reason))
                    continue
                current_qty = units.get(code, 0.0)
                current_value = current_qty * px
                target_value = desired.get(code, 0.0) * marked_nav
                requested_qty = max(0.0, (target_value - current_value) / px)
                qty = _max_affordable_buy_quantity(cash, requested_qty, px, cfg)
                if qty <= 1e-10:
                    blocked.append((code, "BUY", "insufficient_cash_after_fees"))
                    continue
                notional = qty * px
                fees = _fee_components(notional, "BUY", cfg)
                total_outflow = notional + fees["total"]
                # Numerical guard: never allow a negative cash balance.
                if total_outflow > cash + 1e-6:
                    qty = _max_affordable_buy_quantity(cash, qty, px, cfg)
                    notional = qty * px
                    fees = _fee_components(notional, "BUY", cfg)
                    total_outflow = notional + fees["total"]
                if qty <= 1e-10 or total_outflow > cash + 1e-5:
                    blocked.append((code, "BUY", "cash_constraint"))
                    continue
                cash -= total_outflow
                units[code] = current_qty + qty
                last_marks[code] = px
                costs += fees["total"]
                buy_notional += notional
                buy_turnover += notional / marked_nav
                trade_rows.append({
                    "date": exec_date, "signal_date": signal_date, "symbol": code,
                    "side": "BUY", "status": "FILLED", "adjusted_units": qty,
                    "reference_close_qfq": px, "estimated_notional": notional,
                    **fees, "cash_flow": -total_outflow, "blocked": False
                })

            for code, side, reason in blocked:
                trade_rows.append({
                    "date": exec_date, "signal_date": signal_date, "symbol": code,
                    "side": side, "status": "BLOCKED", "adjusted_units": 0.0,
                    "reference_close_qfq": np.nan, "estimated_notional": 0.0,
                    "commission": 0.0, "transfer_fee": 0.0, "stamp_duty": 0.0,
                    "slippage": 0.0, "total": 0.0, "cash_flow": 0.0,
                    "blocked": True, "block_reason": reason
                })

        # Reconcile NAV from cash + marked holdings. Costs are already debited
        # from cash and must not be deducted a second time.
        final_prices = {}
        for code in units:
            px = _execution_price(qfq, code, exec_date)
            if px is None:
                px = last_marks.get(code)
                missing_marks += 1
            final_prices[code] = px
            last_marks[code] = px
        nav = cash + sum(qty * final_prices[code] for code, qty in units.items())
        if cash < -1e-5:
            raise AssertionError(f"Negative cash at {exec_date.date()}: {cash}")
        if not np.isfinite(nav) or nav <= 0:
            raise RuntimeError(f"Invalid NAV at {exec_date.date()}: {nav}")

        trade_cost_sum = sum(float(t.get("total", 0.0)) for t in trade_rows
                             if t.get("date") == exec_date and t.get("status") == "FILLED")
        if not np.isclose(trade_cost_sum, costs, rtol=1e-9, atol=1e-5):
            raise AssertionError(f"Trade cost reconciliation failed at {exec_date.date()}")
        asset_value = nav - cash
        weight_sum = asset_value / nav
        if weight_sum > 1.0 + 1e-8:
            raise AssertionError(f"Portfolio over-invested at {exec_date.date()}: {weight_sum}")

        for code, qty in units.items():
            value = qty * final_prices[code]
            holding_rows.append({
                "date": exec_date, "signal_date": signal_date, "symbol": code,
                "adjusted_units": qty, "price_qfq": final_prices[code],
                "market_value": value, "weight": value / nav
            })

        benchmark_return = 0.0
        if previous_date is not None and previous_date in benchmark.index and exec_date in benchmark.index:
            b0, b1 = benchmark.loc[previous_date], benchmark.loc[exec_date]
            if pd.notna(b0) and pd.notna(b1) and b0 > 0:
                benchmark_return = float(b1) / float(b0) - 1.0

        daily_return = nav / previous_nav - 1.0
        daily_rows.append({
            "date": exec_date, "execution_date": exec_date,
            "signal_date": signal_date, "nav": nav, "strategy_return": daily_return,
            "gross_pnl_before_cost": gross_pnl, "estimated_cost": costs,
            "cash": cash, "cash_weight": cash / nav,
            "market_value": asset_value, "portfolio_weight_sum": weight_sum,
            "turnover_one_way": (buy_notional + sell_notional) / (2.0 * max(marked_nav, 1e-12)),
            "buy_notional": buy_notional, "sell_notional": sell_notional,
            "buy_turnover": buy_turnover, "sell_turnover": sell_turnover,
            "benchmark_return": benchmark_return, "holding_count": len(units),
            "blocked_orders": len(blocked), "missing_valuation_count": missing_marks,
            "accounting_error": nav - (cash + sum(qty * final_prices[code]
                                                    for code, qty in units.items()))
        })
        previous_nav, previous_date = nav, exec_date

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError(f"{name}: 没有有效收益记录")
    daily["strategy_nav"] = daily["nav"]
    # Independent gross ledger: gross P&L is accumulated without using net NAV
    # as its denominator. Trading costs are already reflected only in net NAV.
    daily["gross_nav"] = cfg.initial_capital + daily["gross_pnl_before_cost"].cumsum()
    daily["benchmark_nav"] = cfg.initial_capital * (
        1.0 + daily["benchmark_return"].fillna(0.0)
    ).cumprod()
    daily["excess_return"] = daily["strategy_return"] - daily["benchmark_return"]
    metrics = _metrics(daily, cfg, name)
    metrics.update({
        "accounting_model": "self_financing_adjusted_units",
        "final_cash": float(daily.cash.iloc[-1]),
        "final_market_value": float(daily.market_value.iloc[-1]),
        "max_abs_accounting_error": float(daily.accounting_error.abs().max()),
        "total_buy_notional": float(daily.buy_notional.sum()),
        "total_sell_notional": float(daily.sell_notional.sum()),
        "total_trade_cost": float(daily.estimated_cost.sum()),
        "cash_never_negative": bool((daily.cash >= -1e-5).all()),
        "portfolio_weight_never_over_one": bool((daily.portfolio_weight_sum <= 1.0 + 1e-8).all())
    })
    return metrics, daily, pd.DataFrame(holding_rows), pd.DataFrame(trade_rows)


def newey_west_mean(values, max_lag):
    """HAC standard error and t-statistic for a sample mean (Bartlett kernel)."""
    x = pd.Series(values).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return np.nan, np.nan, n
    mu = float(x.mean())
    u = x - mu
    if np.allclose(u, 0.0, rtol=0.0, atol=1e-14):
        return 0.0, np.nan, n
    lag = min(max(int(max_lag), 0), n - 1)
    gamma0 = float(np.dot(u, u) / n)
    long_run_var = gamma0
    for k in range(1, lag + 1):
        gamma = float(np.dot(u[k:], u[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        long_run_var += 2.0 * weight * gamma
    se = math.sqrt(max(long_run_var, 0.0) / n)
    t_stat = mu / se if se > 0 else np.nan
    return se, t_stat, n


def calculate_alpha_decay(predictions, qfq, market_calendar, horizons=(1,2,3,5,10,15,20)):
    """Forward returns use a common market-session horizon for every security."""
    cal = pd.DatetimeIndex(market_calendar).sort_values().unique()
    rows=[]
    for signal_date, group in predictions.groupby("date",sort=True):
        loc=cal.get_indexer([signal_date])[0]
        if loc < 0: continue
        pred=group.drop_duplicates("symbol").set_index("symbol")["prediction"]
        for h in horizons:
            target_pos=loc+h
            if target_pos >= len(cal): continue
            target_date=cal[target_pos]
            actual={}
            for code in pred.index:
                panel=qfq.get(code)
                if panel is None or signal_date not in panel.index or target_date not in panel.index: continue
                p0,p1=panel.at[signal_date,"close"],panel.at[target_date,"close"]
                if pd.notna(p0) and pd.notna(p1) and p0>0: actual[code]=p1/p0-1
            common=pred.index.intersection(pd.Index(actual))
            if len(common)<20: continue
            x,y=pred.loc[common],pd.Series(actual).loc[common]
            ic=x.corr(y,method="spearman")
            rows.append({"signal_date":signal_date,"horizon_sessions":h,"target_date":target_date,
                         "cross_section":len(common),"rank_ic":ic})
    daily=pd.DataFrame(rows)
    if daily.empty: return daily,pd.DataFrame()
    summary=daily.groupby("horizon_sessions").agg(observations=("rank_ic","count"),
        mean_rank_ic=("rank_ic","mean"),std_rank_ic=("rank_ic","std"),
        positive_ratio=("rank_ic",lambda s:(s>0).mean()),
        mean_cross_section=("cross_section","mean"),min_cross_section=("cross_section","min"),
        max_cross_section=("cross_section","max")).reset_index()
    summary["rank_icir"]=summary.mean_rank_ic/summary.std_rank_ic.replace(0,np.nan)
    hac_rows=[]
    for _, row in summary.iterrows():
        h=int(row.horizon_sessions)
        # Forward returns overlap. HAC lag is at least h-1 sessions.
        auto_lag=max(h-1, int(4*(max(int(row.observations),1)/100)**(2/9)))
        se,tstat,n=newey_west_mean(daily.loc[daily.horizon_sessions.eq(h),"rank_ic"],auto_lag)
        hac_rows.append({"hac_lag":min(auto_lag,max(n-1,0)),"hac_se_mean_rank_ic":se,
                         "hac_t_stat":tstat,"hac_ci95_lower":row.mean_rank_ic-1.96*se if np.isfinite(se) else np.nan,
                         "hac_ci95_upper":row.mean_rank_ic+1.96*se if np.isfinite(se) else np.nan})
    summary=pd.concat([summary.reset_index(drop=True),pd.DataFrame(hac_rows)],axis=1)
    fit=summary[(summary.mean_rank_ic>0)&np.isfinite(summary.mean_rank_ic)].copy()
    lam=half=slope_out=intercept_out=r2=np.nan; fit_n=len(fit)
    if fit_n>=3:
        x=fit.horizon_sessions.to_numpy(float); y=np.log(fit.mean_rank_ic.to_numpy(float))
        slope,intercept=np.polyfit(x,y,1); yhat=intercept+slope*x
        ss_res=np.sum((y-yhat)**2); ss_tot=np.sum((y-y.mean())**2)
        r2=1-ss_res/ss_tot if ss_tot>0 else np.nan
        slope_out=float(slope); intercept_out=float(intercept)
        if slope<0: lam=-float(slope); half=math.log(2)/lam
    summary["fitted_log_ic_slope"]=slope_out
    summary["fitted_log_ic_intercept"]=intercept_out
    summary["fitted_decay_lambda"]=lam
    summary["estimated_half_life_sessions"]=half
    summary["decay_fit_r2"]=r2
    summary["decay_fit_horizons"]=fit_n
    summary["half_life_interpretation"]=("exponential_decay_fit" if np.isfinite(half) else
        ("no_decay_slope" if np.isfinite(slope_out) and slope_out>=0 else "insufficient_fit"))
    return daily,summary


def signal_portfolio_diagnostics(predictions, qfq, market_calendar,
                                  horizons=(1,2,3,5,10,15,20), min_cross_section=20):
    """
    Signal formed at T close; hypothetical entry at T+1 close; exit h sessions
    after entry. Top-minus-bottom is a predictive spread diagnostic, not a
    directly tradable A-share long-short strategy.
    """
    cal = pd.DatetimeIndex(market_calendar).sort_values().unique()
    rows = []
    for signal_date, group in predictions.groupby("date", sort=True):
        pos = cal.get_indexer([pd.Timestamp(signal_date)])[0]
        if pos < 0 or pos + 1 >= len(cal):
            continue
        entry_date = cal[pos + 1]
        pred = group.drop_duplicates("symbol").set_index("symbol")["prediction"]
        for h in horizons:
            exit_pos = pos + 1 + int(h)
            if exit_pos >= len(cal):
                continue
            exit_date = cal[exit_pos]
            actual = {}
            for symbol in pred.index:
                panel = qfq.get(symbol)
                if panel is None or entry_date not in panel.index or exit_date not in panel.index:
                    continue
                p0, p1 = panel.at[entry_date, "close"], panel.at[exit_date, "close"]
                if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                    value = p1 / p0 - 1
                    if np.isfinite(value):
                        actual[symbol] = value
            common = pred.index.intersection(pd.Index(actual))
            if len(common) < min_cross_section:
                continue
            x = pred.loc[common]
            y = pd.Series(actual).loc[common]
            ic = x.corr(y, method="spearman")
            frame = pd.DataFrame({"prediction": x, "forward_return": y})
            frame["rank"] = frame.prediction.rank(method="first", ascending=False)
            frame["bucket"] = pd.qcut(frame["rank"], q=5, labels=False, duplicates="drop")
            top = frame.loc[frame.bucket == frame.bucket.min(), "forward_return"].mean()
            bottom = frame.loc[frame.bucket == frame.bucket.max(), "forward_return"].mean()
            rows.append({
                "signal_date": signal_date, "entry_date": entry_date, "exit_date": exit_date,
                "horizon_sessions": int(h), "cross_section": len(common),
                "rank_ic": ic, "top_quintile_return": top,
                "bottom_quintile_return": bottom, "top_minus_bottom": top-bottom
            })
    daily = pd.DataFrame(rows)
    if daily.empty:
        return daily, pd.DataFrame()
    summaries = []
    for h, group in daily.groupby("horizon_sessions", sort=True):
        n = len(group)
        lag = max(int(h)-1, int(4*(max(n, 1)/100)**(2/9)))
        ic_se, ic_t, ic_n = newey_west_mean(group.rank_ic, lag)
        spread_se, spread_t, spread_n = newey_west_mean(group.top_minus_bottom, lag)
        summaries.append({
            "horizon_sessions": int(h), "observations": n,
            "mean_rank_ic": group.rank_ic.mean(), "rank_ic_std": group.rank_ic.std(),
            "rank_icir": group.rank_ic.mean()/group.rank_ic.std() if group.rank_ic.std() > 0 else np.nan,
            "rank_ic_hac_se": ic_se, "rank_ic_hac_t": ic_t,
            "rank_ic_hac_ci95_low": group.rank_ic.mean()-1.96*ic_se if np.isfinite(ic_se) else np.nan,
            "rank_ic_hac_ci95_high": group.rank_ic.mean()+1.96*ic_se if np.isfinite(ic_se) else np.nan,
            "mean_top_quintile_return": group.top_quintile_return.mean(),
            "mean_bottom_quintile_return": group.bottom_quintile_return.mean(),
            "mean_top_minus_bottom": group.top_minus_bottom.mean(),
            "spread_hac_se": spread_se, "spread_hac_t": spread_t,
            "spread_hac_ci95_low": group.top_minus_bottom.mean()-1.96*spread_se if np.isfinite(spread_se) else np.nan,
            "spread_hac_ci95_high": group.top_minus_bottom.mean()+1.96*spread_se if np.isfinite(spread_se) else np.nan,
            "mean_cross_section": group.cross_section.mean(), "hac_lag": min(lag, max(n-1, 0))
        })
    return daily, pd.DataFrame(summaries)


def main():
    p=argparse.ArgumentParser(description="AQCM v0.3.4 self-financing portfolio and signal diagnostics")
    p.add_argument("--predictions",required=True)
    p.add_argument("--universe",default="representative_100.csv")
    p.add_argument("--benchmark",required=True)
    p.add_argument("--start",required=True); p.add_argument("--end",required=True)
    p.add_argument("--raw-dir",default="Data/Raw/Stock_Daily")
    p.add_argument("--qfq-dir",default="Data/QFQ/Stock_Daily")
    p.add_argument("--output",default="Research/PortfolioTurnover/v0.3.4")
    p.add_argument("--capital",type=float,default=1_000_000)
    p.add_argument("--top-k",type=int,default=20)
    p.add_argument("--horizons",default="1,2,3,5,10,15,20")
    p.add_argument("--slippage-bps",default="0,2,5,10,15,20")
    p.add_argument("--baseline-slippage-bps",type=float,default=10.0)
    p.add_argument("--min-cross-section",type=int,default=20)
    a=p.parse_args()

    horizons=sorted({int(x.strip()) for x in a.horizons.split(",") if x.strip()})
    slippages=sorted({float(x.strip()) for x in a.slippage_bps.split(",") if x.strip()})
    if not horizons or any(h<1 for h in horizons):
        raise ValueError("--horizons 必须是正整数")
    if not slippages or any(s<0 or s>200 for s in slippages):
        raise ValueError("--slippage-bps 必须位于 [0,200]")
    if a.top_k < 2:
        raise ValueError("--top-k 至少为2")

    cfg=Config(a.start,a.end,initial_capital=a.capital,top_k=a.top_k)
    cfg.slippage_rate=a.baseline_slippage_bps/10000.0
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)

    universe=load_universe(a.universe)
    predictions=load_predictions(a.predictions,universe,a.start,a.end)
    if predictions.empty:
        raise ValueError("固定股票池与预测文件在指定区间没有交集")
    pred_codes=set(predictions.symbol.unique())
    raw,qfq=load_price_panels(universe,a.raw_dir,a.qfq_dir,a.start,a.end)
    benchmark=load_benchmark(a.benchmark).sort_index()
    eligible=sorted(set(raw)&set(qfq)&pred_codes)
    if len(eligible)<a.top_k:
        raise ValueError(f"有效股票数 {len(eligible)} 小于 top_k={a.top_k}")
    predictions=predictions[predictions.symbol.isin(eligible)].copy()
    raw={k:v for k,v in raw.items() if k in eligible}
    qfq={k:v for k,v in qfq.items() if k in eligible}
    calendar=benchmark.index[(benchmark.index>=pd.Timestamp(a.start)-pd.Timedelta(days=10)) &
                             (benchmark.index<=pd.Timestamp(a.end)+pd.Timedelta(days=45))]
    if len(calendar)<max(horizons)+3:
        raise ValueError("基准交易日历不足以支持最长持有期限和期末估值")
    benchmark_run=benchmark.loc[(benchmark.index>=pd.Timestamp(a.start)-pd.Timedelta(days=10)) &
                                (benchmark.index<=pd.Timestamp(a.end)+pd.Timedelta(days=45))]

    # 1) Pure signal diagnostics: no portfolio costs or portfolio weight constraints.
    print("[RUN] signal diagnostics",flush=True)
    signal_daily,signal_summary=signal_portfolio_diagnostics(
        predictions,qfq,calendar,horizons,min_cross_section=a.min_cross_section)
    signal_daily.to_csv(out/"signal_diagnostics_daily.csv",index=False,encoding="utf-8-sig")
    signal_summary.to_csv(out/"signal_diagnostics_summary.csv",index=False,encoding="utf-8-sig")

    # 2) Holding-horizon experiment at baseline slippage, equal-weight Top-K.
    horizon_rows=[]
    baseline_slippage=a.baseline_slippage_bps/10000.0
    for h in horizons:
        cfg.weekly_step=h
        cfg.slippage_rate=baseline_slippage
        name=f"Horizon_{h:02d}d_Equal"
        print(f"[RUN] holding horizon={h} sessions",flush=True)
        metrics,daily,holdings,trades=run_strategy(
            name,"weekly",predictions,raw,qfq,benchmark_run,cfg,weighting="equal")
        folder=out/"holding_horizon"/name; folder.mkdir(parents=True,exist_ok=True)
        daily.to_csv(folder/"daily_returns.csv",index=False,encoding="utf-8-sig")
        holdings.to_csv(folder/"daily_holdings.csv",index=False,encoding="utf-8-sig")
        trades.to_csv(folder/"trade_log.csv",index=False,encoding="utf-8-sig")
        metrics["holding_horizon_sessions"]=h
        metrics["slippage_bps"]=a.baseline_slippage_bps
        horizon_rows.append(metrics)
    pd.DataFrame(horizon_rows).to_csv(out/"holding_horizon_comparison.csv",index=False,encoding="utf-8-sig")

    # 3) Cost sensitivity: same signal, same horizon, same weights, only slippage changes.
    cost_rows=[]
    for h in horizons:
        cfg.weekly_step=h
        for bps in slippages:
            cfg.slippage_rate=bps/10000.0
            name=f"H{h:02d}_Slip{bps:g}bps"
            print(f"[RUN] cost sensitivity H={h}, slippage={bps:g}bps",flush=True)
            metrics,daily,holdings,trades=run_strategy(
                name,"weekly",predictions,raw,qfq,benchmark_run,cfg,weighting="equal")
            metrics["holding_horizon_sessions"]=h
            metrics["slippage_bps"]=bps
            cost_rows.append(metrics)
    cost_df=pd.DataFrame(cost_rows)
    cost_df.to_csv(out/"cost_sensitivity.csv",index=False,encoding="utf-8-sig")
    # Per-horizon break-even slippage: linear interpolation of net total return around zero.
    be_rows=[]
    for h,g in cost_df.groupby("holding_horizon_sessions"):
        g=g.sort_values("slippage_bps")
        be=np.nan
        vals=g[["slippage_bps","total_return"]].dropna().to_numpy()
        for j in range(len(vals)-1):
            x0,y0=vals[j]; x1,y1=vals[j+1]
            if y0==0: be=x0; break
            if y0*y1<0:
                be=x0+(0-y0)*(x1-x0)/(y1-y0); break
        be_rows.append({"holding_horizon_sessions":h,"break_even_slippage_bps":be,
                        "observed_min_slippage_bps":g.slippage_bps.min(),
                        "observed_max_slippage_bps":g.slippage_bps.max(),
                        "return_at_min_slippage":g.iloc[0].total_return,
                        "return_at_max_slippage":g.iloc[-1].total_return,
                        "break_even_status":"interpolated_within_grid" if np.isfinite(be) else "not_bracketed_by_grid"})
    pd.DataFrame(be_rows).to_csv(out/"break_even_slippage.csv",index=False,encoding="utf-8-sig")

    # 4) Portfolio construction: equal vs rank-linear weights at selected horizons.
    construction_rows=[]
    construction_horizons=sorted(set([h for h in (1,5,10,20) if h in horizons]))
    cfg.slippage_rate=baseline_slippage
    for h in construction_horizons:
        cfg.weekly_step=h
        for weighting in ("equal","rank_linear"):
            name=f"H{h:02d}_{weighting}"
            print(f"[RUN] portfolio construction H={h}, weighting={weighting}",flush=True)
            metrics,daily,holdings,trades=run_strategy(
                name,"weekly",predictions,raw,qfq,benchmark_run,cfg,weighting=weighting)
            folder=out/"portfolio_construction"/name; folder.mkdir(parents=True,exist_ok=True)
            daily.to_csv(folder/"daily_returns.csv",index=False,encoding="utf-8-sig")
            holdings.to_csv(folder/"daily_holdings.csv",index=False,encoding="utf-8-sig")
            trades.to_csv(folder/"trade_log.csv",index=False,encoding="utf-8-sig")
            metrics["holding_horizon_sessions"]=h
            metrics["weighting"]=weighting
            construction_rows.append(metrics)
    pd.DataFrame(construction_rows).to_csv(out/"portfolio_construction_comparison.csv",index=False,encoding="utf-8-sig")

    metadata={
        "version":"v0.3.4","configured_universe_size":len(universe),
        "prediction_matched_symbols":len(pred_codes & set(universe)),
        "eligible_symbols_with_raw_qfq_and_predictions":len(eligible),
        "universe_symbols_without_prediction":sorted(set(universe)-pred_codes),
        "prediction_symbols_without_complete_raw_qfq":sorted(pred_codes-set(eligible)),
        "prediction_rows":len(predictions),"prediction_dates":int(predictions.date.nunique()),
        "benchmark_calendar_sessions":len(calendar),"calendar_source":"benchmark trading dates only",
        "execution":"signal at T close; entry/rebalance at T+1 close; horizon h return ends h benchmark sessions after entry",
        "holding_horizons_sessions":horizons,"slippage_sensitivity_bps":slippages,
        "baseline_slippage_bps":a.baseline_slippage_bps,"commission_rate":cfg.commission_rate,
        "minimum_commission":cfg.minimum_commission,"transfer_fee_rate":cfg.transfer_fee_rate,
        "stamp_duty_rate":cfg.stamp_duty_rate,"top_k":a.top_k,
        "signal_diagnostics":"cross-sectional RankIC and top-minus-bottom quintile return; spread is diagnostic, not a shortable strategy",
        "portfolio_weightings":["equal","rank_linear"],
         "accounting":"self-financing cash + synthetic QFQ adjusted units; not literal board-lot or corporate-action cash accounting",
        "execution_price_basis":"QFQ close used consistently for synthetic adjusted-unit fills and marks; raw OHLC used for lock heuristic",
        "cost_sensitivity":"only slippage varies; commission, transfer fee, stamp duty and minimum commission remain fixed",
        "limitations":["no market-cap-weighted portfolio because no point-in-time market-cap input is required or assumed",
                       "overlapping horizon observations use Newey-West HAC with lag at least h-1",
                       "break-even slippage is linearly interpolated only when zero return is bracketed by tested grid"]
    }
    (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"[DONE] {out.resolve()}",flush=True)


if __name__=="__main__":
    main()
