"""
Dynamic Factor Allocator v0.3.4

Input contracts:
factor_predictions.csv:
    date,symbol,factor,prediction
factor_history.csv:
    signal_date,label_date,symbol,factor,prediction,forward_return

Each history row must represent a factor prediction made at signal_date and
the subsequently realized forward_return, whose outcome became observable
at label_date. At allocation date d, only rows with label_date < d are used.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


REQUIRED_PRED = {"date", "symbol", "factor", "prediction"}
REQUIRED_HISTORY = {
    "signal_date", "label_date", "symbol", "factor", "prediction", "forward_return"
}


def _cross_sectional_rank_zscore(s):
    r = s.rank(method="average", pct=True)
    z = (r - r.mean()) / (r.std(ddof=0) + 1e-12)
    return z.clip(-3.0, 3.0)


def estimate_factor_weights(history, asof_date, lookback_sessions=60,
                            min_observations=20, max_weight=0.35,
                            temperature=0.02, shrinkage=0.50):
    """Estimate signed IC-based weights using only outcomes known before asof_date."""
    missing = REQUIRED_HISTORY - set(history.columns)
    if missing:
        raise ValueError(f"factor_history missing columns: {sorted(missing)}")
    h = history.copy()
    h["signal_date"] = pd.to_datetime(h["signal_date"]).dt.normalize()
    h["label_date"] = pd.to_datetime(h["label_date"]).dt.normalize()
    h["forward_return"] = pd.to_numeric(h["forward_return"], errors="coerce")
    h["prediction"] = pd.to_numeric(h["prediction"], errors="coerce")
    cutoff = pd.Timestamp(asof_date).normalize()
    h = h[(h.label_date < cutoff) & h.forward_return.notna() & h.prediction.notna()]
    if h.empty:
        return pd.DataFrame(columns=["factor", "mean_ic", "ic_std", "observations", "weight"])
    # Use the most recent distinct signal dates, not future label rows.
    dates = sorted(h.signal_date.unique())
    keep_dates = set(dates[-int(lookback_sessions):])
    h = h[h.signal_date.isin(keep_dates)]
    rows = []
    for factor, g in h.groupby("factor"):
        ics = []
        for _, day in g.groupby("signal_date"):
            if len(day) < 10 or day.prediction.nunique() < 2 or day.forward_return.nunique() < 2:
                continue
            ic = day.prediction.corr(day.forward_return, method="spearman")
            if np.isfinite(ic):
                ics.append(float(ic))
        if len(ics) >= min_observations:
            rows.append({"factor": factor, "mean_ic": float(np.mean(ics)),
                         "ic_std": float(np.std(ics, ddof=1)) if len(ics) > 1 else np.nan,
                         "observations": len(ics)})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["factor", "mean_ic", "ic_std", "observations", "weight"])
    # Shrink noisy IC estimates toward zero; retain direction, do not force
    # negative-IC factors to masquerade as positive predictors.
    reliability = out.mean_ic / (out.ic_std.fillna(out.mean_ic.abs()).clip(lower=0.01))
    strength = np.tanh(out.mean_ic.abs() / max(float(temperature), 1e-6))
    scores = np.sign(out.mean_ic) * strength * np.tanh(reliability.abs() * float(shrinkage))
    scores = scores.where(scores.abs() > 1e-8, 0.0)
    if scores.abs().sum() <= 1e-12:
        out["weight"] = 0.0
        return out
    signs = np.sign(scores).to_numpy(dtype=float)
    strength = scores.abs().to_numpy(dtype=float)
    n_factors = len(strength)
    cap = max(float(max_weight), 0.0)
    # A unit L1 budget and a per-factor cap are jointly feasible only if
    # n_factors * cap >= 1. If not, relax to the mathematically feasible 1/n.
    cap = max(cap, 1.0 / n_factors)
    allocation = np.zeros(n_factors, dtype=float)
    active = np.ones(n_factors, dtype=bool)
    remaining = 1.0
    for _ in range(n_factors + 1):
        if not active.any() or remaining <= 1e-12:
            break
        idx = np.where(active)[0]
        mass = strength[idx]
        if mass.sum() <= 1e-12:
            proposed = np.full(len(idx), remaining / len(idx))
        else:
            proposed = remaining * mass / mass.sum()
        capped = proposed > cap + 1e-12
        if not capped.any():
            allocation[idx] = proposed
            remaining = 0.0
            break
        capped_idx = idx[capped]
        allocation[capped_idx] = cap
        remaining -= cap * len(capped_idx)
        active[capped_idx] = False
    if remaining > 1e-8 and active.any():
        idx = np.where(active)[0]
        allocation[idx] += remaining / len(idx)
    weights = pd.Series(signs * allocation, index=out.index)
    out["weight"] = weights
    out["weight_abs_sum"] = out.weight.abs().sum()
    return out.sort_values("weight", key=lambda x: x.abs(), ascending=False)


def build_dynamic_predictions(factor_predictions, factor_history,
                              lookback_sessions=60, min_observations=20,
                              max_weight=0.35, temperature=0.02,
                              shrinkage=0.50):
    """Combine factor-level forecasts cross-sectionally with lagged IC weights."""
    missing = REQUIRED_PRED - set(factor_predictions.columns)
    if missing:
        raise ValueError(f"factor_predictions missing columns: {sorted(missing)}")
    fp = factor_predictions.copy()
    fp["date"] = pd.to_datetime(fp.date).dt.normalize()
    fp["prediction"] = pd.to_numeric(fp.prediction, errors="coerce")
    fp = fp.dropna(subset=["date", "symbol", "factor", "prediction"])
    all_weights, combined = [], []
    for date, day in fp.groupby("date", sort=True):
        w = estimate_factor_weights(
            factor_history, date, lookback_sessions, min_observations,
            max_weight, temperature, shrinkage
        )
        if w.empty or w.weight.abs().sum() <= 1e-12:
            continue
        all_weights.append(w.assign(asof_date=date))
        weights = w.set_index("factor").weight.to_dict()
        day = day[day.factor.isin(weights)].copy()
        if day.empty:
            continue
        day["factor_z"] = day.groupby("factor").prediction.transform(_cross_sectional_rank_zscore)
        day["weighted_signal"] = day.factor_z * day.factor.map(weights)
        agg = day.groupby("symbol").weighted_signal.sum().reset_index()
        agg["date"] = date
        combined.append(agg.rename(columns={"weighted_signal": "prediction"}))
    predictions = (pd.concat(combined, ignore_index=True)
                   if combined else pd.DataFrame(columns=["date", "symbol", "prediction"]))
    weight_log = (pd.concat(all_weights, ignore_index=True)
                  if all_weights else pd.DataFrame(
                      columns=["factor", "mean_ic", "ic_std", "observations", "weight", "asof_date"]))
    return predictions[["date", "symbol", "prediction"]], weight_log
