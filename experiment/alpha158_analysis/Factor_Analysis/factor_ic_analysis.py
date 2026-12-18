import os
import sys
import time
import traceback
import threading
import multiprocessing
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# Configuration
# ============================================================

PROJECT = Path.home() / "Desktop" / "AKShare_Quant"

PROVIDER_URI = (
    PROJECT
    / "Data"
    / "Qlib"
    / "pipeline"
    / "qfq"
    / "e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98"
)

OUTPUT_DIR = (
    PROJECT
    / "Research"
    / "FactorMining"
    / "Alpha158_First_Round"
    / "Single_Factor_Analysis"
)

START_DATE = "2016-12-05"
END_DATE = "2026-11-27"

LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"

CHECKPOINT_INTERVAL = 100
EXPECTED_FEATURES = 158

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Logging and progress
# ============================================================

GLOBAL_START = time.perf_counter()


def log(message):
    elapsed = time.perf_counter() - GLOBAL_START

    print(
        f"[{time.strftime('%H:%M:%S')}] "
        f"[Elapsed {elapsed / 60:.1f} min] "
        f"{message}",
        flush=True
    )


def run_with_heartbeat(func, stage, interval=15):

    stop_event = threading.Event()
    start = time.perf_counter()

    def heartbeat():
        while not stop_event.wait(interval):
            elapsed = time.perf_counter() - start

            log(
                f"{stage} still running... "
                f"stage elapsed: {elapsed / 60:.1f} min"
            )

    thread = threading.Thread(
        target=heartbeat,
        daemon=True
    )

    thread.start()

    try:
        result = func()
    finally:
        stop_event.set()
        thread.join()

    log(
        f"{stage} completed in "
        f"{time.perf_counter() - start:.1f} seconds"
    )

    return result


def save_checkpoint(
    dates,
    feature_names,
    ic_array,
    rank_array,
    count_array,
    processed
):

    if processed <= 0:
        return

    index = pd.DatetimeIndex(dates[:processed])

    pd.DataFrame(
        ic_array[:processed],
        index=index,
        columns=feature_names
    ).to_csv(
        OUTPUT_DIR / "daily_ic.partial.csv",
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        rank_array[:processed],
        index=index,
        columns=feature_names
    ).to_csv(
        OUTPUT_DIR / "daily_rank_ic.partial.csv",
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        count_array[:processed],
        index=index,
        columns=feature_names
    ).to_csv(
        OUTPUT_DIR / "daily_valid_counts.partial.csv",
        encoding="utf-8-sig"
    )

    log(
        f"Checkpoint saved: "
        f"{processed} trading dates"
    )


# ============================================================
# Vectorized Pearson IC
# ============================================================

def calculate_pearson_ic(x, y):

    valid = np.isfinite(x) & np.isfinite(y[:, None])

    counts = valid.sum(axis=0)

    x0 = np.where(valid, x, 0.0)
    y0 = np.where(valid, y[:, None], 0.0)

    safe_counts = np.maximum(counts, 1)

    mean_x = x0.sum(axis=0) / safe_counts
    mean_y = y0.sum(axis=0) / safe_counts

    dx = np.where(valid, x - mean_x, 0.0)
    dy = np.where(valid, y[:, None] - mean_y, 0.0)

    covariance = (dx * dy).sum(axis=0)

    variance_x = (dx * dx).sum(axis=0)
    variance_y = (dy * dy).sum(axis=0)

    denominator = np.sqrt(
        variance_x * variance_y
    )

    result = np.full(
        x.shape[1],
        np.nan,
        dtype=np.float64
    )

    np.divide(
        covariance,
        denominator,
        out=result,
        where=(counts >= 3) & (denominator > 0)
    )

    return result, counts


# ============================================================
# Pairwise Rank IC
# ============================================================

def calculate_rank_ic(x, y):

    from scipy.stats import rankdata

    n_features = x.shape[1]

    result = np.full(
        n_features,
        np.nan,
        dtype=np.float64
    )

    valid_y = np.isfinite(y)

    for j in range(n_features):

        mask = np.isfinite(x[:, j]) & valid_y

        if mask.sum() < 3:
            continue

        x_valid = x[mask, j]
        y_valid = y[mask]

        # Rank only the paired valid observations.
        # This avoids inconsistent ranks when NaNs differ
        # across factors.

        rx = rankdata(
            x_valid,
            method="average"
        )

        ry = rankdata(
            y_valid,
            method="average"
        )

        rx -= rx.mean()
        ry -= ry.mean()

        denominator = np.sqrt(
            np.dot(rx, rx) * np.dot(ry, ry)
        )

        if denominator > 0:
            result[j] = np.dot(rx, ry) / denominator

    return result


# ============================================================
# Main
# ============================================================

def main():

    log("=" * 65)
    log("ALPHA158 FULL-PERIOD SINGLE FACTOR RESEARCH")
    log("=" * 65)

    log(f"Research period: {START_DATE} to {END_DATE}")
    log(f"Provider: {PROVIDER_URI}")
    log("Qlib data loading workers: 1")
    log(f"Checkpoint interval: {CHECKPOINT_INTERVAL} dates")

    if not PROVIDER_URI.exists():
        raise FileNotFoundError(
            f"Provider not found: {PROVIDER_URI}"
        )

    # --------------------------------------------------------
    # Initialize Qlib
    # --------------------------------------------------------

    log("[1/7] Initializing Qlib...")

    def initialize_qlib():

        import qlib
        from qlib.constant import REG_CN

        qlib.init(
            provider_uri=str(PROVIDER_URI),
            region=REG_CN,
            kernels=1
        )

        return qlib

    qlib = run_with_heartbeat(
        initialize_qlib,
        "Qlib initialization"
    )

    # --------------------------------------------------------
    # Load Alpha158
    # --------------------------------------------------------

    log("[2/7] Constructing Alpha158 Handler...")

    def load_handler():

        from qlib.contrib.data.handler import Alpha158

        handler = Alpha158(
            instruments="all",
            start_time=START_DATE,
            end_time=END_DATE,
            fit_start_time=START_DATE,
            fit_end_time="2022-12-31",
            infer_processors=[],
            learn_processors=[],
            label=[
                [LABEL_EXPRESSION],
                ["LABEL0"]
            ]
        )

        return handler

    handler = run_with_heartbeat(
        load_handler,
        "Alpha158 full-period data loading"
    )

    # --------------------------------------------------------
    # Fetch raw features and labels
    # --------------------------------------------------------

    log("[3/7] Fetching raw features and labels...")

    from qlib.data.dataset.handler import DataHandlerLP

    def fetch_data():

        return handler.fetch(
            selector=slice(START_DATE, END_DATE),
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_R
        )

    data = run_with_heartbeat(
        fetch_data,
        "Handler fetch"
    )

    if data is None or data.empty:
        raise RuntimeError("Qlib returned empty data.")

    if not isinstance(data.columns, pd.MultiIndex):
        raise RuntimeError(
            "Unexpected Qlib column structure."
        )

    features = data.xs(
        "feature",
        axis=1,
        level=0
    )

    labels = data.xs(
        "label",
        axis=1,
        level=0
    )

    if isinstance(labels, pd.Series):
        label = labels
    elif "LABEL0" in labels.columns:
        label = labels["LABEL0"]
    else:
        label = labels.iloc[:, 0]

    features = features.apply(
        pd.to_numeric,
        errors="coerce"
    )

    label = pd.to_numeric(
        label,
        errors="coerce"
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    label = label.replace(
        [np.inf, -np.inf],
        np.nan
    )

    features = features.sort_index()

    label = label.reindex(features.index)

    if not isinstance(features.index, pd.MultiIndex):
        raise RuntimeError("Expected MultiIndex data.")

    date_index = pd.DatetimeIndex(
        features.index.get_level_values(0)
    )

    instrument_index = features.index.get_level_values(1)

    feature_names = list(features.columns)

    n_features = len(feature_names)

    if n_features != EXPECTED_FEATURES:
        log(
            f"WARNING: Expected {EXPECTED_FEATURES} features, "
            f"received {n_features}."
        )

    log(f"Feature count: {n_features}")
    log(f"Instrument count: {instrument_index.nunique()}")
    log(f"Observation count: {len(features):,}")
    log(f"Valid label observations: {label.notna().sum():,}")

    # --------------------------------------------------------
    # Prepare arrays and date boundaries
    # --------------------------------------------------------

    log("[4/7] Preparing NumPy arrays...")

    feature_values = features.to_numpy(
        dtype=np.float64,
        copy=True
    )

    label_values = label.to_numpy(
        dtype=np.float64,
        copy=True
    )

    date_values = date_index.to_numpy()

    if not date_index.is_monotonic_increasing:
        raise RuntimeError(
            "Date index is not sorted."
        )

    starts = np.r_[
        0,
        np.flatnonzero(
            date_values[1:] != date_values[:-1]
        ) + 1
    ]

    ends = np.r_[
        starts[1:],
        len(features)
    ]

    dates = [
        pd.Timestamp(date_index[s])
        for s in starts
    ]

    n_dates = len(dates)

    log(f"Trading dates: {n_dates}")
    log(f"Factor matrix shape: {feature_values.shape}")

    if n_dates == 0:
        raise RuntimeError("No trading dates found.")

    # --------------------------------------------------------
    # Daily IC and Rank IC
    # --------------------------------------------------------

    log("[5/7] Starting daily IC / Rank IC calculation...")

    ic_array = np.full(
        (n_dates, n_features),
        np.nan,
        dtype=np.float64
    )

    rank_array = np.full_like(ic_array, np.nan)

    count_array = np.zeros(
        (n_dates, n_features),
        dtype=np.int32
    )

    daily_stock_counts = np.zeros(
        n_dates,
        dtype=np.int32
    )

    daily_label_counts = np.zeros(
        n_dates,
        dtype=np.int32
    )

    calculation_start = time.perf_counter()

    progress_interval = max(
        1,
        n_dates // 100
    )

    processed = 0

    try:

        for i, (start, end) in enumerate(
            zip(starts, ends)
        ):

            x = feature_values[start:end, :]
            y = label_values[start:end]

            ic, counts = calculate_pearson_ic(x, y)

            rank_ic = calculate_rank_ic(x, y)

            ic_array[i] = ic
            rank_array[i] = rank_ic
            count_array[i] = counts

            daily_stock_counts[i] = end - start
            daily_label_counts[i] = np.isfinite(y).sum()

            processed = i + 1

            if (
                processed % progress_interval == 0
                or processed == n_dates
            ):

                elapsed = (
                    time.perf_counter()
                    - calculation_start
                )

                speed = processed / max(elapsed, 0.001)

                remaining = (
                    n_dates - processed
                ) / max(speed, 0.001)

                percentage = (
                    processed / n_dates * 100
                )

                log(
                    f"IC progress: {processed}/{n_dates} "
                    f"({percentage:.1f}%) | "
                    f"Elapsed: {elapsed / 60:.1f} min | "
                    f"ETA: {remaining / 60:.1f} min"
                )

            if (
                processed % CHECKPOINT_INTERVAL == 0
                or processed == n_dates
            ):

                save_checkpoint(
                    dates,
                    feature_names,
                    ic_array,
                    rank_array,
                    count_array,
                    processed
                )

    finally:

        if processed > 0:
            save_checkpoint(
                dates,
                feature_names,
                ic_array,
                rank_array,
                count_array,
                processed
            )

    log(
        "Daily IC calculation completed in "
        f"{(time.perf_counter() - calculation_start) / 60:.2f} min"
    )

    date_axis = pd.DatetimeIndex(dates)

    daily_ic = pd.DataFrame(
        ic_array,
        index=date_axis,
        columns=feature_names
    )

    daily_rank_ic = pd.DataFrame(
        rank_array,
        index=date_axis,
        columns=feature_names
    )

    daily_valid_counts = pd.DataFrame(
        count_array,
        index=date_axis,
        columns=feature_names
    )

    daily_ic.index.name = "datetime"
    daily_rank_ic.index.name = "datetime"
    daily_valid_counts.index.name = "datetime"

    daily_ic.to_csv(
        OUTPUT_DIR / "daily_ic.csv",
        encoding="utf-8-sig"
    )

    daily_rank_ic.to_csv(
        OUTPUT_DIR / "daily_rank_ic.csv",
        encoding="utf-8-sig"
    )

    daily_valid_counts.to_csv(
        OUTPUT_DIR / "daily_factor_valid_counts.csv",
        encoding="utf-8-sig"
    )

    pd.DataFrame({
        "datetime": date_axis,
        "stock_count": daily_stock_counts,
        "valid_label_count": daily_label_counts
    }).to_csv(
        OUTPUT_DIR / "daily_stock_counts.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    log("[6/7] Calculating factor summary and annual statistics...")

    summary_rows = []

    for col in feature_names:

        ic = daily_ic[col].dropna()
        ric = daily_rank_ic[col].dropna()

        ic_mean = ic.mean()
        ic_std = ic.std(ddof=1)

        ric_mean = ric.mean()
        ric_std = ric.std(ddof=1)

        summary_rows.append({

            "factor": col,

            "IC_mean": ic_mean,
            "IC_std": ic_std,

            "ICIR": (
                ic_mean / ic_std * np.sqrt(252)
                if pd.notna(ic_std) and ic_std > 0
                else np.nan
            ),

            "RankIC_mean": ric_mean,
            "RankIC_std": ric_std,

            "RankICIR": (
                ric_mean / ric_std * np.sqrt(252)
                if pd.notna(ric_std) and ric_std > 0
                else np.nan
            ),

            "IC_positive_ratio": (
                (ic > 0).mean() if len(ic) else np.nan
            ),

            "RankIC_positive_ratio": (
                (ric > 0).mean() if len(ric) else np.nan
            ),

            "valid_days": len(ic),

            "avg_valid_stocks": (
                daily_valid_counts[col].mean()
            )
        })

    summary = pd.DataFrame(summary_rows)

    summary = summary.sort_values(
        "RankIC_mean",
        ascending=False
    )

    summary.to_csv(
        OUTPUT_DIR / "factor_ic_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    annual_rows = []

    years = sorted(
        pd.DatetimeIndex(daily_ic.index).year.unique()
    )

    for year in years:

        mask = (
            pd.DatetimeIndex(daily_ic.index).year == year
        )

        year_ic = daily_ic.loc[mask]
        year_ric = daily_rank_ic.loc[mask]

        for col in feature_names:

            ic = year_ic[col].dropna()
            ric = year_ric[col].dropna()

            annual_rows.append({

                "year": year,
                "factor": col,

                "IC_mean": ic.mean(),

                "ICIR": (
                    ic.mean() / ic.std(ddof=1) * np.sqrt(252)
                    if len(ic) > 1 and ic.std(ddof=1) > 0
                    else np.nan
                ),

                "RankIC_mean": ric.mean(),

                "RankICIR": (
                    ric.mean() / ric.std(ddof=1) * np.sqrt(252)
                    if len(ric) > 1 and ric.std(ddof=1) > 0
                    else np.nan
                ),

                "valid_days": len(ic)
            })

    annual = pd.DataFrame(annual_rows)

    annual.to_csv(
        OUTPUT_DIR / "annual_factor_ic.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Monthly sampled factor correlation
    # --------------------------------------------------------

    log("[7/7] Calculating monthly factor correlation matrices...")

    month_end_dates = {}

    for date in date_axis:
        month_end_dates[date.to_period("M")] = date

    sampled_dates = list(month_end_dates.values())

    correlation_matrices = []

    date_position = {
        pd.Timestamp(date): (start, end)
        for date, start, end in zip(dates, starts, ends)
    }

    corr_start = time.perf_counter()

    for i, date in enumerate(sampled_dates, 1):

        start, end = date_position[pd.Timestamp(date)]

        cross_section = features.iloc[start:end]

        corr = cross_section.corr(
            method="spearman",
            min_periods=20
        )

        correlation_matrices.append(
            corr.to_numpy(dtype=np.float64)
        )

        if i % 12 == 0 or i == len(sampled_dates):

            log(
                f"Correlation progress: "
                f"{i}/{len(sampled_dates)} monthly samples "
                f"({i / len(sampled_dates) * 100:.1f}%)"
            )

    stacked = np.stack(correlation_matrices, axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_correlation = np.nanmean(stacked, axis=0)

    correlation = pd.DataFrame(
        mean_correlation,
        index=feature_names,
        columns=feature_names
    )

    correlation.to_csv(
        OUTPUT_DIR / "factor_correlation.csv",
        encoding="utf-8-sig"
    )

    log(
        f"Monthly correlation completed in "
        f"{time.perf_counter() - corr_start:.1f} seconds"
    )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    log("Generating visualizations...")

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans"
    ]

    plt.rcParams["axes.unicode_minus"] = False

    # 1. Top and bottom 20 Rank IC.

    top = summary.nlargest(
        20,
        "RankIC_mean"
    )

    bottom = summary.nsmallest(
        20,
        "RankIC_mean"
    )

    plot_data = pd.concat(
        [bottom, top]
    ).drop_duplicates(
        subset="factor"
    ).sort_values(
        "RankIC_mean"
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    ax.barh(
        plot_data["factor"],
        plot_data["RankIC_mean"]
    )

    ax.axvline(0, linewidth=0.8)

    ax.set_title(
        "Alpha158 Factor Rank IC: Top and Bottom 20"
    )

    ax.set_xlabel("Mean Rank IC")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rank_ic_top_bottom_20.png",
        dpi=180
    )

    plt.close(fig)

    # 2. Top 10 absolute Rank IC daily series.

    top10 = (
        summary.assign(
            abs_rank_ic=summary["RankIC_mean"].abs()
        )
        .nlargest(10, "abs_rank_ic")["factor"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    daily_rank_ic[top10].plot(
        ax=ax,
        linewidth=0.8,
        alpha=0.8
    )

    ax.axhline(0, linewidth=0.8)

    ax.set_title(
        "Daily Rank IC of 10 Strongest Alpha158 Factors"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Rank IC")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "top10_daily_rank_ic.png",
        dpi=180
    )

    plt.close(fig)

    # 3. Factor correlation heatmap.

    fig, ax = plt.subplots(figsize=(15, 13))

    im = ax.imshow(
        correlation.values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_title(
        "Alpha158 Monthly Average Cross-sectional Spearman Correlation"
    )

    ax.set_xticks([])
    ax.set_yticks([])

    fig.colorbar(
        im,
        ax=ax,
        label="Spearman Correlation"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "factor_correlation_heatmap.png",
        dpi=180
    )

    plt.close(fig)

    # 4. Annual Rank IC heatmap.

    selected_factors = (
        summary.assign(
            abs_rank_ic=summary["RankIC_mean"].abs()
        )
        .nlargest(20, "abs_rank_ic")["factor"]
        .tolist()
    )

    annual_pivot = annual[
        annual["factor"].isin(selected_factors)
    ].pivot(
        index="factor",
        columns="year",
        values="RankIC_mean"
    )

    values = annual_pivot.to_numpy(dtype=float)

    vmax = np.nanmax(np.abs(values))

    if not np.isfinite(vmax) or vmax == 0:
        vmax = 0.01

    fig, ax = plt.subplots(figsize=(12, 9))

    im = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_yticks(
        range(len(annual_pivot.index))
    )

    ax.set_yticklabels(
        annual_pivot.index
    )

    ax.set_xticks(
        range(len(annual_pivot.columns))
    )

    ax.set_xticklabels(
        annual_pivot.columns
    )

    ax.set_title(
        "Annual Rank IC Stability"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Mean Rank IC"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "annual_rank_ic_heatmap.png",
        dpi=180
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = [
        f"Provider: {PROVIDER_URI}",
        f"Start date: {START_DATE}",
        f"End date: {END_DATE}",
        f"Label: {LABEL_EXPRESSION}",
        f"Feature count: {n_features}",
        f"Instrument count: {instrument_index.nunique()}",
        f"Observation count: {len(features)}",
        f"Trading dates: {n_dates}",
        f"Monthly correlation samples: {len(sampled_dates)}",
        "Qlib kernels: 1",
        "Pearson IC: vectorized pairwise calculation",
        "Rank IC: pairwise Spearman rank calculation",
        "Correlation: monthly sampled cross-sectional Spearman matrices averaged over time",
        f"Total elapsed minutes: {(time.perf_counter() - GLOBAL_START) / 60:.2f}"
    ]

    (OUTPUT_DIR / "research_metadata.txt").write_text(
        "\n".join(metadata),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Remove checkpoints after successful completion
    # --------------------------------------------------------

    for name in [
        "daily_ic.partial.csv",
        "daily_rank_ic.partial.csv",
        "daily_valid_counts.partial.csv"
    ]:

        path = OUTPUT_DIR / name

        if path.exists():
            path.unlink()

    log("=" * 65)
    log("RESEARCH COMPLETED SUCCESSFULLY")
    log("=" * 65)

    log(f"Features: {n_features}")
    log(f"Trading dates: {n_dates}")
    log(f"Observations: {len(features):,}")

    log("Top 15 factors by Rank IC:")

    print(
        summary[
            [
                "factor",
                "IC_mean",
                "ICIR",
                "RankIC_mean",
                "RankICIR",
                "valid_days"
            ]
        ].head(15).to_string(index=False),
        flush=True
    )

    log(f"Output directory: {OUTPUT_DIR}")

    for path in sorted(OUTPUT_DIR.iterdir()):

        if path.is_file():

            log(
                f"Output: {path.name} "
                f"({path.stat().st_size / 1024:.1f} KB)"
            )


# ============================================================
# Windows-safe entry point
# ============================================================

if __name__ == "__main__":

    multiprocessing.freeze_support()

    try:
        main()

    except KeyboardInterrupt:

        log("INTERRUPTED BY USER")
        log("Completed checkpoints, if any, have been preserved.")

        raise

    except Exception:

        log("FATAL ERROR")

        traceback.print_exc()

        raise
