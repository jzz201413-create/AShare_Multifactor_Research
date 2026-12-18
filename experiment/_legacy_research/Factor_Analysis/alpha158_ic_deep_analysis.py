
import pandas as pd
import numpy as np
from pathlib import Path
import time
import warnings
import argparse
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib
matplotlib.use("Agg")


# ============================================================
# 1. Configuration
# ============================================================

PROJECT = Path.home() / "Desktop" / "AKShare_Quant"

DEFAULT_INPUT = (
    PROJECT
    / "Research"
    / "FactorMining"
    / "Alpha158_First_Round"
    / "Single_Factor_Analysis"
)

DEFAULT_OUTPUT = (
    PROJECT
    / "Research"
    / "Factor_Analysis"
    / "Alpha158_IC_Deep_Analysis"
)

WINDOWS = [60, 120, 252]

CORR_THRESHOLD = 0.90

START_TIME = time.perf_counter()

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False


def log(message):
    elapsed = time.perf_counter() - START_TIME

    print(
        f"[{time.strftime('%H:%M:%S')}] "
        f"[Elapsed {elapsed / 60:.2f} min] "
        f"{message}",
        flush=True
    )


# ============================================================
# 2. Load Existing Data
# ============================================================

def load_data(input_dir):

    files = {
        "ic": "daily_ic.csv",
        "rank": "daily_rank_ic.csv",
        "annual": "annual_factor_ic.csv",
        "valid": "daily_factor_valid_counts.csv",
        "correlation": "factor_correlation.csv",
    }

    log("Loading existing IC research results...")

    for name, filename in files.items():

        path = input_dir / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    ic = pd.read_csv(
        input_dir / files["ic"],
        index_col=0
    )

    rank = pd.read_csv(
        input_dir / files["rank"],
        index_col=0
    )

    annual_original = pd.read_csv(
        input_dir / files["annual"]
    )

    valid = pd.read_csv(
        input_dir / files["valid"],
        index_col=0
    )

    correlation = pd.read_csv(
        input_dir / files["correlation"],
        index_col=0
    )

    # Convert dates

    for frame in [ic, rank, valid]:

        frame.index = pd.to_datetime(frame.index)

        frame.sort_index(inplace=True)

    # Convert numeric data

    ic = ic.apply(pd.to_numeric, errors="coerce")
    rank = rank.apply(pd.to_numeric, errors="coerce")
    valid = valid.apply(pd.to_numeric, errors="coerce")

    correlation = correlation.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Use common factors

    common = (
        ic.columns
        .intersection(rank.columns)
        .intersection(valid.columns)
    )

    ic = ic[common]
    rank = rank[common]
    valid = valid[common]

    correlation = correlation.reindex(
        index=common,
        columns=common
    )

    # Normalize infinite values

    ic = ic.replace([np.inf, -np.inf], np.nan)
    rank = rank.replace([np.inf, -np.inf], np.nan)

    log(f"Trading days: {len(ic)}")
    log(f"Factors: {len(common)}")
    log(f"Period: {ic.index.min()} - {ic.index.max()}")

    return (
        ic,
        rank,
        annual_original,
        valid,
        correlation
    )


# ============================================================
# 3. Basic IC Statistics
# ============================================================

def calculate_summary(data, valid):

    rows = []

    for factor in data.columns:

        x = data[factor].dropna()

        if len(x) == 0:
            continue

        mean = x.mean()
        std = x.std(ddof=1)

        t_stat = np.nan
        p_value = np.nan

        if len(x) >= 2:

            result = stats.ttest_1samp(
                x,
                0,
                nan_policy="omit"
            )

            t_stat = result.statistic
            p_value = result.pvalue

        rows.append({

            "factor": factor,

            "mean": mean,
            "std": std,
            "median": x.median(),

            "min": x.min(),
            "max": x.max(),

            "q05": x.quantile(0.05),
            "q25": x.quantile(0.25),
            "q75": x.quantile(0.75),
            "q95": x.quantile(0.95),

            "annualized_IR": (
                mean / std * np.sqrt(252)
                if pd.notna(std) and std > 0
                else np.nan
            ),

            "positive_ratio": (x > 0).mean(),
            "negative_ratio": (x < 0).mean(),
            "zero_ratio": (x == 0).mean(),

            "t_stat": t_stat,
            "t_pvalue": p_value,

            "valid_days": len(x),

            "average_stocks": (
                valid[factor].mean()
                if factor in valid.columns
                else np.nan
            ),

        })

    summary = pd.DataFrame(rows)

    if not summary.empty:

        summary.sort_values(
            "mean",
            ascending=False,
            inplace=True
        )

        summary.reset_index(drop=True, inplace=True)

    return summary


# ============================================================
# 4. Monthly IC Analysis
# ============================================================

def monthly_analysis(data):

    monthly = data.resample("ME").mean()

    monthly_positive = (
        data.gt(0)
        .resample("ME")
        .mean()
    )

    monthly_std = data.resample("ME").std()

    return (
        monthly,
        monthly_positive,
        monthly_std
    )


# ============================================================
# 5. Rolling IC Analysis
# ============================================================

def rolling_analysis(data):

    results = {}

    for window in WINDOWS:

        min_periods = max(
            20,
            window // 2
        )

        rolling = data.rolling(
            window=window,
            min_periods=min_periods
        ).mean()

        results[f"rolling_{window}d"] = rolling

    return results


# ============================================================
# 6. Annual Stability Analysis
# ============================================================

def annual_analysis(ic, rank):

    rows = []

    years = sorted(
        ic.index.year.unique()
    )

    for year in years:

        mask = ic.index.year == year

        year_ic = ic.loc[mask]
        year_rank = rank.loc[mask]

        for factor in ic.columns:

            x = year_ic[factor].dropna()
            y = year_rank[factor].dropna()

            if len(x) == 0:
                continue

            rows.append({

                "year": year,
                "factor": factor,

                "IC_mean": x.mean(),
                "IC_std": x.std(),

                "IC_positive_ratio": (
                    (x > 0).mean()
                ),

                "RankIC_mean": y.mean(),
                "RankIC_std": y.std(),

                "RankIC_positive_ratio": (
                    (y > 0).mean()
                ),

                "valid_days": len(x),

            })

    return pd.DataFrame(rows)


# ============================================================
# 7. Factor Stability Summary
# ============================================================

def stability_analysis(annual):

    rows = []

    for factor, group in annual.groupby("factor"):

        x = group["RankIC_mean"].dropna()

        if len(x) == 0:
            continue

        rows.append({

            "factor": factor,

            "annual_mean_rank_ic": x.mean(),

            "annual_rank_ic_std": x.std(),

            "positive_year_ratio": (
                (x > 0).mean()
            ),

            "negative_year_ratio": (
                (x < 0).mean()
            ),

            "positive_years": int((x > 0).sum()),

            "negative_years": int((x < 0).sum()),

            "available_years": len(x),

        })

    return pd.DataFrame(rows)


# ============================================================
# 8. Factor Correlation Analysis
# ============================================================

def correlation_analysis(corr):

    rows = []

    factors = corr.columns.tolist()

    for i in range(len(factors)):

        for j in range(i + 1, len(factors)):

            value = corr.iloc[i, j]

            if (
                pd.notna(value)
                and abs(value) >= CORR_THRESHOLD
            ):

                rows.append({

                    "factor_1": factors[i],

                    "factor_2": factors[j],

                    "correlation": value,

                    "absolute_correlation": abs(value),

                })

    result = pd.DataFrame(
        rows,
        columns=[
            "factor_1",
            "factor_2",
            "correlation",
            "absolute_correlation"
        ]
    )

    if not result.empty:

        result.sort_values(
            "absolute_correlation",
            ascending=False,
            inplace=True
        )

    return result


# ============================================================
# 9. Visualization Helpers
# ============================================================

def get_top_factors(summary, n=15):

    return (
        summary.assign(
            abs_ic=summary["mean"].abs()
        )
        .nlargest(n, "abs_ic")["factor"]
        .tolist()
    )


# ------------------------------------------------------------
# 9.1 Top and Bottom 20
# ------------------------------------------------------------

def plot_rankings(summary, output):

    data = summary.sort_values("mean")

    bottom = data.head(20)
    top = data.tail(20)

    selected = pd.concat(
        [bottom, top]
    ).drop_duplicates(
        subset="factor"
    )

    fig, ax = plt.subplots(figsize=(12, 12))

    ax.barh(
        selected["factor"],
        selected["mean"]
    )

    ax.axvline(0, linewidth=0.8)

    ax.set_title(
        "Alpha158 Rank IC: Top and Bottom 20"
    )

    ax.set_xlabel("Mean Rank IC")

    fig.tight_layout()

    fig.savefig(
        output / "rank_ic_top_bottom_20.png",
        dpi=180
    )

    plt.close(fig)


# ------------------------------------------------------------
# 9.2 Monthly Rank IC
# ------------------------------------------------------------

def plot_monthly(monthly, summary, output):

    factors = get_top_factors(summary, 15)

    if not factors:
        return

    fig, ax = plt.subplots(figsize=(15, 7))

    monthly[factors].plot(
        ax=ax,
        linewidth=0.8
    )

    ax.axhline(0, linewidth=0.8)

    ax.set_title(
        "Monthly Average Rank IC - Top 15 Factors"
    )

    ax.set_ylabel("Monthly Rank IC")

    fig.tight_layout()

    fig.savefig(
        output / "monthly_rank_ic.png",
        dpi=180
    )

    plt.close(fig)


# ------------------------------------------------------------
# 9.3 Rolling Rank IC
# ------------------------------------------------------------

def plot_rolling(rolling, summary, output):

    factors = get_top_factors(summary, 10)

    if not factors:
        return

    for name, frame in rolling.items():

        fig, ax = plt.subplots(figsize=(15, 7))

        frame[factors].plot(
            ax=ax,
            linewidth=0.9
        )

        ax.axhline(0, linewidth=0.8)

        ax.set_title(
            f"Alpha158 {name} - Top 10 Factors"
        )

        ax.set_ylabel("Rolling Rank IC")

        fig.tight_layout()

        fig.savefig(
            output / f"{name}_rank_ic.png",
            dpi=180
        )

        plt.close(fig)


# ------------------------------------------------------------
# 9.4 Rank IC Distribution
# ------------------------------------------------------------

def plot_distribution(data, summary, output):

    factors = get_top_factors(summary, 20)

    if not factors:
        return

    values = [
        data[factor].dropna().values
        for factor in factors
    ]

    fig, ax = plt.subplots(figsize=(15, 8))

    ax.boxplot(
        values,
        tick_labels=factors,
        showfliers=False
    )

    ax.set_title(
        "Rank IC Distribution - Top 20 Factors"
    )

    ax.set_ylabel("Daily Rank IC")

    ax.tick_params(
        axis="x",
        rotation=60
    )

    fig.tight_layout()

    fig.savefig(
        output / "rank_ic_distribution.png",
        dpi=180
    )

    plt.close(fig)


# ------------------------------------------------------------
# 9.5 Annual Rank IC Heatmap
# ------------------------------------------------------------

def plot_annual(annual, summary, output):

    factors = get_top_factors(summary, 20)

    if not factors:
        return

    selected = annual[
        annual["factor"].isin(factors)
    ]

    pivot = selected.pivot(
        index="factor",
        columns="year",
        values="RankIC_mean"
    )

    if pivot.empty:
        return

    values = pivot.to_numpy(dtype=float)

    finite = np.abs(values[np.isfinite(values)])

    vmax = (
        finite.max()
        if len(finite) > 0
        else 0.01
    )

    if vmax == 0:
        vmax = 0.01

    fig, ax = plt.subplots(figsize=(14, 10))

    image = ax.imshow(
        values,
        aspect="auto",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_yticks(
        range(len(pivot.index))
    )

    ax.set_yticklabels(
        pivot.index
    )

    ax.set_xticks(
        range(len(pivot.columns))
    )

    ax.set_xticklabels(
        pivot.columns
    )

    ax.set_title(
        "Annual Rank IC Stability"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean Rank IC"
    )

    fig.tight_layout()

    fig.savefig(
        output / "annual_rank_ic_stability.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 10. Export Results
# ============================================================

def export_results(
    ic_summary,
    rank_summary,
    monthly_ic,
    monthly_rank,
    monthly_ic_positive,
    monthly_rank_positive,
    monthly_ic_std,
    monthly_rank_std,
    rolling_ic,
    rolling_rank,
    annual,
    stability,
    high_corr,
    output
):

    log("Exporting analysis results...")

    # Overall statistics

    ic_summary.to_csv(
        output / "ic_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    rank_summary.to_csv(
        output / "rank_ic_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Monthly statistics

    monthly_ic.to_csv(
        output / "monthly_ic.csv",
        encoding="utf-8-sig"
    )

    monthly_rank.to_csv(
        output / "monthly_rank_ic.csv",
        encoding="utf-8-sig"
    )

    monthly_ic_positive.to_csv(
        output / "monthly_ic_positive_ratio.csv",
        encoding="utf-8-sig"
    )

    monthly_rank_positive.to_csv(
        output / "monthly_rank_ic_positive_ratio.csv",
        encoding="utf-8-sig"
    )

    monthly_ic_std.to_csv(
        output / "monthly_ic_std.csv",
        encoding="utf-8-sig"
    )

    monthly_rank_std.to_csv(
        output / "monthly_rank_ic_std.csv",
        encoding="utf-8-sig"
    )

    # Rolling statistics

    for name, frame in rolling_ic.items():

        frame.to_csv(
            output / f"{name}_ic.csv",
            encoding="utf-8-sig"
        )

    for name, frame in rolling_rank.items():

        frame.to_csv(
            output / f"{name}_rank_ic.csv",
            encoding="utf-8-sig"
        )

    # Annual stability

    annual.to_csv(
        output / "annual_ic_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    stability.to_csv(
        output / "factor_stability.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Correlation

    high_corr.to_csv(
        output / "high_correlation_pairs.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 11. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Alpha158 IC Deep Analysis"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    log("=" * 65)
    log("ALPHA158 IC DEEP ANALYSIS")
    log("=" * 65)

    log(f"Input: {args.input_dir}")
    log(f"Output: {args.output_dir}")

    (
        ic,
        rank,
        annual_original,
        valid,
        correlation
    ) = load_data(args.input_dir)

    # --------------------------------------------------------
    # 1. Overall statistics
    # --------------------------------------------------------

    log("[1/7] Overall IC statistics...")

    ic_summary = calculate_summary(
        ic,
        valid
    )

    rank_summary = calculate_summary(
        rank,
        valid
    )

    # --------------------------------------------------------
    # 2. Monthly analysis
    # --------------------------------------------------------

    log("[2/7] Monthly IC analysis...")

    (
        monthly_ic,
        monthly_ic_positive,
        monthly_ic_std
    ) = monthly_analysis(ic)

    (
        monthly_rank,
        monthly_rank_positive,
        monthly_rank_std
    ) = monthly_analysis(rank)

    # --------------------------------------------------------
    # 3. Rolling analysis
    # --------------------------------------------------------

    log("[3/7] Rolling IC analysis...")

    rolling_ic = rolling_analysis(ic)

    rolling_rank = rolling_analysis(rank)

    # --------------------------------------------------------
    # 4. Annual stability
    # --------------------------------------------------------

    log("[4/7] Annual stability analysis...")

    annual = annual_analysis(
        ic,
        rank
    )

    stability = stability_analysis(
        annual
    )

    # --------------------------------------------------------
    # 5. Factor correlation
    # --------------------------------------------------------

    log("[5/7] Factor correlation analysis...")

    high_corr = correlation_analysis(
        correlation
    )

    # --------------------------------------------------------
    # 6. Export CSV
    # --------------------------------------------------------

    export_results(
        ic_summary,
        rank_summary,
        monthly_ic,
        monthly_rank,
        monthly_ic_positive,
        monthly_rank_positive,
        monthly_ic_std,
        monthly_rank_std,
        rolling_ic,
        rolling_rank,
        annual,
        stability,
        high_corr,
        args.output_dir
    )

    # --------------------------------------------------------
    # 7. Visualization
    # --------------------------------------------------------

    log("[6/7] Generating visualizations...")

    plot_rankings(
        rank_summary,
        args.output_dir
    )

    plot_monthly(
        monthly_rank,
        rank_summary,
        args.output_dir
    )

    plot_rolling(
        rolling_rank,
        rank_summary,
        args.output_dir
    )

    plot_distribution(
        rank,
        rank_summary,
        args.output_dir
    )

    plot_annual(
        annual,
        rank_summary,
        args.output_dir
    )

    # --------------------------------------------------------
    # Combined ranking
    # --------------------------------------------------------

    log("[7/7] Generating combined ranking...")

    combined = rank_summary[
        [
            "factor",
            "mean",
            "std",
            "annualized_IR",
            "positive_ratio",
            "valid_days",
            "t_stat",
            "t_pvalue"
        ]
    ].rename(
        columns={
            "mean": "RankIC_mean",
            "std": "RankIC_std",
            "annualized_IR": "RankICIR",
            "positive_ratio": "RankIC_positive_ratio"
        }
    )

    combined = combined.merge(
        stability,
        on="factor",
        how="left"
    )

    combined["absolute_RankIC"] = (
        combined["RankIC_mean"].abs()
    )

    combined.sort_values(
        "absolute_RankIC",
        ascending=False,
        inplace=True
    )

    combined.to_csv(
        args.output_dir / "factor_ic_final_ranking.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    log("=" * 65)
    log("TOP 15 FACTORS BY ABSOLUTE RANK IC")
    log("=" * 65)

    columns = [
        "factor",
        "RankIC_mean",
        "RankICIR",
        "RankIC_positive_ratio",
        "positive_year_ratio",
        "valid_days"
    ]

    print(
        combined[columns]
        .head(15)
        .to_string(index=False),
        flush=True
    )

    log("=" * 65)
    log("ANALYSIS COMPLETED SUCCESSFULLY")
    log("=" * 65)

    log(f"Factors: {len(rank.columns)}")
    log(f"Trading days: {len(rank)}")
    log(f"Output directory: {args.output_dir}")

    log(
        f"Total elapsed: "
        f"{(time.perf_counter() - START_TIME) / 60:.2f} minutes"
    )


# ============================================================
# 12. Entry Point
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        log("Analysis interrupted by user.")
        raise

    except Exception:

        log("FATAL ERROR")

        import traceback

        traceback.print_exc()

        raise
