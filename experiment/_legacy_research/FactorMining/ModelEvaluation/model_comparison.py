
"""
Unified Multi-Factor Model Evaluation
=====================================

Models:
    Ridge
    ElasticNet
    RandomForest
    LightGBM

Evaluation:
    1. Prediction file validation
    2. Duplicate observation detection
    3. Common sample alignment
    4. Label consistency validation
    5. Daily Pearson IC / Spearman RankIC
    6. ICIR and annualized ICIR
    7. Five-quantile return analysis
    8. Q5-Q1 long-short spread
    9. Prediction collapse diagnostics
    10. Model comparison charts

Important:
    Quantile analysis does NOT split identical predictions
    arbitrarily. Dates with fewer than five distinct
    prediction values are excluded from quantile analysis.

    ICIR:
        mean(IC) / std(IC)

    Annualized ICIR:
        ICIR * sqrt(252)

    These are evaluation statistics, not strategy returns.
"""

from pathlib import Path
import warnings
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Current file:
# Research/FactorMining/ModelEvaluation/model_comparison.py

PROJECT = Path(__file__).resolve().parents[3]

MODEL_ROOT = (
    PROJECT
    / "Research"
    / "FactorMining"
    / "MultiFactor_Models"
)

OUTPUT_DIR = (
    PROJECT
    / "Research"
    / "FactorMining"
    / "ModelEvaluation"
    / "Results"
)

MODEL_CONFIG = {
    "Ridge": {
        "folder": "Ridge",
        "file": "ridge_test_predictions.csv",
    },

    "ElasticNet": {
        "folder": "ElasticNet",
        "file": "elasticnet_test_predictions.csv",
    },

    "RandomForest": {
        "folder": "RandomForest",
        "file": "random_forest_test_predictions.csv",
    },

    "LightGBM": {
        "folder": "LightGBM",
        "file": "lightgbm_test_predictions.csv",
    },
}

# Test period
TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2026-11-27")

# Minimum stocks required for daily evaluation.
MIN_CROSS_SECTION = 20

# Quantile configuration.
N_QUANTILES = 5

# Annualization convention.
ANNUALIZATION_FACTOR = 252

# Label consistency tolerance.
LABEL_TOLERANCE = 1e-6

# Common sample coverage warning threshold.
MIN_COMMON_COVERAGE = 0.80

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. LOGGING
# ============================================================

def log(message):

    timestamp = time.strftime("%H:%M:%S")

    print(
        f"[{timestamp}] {message}",
        flush=True,
    )


# ============================================================
# 3. BASIC UTILITIES
# ============================================================

def safe_float(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (TypeError, ValueError):

        return np.nan


def get_date_index(df):

    return df.index.get_level_values("date")


def get_instrument_index(df):

    return df.index.get_level_values("instrument")


# ============================================================
# 4. LOAD PREDICTION FILE
# ============================================================

def load_prediction_file(model_name, config):

    path = (
        MODEL_ROOT
        / config["folder"]
        / config["file"]
    )

    if not path.exists():

        raise FileNotFoundError(
            f"\n{model_name} prediction file not found:\n"
            f"{path}"
        )

    log(f"Reading {model_name}: {path}")

    df = pd.read_csv(path)

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "instrument",
        "label",
        "prediction",
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{model_name}: Missing columns: "
            f"{missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # --------------------------------------------------------
    # Detect date columns
    # --------------------------------------------------------

    date_candidates = [
        col
        for col in ["datetime", "date"]
        if col in df.columns
    ]

    if not date_candidates:

        raise ValueError(
            f"{model_name}: No date column found."
        )

    parsed_dates = {}

    for col in date_candidates:

        parsed_dates[col] = pd.to_datetime(
            df[col],
            errors="coerce",
        ).dt.normalize()

        if parsed_dates[col].isna().any():

            invalid_count = (
                parsed_dates[col].isna().sum()
            )

            raise ValueError(
                f"{model_name}: "
                f"{invalid_count} invalid dates in {col}."
            )

    # --------------------------------------------------------
    # Check date column consistency
    # --------------------------------------------------------

    if len(date_candidates) > 1:

        first_date = parsed_dates[
            date_candidates[0]
        ]

        for col in date_candidates[1:]:

            mismatch = (
                first_date != parsed_dates[col]
            )

            if mismatch.any():

                examples = df.loc[
                    mismatch,
                    date_candidates,
                ].head(10)

                raise ValueError(
                    f"{model_name}: Conflicting date columns.\n"
                    f"{examples.to_string(index=False)}"
                )

    date_column = (
        "datetime"
        if "datetime" in parsed_dates
        else "date"
    )

    df["__date"] = parsed_dates[date_column]

    # --------------------------------------------------------
    # Convert data types
    # --------------------------------------------------------

    df["instrument"] = (
        df["instrument"]
        .astype(str)
        .str.strip()
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce",
    )

    df["prediction"] = pd.to_numeric(
        df["prediction"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Remove invalid observations
    # --------------------------------------------------------

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    before_count = len(df)

    df.dropna(
        subset=[
            "__date",
            "instrument",
            "label",
            "prediction",
        ],
        inplace=True,
    )

    removed_count = before_count - len(df)

    if removed_count > 0:

        log(
            f"{model_name}: removed "
            f"{removed_count:,} invalid records."
        )

    # --------------------------------------------------------
    # Restrict to Test period
    # --------------------------------------------------------

    df = df.loc[
        (df["__date"] >= TEST_START)
        & (df["__date"] <= TEST_END)
    ].copy()

    if df.empty:

        raise ValueError(
            f"{model_name}: No observations in Test period "
            f"{TEST_START.date()} - {TEST_END.date()}."
        )

    # --------------------------------------------------------
    # Build MultiIndex
    # --------------------------------------------------------

    df = df.set_index(
        ["__date", "instrument"]
    )

    df.index.names = [
        "date",
        "instrument",
    ]

    df = df[
        [
            "label",
            "prediction",
        ]
    ]

    # --------------------------------------------------------
    # Duplicate check
    # --------------------------------------------------------

    duplicate_mask = df.index.duplicated(
        keep=False
    )

    duplicate_count = int(
        duplicate_mask.sum()
    )

    if duplicate_count > 0:

        examples = (
            df.loc[duplicate_mask]
            .head(20)
        )

        raise ValueError(
            f"\n{model_name}: Found "
            f"{duplicate_count:,} rows belonging to "
            f"duplicate (date, instrument) keys.\n"
            f"Examples:\n{examples.to_string()}\n"
            f"Please fix the prediction export. "
            f"Do not silently discard duplicates."
        )

    df.sort_index(inplace=True)

    if df.empty:

        raise ValueError(
            f"{model_name}: No valid prediction records."
        )

    record_count = len(df)

    trading_days = get_date_index(df).nunique()

    instruments = get_instrument_index(df).nunique()

    log(
        f"{model_name}: loaded "
        f"{record_count:,} records, "
        f"{trading_days} trading days, "
        f"{instruments} instruments."
    )

    return df


# ============================================================
# 5. LOAD ALL MODELS
# ============================================================

def load_all_models():

    predictions = {}

    for model_name, config in MODEL_CONFIG.items():

        predictions[model_name] = load_prediction_file(
            model_name,
            config,
        )

    return predictions


# ============================================================
# 6. COMMON SAMPLE ALIGNMENT
# ============================================================

def align_common_samples(predictions):

    log("Checking common samples...")

    # --------------------------------------------------------
    # Find intersection
    # --------------------------------------------------------

    index_sets = [
        set(df.index)
        for df in predictions.values()
    ]

    common_index = set.intersection(
        *index_sets
    )

    if not common_index:

        raise ValueError(
            "No common date-instrument samples found."
        )

    common_index = pd.MultiIndex.from_tuples(
        sorted(common_index),
        names=[
            "date",
            "instrument",
        ],
    )

    aligned = {}

    audit_rows = []

    # --------------------------------------------------------
    # Align all models
    # --------------------------------------------------------

    for model_name, df in predictions.items():

        original_count = len(df)

        aligned_df = df.loc[
            common_index
        ].copy()

        aligned[model_name] = aligned_df

        common_count = len(aligned_df)

        coverage = (
            common_count / original_count
            if original_count > 0
            else 0
        )

        original_days = get_date_index(df).nunique()

        common_days = get_date_index(
            aligned_df
        ).nunique()

        audit_rows.append({

            "model": model_name,

            "original_samples": original_count,

            "common_samples": common_count,

            "coverage": coverage,

            "original_days": original_days,

            "common_days": common_days,

        })

        log(
            f"{model_name}: "
            f"{common_count:,}/{original_count:,} "
            f"common samples ({coverage:.2%})."
        )

        if coverage < MIN_COMMON_COVERAGE:

            warnings.warn(
                f"{model_name}: Common sample coverage "
                f"is below {MIN_COMMON_COVERAGE:.0%}."
            )

    audit = pd.DataFrame(audit_rows)

    audit.to_csv(
        OUTPUT_DIR / "common_sample_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Label consistency
    # --------------------------------------------------------

    label_frame = pd.DataFrame({

        model_name: df["label"]

        for model_name, df in aligned.items()

    })

    label_max_difference = (
        label_frame.max(axis=1)
        - label_frame.min(axis=1)
    ).abs().max()

    log(
        "Maximum label difference across models: "
        f"{label_max_difference:.12g}"
    )

    if (
        pd.isna(label_max_difference)
        or label_max_difference > LABEL_TOLERANCE
    ):

        raise ValueError(
            "Labels are inconsistent across models.\n"
            "Check label expressions and data processing."
        )

    log(
        f"Label consistency passed. "
        f"Common sample: {len(common_index):,} records."
    )

    return aligned, audit


# ============================================================
# 7. DAILY IC AND RANKIC
# ============================================================

def calculate_daily_ic(df):

    records = []

    for date, group in df.groupby(
        level="date",
        sort=True,
    ):

        label = group["label"]

        prediction = group["prediction"]

        sample_count = len(group)

        # Keep the date in the output even when its
        # cross-section is invalid for IC calculation.

        ic = np.nan
        rank_ic = np.nan

        status = "valid"

        if sample_count < MIN_CROSS_SECTION:

            status = "insufficient_stocks"

        elif label.nunique() < 2:

            status = "constant_label"

        elif prediction.nunique() < 2:

            status = "constant_prediction"

        else:

            ic = safe_float(
                label.corr(
                    prediction,
                    method="pearson",
                )
            )

            rank_ic = safe_float(
                label.corr(
                    prediction,
                    method="spearman",
                )
            )

        records.append({

            "date": date,

            "IC": ic,

            "RankIC": rank_ic,

            "sample_count": sample_count,

            "prediction_unique": prediction.nunique(),

            "prediction_std": prediction.std(ddof=0),

            "evaluation_status": status,

        })

    result = pd.DataFrame(records)

    if result.empty:

        raise ValueError(
            "No daily observations found."
        )

    return result


# ============================================================
# 8. QUANTILE ANALYSIS
# ============================================================

def calculate_quantile_returns(
    df,
    model_name,
):

    records = []

    daily_spreads = []

    skipped_rows = []

    monotonic_days = 0

    valid_days = 0

    for date, group in df.groupby(
        level="date",
        sort=True,
    ):

        group = group.copy()

        if len(group) < MIN_CROSS_SECTION:

            skipped_rows.append({
                "date": date,
                "model": model_name,
                "reason": "insufficient_stocks",
                "prediction_unique": group["prediction"].nunique(),
            })

            continue

        prediction = group["prediction"]

        unique_predictions = prediction.nunique()

        # ----------------------------------------------------
        # Critical fix:
        # Do not split identical predictions arbitrarily.
        # ----------------------------------------------------

        if unique_predictions < N_QUANTILES:

            skipped_rows.append({
                "date": date,
                "model": model_name,
                "reason": "insufficient_unique_predictions",
                "prediction_unique": unique_predictions,
            })

            continue

        # ----------------------------------------------------
        # Quantile assignment
        # ----------------------------------------------------

        try:

            quantile = pd.qcut(
                prediction,
                q=N_QUANTILES,
                labels=False,
                duplicates="drop",
            )

        except ValueError:

            skipped_rows.append({
                "date": date,
                "model": model_name,
                "reason": "qcut_failed",
                "prediction_unique": unique_predictions,
            })

            continue

        # qcut may reduce the number of bins when
        # prediction values have tied boundaries.
        if (
            quantile.isna().any()
            or quantile.nunique() != N_QUANTILES
        ):

            skipped_rows.append({
                "date": date,
                "model": model_name,
                "reason": "fewer_than_five_valid_bins",
                "prediction_unique": unique_predictions,
            })

            continue

        temp = pd.DataFrame({

            "label": group["label"].to_numpy(),

            "quantile": quantile.to_numpy(),

        })

        daily_returns = (
            temp.groupby("quantile")["label"]
            .mean()
            .reindex(range(N_QUANTILES))
        )

        counts = (
            temp.groupby("quantile")["label"]
            .count()
            .reindex(range(N_QUANTILES))
        )

        if (
            daily_returns.isna().any()
            or counts.isna().any()
        ):

            skipped_rows.append({
                "date": date,
                "model": model_name,
                "reason": "empty_quantile",
                "prediction_unique": unique_predictions,
            })

            continue

        # ----------------------------------------------------
        # Save daily quantile returns
        # ----------------------------------------------------

        for q in range(N_QUANTILES):

            records.append({

                "date": date,

                "model": model_name,

                "quantile": f"Q{q + 1}",

                "return": daily_returns.iloc[q],

                "sample_count": int(counts.iloc[q]),

            })

        # ----------------------------------------------------
        # Monotonicity
        # ----------------------------------------------------

        q_returns = daily_returns.to_numpy()

        valid_days += 1

        # Non-decreasing returns are considered monotonic.
        is_monotonic = bool(
            np.all(np.diff(q_returns) >= 0)
        )

        if is_monotonic:
            monotonic_days += 1

        # ----------------------------------------------------
        # Q5 - Q1
        # ----------------------------------------------------

        spread = (
            daily_returns.iloc[-1]
            - daily_returns.iloc[0]
        )

        daily_spreads.append({

            "date": date,

            "model": model_name,

            "Q5_Q1": spread,

        })

    quantile_df = pd.DataFrame(records)

    spread_df = pd.DataFrame(daily_spreads)

    skipped_df = pd.DataFrame(skipped_rows)

    monotonicity = (
        monotonic_days / valid_days
        if valid_days > 0
        else np.nan
    )

    return (
        quantile_df,
        spread_df,
        monotonicity,
        skipped_df,
    )


# ============================================================
# 9. MODEL METRICS
# ============================================================

def calculate_model_metrics(
    model_name,
    df,
    daily_ic,
    quantile_df,
    spread_df,
    monotonicity,
):

    ic = daily_ic["IC"].dropna()

    rank_ic = daily_ic["RankIC"].dropna()

    # --------------------------------------------------------
    # IC statistics
    # --------------------------------------------------------

    mean_ic = ic.mean()

    std_ic = ic.std(ddof=1)

    mean_rank_ic = rank_ic.mean()

    std_rank_ic = rank_ic.std(ddof=1)

    icir = (
        mean_ic / std_ic
        if pd.notna(std_ic) and std_ic > 0
        else np.nan
    )

    rank_icir = (
        mean_rank_ic / std_rank_ic
        if pd.notna(std_rank_ic) and std_rank_ic > 0
        else np.nan
    )

    # --------------------------------------------------------
    # Annualized ICIR
    # --------------------------------------------------------

    annualized_icir = (
        icir * np.sqrt(ANNUALIZATION_FACTOR)
        if np.isfinite(icir)
        else np.nan
    )

    annualized_rank_icir = (
        rank_icir * np.sqrt(ANNUALIZATION_FACTOR)
        if np.isfinite(rank_icir)
        else np.nan
    )

    # --------------------------------------------------------
    # Long-short spread
    # --------------------------------------------------------

    spread_mean = (
        spread_df["Q5_Q1"].mean()
        if not spread_df.empty
        else np.nan
    )

    spread_std = (
        spread_df["Q5_Q1"].std(ddof=1)
        if len(spread_df) > 1
        else np.nan
    )

    spread_positive_ratio = (
        (spread_df["Q5_Q1"] > 0).mean()
        if not spread_df.empty
        else np.nan
    )

    # --------------------------------------------------------
    # Average quantile returns
    # --------------------------------------------------------

    q_means = (
        quantile_df
        .groupby("quantile")["return"]
        .mean()
        .to_dict()
        if not quantile_df.empty
        else {}
    )

    # --------------------------------------------------------
    # Prediction error
    # --------------------------------------------------------

    mse = mean_squared_error(
        df["label"],
        df["prediction"],
    )

    mae = mean_absolute_error(
        df["label"],
        df["prediction"],
    )

    # --------------------------------------------------------
    # Prediction collapse diagnostics
    # --------------------------------------------------------

    prediction_unique = daily_ic[
        "prediction_unique"
    ]

    prediction_std = daily_ic[
        "prediction_std"
    ]

    constant_prediction_days = (
        daily_ic["evaluation_status"]
        == "constant_prediction"
    ).sum()

    # --------------------------------------------------------
    # Final metrics
    # --------------------------------------------------------

    metrics = {

        "model": model_name,

        "sample_count": len(df),

        "trading_days": len(daily_ic),

        "IC_days": len(ic),

        "RankIC_days": len(rank_ic),

        "constant_prediction_days": int(
            constant_prediction_days
        ),

        "mean_IC": mean_ic,

        "std_IC": std_ic,

        "ICIR": icir,

        "annualized_ICIR": annualized_icir,

        "IC_positive_ratio": (
            (ic > 0).mean()
            if len(ic) > 0
            else np.nan
        ),

        "mean_RankIC": mean_rank_ic,

        "std_RankIC": std_rank_ic,

        "RankICIR": rank_icir,

        "annualized_RankICIR": annualized_rank_icir,

        "RankIC_positive_ratio": (
            (rank_ic > 0).mean()
            if len(rank_ic) > 0
            else np.nan
        ),

        "MSE": mse,

        "MAE": mae,

        "mean_prediction_unique": (
            prediction_unique.mean()
        ),

        "median_prediction_unique": (
            prediction_unique.median()
        ),

        "mean_prediction_std": (
            prediction_std.mean()
        ),

        "Q1_return": q_means.get("Q1", np.nan),

        "Q2_return": q_means.get("Q2", np.nan),

        "Q3_return": q_means.get("Q3", np.nan),

        "Q4_return": q_means.get("Q4", np.nan),

        "Q5_return": q_means.get("Q5", np.nan),

        "quantile_valid_days": len(spread_df),

        "Q5_Q1_spread": spread_mean,

        "spread_std": spread_std,

        "spread_positive_ratio": (
            spread_positive_ratio
        ),

        "quantile_monotonicity": monotonicity,

    }

    return metrics


# ============================================================
# 10. COMPARISON VISUALIZATION
# ============================================================

def create_comparison_chart(summary):

    chart_config = [

        (
            "mean_RankIC",
            "Mean RankIC",
            "mean_rankic.png",
        ),

        (
            "RankICIR",
            "Unannualized RankICIR",
            "rankicir.png",
        ),

        (
            "Q5_Q1_spread",
            "Mean Q5-Q1 Spread",
            "q5_q1_spread.png",
        ),

        (
            "RankIC_positive_ratio",
            "Positive RankIC Ratio",
            "positive_rankic_ratio.png",
        ),

    ]

    for column, title, filename in chart_config:

        if column not in summary.columns:
            continue

        data = summary.sort_values(
            column,
            ascending=False,
        )

        fig, ax = plt.subplots(
            figsize=(10, 6),
        )

        ax.bar(
            data["model"],
            data[column],
        )

        ax.set_title(title)

        ax.set_ylabel(title)

        ax.set_xlabel("Model")

        ax.axhline(
            y=0,
            linewidth=0.8,
        )

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        plt.xticks(
            rotation=15,
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=200,
        )

        plt.close(fig)

        log(f"Saved chart: {filename}")


# ============================================================
# 11. SAVE RESULTS
# ============================================================

def save_results(
    summary,
    daily_ic_all,
    quantile_all,
    spread_all,
    skipped_quantiles,
    audit,
):

    summary = summary.sort_values(
        "mean_RankIC",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "model_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    daily_ic_all.to_csv(
        OUTPUT_DIR / "daily_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    quantile_all.to_csv(
        OUTPUT_DIR / "quantile_returns.csv",
        index=False,
        encoding="utf-8-sig",
    )

    spread_all.to_csv(
        OUTPUT_DIR / "long_short_daily.csv",
        index=False,
        encoding="utf-8-sig",
    )

    skipped_quantiles.to_csv(
        OUTPUT_DIR / "quantile_skipped_days.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit.to_csv(
        OUTPUT_DIR / "common_sample_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    log("All CSV files saved.")

    return summary


# ============================================================
# 12. PRINT SUMMARY
# ============================================================

def print_summary(summary):

    print("\n")

    print("=" * 110)

    print(
        "                         MODEL COMPARISON SUMMARY"
    )

    print("=" * 110)

    display_columns = [

        "model",

        "sample_count",

        "trading_days",

        "RankIC_days",

        "mean_IC",

        "mean_RankIC",

        "RankICIR",

        "annualized_RankICIR",

        "Q5_Q1_spread",

        "spread_positive_ratio",

        "quantile_monotonicity",

        "constant_prediction_days",

    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n")

    print("=" * 110)

    print("                    ANALYSIS COMPLETED")

    print("=" * 110)

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.iterdir()):

        if file.is_file():

            print(f"  - {file.name}")


# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    start_time = time.time()

    print("=" * 70)

    print(
        "           MULTI-MODEL COMPARISON ANALYSIS"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Step 1: Load predictions
    # --------------------------------------------------------

    log("Step 1/6: Loading model predictions.")

    predictions = load_all_models()

    # --------------------------------------------------------
    # Step 2: Align common samples
    # --------------------------------------------------------

    log("Step 2/6: Aligning common samples.")

    aligned, audit = align_common_samples(
        predictions,
    )

    summary_records = []

    all_daily_ic = []

    all_quantile_returns = []

    all_spreads = []

    all_skipped_quantiles = []

    # --------------------------------------------------------
    # Step 3: Evaluate every model
    # --------------------------------------------------------

    log("Step 3/6: Evaluating models.")

    for model_name, df in aligned.items():

        print("\n")

        log(f"Evaluating {model_name}.")

        # Daily IC and RankIC
        daily_ic = calculate_daily_ic(
            df,
        )

        # Quantile analysis
        (
            quantile_df,
            spread_df,
            monotonicity,
            skipped_df,
        ) = calculate_quantile_returns(
            df,
            model_name,
        )

        # Model metrics
        metrics = calculate_model_metrics(
            model_name,
            df,
            daily_ic,
            quantile_df,
            spread_df,
            monotonicity,
        )

        summary_records.append(metrics)

        daily_ic["model"] = model_name

        all_daily_ic.append(
            daily_ic,
        )

        all_quantile_returns.append(
            quantile_df,
        )

        all_spreads.append(
            spread_df,
        )

        all_skipped_quantiles.append(
            skipped_df,
        )

        log(
            f"{model_name}: "
            f"Mean RankIC = "
            f"{metrics['mean_RankIC']:.6f}, "
            f"RankICIR = "
            f"{metrics['RankICIR']:.6f}, "
            f"Q5-Q1 = "
            f"{metrics['Q5_Q1_spread']:.6f}, "
            f"Valid quantile days = "
            f"{metrics['quantile_valid_days']}, "
            f"Constant prediction days = "
            f"{metrics['constant_prediction_days']}"
        )

    # --------------------------------------------------------
    # Step 4: Merge results
    # --------------------------------------------------------

    log("Step 4/6: Merging evaluation results.")

    summary = pd.DataFrame(
        summary_records,
    )

    daily_ic_all = pd.concat(
        all_daily_ic,
        ignore_index=True,
    )

    quantile_all = pd.concat(
        all_quantile_returns,
        ignore_index=True,
    )

    spread_all = pd.concat(
        all_spreads,
        ignore_index=True,
    )

    skipped_quantiles = pd.concat(
        all_skipped_quantiles,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Step 5: Save results
    # --------------------------------------------------------

    log("Step 5/6: Saving results.")

    summary = save_results(
        summary,
        daily_ic_all,
        quantile_all,
        spread_all,
        skipped_quantiles,
        audit,
    )

    # --------------------------------------------------------
    # Step 6: Generate charts
    # --------------------------------------------------------

    log("Step 6/6: Generating charts.")

    create_comparison_chart(
        summary,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print_summary(
        summary,
    )

    elapsed = (
        time.time() - start_time
    ) / 60

    log(f"Total elapsed time: {elapsed:.2f} minutes.")


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n")

        print("=" * 65)

        print("MODEL EVALUATION FAILED")

        print("=" * 65)

        print(
            f"\nError type: {type(error).__name__}"
        )

        print(
            f"Error message: {error}"
        )

        raise
