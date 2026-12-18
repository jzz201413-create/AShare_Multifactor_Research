
# ============================================================
# Random Forest Multi-Factor Model V2
# Qlib Alpha158 | Time-Series Split | Robust Validation
# ============================================================

from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset.handler import DataHandlerLP

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

from scipy.stats import spearmanr

import qlib
import qlib.config as C
import joblib

import pandas as pd
import numpy as np

import os
import json
import time
import warnings

from pathlib import Path

warnings.filterwarnings("ignore")


# ============================================================
# 1. ENVIRONMENT
# ============================================================

TEMP_DIR = Path("C:/qlib_temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["JOBLIB_TEMP_FOLDER"] = str(TEMP_DIR)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)


# ============================================================
# 2. PATH CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[3]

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
    / "MultiFactor_Models"
    / "RandomForest"
)


# ============================================================
# 3. RESEARCH CONFIGURATION
# ============================================================

START_DATE = "2016-12-05"
END_DATE = "2026-11-27"

TRAIN_START = "2016-12-05"
TRAIN_END = "2022-12-31"

VALID_START = "2023-01-01"
VALID_END = "2024-12-31"

TEST_START = "2025-01-01"
TEST_END = "2026-11-27"

LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"

MAX_FACTORS = 30
CORRELATION_THRESHOLD = 0.90

MIN_CROSS_SECTION = 20
MIN_FACTOR_VALID_DAYS = 30

PURGE_DAYS = 2

RANDOM_STATE = 42
N_JOBS = -1

N_ESTIMATORS = [300]
MAX_DEPTHS = [6, 10, None]
MIN_SAMPLES_LEAF = [20, 50]
MAX_FEATURES = ["sqrt", 0.7]

N_QUANTILES = 5

# Validation quality requirements
MIN_RANKIC_COVERAGE = 0.80
MIN_QUANTILE_COVERAGE = 0.80
MIN_DAILY_UNIQUE_PREDICTIONS = 5

# Require enough validation days
MIN_VALIDATION_DAYS = 100

# Diagnostics
DIAGNOSE_MODEL = True
SAVE_INDIVIDUAL_TREE_PREDICTIONS = False


# ============================================================
# 4. UTILITIES
# ============================================================

def log(message):

    timestamp = time.strftime("%H:%M:%S")

    print(
        f"[{timestamp}] {message}",
        flush=True
    )


def ensure_output_dir():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def save_csv(data, filename, index=False):

    path = OUTPUT_DIR / filename

    data.to_csv(
        path,
        index=index,
        encoding="utf-8-sig"
    )

    log(f"Saved: {path.name}")


def safe_float(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (TypeError, ValueError):

        return np.nan


def get_dates(index):

    return pd.DatetimeIndex(
        pd.to_datetime(
            index.get_level_values(0)
        )
    ).normalize()


def get_prediction_statistics(predictions):

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    return {

        "prediction_unique": int(
            np.unique(predictions).size
        ),

        "prediction_mean": float(
            np.mean(predictions)
        ),

        "prediction_std": float(
            np.std(predictions)
        ),

        "prediction_min": float(
            np.min(predictions)
        ),

        "prediction_max": float(
            np.max(predictions)
        )

    }


# ============================================================
# 5. DATE SPLITTING
# ============================================================

def get_segment(
    data,
    start_date,
    end_date,
    purge_days=0
):

    dates = get_dates(data.index)

    mask = (
        (dates >= pd.Timestamp(start_date))
        &
        (dates <= pd.Timestamp(end_date))
    )

    segment = data.loc[mask].copy()

    if purge_days > 0 and not segment.empty:

        unique_dates = pd.DatetimeIndex(
            sorted(
                get_dates(segment.index).unique()
            )
        )

        if len(unique_dates) <= purge_days:

            raise ValueError(
                "Not enough dates for purge."
            )

        valid_dates = unique_dates[:-purge_days]

        segment_dates = get_dates(segment.index)

        segment = segment.loc[
            segment_dates.isin(valid_dates)
        ]

    return segment


def split_data(dataset):

    log("Splitting dataset...")

    train = get_segment(
        dataset,
        TRAIN_START,
        TRAIN_END,
        PURGE_DAYS
    )

    valid = get_segment(
        dataset,
        VALID_START,
        VALID_END,
        PURGE_DAYS
    )

    test = get_segment(
        dataset,
        TEST_START,
        TEST_END,
        0
    )

    log(f"Train samples: {len(train):,}")
    log(f"Validation samples: {len(valid):,}")
    log(f"Test samples: {len(test):,}")

    if train.empty or valid.empty or test.empty:

        raise ValueError(
            "One or more data segments are empty."
        )

    return train, valid, test


# ============================================================
# 6. LOAD ALPHA158 DATA
# ============================================================

def load_data():

    log("Initializing Qlib...")

    if not PROVIDER_URI.exists():

        raise FileNotFoundError(
            f"Qlib provider not found:\n{PROVIDER_URI}"
        )

    C.joblib_backend = "threading"

    qlib.init(
        provider_uri=str(PROVIDER_URI),
        region=qlib.constant.REG_CN
    )

    log("Loading Alpha158 handler...")

    handler = Alpha158(

        instruments="all",

        start_time=START_DATE,

        end_time=END_DATE,

        fit_start_time=TRAIN_START,

        fit_end_time=TRAIN_END,

        infer_processors=[],

        learn_processors=[],

        label=[
            [LABEL_EXPRESSION],
            ["LABEL0"]
        ]

    )

    data = handler.fetch(

        slice(START_DATE, END_DATE),

        col_set=["feature", "label"],

        data_key=DataHandlerLP.DK_R

    )

    features = data["feature"].copy()

    labels = data["label"].copy()

    if isinstance(labels, pd.DataFrame):

        if "LABEL0" in labels.columns:

            labels = labels["LABEL0"]

        else:

            labels = labels.iloc[:, 0]

    features = features.apply(
        pd.to_numeric,
        errors="coerce"
    )

    labels = pd.to_numeric(
        labels,
        errors="coerce"
    )

    features.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    labels.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    dataset = features.copy()

    dataset["__label__"] = labels

    dataset = dataset.loc[
        dataset["__label__"].notna()
    ]

    dataset = dataset.loc[
        dataset.drop(columns="__label__")
        .notna()
        .any(axis=1)
    ]

    dataset.sort_index(inplace=True)

    feature_cols = list(features.columns)

    log(f"Feature count: {len(feature_cols)}")

    log(f"Valid samples: {len(dataset):,}")

    log(
        f"Data range: "
        f"{get_dates(dataset.index).min()} - "
        f"{get_dates(dataset.index).max()}"
    )

    return dataset, feature_cols


# ============================================================
# 7. TRAINING FACTOR RANKIC
# ============================================================

def calculate_training_rank_ic(train):

    log("Calculating training factor RankIC...")

    feature_cols = [
        col
        for col in train.columns
        if col != "__label__"
    ]

    daily_results = []

    for date, group in train.groupby(level=0):

        y = group["__label__"]

        if len(group) < MIN_CROSS_SECTION:
            continue

        row = {"date": date}

        for factor in feature_cols:

            x = group[factor]

            valid = x.notna() & y.notna()

            if valid.sum() < MIN_CROSS_SECTION:

                row[factor] = np.nan
                continue

            if (
                x[valid].nunique() < 2
                or y[valid].nunique() < 2
            ):

                row[factor] = np.nan
                continue

            row[factor] = safe_float(
                spearmanr(
                    x[valid],
                    y[valid]
                ).statistic
            )

        daily_results.append(row)

    daily_ic = pd.DataFrame(daily_results)

    if daily_ic.empty:

        raise ValueError(
            "No valid daily RankIC results."
        )

    daily_ic.set_index(
        "date",
        inplace=True
    )

    factor_stats = pd.DataFrame({

        "factor": feature_cols,

        "mean_rank_ic": [
            daily_ic[col].mean()
            for col in feature_cols
        ],

        "mean_abs_rank_ic": [
            daily_ic[col].abs().mean()
            for col in feature_cols
        ],

        "rank_ic_std": [
            daily_ic[col].std()
            for col in feature_cols
        ],

        "positive_ratio": [
            (daily_ic[col] > 0).mean()
            for col in feature_cols
        ],

        "valid_days": [
            daily_ic[col].notna().sum()
            for col in feature_cols
        ]

    })

    factor_stats = factor_stats.loc[
        factor_stats["valid_days"]
        >= MIN_FACTOR_VALID_DAYS
    ].copy()

    factor_stats.sort_values(
        "mean_abs_rank_ic",
        ascending=False,
        inplace=True
    )

    if factor_stats.empty:

        raise ValueError(
            "No factors passed valid-day requirements."
        )

    save_csv(
        daily_ic,
        "training_daily_rank_ic.csv",
        index=True
    )

    save_csv(
        factor_stats,
        "training_factor_rank_ic.csv"
    )

    return factor_stats, daily_ic


# ============================================================
# 8. FACTOR CORRELATION
# ============================================================

def calculate_training_correlation(
    train,
    candidates
):

    log("Calculating factor correlation...")

    feature_data = train[candidates].copy()

    dates = pd.DatetimeIndex(
        sorted(
            get_dates(feature_data.index).unique()
        )
    )

    monthly_dates = (
        pd.Series(dates, index=dates)
        .groupby(dates.to_period("M"))
        .last()
        .tolist()
    )

    matrices = []

    for date in monthly_dates:

        try:

            daily = feature_data.xs(
                date,
                level=0
            )

            if len(daily) < MIN_CROSS_SECTION:
                continue

            matrices.append(
                daily.corr(method="spearman")
            )

        except KeyError:

            continue

    if not matrices:

        raise ValueError(
            "Unable to calculate factor correlation."
        )

    correlation = (
        pd.concat(
            matrices,
            keys=range(len(matrices))
        )
        .groupby(level=1)
        .mean()
    )

    correlation = correlation.reindex(
        index=candidates,
        columns=candidates
    )

    save_csv(
        correlation,
        "training_factor_correlation.csv",
        index=True
    )

    return correlation


# ============================================================
# 9. FACTOR SELECTION
# ============================================================

def select_factors(train, factor_stats):

    log("Selecting factors...")

    candidates = factor_stats["factor"].tolist()

    correlation = calculate_training_correlation(
        train,
        candidates
    )

    selected = []

    for factor in candidates:

        redundant = False

        for existing in selected:

            corr_value = correlation.loc[
                factor,
                existing
            ]

            if (
                pd.notna(corr_value)
                and abs(corr_value)
                >= CORRELATION_THRESHOLD
            ):

                redundant = True
                break

        if not redundant:

            selected.append(factor)

        if len(selected) >= MAX_FACTORS:
            break

    if not selected:

        raise ValueError(
            "No factors selected."
        )

    selected_stats = factor_stats.loc[
        factor_stats["factor"].isin(selected)
    ].copy()

    selected_stats["selection_order"] = (
        selected_stats["factor"]
        .map({
            factor: i
            for i, factor in enumerate(selected)
        })
    )

    selected_stats.sort_values(
        "selection_order",
        inplace=True
    )

    save_csv(
        selected_stats,
        "selected_factors.csv"
    )

    log(f"Selected factors: {len(selected)}")

    return selected


# ============================================================
# 10. PREPARE MODEL DATA
# ============================================================

def prepare_arrays(data, selected_factors):

    X = data[selected_factors].copy()

    y = data["__label__"].copy()

    X.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    valid = (
        y.notna()
        & np.isfinite(y)
        & X.notna().any(axis=1)
    )

    X = X.loc[valid]

    y = y.loc[valid]

    return X, y


# ============================================================
# 11. CREATE MODEL
# ============================================================

def create_model(params):

    return Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "model",
            RandomForestRegressor(

                n_estimators=params["n_estimators"],

                max_depth=params["max_depth"],

                min_samples_leaf=params["min_samples_leaf"],

                max_features=params["max_features"],

                random_state=RANDOM_STATE,

                n_jobs=N_JOBS

            )
        )

    ])


# ============================================================
# 12. DAILY EVALUATION
# ============================================================

def evaluate_predictions(
    y_true,
    predictions,
    index
):

    result = pd.DataFrame(

        {
            "label": np.asarray(y_true),
            "prediction": np.asarray(predictions)
        },

        index=index

    )

    result["date"] = get_dates(result.index)

    daily_metrics = []

    quantile_results = []

    skipped_quantiles = []

    eligible_days = 0

    for date, group in result.groupby("date"):

        y = group["label"]

        pred = group["prediction"]

        if len(group) < MIN_CROSS_SECTION:
            continue

        eligible_days += 1

        unique_predictions = int(pred.nunique())

        prediction_std = float(
            pred.std(ddof=0)
        )

        pearson_ic = np.nan

        rank_ic = np.nan

        if (
            y.nunique() >= 2
            and unique_predictions >= 2
        ):

            pearson_ic = safe_float(
                np.corrcoef(y, pred)[0, 1]
            )

            rank_ic = safe_float(
                spearmanr(y, pred).statistic
            )

        daily_metrics.append({

            "date": date,

            "sample_count": len(group),

            "prediction_unique": unique_predictions,

            "prediction_std": prediction_std,

            "IC": pearson_ic,

            "RankIC": rank_ic,

            "unique_prediction_pass": (
                unique_predictions
                >= MIN_DAILY_UNIQUE_PREDICTIONS
            )

        })

        if (
            unique_predictions
            < MIN_DAILY_UNIQUE_PREDICTIONS
        ):

            skipped_quantiles.append({

                "date": date,

                "reason": "insufficient_unique_predictions",

                "prediction_unique": unique_predictions

            })

            continue

        try:

            quantiles = pd.qcut(

                pred,

                q=N_QUANTILES,

                labels=False,

                duplicates="drop"

            )

            if (
                quantiles.isna().any()
                or quantiles.nunique() != N_QUANTILES
            ):

                skipped_quantiles.append({

                    "date": date,

                    "reason": "fewer_than_five_valid_groups",

                    "prediction_unique": unique_predictions

                })

                continue

            temp = pd.DataFrame({

                "label": y.to_numpy(),

                "quantile": quantiles.to_numpy()

            })

            group_returns = (

                temp.groupby("quantile")["label"]

                .mean()

                .sort_index()

            )

            if len(group_returns) != N_QUANTILES:
                continue

            values = group_returns.to_numpy()

            quantile_results.append({

                "date": date,

                "Q1": values[0],

                "Q2": values[1],

                "Q3": values[2],

                "Q4": values[3],

                "Q5": values[4],

                "Q5_Q1": values[4] - values[0],

                "monotonic_non_decreasing": bool(
                    np.diff(values).min() >= 0
                )

            })

        except (ValueError, IndexError):

            skipped_quantiles.append({

                "date": date,

                "reason": "qcut_error",

                "prediction_unique": unique_predictions

            })

    daily = pd.DataFrame(daily_metrics)

    quantile_daily = pd.DataFrame(
        quantile_results
    )

    skipped_df = pd.DataFrame(
        skipped_quantiles
    )

    if daily.empty:

        raise ValueError(
            "No valid daily evaluation results."
        )

    valid_ic = daily["IC"].dropna()

    valid_rank_ic = daily["RankIC"].dropna()

    rank_ic_mean = valid_rank_ic.mean()

    rank_ic_std = valid_rank_ic.std(ddof=1)

    prediction_stats = get_prediction_statistics(
        result["prediction"].to_numpy()
    )

    unique_pass_days = int(
        daily["unique_prediction_pass"].sum()
    )

    metrics = {

        "sample_count": len(result),

        "trading_days": len(daily),

        "eligible_days": eligible_days,

        "valid_IC_days": len(valid_ic),

        "valid_RankIC_days": len(valid_rank_ic),

        "RankIC_coverage": (
            len(valid_rank_ic) / eligible_days
            if eligible_days else 0
        ),

        "mean_IC": valid_ic.mean(),

        "mean_RankIC": rank_ic_mean,

        "RankIC_std": rank_ic_std,

        "RankICIR": (
            rank_ic_mean / rank_ic_std
            if pd.notna(rank_ic_std)
            and rank_ic_std > 0
            else np.nan
        ),

        "RankIC_positive_ratio": (
            (valid_rank_ic > 0).mean()
            if len(valid_rank_ic) else np.nan
        ),

        "unique_prediction_pass_days": unique_pass_days,

        "unique_prediction_coverage": (
            unique_pass_days / eligible_days
            if eligible_days else 0
        ),

        "quantile_valid_days": len(quantile_daily),

        "quantile_skipped_days": len(skipped_df),

        "quantile_coverage": (
            len(quantile_daily) / eligible_days
            if eligible_days else 0
        ),

        "mean_Q5_Q1": (
            quantile_daily["Q5_Q1"].mean()
            if not quantile_daily.empty
            else np.nan
        ),

        "monotonic_ratio": (
            quantile_daily[
                "monotonic_non_decreasing"
            ].mean()
            if not quantile_daily.empty
            else np.nan
        ),

        "MSE": mean_squared_error(
            result["label"],
            result["prediction"]
        ),

        "MAE": mean_absolute_error(
            result["label"],
            result["prediction"]
        ),

        **prediction_stats

    }

    prediction_output = result[
        ["label", "prediction"]
    ].copy()

    return (
        metrics,
        daily,
        quantile_daily,
        prediction_output,
        skipped_df
    )


# ============================================================
# 13. VALIDATION QUALITY GATE
# ============================================================

def validate_parameter_set(metrics):

    reasons = []

    eligible_days = metrics["eligible_days"]

    if eligible_days < MIN_VALIDATION_DAYS:

        reasons.append(
            "insufficient_validation_days"
        )

    if (
        metrics["RankIC_coverage"]
        < MIN_RANKIC_COVERAGE
    ):

        reasons.append(
            "RankIC_coverage_below_threshold"
        )

    if (
        metrics["quantile_coverage"]
        < MIN_QUANTILE_COVERAGE
    ):

        reasons.append(
            "quantile_coverage_below_threshold"
        )

    if (
        metrics["unique_prediction_coverage"]
        < MIN_RANKIC_COVERAGE
    ):

        reasons.append(
            "prediction_diversity_below_threshold"
        )

    if not np.isfinite(metrics["mean_RankIC"]):

        reasons.append(
            "invalid_mean_RankIC"
        )

    return len(reasons) == 0, reasons


# ============================================================
# 14. HYPERPARAMETER SEARCH
# ============================================================

def tune_model(
    X_train,
    y_train,
    X_valid,
    y_valid
):

    log("=" * 65)

    log("RANDOM FOREST VALIDATION SEARCH V2")

    log("=" * 65)

    parameter_grid = []

    for n_estimators in N_ESTIMATORS:

        for max_depth in MAX_DEPTHS:

            for min_samples_leaf in MIN_SAMPLES_LEAF:

                for max_features in MAX_FEATURES:

                    parameter_grid.append({

                        "n_estimators": n_estimators,

                        "max_depth": max_depth,

                        "min_samples_leaf": min_samples_leaf,

                        "max_features": max_features

                    })

    comparison = []

    best_score = -np.inf

    best_params = None

    for i, params in enumerate(
        parameter_grid,
        start=1
    ):

        log("-" * 65)

        log(
            f"Parameter set {i}/{len(parameter_grid)}"
        )

        log(str(params))

        model = create_model(params)

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(X_valid)

        (
            metrics,
            daily,
            quantile_daily,
            prediction_output,
            skipped_df
        ) = evaluate_predictions(

            y_valid,

            predictions,

            X_valid.index

        )

        passed, reasons = validate_parameter_set(
            metrics
        )

        # Record every parameter combination.
        row = {

            **params,

            **metrics,

            "validation_pass": passed,

            "validation_failure_reason": (
                ";".join(reasons)
                if reasons
                else ""
            )

        }

        comparison.append(row)

        log(
            f"Mean RankIC: "
            f"{metrics['mean_RankIC']:.6f}"
        )

        log(
            f"RankIC coverage: "
            f"{metrics['RankIC_coverage']:.2%}"
        )

        log(
            f"Quantile coverage: "
            f"{metrics['quantile_coverage']:.2%}"
        )

        log(
            f"Unique prediction coverage: "
            f"{metrics['unique_prediction_coverage']:.2%}"
        )

        if not passed:

            log(
                "REJECTED: "
                + "; ".join(reasons)
            )

            continue

        # Primary criterion: validation mean RankIC.
        # Secondary tie-breaker: RankICIR.
        score = metrics["mean_RankIC"]

        if score > best_score:

            best_score = score

            best_params = params.copy()

            log("NEW BEST VALIDATION MODEL")

    comparison_df = pd.DataFrame(comparison)

    if not comparison_df.empty:

        comparison_df.sort_values(
            ["validation_pass", "mean_RankIC"],
            ascending=[False, False],
            inplace=True
        )

    save_csv(
        comparison_df,
        "random_forest_parameter_comparison.csv"
    )

    if best_params is None:

        raise RuntimeError(

            "No Random Forest parameter set passed "
            "the validation quality gates.\n"
            "Do not automatically relax the gates. "
            "Inspect the validation diagnostics first."

        )

    log("=" * 65)

    log(f"Best parameters: {best_params}")

    log(f"Best Validation RankIC: {best_score:.6f}")

    return best_params, comparison_df


# ============================================================
# 15. FEATURE DISTRIBUTION DIAGNOSTICS
# ============================================================

def diagnose_feature_distribution(
    model,
    X_train,
    X_valid,
    X_test
):

    imputer = model.named_steps["imputer"]

    datasets = {

        "train": X_train,

        "validation": X_valid,

        "test": X_test

    }

    transformed = {

        name: imputer.transform(data)

        for name, data in datasets.items()

    }

    report = []

    for i, feature in enumerate(X_train.columns):

        row = {"feature": feature}

        for name, matrix in transformed.items():

            values = matrix[:, i]

            row[f"{name}_mean"] = np.mean(values)

            row[f"{name}_std"] = np.std(values)

            row[f"{name}_min"] = np.min(values)

            row[f"{name}_max"] = np.max(values)

            row[f"{name}_unique"] = np.unique(
                values
            ).size

        train_values = transformed["train"][:, i]

        test_values = transformed["test"][:, i]

        row["test_outside_train_range_ratio"] = np.mean(

            (test_values < np.min(train_values))

            |

            (test_values > np.max(train_values))

        )

        report.append(row)

    feature_df = pd.DataFrame(report)

    save_csv(
        feature_df,
        "rf_feature_distribution_debug.csv"
    )

    return feature_df


# ============================================================
# 16. TREE AND PREDICTION DIAGNOSTICS
# ============================================================

def diagnose_random_forest(
    model,
    X_train,
    X_test
):

    log("Starting Random Forest tree diagnostics...")

    imputer = model.named_steps["imputer"]

    rf = model.named_steps["model"]

    X_train_imp = imputer.transform(X_train)

    X_test_imp = imputer.transform(X_test)

    leaves = rf.apply(X_test_imp)

    leaf_report = []

    tree_report = []

    for tree_id, tree in enumerate(rf.estimators_):

        tree_leaves = leaves[:, tree_id]

        counts = pd.Series(
            tree_leaves
        ).value_counts(normalize=True)

        leaf_report.append({

            "tree_id": tree_id,

            "unique_test_leaves": np.unique(
                tree_leaves
            ).size,

            "largest_leaf_share": counts.iloc[0],

            "leaf_entropy": -np.sum(
                counts.to_numpy()
                * np.log(counts.to_numpy())
            )

        })

        tree_predictions = tree.predict(
            X_test_imp
        )

        tree_report.append({

            "tree_id": tree_id,

            "prediction_unique": np.unique(
                tree_predictions
            ).size,

            "prediction_std": np.std(
                tree_predictions
            ),

            "prediction_mean": np.mean(
                tree_predictions
            ),

            "prediction_min": np.min(
                tree_predictions
            ),

            "prediction_max": np.max(
                tree_predictions
            )

        })

    leaf_df = pd.DataFrame(leaf_report)

    tree_df = pd.DataFrame(tree_report)

    save_csv(
        leaf_df,
        "rf_tree_leaf_diversity.csv"
    )

    save_csv(
        tree_df,
        "rf_tree_prediction_diversity.csv"
    )

    # Node threshold diagnostic.
    node_report = []

    for tree_id, estimator in enumerate(rf.estimators_):

        tree = estimator.tree_

        feature = tree.feature

        threshold = tree.threshold

        for node_id in range(tree.node_count):

            if feature[node_id] < 0:
                continue

            feature_index = feature[node_id]

            node_report.append({

                "tree_id": tree_id,

                "node_id": node_id,

                "feature_index": feature_index,

                "feature": X_train.columns[
                    feature_index
                ],

                "threshold": threshold[node_id],

                "training_node_samples": (
                    tree.n_node_samples[node_id]
                ),

                "impurity": tree.impurity[node_id],

                "depth": (
                    tree.compute_node_depths()[node_id]
                    if hasattr(tree, "compute_node_depths")
                    else np.nan
                )

            })

    node_df = pd.DataFrame(node_report)

    save_csv(
        node_df,
        "rf_tree_split_thresholds.csv"
    )

    # Daily prediction diversity.
    predictions = model.predict(X_test)

    result = pd.DataFrame({

        "date": get_dates(X_test.index),

        "prediction": predictions

    })

    daily_report = []

    for date, group in result.groupby("date"):

        values = group["prediction"]

        daily_report.append({

            "date": date,

            "sample_count": len(group),

            "prediction_unique": values.nunique(),

            "prediction_std": values.std(ddof=0),

            "prediction_mean": values.mean(),

            "prediction_min": values.min(),

            "prediction_max": values.max()

        })

    daily_df = pd.DataFrame(daily_report)

    save_csv(
        daily_df,
        "rf_daily_prediction_diversity.csv"
    )

    # Yearly stability.
    daily_df["year"] = pd.to_datetime(
        daily_df["date"]
    ).dt.year

    yearly_df = (

        daily_df.groupby("year")

        .agg({

            "sample_count": "mean",

            "prediction_unique": "mean",

            "prediction_std": "mean",

            "prediction_mean": "mean"

        })

        .reset_index()

    )

    save_csv(
        yearly_df,
        "rf_yearly_prediction_stability.csv"
    )

    summary = {

        "train_samples": len(X_train),

        "test_samples": len(X_test),

        "tree_count": len(rf.estimators_),

        "constant_prediction_trees": int(

            (
                tree_df["prediction_unique"] == 1
            ).sum()

        ),

        "single_leaf_test_trees": int(

            (
                leaf_df["unique_test_leaves"] == 1
            ).sum()

        ),

        "median_unique_test_leaves": float(
            leaf_df["unique_test_leaves"].median()
        ),

        "median_largest_leaf_share": float(
            leaf_df["largest_leaf_share"].median()
        ),

        "median_tree_prediction_std": float(
            tree_df["prediction_std"].median()
        ),

        **get_prediction_statistics(predictions)

    }

    save_csv(
        pd.DataFrame([summary]),
        "rf_collapse_diagnosis_summary.csv"
    )

    log("Tree diagnostics completed.")

    return summary


# ============================================================
# 17. FINAL TRAINING
# ============================================================

def final_training(
    train,
    valid,
    test,
    selected_factors,
    best_params
):

    log("Preparing final training dataset...")

    train_valid = pd.concat(
        [train, valid]
    ).sort_index()

    X_train, y_train = prepare_arrays(
        train_valid,
        selected_factors
    )

    X_valid, y_valid = prepare_arrays(
        valid,
        selected_factors
    )

    X_test, y_test = prepare_arrays(
        test,
        selected_factors
    )

    log(f"Final training samples: {len(X_train):,}")

    log(f"Validation samples: {len(X_valid):,}")

    log(f"Test samples: {len(X_test):,}")

    if X_train.empty or X_test.empty:

        raise ValueError(
            "Final training or test data is empty."
        )

    log("Training final Random Forest...")

    model = create_model(best_params)

    model.fit(
        X_train,
        y_train
    )

    if DIAGNOSE_MODEL:

        diagnose_feature_distribution(
            model,
            X_train,
            X_valid,
            X_test
        )

        diagnose_random_forest(
            model,
            X_train,
            X_test
        )

    log("Predicting independent Test set...")

    predictions = model.predict(X_test)

    (
        metrics,
        daily_metrics,
        quantile_daily,
        prediction_df,
        skipped_df
    ) = evaluate_predictions(

        y_test,

        predictions,

        X_test.index

    )

    # Save model.
    joblib.dump(
        model,
        OUTPUT_DIR / "random_forest_model.joblib"
    )

    # Save selected factors.
    save_csv(

        pd.DataFrame({
            "feature": selected_factors
        }),

        "random_forest_model_features.csv"

    )

    # Feature importance.
    importance = (
        model.named_steps["model"]
        .feature_importances_
    )

    importance_df = pd.DataFrame({

        "feature": selected_factors,

        "importance": importance

    })

    importance_df.sort_values(
        "importance",
        ascending=False,
        inplace=True
    )

    save_csv(
        importance_df,
        "random_forest_feature_importance.csv"
    )

    # Save test metrics.
    save_csv(
        pd.DataFrame([metrics]),
        "random_forest_test_metrics.csv"
    )

    save_csv(
        daily_metrics,
        "random_forest_test_daily_metrics.csv"
    )

    save_csv(
        quantile_daily,
        "random_forest_test_quantile_returns.csv"
    )

    save_csv(
        skipped_df,
        "random_forest_test_quantile_skipped.csv"
    )

    prediction_df.to_csv(

        OUTPUT_DIR
        / "random_forest_test_predictions.csv",

        encoding="utf-8-sig"

    )

    # Save parameters.
    with open(

        OUTPUT_DIR
        / "random_forest_best_parameters.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            best_params,
            f,
            ensure_ascii=False,
            indent=4
        )

    log("=" * 65)

    log("FINAL TEST METRICS")

    log("=" * 65)

    for key, value in metrics.items():

        log(f"{key}: {value}")

    log("=" * 65)

    log("TOP 15 FEATURE IMPORTANCE")

    print(
        importance_df.head(15).to_string(
            index=False
        )
    )

    return model, metrics, importance_df


# ============================================================
# 18. MAIN
# ============================================================

def main():

    start = time.time()

    print("=" * 65)

    print("RANDOM FOREST MULTI-FACTOR ANALYSIS V2")

    print("=" * 65)

    log(f"Project root: {PROJECT}")

    log(f"Provider URI: {PROVIDER_URI}")

    log(f"Output directory: {OUTPUT_DIR}")

    ensure_output_dir()

    # Step 1: Load data.
    dataset, feature_cols = load_data()

    # Step 2: Split data.
    train, valid, test = split_data(dataset)

    # Step 3: Training-only factor analysis.
    factor_stats, daily_ic = (
        calculate_training_rank_ic(train)
    )

    # Step 4: Factor selection.
    selected_factors = select_factors(
        train,
        factor_stats
    )

    # Step 5: Prepare model data.
    X_train, y_train = prepare_arrays(
        train,
        selected_factors
    )

    X_valid, y_valid = prepare_arrays(
        valid,
        selected_factors
    )

    if X_train.empty or X_valid.empty:

        raise ValueError(
            "Training or validation dataset is empty."
        )

    # Step 6: Hyperparameter search.
    best_params, comparison = tune_model(

        X_train,

        y_train,

        X_valid,

        y_valid

    )

    # Step 7: Final model and independent test.
    model, metrics, importance = final_training(

        train,

        valid,

        test,

        selected_factors,

        best_params

    )

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 65)

    print("RANDOM FOREST V2 COMPLETED")

    print("=" * 65)

    log(f"Elapsed time: {elapsed:.2f} minutes")

    log(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()
