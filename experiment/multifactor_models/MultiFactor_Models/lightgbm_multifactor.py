
"""
LightGBM Multi-Factor Model
===========================

Research pipeline:
1. Load Alpha158 features and labels from Qlib.
2. Split Train / Validation / Test with 2-day purge.
3. Select factors using training-period Rank IC.
4. Remove highly correlated factors.
5. Tune LightGBM hyperparameters on Validation RankIC.
6. Refit on Train + Validation.
7. Evaluate on the independent Test set.
8. Save metrics, predictions, feature importance and model.

Output:
Research/FactorMining/MultiFactor_Models/LightGBM/
"""

# ============================================================
# 0. ENVIRONMENT CONFIGURATION
# Must be configured before importing Qlib / Joblib.
# ============================================================

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset.handler import DataHandlerLP
import qlib.config as C
import qlib
import pandas as pd
import numpy as np
import joblib
import time
import json
import warnings
import os
from pathlib import Path

TEMP_DIR = Path("C:/qlib_temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["JOBLIB_TEMP_FOLDER"] = str(TEMP_DIR)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)


# ============================================================
# 1. IMPORTS
# ============================================================


warnings.filterwarnings("ignore")


# ============================================================
# 2. CONFIGURATION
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
    / "LightGBM"
)

# Data range
START_DATE = "2016-12-05"
END_DATE = "2026-11-27"

# Train / Validation / Test
TRAIN_START = "2016-12-05"
TRAIN_END = "2022-12-31"

VALID_START = "2023-01-01"
VALID_END = "2024-12-31"

TEST_START = "2025-01-01"
TEST_END = "2026-11-27"

# Label
LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"

# Factor selection
MAX_FACTORS = 30
CORRELATION_THRESHOLD = 0.90
MIN_CROSS_SECTION = 20

# Purge last two trading days of Train and Validation
PURGE_DAYS = 2

# LightGBM
RANDOM_STATE = 42
N_JOBS = -1

# Hyperparameter grid
N_ESTIMATORS = [500]
LEARNING_RATES = [0.03, 0.05]
NUM_LEAVES = [15, 31]
MAX_DEPTHS = [-1, 6]

# Fixed parameters
MIN_CHILD_SAMPLES = 100
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
REG_LAMBDA = 1.0


# ============================================================
# 3. UTILITIES
# ============================================================

def log(message):
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def get_dates(index):
    return pd.DatetimeIndex(
        pd.to_datetime(index.get_level_values(0))
    ).normalize()


def get_segment(
    data,
    start_date,
    end_date,
    purge_days=0,
):
    dates = get_dates(data.index)

    mask = (
        (dates >= pd.Timestamp(start_date))
        & (dates <= pd.Timestamp(end_date))
    )

    segment = data.loc[mask].copy()

    if purge_days > 0 and not segment.empty:
        unique_dates = pd.DatetimeIndex(
            sorted(get_dates(segment.index).unique())
        )

        if len(unique_dates) > purge_days:
            valid_dates = unique_dates[:-purge_days]
            segment_dates = get_dates(segment.index)

            segment = segment.loc[
                segment_dates.isin(valid_dates)
            ]

    return segment


# ============================================================
# 4. LOAD ALPHA158 DATA
# ============================================================

def load_data():

    log("Initializing Qlib...")

    # Avoid Windows Unicode path issues in Qlib Joblib loading.
    C.joblib_backend = "threading"

    qlib.init(
        provider_uri=str(PROVIDER_URI),
        region=qlib.constant.REG_CN,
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
            ["LABEL0"],
        ],
    )

    data = handler.fetch(
        slice(START_DATE, END_DATE),
        col_set=["feature", "label"],
        data_key=DataHandlerLP.DK_R,
    )

    features = data["feature"].copy()
    labels = data["label"].copy()

    if isinstance(labels, pd.DataFrame):
        if "LABEL0" in labels.columns:
            labels = labels["LABEL0"]
        else:
            labels = labels.iloc[:, 0]

    labels = pd.to_numeric(
        labels,
        errors="coerce",
    )

    features = features.apply(
        pd.to_numeric,
        errors="coerce",
    )

    features.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    labels.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    dataset = features.copy()
    dataset["__label__"] = labels

    # Remove samples without valid labels.
    dataset = dataset.loc[
        dataset["__label__"].notna()
    ]

    # Remove samples where all features are missing.
    dataset = dataset.loc[
        dataset.drop(
            columns="__label__"
        ).notna().any(axis=1)
    ]

    dataset.sort_index(inplace=True)

    feature_cols = list(features.columns)

    log(f"Feature count: {len(feature_cols)}")
    log(f"Valid sample count: {len(dataset):,}")

    log(
        f"Date range: "
        f"{get_dates(dataset.index).min()} - "
        f"{get_dates(dataset.index).max()}"
    )

    return dataset, feature_cols


# ============================================================
# 5. SPLIT DATA
# ============================================================

def split_data(dataset):

    log("Splitting dataset...")

    train = get_segment(
        dataset,
        TRAIN_START,
        TRAIN_END,
        PURGE_DAYS,
    )

    valid = get_segment(
        dataset,
        VALID_START,
        VALID_END,
        PURGE_DAYS,
    )

    test = get_segment(
        dataset,
        TEST_START,
        TEST_END,
        0,
    )

    log(f"Train samples: {len(train):,}")
    log(f"Validation samples: {len(valid):,}")
    log(f"Test samples: {len(test):,}")

    if train.empty or valid.empty or test.empty:
        raise ValueError(
            "One or more dataset segments are empty. "
            "Check the date range and Qlib data."
        )

    return train, valid, test


# ============================================================
# 6. TRAINING FACTOR RANK IC
# ============================================================

def calculate_training_rank_ic(train):

    log(
        "Calculating training-period daily factor Rank IC..."
    )

    feature_cols = [
        col for col in train.columns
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
                    y[valid],
                ).statistic
            )

        daily_results.append(row)

    daily_ic = pd.DataFrame(daily_results)

    if daily_ic.empty:
        raise ValueError(
            "No valid daily Rank IC results."
        )

    daily_ic.set_index(
        "date",
        inplace=True,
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
    })

    factor_stats.sort_values(
        "mean_abs_rank_ic",
        ascending=False,
        inplace=True,
    )

    daily_ic.to_csv(
        OUTPUT_DIR / "training_daily_rank_ic.csv",
        encoding="utf-8-sig",
    )

    factor_stats.to_csv(
        OUTPUT_DIR / "training_factor_rank_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return factor_stats, daily_ic


# ============================================================
# 7. FACTOR CORRELATION
# ============================================================

def calculate_training_correlation(
    train,
    candidates,
):

    log(
        "Calculating training-period factor correlation..."
    )

    feature_data = train[candidates].copy()

    dates = pd.DatetimeIndex(
        sorted(
            get_dates(feature_data.index).unique()
        )
    )

    # Select the last available trading day of each month.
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
                level=0,
            )

            if len(daily) < MIN_CROSS_SECTION:
                continue

            corr = daily.corr(
                method="spearman"
            )

            matrices.append(corr)

        except KeyError:
            continue

    if not matrices:
        raise ValueError(
            "Unable to calculate factor correlation."
        )

    # NaN-safe average correlation matrix.
    correlation = pd.concat(
        matrices,
        keys=range(len(matrices)),
    ).groupby(level=1).mean()

    correlation = correlation.reindex(
        index=candidates,
        columns=candidates,
    )

    correlation.to_csv(
        OUTPUT_DIR / "training_factor_correlation.csv",
        encoding="utf-8-sig",
    )

    return correlation


# ============================================================
# 8. FACTOR SELECTION
# ============================================================

def select_factors(
    train,
    factor_stats,
):

    log(
        "Selecting factors using training data only..."
    )

    candidates = (
        factor_stats["factor"].tolist()
    )

    correlation = calculate_training_correlation(
        train,
        candidates,
    )

    selected = []

    for factor in candidates:

        redundant = False

        for existing in selected:

            corr_value = correlation.loc[
                factor,
                existing,
            ]

            if (
                pd.notna(corr_value)
                and abs(corr_value) >= CORRELATION_THRESHOLD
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

    selected_stats = factor_stats[
        factor_stats["factor"].isin(selected)
    ].copy()

    selected_stats["selection_order"] = [
        selected.index(factor)
        for factor in selected_stats["factor"]
    ]

    selected_stats.sort_values(
        "selection_order",
        inplace=True,
    )

    selected_stats.to_csv(
        OUTPUT_DIR / "selected_factors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    log(
        f"Selected {len(selected)} factors."
    )

    return selected


# ============================================================
# 9. PREPARE MODEL DATA
# ============================================================

def prepare_arrays(
    data,
    selected_factors,
):

    X = data[selected_factors].copy()
    y = data["__label__"].copy()

    valid = (
        y.notna()
        & np.isfinite(y)
        & X.notna().any(axis=1)
    )

    X = X.loc[valid]
    y = y.loc[valid]

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


# ============================================================
# 10. LIGHTGBM MODEL
# ============================================================

def create_model(params):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
            ),
        ),

        (
            "model",
            LGBMRegressor(
                objective="regression",
                n_estimators=params["n_estimators"],
                learning_rate=params["learning_rate"],
                num_leaves=params["num_leaves"],
                max_depth=params["max_depth"],
                min_child_samples=MIN_CHILD_SAMPLES,
                subsample=SUBSAMPLE,
                subsample_freq=1,
                colsample_bytree=COLSAMPLE_BYTREE,
                reg_lambda=REG_LAMBDA,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            ),
        ),
    ])


# ============================================================
# 11. EVALUATION
# ============================================================

def evaluate_predictions(
    y_true,
    predictions,
    index,
):

    result = pd.DataFrame(
        {
            "label": np.asarray(y_true),
            "prediction": np.asarray(predictions),
        },
        index=index,
    )

    result["date"] = get_dates(result.index)

    daily_metrics = []

    for date, group in result.groupby("date"):

        y = group["label"]
        pred = group["prediction"]

        if len(group) < MIN_CROSS_SECTION:
            continue

        pearson_ic = np.nan
        rank_ic = np.nan

        if (
            y.nunique() >= 2
            and pred.nunique() >= 2
        ):

            pearson_ic = safe_float(
                np.corrcoef(
                    y,
                    pred,
                )[0, 1]
            )

            rank_ic = safe_float(
                spearmanr(
                    y,
                    pred,
                ).statistic
            )

        daily_metrics.append({
            "date": date,
            "sample_count": len(group),
            "IC": pearson_ic,
            "RankIC": rank_ic,
        })

    daily = pd.DataFrame(daily_metrics)

    if daily.empty:
        raise ValueError(
            "No valid daily evaluation metrics."
        )

    rank_ic_mean = daily["RankIC"].mean()
    rank_ic_std = daily["RankIC"].std()

    metrics = {
        "sample_count": len(result),

        "trading_days": len(daily),

        "mean_IC": daily["IC"].mean(),

        "mean_RankIC": rank_ic_mean,

        "RankIC_std": rank_ic_std,

        "RankICIR": (
            rank_ic_mean / rank_ic_std
            if (
                pd.notna(rank_ic_std)
                and rank_ic_std > 0
            )
            else np.nan
        ),

        "RankIC_positive_ratio": (
            daily["RankIC"] > 0
        ).mean(),

        "MSE": mean_squared_error(
            result["label"],
            result["prediction"],
        ),

        "MAE": mean_absolute_error(
            result["label"],
            result["prediction"],
        ),
    }

    return metrics, daily, result


# ============================================================
# 12. HYPERPARAMETER SEARCH
# ============================================================

def tune_model(
    X_train,
    y_train,
    X_valid,
    y_valid,
):

    log(
        "Starting LightGBM hyperparameter search..."
    )

    parameter_grid = []

    for n_estimators in N_ESTIMATORS:

        for learning_rate in LEARNING_RATES:

            for num_leaves in NUM_LEAVES:

                for max_depth in MAX_DEPTHS:

                    parameter_grid.append({
                        "n_estimators": n_estimators,
                        "learning_rate": learning_rate,
                        "num_leaves": num_leaves,
                        "max_depth": max_depth,
                    })

    comparison = []

    best_score = -np.inf
    best_params = None

    for i, params in enumerate(
        parameter_grid,
        start=1,
    ):

        log(
            f"Parameter set {i}/{len(parameter_grid)}: "
            f"{params}"
        )

        model = create_model(params)

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(X_valid)

        metrics, _, _ = evaluate_predictions(
            y_valid,
            predictions,
            X_valid.index,
        )

        score = metrics["mean_RankIC"]

        comparison.append({
            **params,
            "min_child_samples": MIN_CHILD_SAMPLES,
            "subsample": SUBSAMPLE,
            "colsample_bytree": COLSAMPLE_BYTREE,
            "reg_lambda": REG_LAMBDA,
            **metrics,
        })

        log(
            f"Validation mean RankIC: {score:.6f}"
        )

        if (
            pd.notna(score)
            and score > best_score
        ):

            best_score = score
            best_params = params.copy()

    comparison_df = pd.DataFrame(comparison)

    comparison_df.sort_values(
        "mean_RankIC",
        ascending=False,
        inplace=True,
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "lightgbm_parameter_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if best_params is None:
        raise ValueError(
            "Hyperparameter search failed: "
            "no valid Validation RankIC."
        )

    log(
        f"Best parameters: {best_params}"
    )

    log(
        f"Best Validation RankIC: {best_score:.6f}"
    )

    return best_params, comparison_df


# ============================================================
# 13. FINAL TRAINING AND TEST
# ============================================================

def final_training(
    train,
    valid,
    test,
    selected_factors,
    best_params,
):

    log(
        "Preparing final training dataset..."
    )

    train_valid = pd.concat(
        [
            train,
            valid,
        ]
    ).sort_index()

    X_train, y_train = prepare_arrays(
        train_valid,
        selected_factors,
    )

    X_test, y_test = prepare_arrays(
        test,
        selected_factors,
    )

    log(
        f"Final training samples: {len(X_train):,}"
    )

    log(
        f"Test samples: {len(X_test):,}"
    )

    if X_train.empty or X_test.empty:
        raise ValueError(
            "Final training or test dataset is empty."
        )

    log(
        "Training final LightGBM model..."
    )

    model = create_model(best_params)

    model.fit(
        X_train,
        y_train,
    )

    log(
        "Predicting Test set..."
    )

    predictions = model.predict(X_test)

    metrics, daily_metrics, prediction_df = (
        evaluate_predictions(
            y_test,
            predictions,
            X_test.index,
        )
    )

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------

    joblib.dump(
        model,
        OUTPUT_DIR / "lightgbm_model.joblib",
    )

    # --------------------------------------------------------
    # Save model features
    # --------------------------------------------------------

    pd.DataFrame({
        "feature": selected_factors,
    }).to_csv(
        OUTPUT_DIR / "lightgbm_model_features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save feature importance
    # --------------------------------------------------------

    fitted_model = model.named_steps["model"]

    gain_importance = fitted_model.booster_.feature_importance(
        importance_type="gain"
    )

    split_importance = fitted_model.booster_.feature_importance(
        importance_type="split"
    )

    importance_df = pd.DataFrame({
        "feature": selected_factors,
        "gain_importance": gain_importance,
        "split_importance": split_importance,
    })

    importance_df.sort_values(
        "gain_importance",
        ascending=False,
        inplace=True,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "lightgbm_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save test metrics
    # --------------------------------------------------------

    pd.DataFrame(
        [metrics]
    ).to_csv(
        OUTPUT_DIR / "lightgbm_test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    daily_metrics.to_csv(
        OUTPUT_DIR / "lightgbm_test_daily_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    prediction_df.to_csv(
        OUTPUT_DIR / "lightgbm_test_predictions.csv",
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save best parameters
    # --------------------------------------------------------

    with open(
        OUTPUT_DIR / "lightgbm_best_parameters.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            best_params,
            f,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    log("Final Test metrics:")

    for key, value in metrics.items():
        log(f"{key}: {value}")

    log("Top 15 feature importance:")

    print(
        importance_df.head(15).to_string(
            index=False
        )
    )

    return (
        model,
        metrics,
        importance_df,
    )


# ============================================================
# 14. MAIN
# ============================================================

def main():

    start = time.time()

    print("=" * 65)
    print("LIGHTGBM MULTI-FACTOR ANALYSIS")
    print("=" * 65)

    ensure_output_dir()

    # Step 1: Load data
    dataset, feature_cols = load_data()

    # Step 2: Split data
    train, valid, test = split_data(dataset)

    # Step 3: Training-period factor analysis
    factor_stats, daily_ic = (
        calculate_training_rank_ic(train)
    )

    # Step 4: Factor selection
    selected_factors = select_factors(
        train,
        factor_stats,
    )

    # Step 5: Prepare training and validation data
    X_train, y_train = prepare_arrays(
        train,
        selected_factors,
    )

    X_valid, y_valid = prepare_arrays(
        valid,
        selected_factors,
    )

    log(
        f"Model training samples: {len(X_train):,}"
    )

    log(
        f"Model validation samples: {len(X_valid):,}"
    )

    # Step 6: Hyperparameter search
    best_params, comparison = tune_model(
        X_train,
        y_train,
        X_valid,
        y_valid,
    )

    # Step 7: Final training and independent test
    model, metrics, importance = final_training(
        train,
        valid,
        test,
        selected_factors,
        best_params,
    )

    elapsed = (
        time.time() - start
    ) / 60

    print("\n" + "=" * 65)
    print("LIGHTGBM ANALYSIS COMPLETED")
    print("=" * 65)

    log(
        f"Elapsed time: {elapsed:.2f} minutes"
    )

    log(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
