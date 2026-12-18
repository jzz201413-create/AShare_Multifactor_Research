
"""
ElasticNet Multifactor Model
=============================
Model 02: L1 + L2 Regularized Linear Regression

Research pipeline:
1. Load Alpha158 features and LABEL0 from Qlib.
2. Select factors using TRAIN-only RankIC.
3. Remove redundant factors using TRAIN-only monthly
   cross-sectional Spearman correlation.
4. Tune alpha and l1_ratio on validation data.
5. Refit on train + validation.
6. Evaluate on the untouched test period.

Data configuration and evaluation are kept consistent
with the Ridge multifactor experiment.
"""

import logging
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")


# ============================================================
# 1. Configuration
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
    / "MultiFactor_Models"
    / "ElasticNet"
)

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
PURGE_DAYS = 2

# ElasticNet hyperparameter grid
ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0]
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]

# Coordinate descent configuration
MAX_ITER = 20000
TOL = 1e-4


# ============================================================
# 2. Logging
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger("ElasticNetMultifactor")
START_TIME = time.perf_counter()


def log(message):
    logger.info(message)


# ============================================================
# 3. Load Qlib Alpha158 data
# ============================================================

def load_qlib_data():

    log("Initializing Qlib...")

    if not PROVIDER_URI.exists():
        raise FileNotFoundError(
            f"Qlib provider not found: {PROVIDER_URI}"
        )

    import qlib
    from qlib.constant import REG_CN
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.contrib.data.handler import Alpha158

    qlib.init(
        provider_uri=str(PROVIDER_URI),
        region=REG_CN,
        kernels=1
    )

    log("Constructing Alpha158 Handler...")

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

    log("Fetching features and labels...")

    data = handler.fetch(
        selector=slice(START_DATE, END_DATE),
        col_set=["feature", "label"],
        data_key=DataHandlerLP.DK_R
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
        raise RuntimeError(
            "LABEL0 not found in Qlib data."
        )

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
        raise RuntimeError(
            "Expected datetime/instrument MultiIndex."
        )

    if features.index.nlevels != 2:
        raise RuntimeError(
            "Expected exactly two index levels."
        )

    if not features.index.is_unique:
        raise RuntimeError(
            "Duplicate observations detected."
        )

    if not features.index.is_monotonic_increasing:
        raise RuntimeError(
            "Feature index is not sorted."
        )

    log(f"Observations: {len(features):,}")
    log(f"Features: {features.shape[1]}")

    return features, label


# ============================================================
# 4. Time-based splitting with boundary purging
# ============================================================

def get_segment(features, label, start, end, purge_days=0):

    dates = pd.DatetimeIndex(
        features.index.get_level_values(0)
    )

    mask = (
        (dates >= pd.Timestamp(start))
        & (dates <= pd.Timestamp(end))
    )

    selected_dates = pd.DatetimeIndex(
        dates[mask].unique()
    ).sort_values()

    if purge_days > 0:

        if len(selected_dates) <= purge_days:
            raise RuntimeError(
                "Insufficient dates for purging."
            )

        removed_dates = selected_dates[-purge_days:]

        log(
            f"Purging {len(removed_dates)} dates: "
            f"{removed_dates.min()} - {removed_dates.max()}"
        )

        selected_dates = selected_dates[:-purge_days]

    mask = dates.isin(selected_dates)

    X = features.loc[mask]
    y = label.loc[X.index]

    return X, y


# ============================================================
# 5. Training-only factor RankIC
# ============================================================

def calculate_training_rank_ic(X, y):

    log("Calculating training-only factor RankIC...")

    dates = pd.DatetimeIndex(
        X.index.get_level_values(0)
    ).unique().sort_values()

    factor_names = X.columns.tolist()
    daily_results = []

    for i, date in enumerate(dates, 1):

        x_day = X.xs(date, level=0)
        y_day = y.xs(date, level=0)

        y_day = y_day.reindex(x_day.index)

        row = {}

        for factor in factor_names:

            x = x_day[factor]

            valid = x.notna() & y_day.notna()

            if valid.sum() < 20:
                row[factor] = np.nan
                continue

            row[factor] = spearmanr(
                x[valid].to_numpy(),
                y_day[valid].to_numpy()
            ).statistic

        daily_results.append(row)

        if i % 100 == 0 or i == len(dates):
            log(f"RankIC progress: {i}/{len(dates)}")

    daily_ic = pd.DataFrame(
        daily_results,
        index=dates
    )

    summary = pd.DataFrame({
        "factor": factor_names,
        "RankIC_mean": [
            daily_ic[c].mean() for c in factor_names
        ],
        "RankIC_std": [
            daily_ic[c].std() for c in factor_names
        ],
        "positive_ratio": [
            (daily_ic[c].dropna() > 0).mean()
            for c in factor_names
        ],
        "valid_days": [
            daily_ic[c].count() for c in factor_names
        ]
    })

    summary["RankICIR"] = (
        summary["RankIC_mean"]
        / summary["RankIC_std"]
        * np.sqrt(252)
    )

    summary["abs_RankIC"] = (
        summary["RankIC_mean"].abs()
    )

    summary = summary.sort_values(
        "abs_RankIC",
        ascending=False
    ).reset_index(drop=True)

    daily_ic.to_csv(
        OUTPUT_DIR / "training_daily_rank_ic.csv",
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUTPUT_DIR / "training_factor_rank_ic.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return summary


# ============================================================
# 6. Training-only factor correlation
# ============================================================

def calculate_training_correlation(X):

    log("Calculating training-only factor correlation...")

    dates = pd.DatetimeIndex(
        X.index.get_level_values(0)
    ).unique().sort_values()

    monthly_dates = (
        pd.Series(dates, index=dates)
        .groupby(dates.to_period("M"))
        .last()
        .tolist()
    )

    matrices = []

    for i, date in enumerate(monthly_dates, 1):

        cross_section = X.xs(
            date,
            level=0
        )

        corr = cross_section.corr(
            method="spearman",
            min_periods=20
        )

        matrices.append(corr)

        if i % 12 == 0 or i == len(monthly_dates):
            log(
                f"Correlation progress: "
                f"{i}/{len(monthly_dates)}"
            )

    if not matrices:
        raise RuntimeError(
            "No correlation matrices generated."
        )

    mean_corr = sum(matrices) / len(matrices)

    mean_corr.to_csv(
        OUTPUT_DIR / "training_factor_correlation.csv",
        encoding="utf-8-sig"
    )

    return mean_corr


# ============================================================
# 7. Factor selection
# ============================================================

def select_factors(rank_ic_summary, correlation):

    log("Selecting factors...")

    selected = []

    candidates = rank_ic_summary[
        "factor"
    ].tolist()

    for factor in candidates:

        if factor not in correlation.columns:
            continue

        redundant = False

        for existing in selected:

            corr_value = correlation.loc[
                factor,
                existing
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

    if len(selected) < 2:
        raise RuntimeError(
            "Too few factors survived factor selection."
        )

    log(f"Selected factors: {len(selected)}")

    selection = rank_ic_summary[
        rank_ic_summary["factor"].isin(selected)
    ].copy()

    selection["selected"] = True

    selection.to_csv(
        OUTPUT_DIR / "selected_factors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return selected


# ============================================================
# 8. Prepare model arrays
# ============================================================

def prepare_arrays(X, y):

    X_values = X.to_numpy(
        dtype=np.float32,
        copy=True
    )

    y_values = y.to_numpy(
        dtype=np.float32,
        copy=True
    )

    valid = (
        np.isfinite(y_values)
        & np.isfinite(X_values).any(axis=1)
    )

    X_values = X_values[valid]
    y_values = y_values[valid]

    index = X.index[valid]

    if len(y_values) == 0:
        raise RuntimeError(
            "No valid observations after filtering."
        )

    return X_values, y_values, index


# ============================================================
# 9. ElasticNet pipeline
# ============================================================

def build_model(alpha, l1_ratio):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "elasticnet",
            ElasticNet(
                alpha=alpha,
                l1_ratio=l1_ratio,
                fit_intercept=True,
                max_iter=MAX_ITER,
                tol=TOL,
                selection="cyclic"
            )
        )
    ])


# ============================================================
# 10. Prediction evaluation
# ============================================================

def evaluate_predictions(index, y_true, y_pred):

    result = pd.DataFrame({
        "label": y_true,
        "prediction": y_pred
    }, index=index)

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    daily_rows = []

    for date, group in result.groupby(level=0):

        if len(group) < 20:
            continue

        actual = group["label"].to_numpy()
        prediction = group["prediction"].to_numpy()

        rank_ic = spearmanr(
            prediction,
            actual
        ).statistic

        pearson_ic = (
            np.corrcoef(prediction, actual)[0, 1]
            if np.std(prediction) > 0
            and np.std(actual) > 0
            else np.nan
        )

        daily_rows.append({
            "date": date,
            "IC": pearson_ic,
            "RankIC": rank_ic,
            "stock_count": len(group)
        })

    daily = pd.DataFrame(daily_rows)

    if daily.empty:
        raise RuntimeError(
            "No valid daily cross-sectional evaluation."
        )

    rank_mean = daily["RankIC"].mean()
    rank_std = daily["RankIC"].std()

    metrics = {
        "observations": len(result),
        "trading_days": len(daily),
        "IC_mean": daily["IC"].mean(),
        "RankIC_mean": rank_mean,
        "RankIC_std": rank_std,

        "RankICIR": (
            rank_mean / rank_std * np.sqrt(252)
            if pd.notna(rank_std) and rank_std > 0
            else np.nan
        ),

        "RankIC_positive_ratio": (
            daily["RankIC"].dropna() > 0
        ).mean(),

        "MSE": mean_squared_error(
            result["label"],
            result["prediction"]
        ),

        "MAE": mean_absolute_error(
            result["label"],
            result["prediction"]
        )
    }

    return metrics, daily, result


# ============================================================
# 11. Main
# ============================================================

def main():

    log("=" * 70)
    log("ELASTICNET MULTIFACTOR MODEL")
    log("=" * 70)

    # Load data
    features, label = load_qlib_data()

    # Split data
    log("Splitting train / validation / test data...")

    X_train, y_train = get_segment(
        features, label,
        TRAIN_START, TRAIN_END,
        purge_days=PURGE_DAYS
    )

    X_valid, y_valid = get_segment(
        features, label,
        VALID_START, VALID_END,
        purge_days=PURGE_DAYS
    )

    X_test, y_test = get_segment(
        features, label,
        TEST_START, TEST_END
    )

    log(f"Train observations: {len(X_train):,}")
    log(f"Validation observations: {len(X_valid):,}")
    log(f"Test observations: {len(X_test):,}")

    # Factor selection
    rank_ic_summary = calculate_training_rank_ic(
        X_train, y_train
    )

    correlation = calculate_training_correlation(
        X_train
    )

    selected_factors = select_factors(
        rank_ic_summary,
        correlation
    )

    X_train = X_train[selected_factors]
    X_valid = X_valid[selected_factors]
    X_test = X_test[selected_factors]

    # Prepare arrays
    X_train_values, y_train_values, train_index = (
        prepare_arrays(X_train, y_train)
    )

    X_valid_values, y_valid_values, valid_index = (
        prepare_arrays(X_valid, y_valid)
    )

    X_test_values, y_test_values, test_index = (
        prepare_arrays(X_test, y_test)
    )

    # --------------------------------------------------------
    # Hyperparameter search
    # --------------------------------------------------------

    log("Starting ElasticNet hyperparameter search...")

    search_results = []

    total = len(ALPHAS) * len(L1_RATIOS)
    current = 0

    for alpha in ALPHAS:

        for l1_ratio in L1_RATIOS:

            current += 1

            log(
                f"Testing configuration "
                f"{current}/{total}: "
                f"alpha={alpha}, "
                f"l1_ratio={l1_ratio}"
            )

            model = build_model(
                alpha,
                l1_ratio
            )

            model.fit(
                X_train_values,
                y_train_values
            )

            valid_predictions = model.predict(
                X_valid_values
            )

            metrics, _, _ = evaluate_predictions(
                valid_index,
                y_valid_values,
                valid_predictions
            )

            coefficients = model.named_steps[
                "elasticnet"
            ].coef_

            nonzero_count = int(
                np.count_nonzero(
                    np.abs(coefficients) > 1e-10
                )
            )

            row = {
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "nonzero_factors": nonzero_count,
                **metrics
            }

            search_results.append(row)

            log(
                f"Validation RankIC="
                f"{metrics['RankIC_mean']:.6f} | "
                f"RankICIR="
                f"{metrics['RankICIR']:.4f} | "
                f"Nonzero factors="
                f"{nonzero_count}"
            )

    search_table = pd.DataFrame(
        search_results
    )

    search_table.to_csv(
        OUTPUT_DIR / "elasticnet_parameter_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Select best validation RankIC
    best_row = search_table.loc[
        search_table["RankIC_mean"].idxmax()
    ]

    best_alpha = float(best_row["alpha"])
    best_l1_ratio = float(best_row["l1_ratio"])

    log(
        f"Selected alpha: {best_alpha}"
    )

    log(
        f"Selected l1_ratio: {best_l1_ratio}"
    )

    # --------------------------------------------------------
    # Refit on train + validation
    # --------------------------------------------------------

    log("Refitting final ElasticNet model...")

    X_train_valid = pd.concat([
        X_train,
        X_valid
    ])

    y_train_valid = pd.concat([
        y_train,
        y_valid
    ])

    X_train_valid_values, y_train_valid_values, _ = (
        prepare_arrays(
            X_train_valid,
            y_train_valid
        )
    )

    final_model = build_model(
        best_alpha,
        best_l1_ratio
    )

    final_model.fit(
        X_train_valid_values,
        y_train_valid_values
    )

    # --------------------------------------------------------
    # Test evaluation
    # --------------------------------------------------------

    log("Evaluating untouched test set...")

    test_predictions = final_model.predict(
        X_test_values
    )

    test_metrics, daily_metrics, prediction_frame = (
        evaluate_predictions(
            test_index,
            y_test_values,
            test_predictions
        )
    )

    # --------------------------------------------------------
    # Export model and results
    # --------------------------------------------------------

    pd.DataFrame([
        {
            "model": "ElasticNet",
            "alpha": best_alpha,
            "l1_ratio": best_l1_ratio,
            "factor_count": len(selected_factors),
            "nonzero_factors": int(
                np.count_nonzero(
                    np.abs(
                        final_model.named_steps[
                            "elasticnet"
                        ].coef_
                    ) > 1e-10
                )
            ),
            **test_metrics
        }
    ]).to_csv(
        OUTPUT_DIR / "elasticnet_test_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    daily_metrics.to_csv(
        OUTPUT_DIR / "elasticnet_test_daily_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    prediction_frame.to_csv(
        OUTPUT_DIR / "elasticnet_test_predictions.csv",
        encoding="utf-8-sig"
    )

    joblib.dump(
        final_model,
        OUTPUT_DIR / "elasticnet_model.joblib"
    )

    pd.Series(
        selected_factors,
        name="factor"
    ).to_csv(
        OUTPUT_DIR / "elasticnet_model_features.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Export coefficient analysis
    coefficients = pd.DataFrame({
        "factor": selected_factors,
        "coefficient": final_model.named_steps[
            "elasticnet"
        ].coef_
    })

    coefficients["abs_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients["selected_by_model"] = (
        coefficients["abs_coefficient"] > 1e-10
    )

    coefficients.sort_values(
        "abs_coefficient",
        ascending=False,
        inplace=True
    )

    coefficients.to_csv(
        OUTPUT_DIR / "elasticnet_coefficients.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    log("=" * 70)
    log("ELASTICNET TEST RESULTS")
    log("=" * 70)

    for key, value in test_metrics.items():
        log(f"{key}: {value}")

    log(f"Selected alpha: {best_alpha}")
    log(f"Selected l1_ratio: {best_l1_ratio}")
    log(f"Selected factors: {len(selected_factors)}")

    log(
        "Nonzero model factors: "
        f"{int(np.count_nonzero(np.abs(final_model.named_steps['elasticnet'].coef_) > 1e-10))}"
    )

    log(f"Output: {OUTPUT_DIR}")

    log(
        f"Total elapsed: "
        f"{(time.perf_counter() - START_TIME) / 60:.2f} min"
    )

    log("ELASTICNET MODEL COMPLETED")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        log("Interrupted by user.")
        raise

    except Exception:
        log("FATAL ERROR")
        import traceback
        traceback.print_exc()
        raise
