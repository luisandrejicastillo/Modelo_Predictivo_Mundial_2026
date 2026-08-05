"""Train XGBoost models to predict home and away goals.

The training dataset comes from the previous pipeline stages and includes ELO,
rolling form features and Dixon-Coles expected goals. Outcome/leakage columns
are excluded before model training.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "dixon_coles_predictions.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "xgboost_goal_predictions.csv"

TARGET_COLUMNS = ("home_score", "away_score")

LEAKAGE_COLUMNS = {
    "home_score",
    "away_score",
    "score_diff",
    "total_goals",
    "result_label",
    "home_win",
    "draw",
    "away_win",
    "goal_event_count",
    "home_goal_events",
    "away_goal_events",
    "own_goal_events",
    "penalty_goal_events",
    "missing_scorer_events",
    "missing_minute_events",
    "has_shootout",
    "shootout_winner",
    "first_shooter",
    "home_shootout_win",
    "away_shootout_win",
}

NON_FEATURE_COLUMNS = {
    "date",
    "home_team",
    "away_team",
    "tournament",
    "city",
    "country",
}


def load_training_data(input_path: Path | str = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load and chronologically sort the modeling dataset."""
    df = pd.read_csv(input_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", *TARGET_COLUMNS])
    return df.sort_values("date").reset_index(drop=True)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select numeric feature columns while excluding leakage and IDs."""
    excluded = LEAKAGE_COLUMNS | NON_FEATURE_COLUMNS
    numeric_columns = df.select_dtypes(include=[np.number, "bool"]).columns
    return [column for column in numeric_columns if column not in excluded]


def build_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Return X, home target, away target and feature names."""
    feature_columns = select_feature_columns(df)
    x = df[feature_columns].copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    y_home = df["home_score"].astype(float)
    y_away = df["away_score"].astype(float)
    return x, y_home, y_away, feature_columns


def temporal_split_indices(
    n_rows: int,
    train_size: float = 0.70,
    validation_size: float = 0.15,
) -> dict[str, np.ndarray]:
    """Create chronological train/validation/test index splits."""
    train_end = int(n_rows * train_size)
    validation_end = int(n_rows * (train_size + validation_size))
    return {
        "train": np.arange(0, train_end),
        "validation": np.arange(train_end, validation_end),
        "test": np.arange(validation_end, n_rows),
        "train_validation": np.arange(0, validation_end),
    }


def default_param_grid() -> list[dict]:
    """Small, deterministic grid for XGBoost hyperparameter optimization."""
    grid = []
    for max_depth, learning_rate, reg_lambda in product([2, 3], [0.03, 0.06], [1.0, 3.0]):
        grid.append(
            {
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "reg_lambda": reg_lambda,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "min_child_weight": 3,
            }
        )
    return grid


def make_model(params: dict, n_estimators: int = 250, random_state: int = 42) -> XGBRegressor:
    """Build a configured XGBoost regressor."""
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=n_estimators,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
        eval_metric="rmse",
        **params,
    )


def evaluate_predictions(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    """Calculate MAE and RMSE after clipping predicted goals to non-negative values."""
    clipped = np.clip(np.asarray(list(y_pred), dtype=float), 0, None)
    actual = np.asarray(list(y_true), dtype=float)
    return {
        "mae": float(mean_absolute_error(actual, clipped)),
        "rmse": float(math.sqrt(mean_squared_error(actual, clipped))),
    }


def optimize_hyperparameters(
    x: pd.DataFrame,
    y: pd.Series,
    param_grid: list[dict] | None = None,
    n_splits: int = 3,
    n_estimators: int = 250,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Optimize hyperparameters with expanding-window temporal validation."""
    grid = param_grid or default_param_grid()
    splitter = TimeSeriesSplit(n_splits=n_splits)
    results = []

    for params in grid:
        fold_scores = []
        for fold, (train_idx, validation_idx) in enumerate(splitter.split(x), start=1):
            model = make_model(params, n_estimators=n_estimators, random_state=random_state)
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            predictions = model.predict(x.iloc[validation_idx])
            metrics = evaluate_predictions(y.iloc[validation_idx], predictions)
            fold_scores.append(metrics["rmse"])
            results.append(
                {
                    "fold": fold,
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    **params,
                }
            )

    search_results = pd.DataFrame(results)
    grouped = (
        search_results.groupby(
            ["max_depth", "learning_rate", "reg_lambda", "subsample", "colsample_bytree", "min_child_weight"],
            as_index=False,
        )
        .agg(mean_rmse=("rmse", "mean"), mean_mae=("mae", "mean"))
        .sort_values(["mean_rmse", "mean_mae"])
    )
    best_row = grouped.iloc[0].to_dict()
    best_params = {
        "max_depth": int(best_row["max_depth"]),
        "learning_rate": float(best_row["learning_rate"]),
        "reg_lambda": float(best_row["reg_lambda"]),
        "subsample": float(best_row["subsample"]),
        "colsample_bytree": float(best_row["colsample_bytree"]),
        "min_child_weight": float(best_row["min_child_weight"]),
    }
    return best_params, grouped


def train_target_model(
    x: pd.DataFrame,
    y: pd.Series,
    splits: dict[str, np.ndarray],
    target_name: str,
    n_estimators: int = 250,
) -> tuple[XGBRegressor, dict, pd.DataFrame]:
    """Optimize and train one target model."""
    best_params, search_results = optimize_hyperparameters(
        x.iloc[splits["train_validation"]],
        y.iloc[splits["train_validation"]],
        n_estimators=n_estimators,
    )
    model = make_model(best_params, n_estimators=n_estimators)
    model.fit(x.iloc[splits["train_validation"]], y.iloc[splits["train_validation"]])

    validation_model = make_model(best_params, n_estimators=n_estimators)
    validation_model.fit(x.iloc[splits["train"]], y.iloc[splits["train"]])
    validation_pred = validation_model.predict(x.iloc[splits["validation"]])
    test_pred = model.predict(x.iloc[splits["test"]])

    metrics = {
        "target": target_name,
        "best_params": best_params,
        "validation": evaluate_predictions(y.iloc[splits["validation"]], validation_pred),
        "test": evaluate_predictions(y.iloc[splits["test"]], test_pred),
        "cv": {
            "best_mean_rmse": float(search_results.iloc[0]["mean_rmse"]),
            "best_mean_mae": float(search_results.iloc[0]["mean_mae"]),
        },
    }
    return model, metrics, search_results


def build_feature_importance(
    model: XGBRegressor,
    feature_columns: list[str],
    target_name: str,
) -> pd.DataFrame:
    """Return gain-based feature importance from a trained model."""
    booster = model.get_booster()
    score = booster.get_score(importance_type="gain")
    rows = []
    for feature in feature_columns:
        rows.append(
            {
                "target": target_name,
                "feature": feature,
                "importance_gain": float(score.get(feature, 0.0)),
            }
        )
    importance = pd.DataFrame(rows)
    total = importance["importance_gain"].sum()
    if total > 0:
        importance["importance_share"] = importance["importance_gain"] / total
    else:
        importance["importance_share"] = 0.0
    return importance.sort_values("importance_gain", ascending=False)


def _write_importance_svg(importance: pd.DataFrame, output_path: Path, title: str) -> None:
    """Write a simple horizontal bar chart as SVG."""
    top = importance.head(20).sort_values("importance_gain", ascending=True)
    width, height = 1000, 660
    left, top_margin, bottom, right = 330, 55, 35, 40
    chart_width = width - left - right
    chart_height = height - top_margin - bottom
    row_height = chart_height / max(len(top), 1)
    max_value = max(float(top["importance_gain"].max()), 1e-9)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="32" font-family="Arial" font-size="22" font-weight="700">{title}</text>',
    ]
    for index, row in enumerate(top.itertuples(index=False)):
        y = top_margin + index * row_height + 4
        bar_width = float(row.importance_gain) / max_value * chart_width
        feature_label = str(row.feature).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        lines.append(
            f'<text x="18" y="{y + row_height * 0.62:.1f}" font-family="Arial" font-size="12">{feature_label}</text>'
        )
        lines.append(
            f'<rect x="{left}" y="{y:.1f}" width="{bar_width:.1f}" height="{max(row_height - 7, 8):.1f}" fill="#2f6f73"/>'
        )
        lines.append(
            f'<text x="{left + bar_width + 6:.1f}" y="{y + row_height * 0.62:.1f}" font-family="Arial" font-size="12">{row.importance_gain:.2f}</text>'
        )
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_training_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    predictions_path: Path | str = DEFAULT_PREDICTIONS_PATH,
    n_estimators: int = 250,
) -> tuple[dict, pd.DataFrame]:
    """Train home/away XGBoost goal models and export all artifacts."""
    df = load_training_data(input_path)
    x, y_home, y_away, feature_columns = build_model_matrix(df)
    splits = temporal_split_indices(len(df))

    models_output = Path(models_dir)
    reports_output = Path(reports_dir)
    figures_output = Path(figures_dir)
    predictions_output = Path(predictions_path)
    models_output.mkdir(parents=True, exist_ok=True)
    reports_output.mkdir(parents=True, exist_ok=True)
    figures_output.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)

    home_model, home_metrics, home_search = train_target_model(
        x, y_home, splits, "home_goals", n_estimators=n_estimators
    )
    away_model, away_metrics, away_search = train_target_model(
        x, y_away, splits, "away_goals", n_estimators=n_estimators
    )

    joblib.dump({"model": home_model, "features": feature_columns}, models_output / "xgboost_home_goals.joblib")
    joblib.dump({"model": away_model, "features": feature_columns}, models_output / "xgboost_away_goals.joblib")

    scored = df.copy()
    scored["xgb_expected_home_goals"] = np.clip(home_model.predict(x), 0, None)
    scored["xgb_expected_away_goals"] = np.clip(away_model.predict(x), 0, None)
    scored["xgb_expected_goal_diff"] = scored["xgb_expected_home_goals"] - scored["xgb_expected_away_goals"]
    scored.to_csv(predictions_output, index=False)

    home_importance = build_feature_importance(home_model, feature_columns, "home_goals")
    away_importance = build_feature_importance(away_model, feature_columns, "away_goals")
    importance = pd.concat([home_importance, away_importance], ignore_index=True)
    importance.to_csv(reports_output / "xgboost_feature_importance.csv", index=False)
    home_search.to_csv(reports_output / "xgboost_home_hyperparameter_search.csv", index=False)
    away_search.to_csv(reports_output / "xgboost_away_hyperparameter_search.csv", index=False)

    _write_importance_svg(home_importance, figures_output / "xgboost_home_feature_importance.svg", "XGBoost home goals feature importance")
    _write_importance_svg(away_importance, figures_output / "xgboost_away_feature_importance.svg", "XGBoost away goals feature importance")

    metrics = {
        "rows": int(len(df)),
        "features": int(len(feature_columns)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "splits": {name: int(len(indices)) for name, indices in splits.items()},
        "home_goals": home_metrics,
        "away_goals": away_metrics,
    }
    (reports_output / "xgboost_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics, scored


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--n-estimators", type=int, default=250)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    training_metrics, predictions = run_training_pipeline(
        input_path=args.input_path,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        predictions_path=args.predictions_path,
        n_estimators=args.n_estimators,
    )
    print(f"Rows: {len(predictions)}")
    print(f"Features: {training_metrics['features']}")
    print(f"Home goals test MAE: {training_metrics['home_goals']['test']['mae']:.4f}")
    print(f"Home goals test RMSE: {training_metrics['home_goals']['test']['rmse']:.4f}")
    print(f"Away goals test MAE: {training_metrics['away_goals']['test']['mae']:.4f}")
    print(f"Away goals test RMSE: {training_metrics['away_goals']['test']['rmse']:.4f}")
