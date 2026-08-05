"""Ensemble of Dixon-Coles, XGBoost and Bayesian expected-goals models."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.metrics import accuracy_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DC_PATH = PROJECT_ROOT / "data" / "processed" / "dixon_coles_predictions.csv"
DEFAULT_XGB_PATH = PROJECT_ROOT / "data" / "processed" / "xgboost_goal_predictions.csv"
DEFAULT_BAYES_PATH = PROJECT_ROOT / "data" / "processed" / "bayesian_goal_predictions.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ensemble_predictions.csv"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

RESULT_LABELS = ["home_win", "draw", "away_win"]
MODEL_COLUMNS = {
    "dixon_coles": ("dc_expected_home_goals", "dc_expected_away_goals"),
    "xgboost": ("xgb_expected_home_goals", "xgb_expected_away_goals"),
    "bayesian": ("bayes_expected_home_goals", "bayes_expected_away_goals"),
}
MERGE_KEYS = [
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
]


def result_label(home_score: float, away_score: float) -> str:
    """Return the three-way match result label."""
    if home_score > away_score:
        return "home_win"
    if home_score == away_score:
        return "draw"
    return "away_win"


def poisson_result_probabilities(
    expected_home_goals: np.ndarray,
    expected_away_goals: np.ndarray,
    max_goals: int = 12,
) -> np.ndarray:
    """Convert expected goals into home/draw/away probabilities."""
    goals = np.arange(max_goals + 1)
    probabilities = np.zeros((len(expected_home_goals), 3), dtype=float)

    for index, (home_lambda, away_lambda) in enumerate(
        zip(expected_home_goals, expected_away_goals)
    ):
        home_lambda = max(float(home_lambda), 1e-6)
        away_lambda = max(float(away_lambda), 1e-6)
        home_pmf = poisson.pmf(goals, home_lambda)
        away_pmf = poisson.pmf(goals, away_lambda)
        score_matrix = np.outer(home_pmf, away_pmf)
        probabilities[index, 0] = np.tril(score_matrix, k=-1).sum()
        probabilities[index, 1] = np.trace(score_matrix)
        probabilities[index, 2] = np.triu(score_matrix, k=1).sum()
        probabilities[index] = probabilities[index] / probabilities[index].sum()

    return np.clip(probabilities, 1e-12, 1.0)


def load_model_predictions(
    dc_path: Path | str = DEFAULT_DC_PATH,
    xgb_path: Path | str = DEFAULT_XGB_PATH,
    bayes_path: Path | str = DEFAULT_BAYES_PATH,
) -> pd.DataFrame:
    """Load and align predictions from the three component models."""
    dc = pd.read_csv(dc_path, low_memory=False)
    xgb = pd.read_csv(xgb_path, low_memory=False)
    bayes = pd.read_csv(bayes_path, low_memory=False)

    for frame in (dc, xgb, bayes):
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    base_columns = MERGE_KEYS + list(MODEL_COLUMNS["dixon_coles"])
    xgb_columns = MERGE_KEYS + list(MODEL_COLUMNS["xgboost"])
    bayes_columns = MERGE_KEYS + list(MODEL_COLUMNS["bayesian"])

    merged = dc[base_columns].merge(xgb[xgb_columns], how="inner", on=MERGE_KEYS)
    merged = merged.merge(bayes[bayes_columns], how="inner", on=MERGE_KEYS)
    merged = merged.sort_values("date").reset_index(drop=True)
    merged["actual_result"] = [
        result_label(home, away)
        for home, away in zip(merged["home_score"], merged["away_score"])
    ]
    return merged


def add_model_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """Append result probabilities for each component model."""
    output = df.copy()
    for model_name, (home_col, away_col) in MODEL_COLUMNS.items():
        probabilities = poisson_result_probabilities(output[home_col].to_numpy(), output[away_col].to_numpy())
        for index, label in enumerate(RESULT_LABELS):
            output[f"{model_name}_prob_{label}"] = probabilities[:, index]
    return output


def temporal_validation_split(n_rows: int, validation_size: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Create chronological validation and test splits for ensemble weighting."""
    split = int(n_rows * (1 - validation_size))
    split = max(1, min(split, n_rows - 1))
    return np.arange(0, split), np.arange(split, n_rows)


def _stack_model_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Return an array with shape model x row x class."""
    stacks = []
    for model_name in MODEL_COLUMNS:
        stacks.append(df[[f"{model_name}_prob_{label}" for label in RESULT_LABELS]].to_numpy())
    return np.stack(stacks, axis=0)


def optimize_weights(probabilities: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Optimize ensemble weights on validation LogLoss."""
    model_names = list(MODEL_COLUMNS)
    n_models = len(model_names)

    def objective(weights: np.ndarray) -> float:
        combined = np.tensordot(weights, probabilities, axes=(0, 0))
        return multiclass_log_loss(y_true, combined)

    constraints = ({"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},)
    bounds = [(0.0, 1.0)] * n_models
    initial = np.repeat(1.0 / n_models, n_models)
    result = minimize(objective, initial, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = result.x if result.success else initial
    weights = np.clip(weights, 0, 1)
    weights = weights / weights.sum()
    return {model_name: float(weight) for model_name, weight in zip(model_names, weights)}


def combine_probabilities(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Append final ensemble probabilities and expected goals."""
    output = df.copy()
    for label in RESULT_LABELS:
        output[f"ensemble_prob_{label}"] = sum(
            weights[model_name] * output[f"{model_name}_prob_{label}"]
            for model_name in MODEL_COLUMNS
        )

    output["ensemble_expected_home_goals"] = sum(
        weights[model_name] * output[MODEL_COLUMNS[model_name][0]] for model_name in MODEL_COLUMNS
    )
    output["ensemble_expected_away_goals"] = sum(
        weights[model_name] * output[MODEL_COLUMNS[model_name][1]] for model_name in MODEL_COLUMNS
    )
    output["ensemble_expected_goal_diff"] = (
        output["ensemble_expected_home_goals"] - output["ensemble_expected_away_goals"]
    )
    return output


def evaluate_result_probabilities(df: pd.DataFrame, probability_prefix: str) -> dict[str, float]:
    """Evaluate Accuracy, LogLoss and multiclass Brier Score."""
    probability_columns = [f"{probability_prefix}_prob_{label}" for label in RESULT_LABELS]
    probabilities = df[probability_columns].to_numpy()
    predicted = np.array(RESULT_LABELS)[probabilities.argmax(axis=1)]
    y_true = df["actual_result"].to_numpy()
    one_hot = np.column_stack([(y_true == label).astype(float) for label in RESULT_LABELS])
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "log_loss": multiclass_log_loss(y_true, probabilities),
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
    }


def multiclass_log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Calculate multiclass LogLoss with the fixed RESULT_LABELS order."""
    label_to_index = {label: index for index, label in enumerate(RESULT_LABELS)}
    y_index = np.array([label_to_index[label] for label in y_true], dtype=int)
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return float(-np.log(clipped[np.arange(len(y_index)), y_index]).mean())


def evaluate_models(df: pd.DataFrame, test_index: np.ndarray) -> pd.DataFrame:
    """Evaluate every component model and the ensemble on the test split."""
    test_df = df.iloc[test_index].copy()
    rows = []
    for model_name in [*MODEL_COLUMNS.keys(), "ensemble"]:
        rows.append({"model": model_name, **evaluate_result_probabilities(test_df, model_name)})
    return pd.DataFrame(rows).sort_values("log_loss")


def run_ensemble_pipeline(
    dc_path: Path | str = DEFAULT_DC_PATH,
    xgb_path: Path | str = DEFAULT_XGB_PATH,
    bayes_path: Path | str = DEFAULT_BAYES_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Build the ensemble, optimize weights and export metrics/predictions."""
    reports_output = Path(reports_dir)
    reports_output.mkdir(parents=True, exist_ok=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    predictions = add_model_probabilities(load_model_predictions(dc_path, xgb_path, bayes_path))
    validation_index, test_index = temporal_validation_split(len(predictions))
    validation_probs = _stack_model_probabilities(predictions.iloc[validation_index])
    weights = optimize_weights(validation_probs, predictions.iloc[validation_index]["actual_result"].to_numpy())

    ensemble = combine_probabilities(predictions, weights)
    metrics = evaluate_models(ensemble, test_index)
    ensemble.to_csv(output, index=False)
    metrics.to_csv(reports_output / "ensemble_model_metrics.csv", index=False)

    report = {
        "rows": int(len(ensemble)),
        "validation_rows": int(len(validation_index)),
        "test_rows": int(len(test_index)),
        "weights": weights,
        "metrics": metrics.to_dict(orient="records"),
        "note": "Metrics are computed on matches where Dixon-Coles, XGBoost and Bayesian predictions are all available.",
    }
    (reports_output / "ensemble_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return ensemble, metrics, weights


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dc-path", type=Path, default=DEFAULT_DC_PATH)
    parser.add_argument("--xgb-path", type=Path, default=DEFAULT_XGB_PATH)
    parser.add_argument("--bayes-path", type=Path, default=DEFAULT_BAYES_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensemble_predictions, model_metrics, optimal_weights = run_ensemble_pipeline(
        dc_path=args.dc_path,
        xgb_path=args.xgb_path,
        bayes_path=args.bayes_path,
        output_path=args.output_path,
        reports_dir=args.reports_dir,
    )
    print(f"Rows: {len(ensemble_predictions)}")
    print(f"Weights: {optimal_weights}")
    print(model_metrics.to_string(index=False))
