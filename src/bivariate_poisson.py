"""Bivariate Poisson model for dependent football score probabilities.

The model uses pre-computed expected goals as baseline intensities and estimates
one shared dependency parameter. For each match:

    home_goals = independent_home + shared_component
    away_goals = independent_away + shared_component

The shared component introduces positive dependence between team goal counts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "xgboost_goal_predictions.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "bivariate_poisson_predictions.csv"
DEFAULT_MATRIX_PATH = PROJECT_ROOT / "data" / "processed" / "bivariate_score_matrix.npz"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def load_prediction_data(input_path: Path | str = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load match predictions and choose expected-goals columns."""
    df = pd.read_csv(input_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    required = {"date", "home_team", "away_team", "home_score", "away_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if {"xgb_expected_home_goals", "xgb_expected_away_goals"} <= set(df.columns):
        df = df.assign(
            base_expected_home_goals=df["xgb_expected_home_goals"],
            base_expected_away_goals=df["xgb_expected_away_goals"],
        ).copy()
        source = "xgboost"
    elif {"ensemble_expected_home_goals", "ensemble_expected_away_goals"} <= set(df.columns):
        df = df.assign(
            base_expected_home_goals=df["ensemble_expected_home_goals"],
            base_expected_away_goals=df["ensemble_expected_away_goals"],
        ).copy()
        source = "ensemble"
    elif {"dc_expected_home_goals", "dc_expected_away_goals"} <= set(df.columns):
        df = df.assign(
            base_expected_home_goals=df["dc_expected_home_goals"],
            base_expected_away_goals=df["dc_expected_away_goals"],
        ).copy()
        source = "dixon_coles"
    else:
        raise ValueError("No expected-goals columns found.")

    df.attrs["prediction_source"] = source
    return df.dropna(
        subset=[
            "base_expected_home_goals",
            "base_expected_away_goals",
            "home_score",
            "away_score",
        ]
    ).sort_values("date").reset_index(drop=True)


def bivariate_poisson_logpmf(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lambda_home: np.ndarray,
    lambda_away: np.ndarray,
    lambda_shared: float,
) -> np.ndarray:
    """Calculate Bivariate Poisson log PMF for observed score arrays."""
    home_goals = home_goals.astype(int)
    away_goals = away_goals.astype(int)
    lambda_home = np.clip(lambda_home, 1e-9, None)
    lambda_away = np.clip(lambda_away, 1e-9, None)
    lambda_shared = max(float(lambda_shared), 1e-12)
    output = np.empty(len(home_goals), dtype=float)

    for index, (home, away, lam_home, lam_away) in enumerate(
        zip(home_goals, away_goals, lambda_home, lambda_away)
    ):
        shared_terms = np.arange(min(home, away) + 1)
        terms = (
            (home - shared_terms) * np.log(lam_home)
            - gammaln(home - shared_terms + 1)
            + (away - shared_terms) * np.log(lam_away)
            - gammaln(away - shared_terms + 1)
            + shared_terms * np.log(lambda_shared)
            - gammaln(shared_terms + 1)
        )
        output[index] = -(lam_home + lam_away + lambda_shared) + logsumexp(terms)
    return output


def estimate_shared_parameter(df: pd.DataFrame, fit_rows: int | None = 10000) -> dict[str, float]:
    """Estimate the global shared-goal dependency parameter by MLE."""
    fit_df = df.tail(fit_rows).copy() if fit_rows is not None and len(df) > fit_rows else df
    home_mu = fit_df["base_expected_home_goals"].to_numpy(dtype=float)
    away_mu = fit_df["base_expected_away_goals"].to_numpy(dtype=float)
    home_goals = fit_df["home_score"].to_numpy(dtype=int)
    away_goals = fit_df["away_score"].to_numpy(dtype=int)
    upper_bound = max(1e-4, min(np.quantile(home_mu, 0.25), np.quantile(away_mu, 0.25)) * 0.8)

    def objective(shared_lambda: float) -> float:
        lambda_home = np.clip(home_mu - shared_lambda, 1e-6, None)
        lambda_away = np.clip(away_mu - shared_lambda, 1e-6, None)
        return float(
            -bivariate_poisson_logpmf(
                home_goals,
                away_goals,
                lambda_home,
                lambda_away,
                shared_lambda,
            ).mean()
        )

    result = minimize_scalar(objective, bounds=(1e-6, upper_bound), method="bounded")
    shared = float(result.x)
    return {
        "lambda_shared": shared,
        "negative_log_likelihood": float(result.fun),
        "success": bool(result.success),
        "upper_bound": float(upper_bound),
        "implied_goal_covariance": shared,
        "fit_rows": int(len(fit_df)),
    }


def score_probability_matrix(
    expected_home_goals: float,
    expected_away_goals: float,
    lambda_shared: float,
    max_goals: int = 10,
) -> np.ndarray:
    """Return a full score-probability matrix up to ``max_goals``."""
    lambda_home = max(float(expected_home_goals) - lambda_shared, 1e-6)
    lambda_away = max(float(expected_away_goals) - lambda_shared, 1e-6)
    matrix = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    goals = np.arange(max_goals + 1)
    home_pmf = poisson.pmf(goals, lambda_home)
    away_pmf = poisson.pmf(goals, lambda_away)
    shared_pmf = poisson.pmf(goals, lambda_shared)
    for shared_goals in goals:
        matrix[shared_goals:, shared_goals:] += (
            shared_pmf[shared_goals]
            * np.outer(home_pmf[: max_goals + 1 - shared_goals], away_pmf[: max_goals + 1 - shared_goals])
        )
    return matrix / matrix.sum()


def build_score_matrices(df: pd.DataFrame, lambda_shared: float, max_goals: int = 10) -> np.ndarray:
    """Build score-probability matrices for every match."""
    matrices = np.empty((len(df), max_goals + 1, max_goals + 1), dtype=np.float32)
    for index, row in enumerate(df.itertuples(index=False)):
        matrices[index] = score_probability_matrix(
            row.base_expected_home_goals,
            row.base_expected_away_goals,
            lambda_shared,
            max_goals=max_goals,
        )
    return matrices


def summarize_match_probabilities(df: pd.DataFrame, matrices: np.ndarray) -> pd.DataFrame:
    """Append exact-score, BTTS and Over/Under probabilities."""
    output = df.copy()
    flat_index = matrices.reshape(len(matrices), -1).argmax(axis=1)
    home_exact, away_exact = np.unravel_index(flat_index, matrices.shape[1:])
    output["bp_most_likely_home_goals"] = home_exact
    output["bp_most_likely_away_goals"] = away_exact
    output["bp_most_likely_score"] = (
        output["bp_most_likely_home_goals"].astype(str)
        + "-"
        + output["bp_most_likely_away_goals"].astype(str)
    )
    output["bp_most_likely_score_prob"] = matrices.reshape(len(matrices), -1).max(axis=1)

    actual_probs = []
    for row_index, row in enumerate(output.itertuples(index=False)):
        home = int(row.home_score)
        away = int(row.away_score)
        if home < matrices.shape[1] and away < matrices.shape[2]:
            actual_probs.append(float(matrices[row_index, home, away]))
        else:
            actual_probs.append(0.0)
    output["bp_actual_score_prob"] = actual_probs

    output["bp_btts_prob"] = matrices[:, 1:, 1:].sum(axis=(1, 2))
    totals = np.add.outer(np.arange(matrices.shape[1]), np.arange(matrices.shape[2]))
    for threshold in (1.5, 2.5, 3.5):
        output[f"bp_over_{str(threshold).replace('.', '_')}_prob"] = matrices[:, totals > threshold].sum(axis=1)
        output[f"bp_under_{str(threshold).replace('.', '_')}_prob"] = matrices[:, totals < threshold].sum(axis=1)

    output["bp_expected_home_goals"] = output["base_expected_home_goals"]
    output["bp_expected_away_goals"] = output["base_expected_away_goals"]
    return output


def validate_bivariate_model(predictions: pd.DataFrame, params: dict[str, float]) -> dict:
    """Produce statistical validation metrics."""
    exact_hit = (
        (predictions["home_score"] == predictions["bp_most_likely_home_goals"])
        & (predictions["away_score"] == predictions["bp_most_likely_away_goals"])
    ).mean()
    actual_btts = ((predictions["home_score"] > 0) & (predictions["away_score"] > 0)).astype(float)
    actual_over_25 = ((predictions["home_score"] + predictions["away_score"]) > 2.5).astype(float)
    observed_covariance = float(np.cov(predictions["home_score"], predictions["away_score"])[0, 1])
    return {
        "rows": int(len(predictions)),
        "lambda_shared": params["lambda_shared"],
        "negative_log_likelihood": params["negative_log_likelihood"],
        "exact_score_accuracy": float(exact_hit),
        "mean_actual_score_probability": float(predictions["bp_actual_score_prob"].mean()),
        "btts_mae": float(np.abs(actual_btts - predictions["bp_btts_prob"]).mean()),
        "over_2_5_mae": float(np.abs(actual_over_25 - predictions["bp_over_2_5_prob"]).mean()),
        "observed_goal_covariance": observed_covariance,
        "implied_goal_covariance": params["implied_goal_covariance"],
    }


def write_visualizations(predictions: pd.DataFrame, matrices: np.ndarray, figures_dir: Path | str) -> list[Path]:
    """Write distribution visualizations for the Bivariate Poisson model."""
    import matplotlib.pyplot as plt

    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    mean_matrix = matrices.mean(axis=0)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(mean_matrix.T, origin="lower", cmap="viridis")
    ax.set_title("Average Bivariate Poisson score distribution")
    ax.set_xlabel("Home goals")
    ax.set_ylabel("Away goals")
    fig.colorbar(image, ax=ax, label="Probability")
    heatmap_path = output_dir / "bivariate_poisson_average_score_heatmap.png"
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    written.append(heatmap_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(predictions["bp_btts_prob"], bins=30, color="#2f6f73", alpha=0.85)
    ax.set_title("BTTS probability distribution")
    ax.set_xlabel("BTTS probability")
    ax.set_ylabel("Matches")
    btts_path = output_dir / "bivariate_poisson_btts_distribution.png"
    fig.tight_layout()
    fig.savefig(btts_path, dpi=150)
    plt.close(fig)
    written.append(btts_path)

    latest = predictions.iloc[-1]
    latest_matrix = matrices[-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(latest_matrix.T, origin="lower", cmap="magma")
    ax.set_title(f"Score distribution: {latest.home_team} vs {latest.away_team}")
    ax.set_xlabel("Home goals")
    ax.set_ylabel("Away goals")
    fig.colorbar(image, ax=ax, label="Probability")
    latest_path = output_dir / "bivariate_poisson_latest_match_heatmap.png"
    fig.tight_layout()
    fig.savefig(latest_path, dpi=150)
    plt.close(fig)
    written.append(latest_path)
    return written


def run_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    matrix_path: Path | str = DEFAULT_MATRIX_PATH,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    max_goals: int = 10,
    fit_rows: int | None = 10000,
) -> tuple[pd.DataFrame, dict]:
    """Estimate, score and export the Bivariate Poisson model."""
    df = load_prediction_data(input_path)
    params = estimate_shared_parameter(df, fit_rows=fit_rows)
    matrices = build_score_matrices(df, params["lambda_shared"], max_goals=max_goals)
    predictions = summarize_match_probabilities(df, matrices)
    metrics = validate_bivariate_model(predictions, params)
    metrics["prediction_source"] = df.attrs.get("prediction_source", "unknown")
    metrics["max_goals_matrix"] = int(max_goals)

    output = Path(output_path)
    matrix_output = Path(matrix_path)
    reports_output = Path(reports_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_output.parent.mkdir(parents=True, exist_ok=True)
    reports_output.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(output, index=False)
    np.savez_compressed(
        matrix_output,
        score_matrices=matrices,
        match_ids=np.arange(len(predictions)),
        max_goals=max_goals,
        lambda_shared=params["lambda_shared"],
    )
    (reports_output / "bivariate_poisson_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([params]).to_csv(reports_output / "bivariate_poisson_parameters.csv", index=False)
    write_visualizations(predictions, matrices, figures_dir)
    return predictions, metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--matrix-path", type=Path, default=DEFAULT_MATRIX_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--max-goals", type=int, default=10)
    parser.add_argument("--fit-rows", type=int, default=10000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    scored, validation = run_pipeline(
        input_path=args.input_path,
        output_path=args.output_path,
        matrix_path=args.matrix_path,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        max_goals=args.max_goals,
        fit_rows=args.fit_rows,
    )
    print(f"Rows: {len(scored)}")
    print(f"Lambda shared: {validation['lambda_shared']:.6f}")
    print(f"Exact score accuracy: {validation['exact_score_accuracy']:.4f}")
    print(f"BTTS MAE: {validation['btts_mae']:.4f}")
