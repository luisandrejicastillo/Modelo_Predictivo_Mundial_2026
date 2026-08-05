"""Dixon-Coles model for international football score prediction.

This implementation uses only pandas/numpy and optimizes the weighted
log-likelihood with Adam. It estimates:

* attacking strength per team,
* defensive strength per team,
* home advantage,
* Dixon-Coles low-score correction ``rho``,
* temporally decayed match weights.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "training_dataset.csv"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "dixon_coles_predictions.csv"
DEFAULT_PARAMETERS_PATH = PROJECT_ROOT / "reports" / "dixon_coles_parameters.csv"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "dixon_coles_metrics.json"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


@dataclass
class DixonColesResult:
    """Container for fitted model outputs."""

    teams: list[str]
    attack: np.ndarray
    defense: np.ndarray
    home_advantage: float
    rho: float
    metrics: dict


def temporal_weights(dates: pd.Series, half_life_days: float = 1460.0) -> np.ndarray:
    """Return exponential recency weights using the latest match as reference."""
    parsed = pd.to_datetime(dates, errors="coerce")
    latest = parsed.max()
    age_days = (latest - parsed).dt.days.to_numpy(dtype=float)
    return np.exp(-math.log(2.0) * age_days / half_life_days)


def dixon_coles_tau(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lambda_home: np.ndarray,
    lambda_away: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Return Dixon-Coles low-score correction factors."""
    tau = np.ones_like(lambda_home, dtype=float)
    mask_00 = (home_goals == 0) & (away_goals == 0)
    mask_01 = (home_goals == 0) & (away_goals == 1)
    mask_10 = (home_goals == 1) & (away_goals == 0)
    mask_11 = (home_goals == 1) & (away_goals == 1)
    tau[mask_00] = 1.0 - lambda_home[mask_00] * lambda_away[mask_00] * rho
    tau[mask_01] = 1.0 + lambda_home[mask_01] * rho
    tau[mask_10] = 1.0 + lambda_away[mask_10] * rho
    tau[mask_11] = 1.0 - rho
    return np.clip(tau, 1e-10, None)


def _log_factorials(values: np.ndarray) -> np.ndarray:
    """Vectorized log-factorial for non-negative integer score arrays."""
    max_value = int(values.max())
    lookup = np.array([math.lgamma(value + 1) for value in range(max_value + 1)])
    return lookup[values.astype(int)]


def negative_log_likelihood(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lambda_home: np.ndarray,
    lambda_away: np.ndarray,
    rho: float,
    weights: np.ndarray,
) -> float:
    """Return weighted negative Dixon-Coles log-likelihood."""
    tau = dixon_coles_tau(home_goals, away_goals, lambda_home, lambda_away, rho)
    log_likelihood = (
        home_goals * np.log(lambda_home)
        - lambda_home
        - _log_factorials(home_goals)
        + away_goals * np.log(lambda_away)
        - lambda_away
        - _log_factorials(away_goals)
        + np.log(tau)
    )
    return float(-(weights * log_likelihood).sum() / weights.sum())


def _prepare_training_arrays(matches: pd.DataFrame) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    """Sort matches and encode team names as integer ids."""
    required = {"date", "home_team", "away_team", "home_score", "away_score"}
    missing = required - set(matches.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = matches.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df = df.sort_values("date").reset_index(drop=True)

    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    team_to_id = {team: index for index, team in enumerate(teams)}
    home_ids = df["home_team"].map(team_to_id).to_numpy(dtype=int)
    away_ids = df["away_team"].map(team_to_id).to_numpy(dtype=int)
    return df, teams, home_ids, away_ids


def _rho_from_raw(raw_rho: float) -> float:
    """Bound rho to a conservative range that keeps correction factors stable."""
    return float(0.05 * np.tanh(raw_rho))


def fit_dixon_coles(
    matches: pd.DataFrame,
    half_life_days: float = 1460.0,
    iterations: int = 700,
    learning_rate: float = 0.03,
    l2_penalty: float = 0.001,
    random_seed: int = 42,
) -> DixonColesResult:
    """Fit the Dixon-Coles model with weighted maximum likelihood."""
    df, teams, home_ids, away_ids = _prepare_training_arrays(matches)
    rng = np.random.default_rng(random_seed)
    team_count = len(teams)
    home_goals = df["home_score"].to_numpy(dtype=int)
    away_goals = df["away_score"].to_numpy(dtype=int)
    weights = temporal_weights(df["date"], half_life_days=half_life_days)
    weights = weights / weights.mean()

    attack = rng.normal(0.0, 0.01, size=team_count)
    defense = rng.normal(0.0, 0.01, size=team_count)
    attack -= attack.mean()
    defense -= defense.mean()
    home_advantage = float(np.log(max(df["home_score"].mean(), 0.1) / max(df["away_score"].mean(), 0.1)))
    raw_rho = 0.0

    m_attack = np.zeros(team_count)
    v_attack = np.zeros(team_count)
    m_defense = np.zeros(team_count)
    v_defense = np.zeros(team_count)
    m_home = v_home = 0.0
    m_rho = v_rho = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, iterations + 1):
        log_lambda_home = home_advantage + attack[home_ids] + defense[away_ids]
        log_lambda_away = attack[away_ids] + defense[home_ids]
        lambda_home = np.exp(np.clip(log_lambda_home, -6, 4))
        lambda_away = np.exp(np.clip(log_lambda_away, -6, 4))
        rho = _rho_from_raw(raw_rho)

        tau = dixon_coles_tau(home_goals, away_goals, lambda_home, lambda_away, rho)
        corr_home = np.zeros_like(lambda_home)
        corr_away = np.zeros_like(lambda_away)
        corr_rho = np.zeros_like(lambda_home)

        mask_00 = (home_goals == 0) & (away_goals == 0)
        mask_01 = (home_goals == 0) & (away_goals == 1)
        mask_10 = (home_goals == 1) & (away_goals == 0)
        mask_11 = (home_goals == 1) & (away_goals == 1)

        corr_home[mask_00] = -lambda_home[mask_00] * lambda_away[mask_00] * rho / tau[mask_00]
        corr_away[mask_00] = corr_home[mask_00]
        corr_rho[mask_00] = -lambda_home[mask_00] * lambda_away[mask_00] / tau[mask_00]

        corr_home[mask_01] = lambda_home[mask_01] * rho / tau[mask_01]
        corr_rho[mask_01] = lambda_home[mask_01] / tau[mask_01]

        corr_away[mask_10] = lambda_away[mask_10] * rho / tau[mask_10]
        corr_rho[mask_10] = lambda_away[mask_10] / tau[mask_10]

        corr_rho[mask_11] = -1.0 / tau[mask_11]

        weighted_home_grad = weights * (home_goals - lambda_home + corr_home) / weights.sum()
        weighted_away_grad = weights * (away_goals - lambda_away + corr_away) / weights.sum()
        weighted_rho_grad = float((weights * corr_rho).sum() / weights.sum())

        grad_attack = np.zeros(team_count)
        grad_defense = np.zeros(team_count)
        np.add.at(grad_attack, home_ids, weighted_home_grad)
        np.add.at(grad_defense, away_ids, weighted_home_grad)
        np.add.at(grad_attack, away_ids, weighted_away_grad)
        np.add.at(grad_defense, home_ids, weighted_away_grad)

        grad_home = float(weighted_home_grad.sum())
        grad_rho_raw = weighted_rho_grad * 0.05 * (1.0 - np.tanh(raw_rho) ** 2)

        grad_attack -= l2_penalty * attack
        grad_defense -= l2_penalty * defense
        grad_home -= l2_penalty * home_advantage

        neg_grad_attack = -grad_attack
        neg_grad_defense = -grad_defense
        neg_grad_home = -grad_home
        neg_grad_rho = -grad_rho_raw

        m_attack = beta1 * m_attack + (1 - beta1) * neg_grad_attack
        v_attack = beta2 * v_attack + (1 - beta2) * (neg_grad_attack**2)
        m_defense = beta1 * m_defense + (1 - beta1) * neg_grad_defense
        v_defense = beta2 * v_defense + (1 - beta2) * (neg_grad_defense**2)
        m_home = beta1 * m_home + (1 - beta1) * neg_grad_home
        v_home = beta2 * v_home + (1 - beta2) * (neg_grad_home**2)
        m_rho = beta1 * m_rho + (1 - beta1) * neg_grad_rho
        v_rho = beta2 * v_rho + (1 - beta2) * (neg_grad_rho**2)

        attack -= learning_rate * (m_attack / (1 - beta1**step)) / (
            np.sqrt(v_attack / (1 - beta2**step)) + eps
        )
        defense -= learning_rate * (m_defense / (1 - beta1**step)) / (
            np.sqrt(v_defense / (1 - beta2**step)) + eps
        )
        home_advantage -= learning_rate * (m_home / (1 - beta1**step)) / (
            math.sqrt(v_home / (1 - beta2**step)) + eps
        )
        raw_rho -= learning_rate * (m_rho / (1 - beta1**step)) / (
            math.sqrt(v_rho / (1 - beta2**step)) + eps
        )

        attack -= attack.mean()
        defense -= defense.mean()

    lambda_home, lambda_away = predict_expected_goals_arrays(
        home_ids=home_ids,
        away_ids=away_ids,
        attack=attack,
        defense=defense,
        home_advantage=home_advantage,
    )
    rho = _rho_from_raw(raw_rho)
    metrics = calculate_metrics(
        home_goals=home_goals,
        away_goals=away_goals,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        rho=rho,
        weights=weights,
    )
    metrics.update(
        {
            "teams": team_count,
            "matches": int(len(df)),
            "half_life_days": float(half_life_days),
            "iterations": int(iterations),
            "home_advantage": float(home_advantage),
            "rho": float(rho),
        }
    )
    return DixonColesResult(teams, attack, defense, home_advantage, rho, metrics)


def predict_expected_goals_arrays(
    home_ids: np.ndarray,
    away_ids: np.ndarray,
    attack: np.ndarray,
    defense: np.ndarray,
    home_advantage: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return expected home and away goals for encoded teams."""
    lambda_home = np.exp(np.clip(home_advantage + attack[home_ids] + defense[away_ids], -6, 4))
    lambda_away = np.exp(np.clip(attack[away_ids] + defense[home_ids], -6, 4))
    return lambda_home, lambda_away


def calculate_metrics(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lambda_home: np.ndarray,
    lambda_away: np.ndarray,
    rho: float,
    weights: np.ndarray,
) -> dict:
    """Calculate fit metrics for observed and expected goals."""
    home_rmse = float(np.sqrt(np.mean((home_goals - lambda_home) ** 2)))
    away_rmse = float(np.sqrt(np.mean((away_goals - lambda_away) ** 2)))
    home_mae = float(np.mean(np.abs(home_goals - lambda_home)))
    away_mae = float(np.mean(np.abs(away_goals - lambda_away)))
    pred_home = np.rint(lambda_home).astype(int)
    pred_away = np.rint(lambda_away).astype(int)
    exact_score_accuracy = float(((pred_home == home_goals) & (pred_away == away_goals)).mean())
    actual_result = np.sign(home_goals - away_goals)
    predicted_result = np.sign(lambda_home - lambda_away)
    result_accuracy = float((actual_result == predicted_result).mean())
    return {
        "weighted_negative_log_likelihood": negative_log_likelihood(
            home_goals, away_goals, lambda_home, lambda_away, rho, weights
        ),
        "home_goal_rmse": home_rmse,
        "away_goal_rmse": away_rmse,
        "overall_goal_rmse": float(np.sqrt((home_rmse**2 + away_rmse**2) / 2)),
        "home_goal_mae": home_mae,
        "away_goal_mae": away_mae,
        "exact_score_accuracy": exact_score_accuracy,
        "result_accuracy": result_accuracy,
        "mean_expected_home_goals": float(lambda_home.mean()),
        "mean_expected_away_goals": float(lambda_away.mean()),
    }


def build_parameter_frame(result: DixonColesResult) -> pd.DataFrame:
    """Return a tidy parameter table by national team."""
    return pd.DataFrame(
        {
            "team": result.teams,
            "attack_strength": result.attack,
            "defense_strength": result.defense,
        }
    ).sort_values("attack_strength", ascending=False)


def add_predictions(matches: pd.DataFrame, result: DixonColesResult) -> pd.DataFrame:
    """Append expected goals to a match dataset using fitted parameters."""
    team_to_id = {team: index for index, team in enumerate(result.teams)}
    output = matches.copy()
    home_ids = output["home_team"].map(team_to_id)
    away_ids = output["away_team"].map(team_to_id)
    if home_ids.isna().any() or away_ids.isna().any():
        missing = sorted(
            set(output.loc[home_ids.isna(), "home_team"]).union(
                output.loc[away_ids.isna(), "away_team"]
            )
        )
        raise ValueError(f"Cannot predict for unseen teams: {missing[:10]}")
    lambda_home, lambda_away = predict_expected_goals_arrays(
        home_ids.to_numpy(dtype=int),
        away_ids.to_numpy(dtype=int),
        result.attack,
        result.defense,
        result.home_advantage,
    )
    output["dc_expected_home_goals"] = lambda_home
    output["dc_expected_away_goals"] = lambda_away
    output["dc_expected_goal_diff"] = lambda_home - lambda_away
    output["dc_rho"] = result.rho
    return output


def _write_svg_scatter(predictions: pd.DataFrame, output_path: Path) -> None:
    """Write a compact expected-vs-actual goals SVG."""
    sample = predictions.sample(min(len(predictions), 4000), random_state=42)
    width, height = 900, 520
    left, top, bottom, right = 70, 45, 55, 30
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_goal = float(
        max(
            sample["home_score"].max(),
            sample["away_score"].max(),
            sample["dc_expected_home_goals"].max(),
            sample["dc_expected_away_goals"].max(),
            1,
        )
    )

    def scale_x(value: float) -> float:
        return left + value / max_goal * plot_width

    def scale_y(value: float) -> float:
        return top + (1 - value / max_goal) * plot_height

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="70" y="28" font-family="Arial" font-size="22" font-weight="700">Dixon-Coles expected vs actual goals</text>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{top}" stroke="#aaa" stroke-dasharray="5 5"/>',
    ]
    for _, row in sample.iterrows():
        lines.append(
            f'<circle cx="{scale_x(row.dc_expected_home_goals):.1f}" cy="{scale_y(row.home_score):.1f}" r="2" fill="#2f6f73" opacity="0.35"/>'
        )
        lines.append(
            f'<circle cx="{scale_x(row.dc_expected_away_goals):.1f}" cy="{scale_y(row.away_score):.1f}" r="2" fill="#c44536" opacity="0.35"/>'
        )
    lines.extend(
        [
            f'<text x="{width/2-60}" y="{height-15}" font-family="Arial" font-size="14">Expected goals</text>',
            '<text transform="translate(18 320) rotate(-90)" font-family="Arial" font-size="14">Actual goals</text>',
            '<circle cx="680" cy="30" r="5" fill="#2f6f73"/><text x="692" y="35" font-family="Arial" font-size="13">Home</text>',
            '<circle cx="750" cy="30" r="5" fill="#c44536"/><text x="762" y="35" font-family="Arial" font-size="13">Away</text>',
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_svg_residuals(predictions: pd.DataFrame, output_path: Path) -> None:
    """Write a residual histogram SVG."""
    residuals = pd.concat(
        [
            predictions["home_score"] - predictions["dc_expected_home_goals"],
            predictions["away_score"] - predictions["dc_expected_away_goals"],
        ],
        ignore_index=True,
    ).clip(-5, 5)
    counts, edges = np.histogram(residuals, bins=30)
    width, height = 900, 500
    left, top, bottom, right = 70, 45, 55, 30
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_count = max(int(counts.max()), 1)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="70" y="28" font-family="Arial" font-size="22" font-weight="700">Dixon-Coles goal residuals</text>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
    ]
    bar_width = plot_width / len(counts)
    for index, count in enumerate(counts):
        bar_height = count / max_count * plot_height
        x = left + index * bar_width
        y = height - bottom - bar_height
        lines.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-1:.1f}" height="{bar_height:.1f}" fill="#4f5d75"/>'
        )
    lines.extend(
        [
            f'<text x="{left}" y="{height-15}" font-family="Arial" font-size="13">{edges[0]:.1f}</text>',
            f'<text x="{width-right-35}" y="{height-15}" font-family="Arial" font-size="13">{edges[-1]:.1f}</text>',
            f'<text x="{width/2-35}" y="{height-15}" font-family="Arial" font-size="14">Residual</text>',
            '<text transform="translate(18 310) rotate(-90)" font-family="Arial" font-size="14">Matches</text>',
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_validation_charts(predictions: pd.DataFrame, figures_dir: Path | str) -> list[Path]:
    """Write validation charts and return their paths."""
    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scatter_path = output_dir / "dixon_coles_expected_vs_actual.svg"
    residual_path = output_dir / "dixon_coles_residuals.svg"
    _write_svg_scatter(predictions, scatter_path)
    _write_svg_residuals(predictions, residual_path)
    return [scatter_path, residual_path]


def run_training_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    predictions_path: Path | str = DEFAULT_PREDICTIONS_PATH,
    parameters_path: Path | str = DEFAULT_PARAMETERS_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    half_life_days: float = 1460.0,
    iterations: int = 700,
    learning_rate: float = 0.03,
) -> tuple[DixonColesResult, pd.DataFrame]:
    """Train Dixon-Coles, export predictions, parameters, metrics and charts."""
    matches = pd.read_csv(input_path, low_memory=False)
    result = fit_dixon_coles(
        matches,
        half_life_days=half_life_days,
        iterations=iterations,
        learning_rate=learning_rate,
    )
    predictions = add_predictions(matches, result)

    predictions_output = Path(predictions_path)
    parameters_output = Path(parameters_path)
    metrics_output = Path(metrics_path)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    parameters_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(predictions_output, index=False)
    build_parameter_frame(result).to_csv(parameters_output, index=False)
    metrics_output.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    write_validation_charts(predictions, figures_dir)
    return result, predictions


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--parameters-path", type=Path, default=DEFAULT_PARAMETERS_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--half-life-days", type=float, default=1460.0)
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fitted, scored = run_training_pipeline(
        input_path=args.input_path,
        predictions_path=args.predictions_path,
        parameters_path=args.parameters_path,
        metrics_path=args.metrics_path,
        figures_dir=args.figures_dir,
        half_life_days=args.half_life_days,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
    )
    print(f"Matches: {len(scored)}")
    print(f"Teams: {len(fitted.teams)}")
    print(f"Home advantage: {fitted.home_advantage:.4f}")
    print(f"Rho: {fitted.rho:.4f}")
    print(f"Weighted NLL: {fitted.metrics['weighted_negative_log_likelihood']:.4f}")
