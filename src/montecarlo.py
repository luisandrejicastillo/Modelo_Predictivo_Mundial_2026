"""Vectorized Monte Carlo simulation for a football matchup.

The simulator uses expected-goal profiles from the final model artifacts and the
Bivariate Poisson shared dependency parameter. It is optimized with NumPy arrays
and avoids Python loops over simulations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENSEMBLE_PATH = PROJECT_ROOT / "data" / "processed" / "ensemble_predictions.csv"
DEFAULT_BIVARIATE_PATH = PROJECT_ROOT / "data" / "processed" / "bivariate_poisson_predictions.csv"
DEFAULT_BIVARIATE_PARAMS_PATH = PROJECT_ROOT / "reports" / "bivariate_poisson_parameters.csv"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TEAM_ALIASES = {
    "alemania": "Germany",
    "germany": "Germany",
    "costa de marfil": "Ivory Coast",
    "ivory coast": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
}


def canonical_team_name(team: str) -> str:
    """Map Spanish/common aliases to dataset team names."""
    return TEAM_ALIASES.get(team.strip().lower(), team.strip())


def load_prediction_source(
    ensemble_path: Path | str = DEFAULT_ENSEMBLE_PATH,
    bivariate_path: Path | str = DEFAULT_BIVARIATE_PATH,
    home_team: str = "Germany",
    away_team: str = "Ivory Coast",
) -> tuple[pd.DataFrame, str, str, str]:
    """Load the best available prediction source for the requested matchup."""
    ensemble_file = Path(ensemble_path)
    if ensemble_file.exists():
        ensemble = pd.read_csv(ensemble_file, low_memory=False)
        if {home_team, away_team} <= set(ensemble.get("home_team", pd.Series()).dropna()).union(
            set(ensemble.get("away_team", pd.Series()).dropna())
        ):
            return (
                ensemble,
                "ensemble",
                "ensemble_expected_home_goals",
                "ensemble_expected_away_goals",
            )

    bivariate = pd.read_csv(bivariate_path, low_memory=False)
    return bivariate, "bivariate_poisson_xgboost_base", "bp_expected_home_goals", "bp_expected_away_goals"


def recent_mean(series: pd.Series, fallback: float) -> float:
    """Return a robust mean with fallback."""
    cleaned = pd.to_numeric(series, errors="coerce").dropna()
    if cleaned.empty:
        return float(fallback)
    return float(cleaned.mean())


def estimate_match_expected_goals(
    predictions: pd.DataFrame,
    home_team: str,
    away_team: str,
    home_xg_col: str,
    away_xg_col: str,
    recent_matches: int = 20,
) -> dict[str, float]:
    """Estimate matchup expected goals from recent attack/defense profiles."""
    df = predictions.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date")

    global_home_xg = recent_mean(df[home_xg_col], fallback=1.4)
    global_away_xg = recent_mean(df[away_xg_col], fallback=1.0)

    home_home = df[df["home_team"].eq(home_team)].tail(recent_matches)
    away_away = df[df["away_team"].eq(away_team)].tail(recent_matches)
    home_defense = df[df["home_team"].eq(home_team)].tail(recent_matches)
    away_defense = df[df["away_team"].eq(away_team)].tail(recent_matches)

    home_attack_factor = recent_mean(home_home[home_xg_col], global_home_xg) / global_home_xg
    away_defense_factor = recent_mean(away_defense[home_xg_col], global_home_xg) / global_home_xg
    away_attack_factor = recent_mean(away_away[away_xg_col], global_away_xg) / global_away_xg
    home_defense_factor = recent_mean(home_defense[away_xg_col], global_away_xg) / global_away_xg

    expected_home = global_home_xg * home_attack_factor * away_defense_factor
    expected_away = global_away_xg * away_attack_factor * home_defense_factor
    return {
        "expected_home_goals": float(max(expected_home, 0.05)),
        "expected_away_goals": float(max(expected_away, 0.05)),
        "global_home_xg": float(global_home_xg),
        "global_away_xg": float(global_away_xg),
        "home_attack_factor": float(home_attack_factor),
        "away_defense_factor": float(away_defense_factor),
        "away_attack_factor": float(away_attack_factor),
        "home_defense_factor": float(home_defense_factor),
        "recent_matches": int(recent_matches),
    }


def load_shared_lambda(params_path: Path | str = DEFAULT_BIVARIATE_PARAMS_PATH) -> float:
    """Load Bivariate Poisson dependency parameter."""
    params = pd.read_csv(params_path)
    return float(params.loc[0, "lambda_shared"])


def simulate_bivariate_poisson(
    expected_home_goals: float,
    expected_away_goals: float,
    lambda_shared: float,
    n_simulations: int = 10000,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run a vectorized Bivariate Poisson Monte Carlo simulation."""
    rng = np.random.default_rng(random_seed)
    shared = min(float(lambda_shared), expected_home_goals - 1e-6, expected_away_goals - 1e-6)
    shared = max(shared, 0.0)
    home_independent_lambda = max(expected_home_goals - shared, 1e-6)
    away_independent_lambda = max(expected_away_goals - shared, 1e-6)

    shared_goals = rng.poisson(shared, size=n_simulations)
    home_goals = rng.poisson(home_independent_lambda, size=n_simulations) + shared_goals
    away_goals = rng.poisson(away_independent_lambda, size=n_simulations) + shared_goals
    params = {
        "lambda_shared_used": float(shared),
        "lambda_home_independent": float(home_independent_lambda),
        "lambda_away_independent": float(away_independent_lambda),
    }
    return home_goals, away_goals, params


def probability_table(home_goals: np.ndarray, away_goals: np.ndarray) -> pd.DataFrame:
    """Calculate requested probability table."""
    n = len(home_goals)
    rows = [
        ("Victoria Alemania", np.mean(home_goals > away_goals)),
        ("Empate", np.mean(home_goals == away_goals)),
        ("Victoria Costa de Marfil", np.mean(home_goals < away_goals)),
        ("BTTS", np.mean((home_goals > 0) & (away_goals > 0))),
        ("Over 2.5", np.mean((home_goals + away_goals) > 2.5)),
        ("Under 2.5", np.mean((home_goals + away_goals) < 2.5)),
    ]
    return pd.DataFrame(
        {
            "metric": [name for name, _ in rows],
            "probability": [float(value) for _, value in rows],
            "percentage": [float(value * 100) for _, value in rows],
            "n_simulations": n,
        }
    )


def exact_score_table(home_goals: np.ndarray, away_goals: np.ndarray, top_n: int = 10) -> pd.DataFrame:
    """Return the most frequent exact scores from simulations."""
    scores = pd.DataFrame({"home_goals": home_goals, "away_goals": away_goals})
    table = (
        scores.value_counts()
        .reset_index(name="count")
        .assign(
            probability=lambda frame: frame["count"] / len(scores),
            percentage=lambda frame: frame["probability"] * 100,
            score=lambda frame: frame["home_goals"].astype(str) + "-" + frame["away_goals"].astype(str),
        )
        .sort_values(["probability", "home_goals", "away_goals"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    return table[["score", "home_goals", "away_goals", "count", "probability", "percentage"]]


def write_distribution_charts(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Generate goal-distribution charts."""
    import matplotlib.pyplot as plt

    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    max_goal = int(max(home_goals.max(), away_goals.max(), 6))
    bins = np.arange(max_goal + 2) - 0.5

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(home_goals, bins=bins, alpha=0.7, label="Germany", color="#2f6f73", density=True)
    ax.hist(away_goals, bins=bins, alpha=0.7, label="Ivory Coast", color="#c44536", density=True)
    ax.set_title("Monte Carlo goal distribution")
    ax.set_xlabel("Goals")
    ax.set_ylabel("Probability density")
    ax.set_xticks(np.arange(max_goal + 1))
    ax.legend()
    goal_path = output_dir / "montecarlo_germany_ivory_coast_goal_distribution.png"
    fig.tight_layout()
    fig.savefig(goal_path, dpi=150)
    plt.close(fig)
    written.append(goal_path)

    score_counts = pd.DataFrame({"home": home_goals, "away": away_goals}).value_counts().reset_index(name="count")
    pivot = score_counts.pivot(index="away", columns="home", values="count").fillna(0)
    pivot = pivot / len(home_goals)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(pivot.values, origin="lower", cmap="viridis")
    ax.set_title("Monte Carlo exact-score probability heatmap")
    ax.set_xlabel("Germany goals")
    ax.set_ylabel("Ivory Coast goals")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    fig.colorbar(image, ax=ax, label="Probability")
    heatmap_path = output_dir / "montecarlo_germany_ivory_coast_score_heatmap.png"
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    written.append(heatmap_path)
    return written


def run_simulation(
    home_team: str = "Germany",
    away_team: str = "Ivory Coast",
    n_simulations: int = 10000,
    random_seed: int = 42,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run the complete Monte Carlo workflow."""
    home_team = canonical_team_name(home_team)
    away_team = canonical_team_name(away_team)
    predictions, source, home_xg_col, away_xg_col = load_prediction_source(
        home_team=home_team,
        away_team=away_team,
    )
    xg_info = estimate_match_expected_goals(predictions, home_team, away_team, home_xg_col, away_xg_col)
    lambda_shared = load_shared_lambda()
    home_goals, away_goals, simulation_params = simulate_bivariate_poisson(
        xg_info["expected_home_goals"],
        xg_info["expected_away_goals"],
        lambda_shared,
        n_simulations=n_simulations,
        random_seed=random_seed,
    )

    probabilities = probability_table(home_goals, away_goals)
    exact_scores = exact_score_table(home_goals, away_goals)
    reports_output = Path(reports_dir)
    reports_output.mkdir(parents=True, exist_ok=True)
    probabilities.to_csv(reports_output / "montecarlo_germany_ivory_coast_probabilities.csv", index=False)
    exact_scores.to_csv(reports_output / "montecarlo_germany_ivory_coast_exact_scores.csv", index=False)
    write_distribution_charts(home_goals, away_goals, figures_dir)

    metadata = {
        "home_team": home_team,
        "away_team": away_team,
        "prediction_source": source,
        "n_simulations": int(n_simulations),
        "random_seed": int(random_seed),
        **xg_info,
        **simulation_params,
    }
    (reports_output / "montecarlo_germany_ivory_coast_summary.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return probabilities, exact_scores, metadata


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home-team", default="Germany")
    parser.add_argument("--away-team", default="Ivory Coast")
    parser.add_argument("--n-simulations", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    probability_results, exact_score_results, info = run_simulation(
        home_team=args.home_team,
        away_team=args.away_team,
        n_simulations=args.n_simulations,
        random_seed=args.random_seed,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
    )
    print(json.dumps(info, indent=2))
    print(probability_results.to_string(index=False))
    print(exact_score_results.to_string(index=False))
