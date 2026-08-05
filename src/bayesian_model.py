"""Hierarchical Bayesian model for international football expected goals.

The model uses PyMC to estimate team attack, team defense, home advantage and
posterior expected goals with uncertainty intervals.
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "dixon_coles_predictions.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "bayesian_goal_predictions.csv"


@dataclass
class BayesianDataset:
    """Encoded data required by the PyMC model."""

    frame: pd.DataFrame
    teams: list[str]
    home_ids: np.ndarray
    away_ids: np.ndarray
    home_goals: np.ndarray
    away_goals: np.ndarray


def load_modeling_data(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    max_matches: int | None = None,
    max_teams: int | None = None,
    recent_only: bool = True,
) -> pd.DataFrame:
    """Load the modeling dataset and optionally restrict size for MCMC runtime."""
    df = pd.read_csv(input_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df = df.sort_values("date").reset_index(drop=True)

    if max_teams is not None:
        recent = df.tail(max_matches or len(df)) if recent_only else df
        teams = pd.concat([recent["home_team"], recent["away_team"]]).value_counts().head(max_teams).index
        df = df[df["home_team"].isin(teams) & df["away_team"].isin(teams)].copy()

    if max_matches is not None:
        df = df.tail(max_matches) if recent_only else df.head(max_matches)

    return df.reset_index(drop=True)


def encode_dataset(df: pd.DataFrame) -> BayesianDataset:
    """Encode teams as integer ids for PyMC indexing."""
    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    team_to_id = {team: index for index, team in enumerate(teams)}
    return BayesianDataset(
        frame=df.copy(),
        teams=teams,
        home_ids=df["home_team"].map(team_to_id).to_numpy(dtype=int),
        away_ids=df["away_team"].map(team_to_id).to_numpy(dtype=int),
        home_goals=df["home_score"].to_numpy(dtype=int),
        away_goals=df["away_score"].to_numpy(dtype=int),
    )


def build_bayesian_model(data: BayesianDataset) -> pm.Model:
    """Build a hierarchical Poisson expected-goals model."""
    coords = {"team": data.teams, "match": np.arange(len(data.frame))}
    mean_goals = max(
        float(pd.concat([data.frame["home_score"], data.frame["away_score"]]).mean()),
        0.25,
    )

    with pm.Model(coords=coords) as model:
        home_team = pm.Data("home_team", data.home_ids, dims="match")
        away_team = pm.Data("away_team", data.away_ids, dims="match")

        sigma_attack = pm.HalfNormal("sigma_attack", sigma=0.5)
        sigma_defense = pm.HalfNormal("sigma_defense", sigma=0.5)
        attack_raw = pm.Normal("attack_raw", mu=0.0, sigma=sigma_attack, dims="team")
        defense_raw = pm.Normal("defense_raw", mu=0.0, sigma=sigma_defense, dims="team")

        attack = pm.Deterministic("attack", attack_raw - pm.math.mean(attack_raw), dims="team")
        defense = pm.Deterministic("defense", defense_raw - pm.math.mean(defense_raw), dims="team")
        intercept = pm.Normal("intercept", mu=np.log(mean_goals), sigma=0.75)
        home_advantage = pm.Normal("home_advantage", mu=0.20, sigma=0.30)

        lambda_home = pm.Deterministic(
            "lambda_home",
            pm.math.exp(intercept + home_advantage + attack[home_team] - defense[away_team]),
            dims="match",
        )
        lambda_away = pm.Deterministic(
            "lambda_away",
            pm.math.exp(intercept + attack[away_team] - defense[home_team]),
            dims="match",
        )

        pm.Poisson("home_goals", mu=lambda_home, observed=data.home_goals, dims="match")
        pm.Poisson("away_goals", mu=lambda_away, observed=data.away_goals, dims="match")

    return model


def sample_posterior(
    model: pm.Model,
    draws: int = 5000,
    tune: int = 2000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_seed: int = 42,
) -> az.InferenceData:
    """Run MCMC sampling with PyMC NUTS."""
    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            return_inferencedata=True,
            progressbar=True,
        )


def summarize_team_parameters(idata: az.InferenceData, teams: list[str]) -> pd.DataFrame:
    """Create posterior summaries and credibility intervals by team."""
    interval_arg = "hdi_prob" if "hdi_prob" in inspect.signature(az.summary).parameters else "ci_prob"
    summary = az.summary(
        idata,
        var_names=["attack", "defense"],
        kind="stats",
        **{interval_arg: 0.90},
    ).reset_index(names="parameter")
    summary = _normalize_interval_columns(summary)
    summary["team"] = summary["parameter"].str.extract(r"\[(.*)\]")
    summary["effect"] = summary["parameter"].str.extract(r"^(attack|defense)")
    summary["team"] = summary["team"].fillna("")
    return summary[
        ["team", "effect", "mean", "sd", "hdi_5%", "hdi_95%"]
    ].sort_values(["effect", "mean"], ascending=[True, False])


def summarize_global_parameters(idata: az.InferenceData) -> pd.DataFrame:
    """Create posterior summaries for global parameters."""
    interval_arg = "hdi_prob" if "hdi_prob" in inspect.signature(az.summary).parameters else "ci_prob"
    summary = az.summary(
        idata,
        var_names=["intercept", "home_advantage", "sigma_attack", "sigma_defense"],
        kind="stats",
        **{interval_arg: 0.90},
    ).reset_index(names="parameter")
    return _normalize_interval_columns(summary)


def _normalize_interval_columns(summary: pd.DataFrame) -> pd.DataFrame:
    """Normalize ArviZ interval column names across versions."""
    lower_candidates = ["hdi_5%", "ci_lower", "eti_5%", "eti 5%", "eti90_lb"]
    upper_candidates = ["hdi_95%", "ci_upper", "eti_95%", "eti 95%", "eti90_ub"]
    lower = next((column for column in lower_candidates if column in summary.columns), None)
    upper = next((column for column in upper_candidates if column in summary.columns), None)
    if lower and lower != "hdi_5%":
        summary = summary.rename(columns={lower: "hdi_5%"})
    if upper and upper != "hdi_95%":
        summary = summary.rename(columns={upper: "hdi_95%"})
    return summary


def add_posterior_predictions(df: pd.DataFrame, idata: az.InferenceData) -> pd.DataFrame:
    """Append posterior expected-goal means and 90% credible intervals."""
    output = df.copy()
    lambda_home = idata.posterior["lambda_home"].stack(sample=("chain", "draw")).values
    lambda_away = idata.posterior["lambda_away"].stack(sample=("chain", "draw")).values

    output["bayes_expected_home_goals"] = lambda_home.mean(axis=1)
    output["bayes_expected_away_goals"] = lambda_away.mean(axis=1)
    output["bayes_home_goals_hdi_5"] = np.quantile(lambda_home, 0.05, axis=1)
    output["bayes_home_goals_hdi_95"] = np.quantile(lambda_home, 0.95, axis=1)
    output["bayes_away_goals_hdi_5"] = np.quantile(lambda_away, 0.05, axis=1)
    output["bayes_away_goals_hdi_95"] = np.quantile(lambda_away, 0.95, axis=1)
    output["bayes_home_uncertainty"] = output["bayes_home_goals_hdi_95"] - output["bayes_home_goals_hdi_5"]
    output["bayes_away_uncertainty"] = output["bayes_away_goals_hdi_95"] - output["bayes_away_goals_hdi_5"]
    return output


def calculate_fit_metrics(predictions: pd.DataFrame) -> dict:
    """Calculate simple posterior predictive fit metrics from expected goals."""
    home_error = predictions["home_score"] - predictions["bayes_expected_home_goals"]
    away_error = predictions["away_score"] - predictions["bayes_expected_away_goals"]
    return {
        "rows": int(len(predictions)),
        "home_mae": float(home_error.abs().mean()),
        "away_mae": float(away_error.abs().mean()),
        "home_rmse": float(np.sqrt(np.mean(home_error**2))),
        "away_rmse": float(np.sqrt(np.mean(away_error**2))),
        "mean_home_uncertainty": float(predictions["bayes_home_uncertainty"].mean()),
        "mean_away_uncertainty": float(predictions["bayes_away_uncertainty"].mean()),
    }


def write_arviz_plots(idata: az.InferenceData, figures_dir: Path | str) -> list[Path]:
    """Generate ArviZ trace, posterior and forest plots."""
    import matplotlib.pyplot as plt

    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    trace_axes = az.plot_trace(
        idata,
        var_names=["intercept", "home_advantage", "sigma_attack", "sigma_defense"],
    )
    trace_path = output_dir / "bayesian_trace_global.png"
    plt.gcf().tight_layout()
    plt.gcf().savefig(trace_path, dpi=150)
    plt.close(plt.gcf())
    written.append(trace_path)

    posterior_vars = ["intercept", "home_advantage", "sigma_attack", "sigma_defense"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, variable in zip(axes.ravel(), posterior_vars):
        values = idata.posterior[variable].values.ravel()
        ax.hist(values, bins=30, density=True, color="#2f6f73", alpha=0.75)
        lower, upper = np.quantile(values, [0.05, 0.95])
        ax.axvline(lower, color="#c44536", linestyle="--", linewidth=1)
        ax.axvline(upper, color="#c44536", linestyle="--", linewidth=1)
        ax.set_title(f"{variable} posterior")
    posterior_path = output_dir / "bayesian_posterior_global.png"
    fig.tight_layout()
    fig.savefig(posterior_path, dpi=150)
    plt.close(fig)
    written.append(posterior_path)

    az.plot_forest(
        idata,
        var_names=["attack", "defense"],
        combined=True,
    )
    forest_path = output_dir / "bayesian_team_effects_forest.png"
    plt.gcf().tight_layout()
    plt.gcf().savefig(forest_path, dpi=150)
    plt.close(plt.gcf())
    written.append(forest_path)

    return written


def run_training_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    predictions_path: Path | str = DEFAULT_PREDICTIONS_PATH,
    draws: int = 5000,
    tune: int = 2000,
    chains: int = 4,
    target_accept: float = 0.9,
    max_matches: int | None = None,
    max_teams: int | None = None,
) -> tuple[az.InferenceData, pd.DataFrame, dict]:
    """Train the Bayesian model and export posterior artifacts."""
    df = load_modeling_data(input_path, max_matches=max_matches, max_teams=max_teams)
    data = encode_dataset(df)
    model = build_bayesian_model(data)
    idata = sample_posterior(
        model,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
    )

    models_output = Path(models_dir)
    reports_output = Path(reports_dir)
    figures_output = Path(figures_dir)
    predictions_output = Path(predictions_path)
    models_output.mkdir(parents=True, exist_ok=True)
    reports_output.mkdir(parents=True, exist_ok=True)
    figures_output.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)

    idata_path = models_output / "bayesian_expected_goals_inference.nc"
    idata.to_netcdf(idata_path)

    team_summary = summarize_team_parameters(idata, data.teams)
    global_summary = summarize_global_parameters(idata)
    predictions = add_posterior_predictions(df, idata)
    metrics = calculate_fit_metrics(predictions)
    metrics.update(
        {
            "teams": int(len(data.teams)),
            "draws": int(draws),
            "tune": int(tune),
            "chains": int(chains),
            "target_accept": float(target_accept),
            "inference_data": str(idata_path),
        }
    )

    team_summary.to_csv(reports_output / "bayesian_team_posteriors.csv", index=False)
    global_summary.to_csv(reports_output / "bayesian_global_posteriors.csv", index=False)
    predictions.to_csv(predictions_output, index=False)
    (reports_output / "bayesian_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    write_arviz_plots(idata, figures_output)
    return idata, predictions, metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.9)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--max-teams", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, scored, fit_metrics = run_training_pipeline(
        input_path=args.input_path,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        predictions_path=args.predictions_path,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        target_accept=args.target_accept,
        max_matches=args.max_matches,
        max_teams=args.max_teams,
    )
    print(f"Rows: {len(scored)}")
    print(f"Teams: {fit_metrics['teams']}")
    print(f"Home MAE: {fit_metrics['home_mae']:.4f}")
    print(f"Away MAE: {fit_metrics['away_mae']:.4f}")
