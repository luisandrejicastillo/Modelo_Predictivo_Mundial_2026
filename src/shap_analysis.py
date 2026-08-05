"""SHAP interpretability for the Germany vs Ivory Coast prediction.

This module explains the XGBoost expected-goals component used downstream by
the ensemble/Bivariate/Monte Carlo pipeline. A synthetic local matchup row is
constructed from Germany's recent home profile and Ivory Coast's recent away
profile, then explained with Tree SHAP.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.xgboost_model import build_model_matrix, load_training_data

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "dixon_coles_predictions.csv"
DEFAULT_HOME_MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_home_goals.joblib"
DEFAULT_AWAY_MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_away_goals.joblib"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TEAM_ALIASES = {
    "alemania": "Germany",
    "germany": "Germany",
    "costa de marfil": "Ivory Coast",
    "ivory coast": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
}


def canonical_team_name(team: str) -> str:
    """Map common Spanish names to dataset team names."""
    return TEAM_ALIASES.get(team.strip().lower(), team.strip())


def load_model_bundle(model_path: Path | str) -> tuple[object, list[str]]:
    """Load a serialized XGBoost model bundle."""
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["features"]


def latest_side_row(df: pd.DataFrame, team: str, side: str) -> pd.Series:
    """Return the latest row where ``team`` appears in the requested side."""
    column = "home_team" if side == "home" else "away_team"
    rows = df[df[column].eq(team)].sort_values("date")
    if rows.empty:
        raise ValueError(f"No {side} rows found for team: {team}")
    return rows.iloc[-1]


def build_local_matchup_row(
    df: pd.DataFrame,
    feature_columns: list[str],
    home_team: str,
    away_team: str,
) -> pd.DataFrame:
    """Create a local feature row for a future home-vs-away matchup."""
    _, _, _, _ = build_model_matrix(df)
    home_profile = latest_side_row(df, home_team, "home")
    away_profile = latest_side_row(df, away_team, "away")
    local = df[feature_columns].median(numeric_only=True).to_frame().T

    for column in feature_columns:
        if column.startswith("home_") and column in home_profile.index:
            local.loc[0, column] = home_profile[column]
        elif column.startswith("away_") and column in away_profile.index:
            local.loc[0, column] = away_profile[column]
        elif column in home_profile.index and column in {"elo_home", "elo_home_after"}:
            local.loc[0, column] = home_profile[column]
        elif column in away_profile.index and column in {"elo_away", "elo_away_after"}:
            local.loc[0, column] = away_profile[column]

    for column in feature_columns:
        if not column.startswith("diff_"):
            continue
        suffix = column.removeprefix("diff_")
        home_column = f"home_{suffix}"
        away_column = f"away_{suffix}"
        if home_column in local.columns and away_column in local.columns:
            local.loc[0, column] = local.loc[0, home_column] - local.loc[0, away_column]

    if "elo_diff" in local.columns and "elo_home" in local.columns and "elo_away" in local.columns:
        local.loc[0, "elo_diff"] = local.loc[0, "elo_home"] - local.loc[0, "elo_away"]

    return local.replace([np.inf, -np.inf], np.nan).fillna(0)[feature_columns]


def compute_shap_values(model: object, background: pd.DataFrame, local_row: pd.DataFrame):
    """Compute global and local SHAP values with TreeExplainer."""
    explainer = shap.TreeExplainer(model)
    global_values = explainer(background)
    local_values = explainer(local_row)
    return explainer, global_values, local_values


def global_importance_frame(shap_values, feature_columns: list[str], target: str) -> pd.DataFrame:
    """Return mean absolute SHAP importance."""
    values = np.asarray(shap_values.values)
    importance = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame(
            {
                "target": target,
                "feature": feature_columns,
                "mean_abs_shap": importance,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def local_importance_frame(shap_values, feature_columns: list[str], target: str) -> pd.DataFrame:
    """Return local SHAP contributions for one prediction."""
    values = np.asarray(shap_values.values)[0]
    return (
        pd.DataFrame(
            {
                "target": target,
                "feature": feature_columns,
                "shap_value": values,
                "abs_shap_value": np.abs(values),
            }
        )
        .sort_values("abs_shap_value", ascending=False)
        .reset_index(drop=True)
    )


def write_shap_plots(
    shap_values,
    local_values,
    local_row: pd.DataFrame,
    target: str,
    figures_dir: Path | str,
) -> list[Path]:
    """Write summary, waterfall and force plots."""
    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    plt.figure()
    shap.summary_plot(shap_values, show=False, max_display=25)
    summary_path = output_dir / f"shap_{target}_summary.png"
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    written.append(summary_path)

    plt.figure()
    shap.plots.waterfall(local_values[0], show=False, max_display=20)
    waterfall_path = output_dir / f"shap_{target}_waterfall.png"
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
    plt.close()
    written.append(waterfall_path)

    force = shap.plots.force(local_values[0], matplotlib=False)
    force_path = output_dir / f"shap_{target}_force.html"
    shap.save_html(str(force_path), force)
    written.append(force_path)
    return written


def write_report(
    metadata: dict,
    global_importance: pd.DataFrame,
    local_importance: pd.DataFrame,
    reports_dir: Path | str,
) -> Path:
    """Write the final interpretability report."""
    output = Path(reports_dir) / "shap_interpretability_report.md"
    home_global = global_importance[global_importance["target"].eq("home_goals")].head(10)
    away_global = global_importance[global_importance["target"].eq("away_goals")].head(10)
    home_local = local_importance[local_importance["target"].eq("home_goals")].head(10)
    away_local = local_importance[local_importance["target"].eq("away_goals")].head(10)

    lines = [
        "# SHAP Interpretability Report",
        "",
        "## Matchup",
        f"- Home team: {metadata['home_team']}",
        f"- Away team: {metadata['away_team']}",
        f"- Predicted Germany goals: {metadata['predicted_home_goals']:.4f}",
        f"- Predicted Ivory Coast goals: {metadata['predicted_away_goals']:.4f}",
        "",
        "## Global Importance - Home Goals",
        dataframe_to_markdown(home_global),
        "",
        "## Global Importance - Away Goals",
        dataframe_to_markdown(away_global),
        "",
        "## Local Explanation - Germany Goals",
        dataframe_to_markdown(home_local),
        "",
        "## Local Explanation - Ivory Coast Goals",
        dataframe_to_markdown(away_local),
        "",
        "## Notes",
        "- SHAP explains the XGBoost expected-goals component used by downstream simulations.",
        "- The local row is a synthetic Germany-home vs Ivory-Coast-away profile built from the latest available side-specific team profiles.",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional deps."""
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def run_shap_analysis(
    data_path: Path | str = DEFAULT_DATA_PATH,
    home_model_path: Path | str = DEFAULT_HOME_MODEL_PATH,
    away_model_path: Path | str = DEFAULT_AWAY_MODEL_PATH,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    home_team: str = "Germany",
    away_team: str = "Ivory Coast",
    sample_size: int = 2000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run global and local SHAP analysis for the matchup."""
    home_team = canonical_team_name(home_team)
    away_team = canonical_team_name(away_team)
    df = load_training_data(data_path)
    home_model, feature_columns = load_model_bundle(home_model_path)
    away_model, away_features = load_model_bundle(away_model_path)
    if feature_columns != away_features:
        raise ValueError("Home and away model feature columns do not match.")

    x, _, _, _ = build_model_matrix(df)
    x = x[feature_columns]
    background = x.sample(min(sample_size, len(x)), random_state=random_seed)
    local_row = build_local_matchup_row(df, feature_columns, home_team, away_team)

    _, home_global_values, home_local_values = compute_shap_values(home_model, background, local_row)
    _, away_global_values, away_local_values = compute_shap_values(away_model, background, local_row)

    global_importance = pd.concat(
        [
            global_importance_frame(home_global_values, feature_columns, "home_goals"),
            global_importance_frame(away_global_values, feature_columns, "away_goals"),
        ],
        ignore_index=True,
    )
    local_importance = pd.concat(
        [
            local_importance_frame(home_local_values, feature_columns, "home_goals"),
            local_importance_frame(away_local_values, feature_columns, "away_goals"),
        ],
        ignore_index=True,
    )

    reports_output = Path(reports_dir)
    reports_output.mkdir(parents=True, exist_ok=True)
    global_importance.to_csv(reports_output / "shap_global_importance.csv", index=False)
    local_importance.to_csv(reports_output / "shap_local_germany_ivory_coast.csv", index=False)

    write_shap_plots(home_global_values, home_local_values, local_row, "home_goals", figures_dir)
    write_shap_plots(away_global_values, away_local_values, local_row, "away_goals", figures_dir)

    predicted_home = float(home_model.predict(local_row)[0])
    predicted_away = float(away_model.predict(local_row)[0])
    metadata = {
        "home_team": home_team,
        "away_team": away_team,
        "sample_size": int(len(background)),
        "predicted_home_goals": predicted_home,
        "predicted_away_goals": predicted_away,
        "feature_count": int(len(feature_columns)),
    }
    (reports_output / "shap_germany_ivory_coast_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    write_report(metadata, global_importance, local_importance, reports_output)
    return global_importance, local_importance, metadata


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--home-model-path", type=Path, default=DEFAULT_HOME_MODEL_PATH)
    parser.add_argument("--away-model-path", type=Path, default=DEFAULT_AWAY_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--home-team", default="Germany")
    parser.add_argument("--away-team", default="Ivory Coast")
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    global_df, local_df, info = run_shap_analysis(
        data_path=args.data_path,
        home_model_path=args.home_model_path,
        away_model_path=args.away_model_path,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        home_team=args.home_team,
        away_team=args.away_team,
        sample_size=args.sample_size,
        random_seed=args.random_seed,
    )
    print(json.dumps(info, indent=2))
    print(global_df.head(10).to_string(index=False))
    print(local_df.head(10).to_string(index=False))
