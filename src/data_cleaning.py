"""Clean raw football datasets and build a modeling-ready match dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

try:
    from src.data_loader import (
        DEFAULT_RAW_DATA_DIR,
        PROJECT_ROOT,
        load_all_datasets,
        profile_datasets,
    )
except ModuleNotFoundError:  # Allows running as ``python src/data_cleaning.py``.
    from data_loader import (  # type: ignore
        DEFAULT_RAW_DATA_DIR,
        PROJECT_ROOT,
        load_all_datasets,
        profile_datasets,
    )


DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

TEAM_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "results": ("home_team", "away_team", "country"),
    "goalscorers": ("home_team", "away_team", "team"),
    "shootouts": ("home_team", "away_team", "winner", "first_shooter"),
}


def parse_date_column(df: pd.DataFrame, column: str = "date") -> pd.DataFrame:
    """Return a copy with a parsed datetime column."""
    cleaned = df.copy()
    cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
    return cleaned


def normalize_text_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Trim repeated whitespace and blank strings in selected text columns."""
    cleaned = df.copy()
    for column in columns:
        if column in cleaned.columns:
            cleaned[column] = (
                cleaned[column]
                .astype("string")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )
            cleaned[column] = cleaned[column].mask(cleaned[column].eq(""))
    return cleaned


def build_former_name_lookup(former_names: pd.DataFrame) -> pd.DataFrame:
    """Prepare a date-aware lookup table for former selection names."""
    lookup = former_names.copy()
    lookup["start_date"] = pd.to_datetime(lookup["start_date"], errors="coerce")
    lookup["end_date"] = pd.to_datetime(lookup["end_date"], errors="coerce")
    lookup = normalize_text_columns(lookup, ["current", "former"])
    return lookup.drop_duplicates(subset=["current", "former", "start_date", "end_date"])


def standardize_team_names(
    df: pd.DataFrame,
    former_names: pd.DataFrame,
    team_columns: Iterable[str],
    date_column: str = "date",
) -> pd.DataFrame:
    """Replace historical team names with current standardized names.

    The mapping is date-aware: a former name is replaced only when the match
    date falls inside the validity window from ``former_names.csv``.
    """
    cleaned = df.copy()
    lookup = build_former_name_lookup(former_names)

    for column in team_columns:
        if column not in cleaned.columns:
            continue

        for row in lookup.itertuples(index=False):
            mask = cleaned[column].eq(row.former)
            if date_column in cleaned.columns:
                mask &= cleaned[date_column].ge(row.start_date)
                mask &= cleaned[date_column].le(row.end_date)
            cleaned.loc[mask, column] = row.current

    return cleaned


def clean_results(results: pd.DataFrame, former_names: pd.DataFrame) -> pd.DataFrame:
    """Clean match results and create target variables for modeling."""
    cleaned = results.drop_duplicates().pipe(parse_date_column)
    cleaned = normalize_text_columns(
        cleaned, ["home_team", "away_team", "tournament", "city", "country"]
    )
    cleaned = standardize_team_names(cleaned, former_names, TEAM_COLUMNS["results"])
    cleaned["home_score"] = pd.to_numeric(cleaned["home_score"], errors="coerce")
    cleaned["away_score"] = pd.to_numeric(cleaned["away_score"], errors="coerce")

    cleaned = cleaned.dropna(subset=["date", "home_team", "away_team"])
    cleaned = cleaned.dropna(subset=["home_score", "away_score"]).copy()
    cleaned["home_score"] = cleaned["home_score"].astype("int64")
    cleaned["away_score"] = cleaned["away_score"].astype("int64")
    cleaned["score_diff"] = cleaned["home_score"] - cleaned["away_score"]
    cleaned["total_goals"] = cleaned["home_score"] + cleaned["away_score"]
    cleaned["result_label"] = cleaned["score_diff"].map(
        lambda diff: "home_win" if diff > 0 else "away_win" if diff < 0 else "draw"
    )
    cleaned["home_win"] = (cleaned["score_diff"] > 0).astype("int8")
    cleaned["draw"] = (cleaned["score_diff"] == 0).astype("int8")
    cleaned["away_win"] = (cleaned["score_diff"] < 0).astype("int8")
    return cleaned


def clean_goalscorers(goalscorers: pd.DataFrame, former_names: pd.DataFrame) -> pd.DataFrame:
    """Clean goalscorer events."""
    cleaned = goalscorers.drop_duplicates().pipe(parse_date_column)
    cleaned = normalize_text_columns(cleaned, ["home_team", "away_team", "team", "scorer"])
    cleaned = standardize_team_names(cleaned, former_names, TEAM_COLUMNS["goalscorers"])
    cleaned["minute"] = pd.to_numeric(cleaned["minute"], errors="coerce")
    cleaned["own_goal"] = cleaned["own_goal"].astype(bool)
    cleaned["penalty"] = cleaned["penalty"].astype(bool)
    return cleaned.dropna(subset=["date", "home_team", "away_team", "team"])


def aggregate_goalscorers(goalscorers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate goalscorer events to match-level features."""
    df = goalscorers.copy()
    keys = ["date", "home_team", "away_team"]
    df["home_goal_events"] = df["team"].eq(df["home_team"]).astype("int64")
    df["away_goal_events"] = df["team"].eq(df["away_team"]).astype("int64")
    grouped = (
        df.groupby(keys, as_index=False)
        .agg(
            goal_event_count=("team", "size"),
            home_goal_events=("home_goal_events", "sum"),
            away_goal_events=("away_goal_events", "sum"),
            own_goal_events=("own_goal", "sum"),
            penalty_goal_events=("penalty", "sum"),
            missing_scorer_events=("scorer", lambda series: int(series.isna().sum())),
            missing_minute_events=("minute", lambda series: int(series.isna().sum())),
        )
        .astype(
            {
                "goal_event_count": "int64",
                "home_goal_events": "int64",
                "away_goal_events": "int64",
                "own_goal_events": "int64",
                "penalty_goal_events": "int64",
                "missing_scorer_events": "int64",
                "missing_minute_events": "int64",
            }
        )
    )
    return grouped


def clean_shootouts(shootouts: pd.DataFrame, former_names: pd.DataFrame) -> pd.DataFrame:
    """Clean penalty shootout outcomes."""
    cleaned = shootouts.drop_duplicates().pipe(parse_date_column)
    cleaned = normalize_text_columns(
        cleaned, ["home_team", "away_team", "winner", "first_shooter"]
    )
    cleaned = standardize_team_names(cleaned, former_names, TEAM_COLUMNS["shootouts"])
    return cleaned.dropna(subset=["date", "home_team", "away_team", "winner"])


def build_master_dataset(cleaned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Build one match-level dataset ready for modeling."""
    master = cleaned["results"].copy()
    goal_features = aggregate_goalscorers(cleaned["goalscorers"])
    shootouts = cleaned["shootouts"].rename(columns={"winner": "shootout_winner"})
    keys = ["date", "home_team", "away_team"]

    master = master.merge(goal_features, how="left", on=keys)
    master = master.merge(shootouts, how="left", on=keys)
    master["has_goalscorer_data"] = master["goal_event_count"].notna()
    master["has_shootout"] = master["shootout_winner"].notna()

    numeric_fill_columns = [
        "goal_event_count",
        "home_goal_events",
        "away_goal_events",
        "own_goal_events",
        "penalty_goal_events",
        "missing_scorer_events",
        "missing_minute_events",
    ]
    master[numeric_fill_columns] = master[numeric_fill_columns].fillna(0).astype("int64")
    master["home_shootout_win"] = (
        master["shootout_winner"].eq(master["home_team"]).fillna(False).astype("int8")
    )
    master["away_shootout_win"] = (
        master["shootout_winner"].eq(master["away_team"]).fillna(False).astype("int8")
    )

    ordered_columns = [
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "score_diff",
        "total_goals",
        "result_label",
        "home_win",
        "draw",
        "away_win",
        "tournament",
        "city",
        "country",
        "neutral",
        "has_goalscorer_data",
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
    ]
    return master[ordered_columns].sort_values(["date", "home_team", "away_team"]).reset_index(
        drop=True
    )


def clean_all_datasets(datasets: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean every raw dataset and return cleaned DataFrames."""
    former_names = datasets["former_names"]
    return {
        "results": clean_results(datasets["results"], former_names),
        "goalscorers": clean_goalscorers(datasets["goalscorers"], former_names),
        "shootouts": clean_shootouts(datasets["shootouts"], former_names),
        "former_names": build_former_name_lookup(former_names),
    }


def generate_quality_report(
    raw_datasets: Mapping[str, pd.DataFrame],
    cleaned_datasets: Mapping[str, pd.DataFrame],
    master: pd.DataFrame,
) -> dict:
    """Create a serializable quality report before and after cleaning."""
    report = {
        "raw_profile": profile_datasets(raw_datasets),
        "cleaned_profile": profile_datasets(cleaned_datasets),
        "master_dataset": {
            **profile_datasets({"master_matches": master})["master_matches"],
            "date_min": master["date"].min().strftime("%Y-%m-%d"),
            "date_max": master["date"].max().strftime("%Y-%m-%d"),
            "target_distribution": master["result_label"].value_counts().to_dict(),
            "shootout_matches": int(master["has_shootout"].sum()),
            "matches_with_goalscorer_data": int(master["has_goalscorer_data"].sum()),
        },
    }
    return report


def write_quality_report_markdown(report: Mapping, path: Path) -> None:
    """Write a human-readable markdown summary of the quality report."""
    master = report["master_dataset"]
    lines = [
        "# Data Quality Report",
        "",
        "## Raw Datasets",
    ]
    for name, profile in report["raw_profile"].items():
        lines.extend(
            [
                f"### {name}",
                f"- Rows: {profile['rows']}",
                f"- Columns: {profile['columns']}",
                f"- Duplicate rows: {profile['duplicate_rows']}",
                f"- Missing values: {profile['missing_values']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Master Dataset",
            f"- Rows: {master['rows']}",
            f"- Columns: {master['columns']}",
            f"- Date range: {master['date_min']} to {master['date_max']}",
            f"- Duplicate rows: {master['duplicate_rows']}",
            f"- Target distribution: {master['target_distribution']}",
            f"- Shootout matches: {master['shootout_matches']}",
            f"- Matches with goalscorer data: {master['matches_with_goalscorer_data']}",
            f"- Missing values: {master['missing_values']}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    data_dir: Path | str = DEFAULT_RAW_DATA_DIR,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Run the complete preparation pipeline and write all deliverables."""
    processed_path = Path(processed_dir)
    reports_path = Path(reports_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    raw_datasets = load_all_datasets(data_dir)
    cleaned_datasets = clean_all_datasets(raw_datasets)
    master = build_master_dataset(cleaned_datasets)
    report = generate_quality_report(raw_datasets, cleaned_datasets, master)

    master.to_csv(processed_path / "master_matches.csv", index=False)
    cleaned_datasets["results"].to_csv(processed_path / "results_clean.csv", index=False)
    cleaned_datasets["goalscorers"].to_csv(
        processed_path / "goalscorers_clean.csv", index=False
    )
    cleaned_datasets["shootouts"].to_csv(processed_path / "shootouts_clean.csv", index=False)
    cleaned_datasets["former_names"].to_csv(
        processed_path / "former_names_clean.csv", index=False
    )

    (reports_path / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    write_quality_report_markdown(report, reports_path / "data_quality_report.md")
    return master, report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    master_dataset, quality_report = run_pipeline(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
    )
    print(f"Master dataset rows: {len(master_dataset)}")
    print(f"Master dataset columns: {master_dataset.shape[1]}")
    print(f"Date range: {quality_report['master_dataset']['date_min']} to "
          f"{quality_report['master_dataset']['date_max']}")
