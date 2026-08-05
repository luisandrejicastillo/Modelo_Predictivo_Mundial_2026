"""Feature engineering for the ELO-enriched international match dataset.

All generated features are pre-match features. For a given match, rolling
statistics use only each team's previous matches, which keeps the final training
dataset free from target leakage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "master_matches_elo.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "training_dataset.csv"
WINDOWS = (3, 5, 10)


@dataclass(frozen=True)
class TeamMatchEvent:
    """One historical match from a single team's perspective."""

    date: pd.Timestamp
    goals_for: int
    goals_against: int
    result: str
    clean_sheet: int
    both_teams_scored: int
    opponent_elo: float
    opponent_rank: float


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _weighted_mean(values: list[float]) -> float:
    """Return a recency-weighted mean where newer values have larger weights."""
    if not values:
        return 0.0
    weights = list(range(1, len(values) + 1))
    return float(sum(value * weight for value, weight in zip(values, weights)) / sum(weights))


def _dynamic_rank_map(ratings: dict[str, float]) -> dict[str, int]:
    """Return rank positions from a team-rating mapping, rank 1 being best."""
    ranked = sorted(ratings.items(), key=lambda item: (-item[1], item[0]))
    return {team: rank for rank, (team, _) in enumerate(ranked, start=1)}


def _window_features(history: Deque[TeamMatchEvent], window: int) -> dict[str, float]:
    """Calculate rolling features over the latest ``window`` historical events."""
    events = list(history)[-window:]
    if not events:
        return {
            "avg_goals_for": 0.0,
            "avg_goals_against": 0.0,
            "wins": 0.0,
            "draws": 0.0,
            "losses": 0.0,
            "clean_sheets": 0.0,
            "btts_rate": 0.0,
            "avg_opponent_elo": 0.0,
            "avg_opponent_rank": 0.0,
        }

    return {
        "avg_goals_for": _mean(event.goals_for for event in events),
        "avg_goals_against": _mean(event.goals_against for event in events),
        "wins": float(sum(event.result == "win" for event in events)),
        "draws": float(sum(event.result == "draw" for event in events)),
        "losses": float(sum(event.result == "loss" for event in events)),
        "clean_sheets": float(sum(event.clean_sheet for event in events)),
        "btts_rate": _mean(event.both_teams_scored for event in events),
        "avg_opponent_elo": _mean(event.opponent_elo for event in events),
        "avg_opponent_rank": _mean(event.opponent_rank for event in events),
    }


def _days_since_last_match(history: Deque[TeamMatchEvent], current_date: pd.Timestamp) -> float:
    """Return days since the team's previous match, or 0 for debuting teams."""
    if not history:
        return 0.0
    return float((current_date - history[-1].date).days)


def _recent_form_index(history: Deque[TeamMatchEvent], window: int = 5) -> float:
    """Return recency-weighted points per match normalized to the 0-1 range."""
    events = list(history)[-window:]
    point_values = [
        1.0 if event.result == "win" else 0.5 if event.result == "draw" else 0.0
        for event in events
    ]
    return _weighted_mean(point_values)


def _offensive_form(history: Deque[TeamMatchEvent], window: int = 5) -> float:
    """Return recency-weighted goals for over the latest matches."""
    events = list(history)[-window:]
    return _weighted_mean([float(event.goals_for) for event in events])


def _defensive_form(history: Deque[TeamMatchEvent], window: int = 5) -> float:
    """Return recency-weighted defensive score, where higher is better."""
    events = list(history)[-window:]
    conceded = _weighted_mean([float(event.goals_against) for event in events])
    clean_sheet_rate = _weighted_mean([float(event.clean_sheet) for event in events])
    return float(clean_sheet_rate - conceded)


def _result_from_team_view(goals_for: int, goals_against: int) -> str:
    """Classify a match result from one team's perspective."""
    if goals_for > goals_against:
        return "win"
    if goals_for == goals_against:
        return "draw"
    return "loss"


def add_predictive_features(
    matches: pd.DataFrame,
    windows: tuple[int, ...] = WINDOWS,
) -> pd.DataFrame:
    """Append rolling predictive features to an ELO-enriched match dataset."""
    required_columns = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "elo_home",
        "elo_away",
        "elo_home_after",
        "elo_away_after",
    }
    missing_columns = required_columns - set(matches.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    featured = matches.copy()
    featured["date"] = pd.to_datetime(featured["date"], errors="coerce")
    if featured["date"].isna().any():
        raise ValueError("The date column contains values that cannot be parsed.")

    featured["_original_order"] = range(len(featured))
    featured = featured.sort_values(["date", "_original_order"]).reset_index(drop=True)

    history: defaultdict[str, Deque[TeamMatchEvent]] = defaultdict(lambda: deque(maxlen=max(windows)))
    ratings: dict[str, float] = {}
    feature_rows: list[dict[str, float]] = []

    for row in featured.itertuples(index=False):
        current_date = row.date
        home_team = row.home_team
        away_team = row.away_team

        ratings[home_team] = float(row.elo_home)
        ratings[away_team] = float(row.elo_away)
        rank_map = _dynamic_rank_map(ratings)

        row_features: dict[str, float] = {}
        for side, team in (("home", home_team), ("away", away_team)):
            team_history = history[team]
            for window in windows:
                stats = _window_features(team_history, window)
                for name, value in stats.items():
                    row_features[f"{side}_{name}_{window}"] = value

            row_features[f"{side}_days_since_last_match"] = _days_since_last_match(
                team_history, current_date
            )
            row_features[f"{side}_recent_form_index"] = _recent_form_index(team_history)
            row_features[f"{side}_offensive_form"] = _offensive_form(team_history)
            row_features[f"{side}_defensive_form"] = _defensive_form(team_history)

        home_keys = [key for key in row_features if key.startswith("home_")]
        for home_key in home_keys:
            away_key = "away_" + home_key.removeprefix("home_")
            if away_key in row_features:
                diff_key = "diff_" + home_key.removeprefix("home_")
                row_features[diff_key] = row_features[home_key] - row_features[away_key]

        feature_rows.append(row_features)

        home_score = int(row.home_score)
        away_score = int(row.away_score)
        history[home_team].append(
            TeamMatchEvent(
                date=current_date,
                goals_for=home_score,
                goals_against=away_score,
                result=_result_from_team_view(home_score, away_score),
                clean_sheet=int(away_score == 0),
                both_teams_scored=int(home_score > 0 and away_score > 0),
                opponent_elo=float(row.elo_away),
                opponent_rank=float(rank_map[away_team]),
            )
        )
        history[away_team].append(
            TeamMatchEvent(
                date=current_date,
                goals_for=away_score,
                goals_against=home_score,
                result=_result_from_team_view(away_score, home_score),
                clean_sheet=int(home_score == 0),
                both_teams_scored=int(home_score > 0 and away_score > 0),
                opponent_elo=float(row.elo_home),
                opponent_rank=float(rank_map[home_team]),
            )
        )
        ratings[home_team] = float(row.elo_home_after)
        ratings[away_team] = float(row.elo_away_after)

    feature_frame = pd.DataFrame(feature_rows)
    output = pd.concat([featured.drop(columns=["_original_order"]), feature_frame], axis=1)
    return output


def run_feature_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load ELO-enriched matches, add predictive features and write the final CSV."""
    matches = pd.read_csv(input_path)
    training_dataset = add_predictive_features(matches)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    training_dataset.to_csv(output, index=False)
    return training_dataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_feature_pipeline(input_path=args.input_path, output_path=args.output_path)
    print(f"Rows: {len(result)}")
    print(f"Columns: {result.shape[1]}")
    print(f"Output: {args.output_path}")
