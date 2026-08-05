"""Dynamic ELO ratings for national football teams.

The module enriches the match-level master dataset with pre-match ELO features:

* ``elo_home``: home team rating before the match.
* ``elo_away``: away team rating before the match.
* ``elo_diff``: ``elo_home - elo_away``.
* ``elo_form_5``: home minus away average ELO movement over each team's last
  five matches before the current match.
* ``elo_form_10``: same calculation over the last ten matches.
"""

from __future__ import annotations

import argparse
from html import escape
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "master_matches.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "master_matches_elo.csv"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "reports" / "figures"


def expected_score(rating_a: float, rating_b: float) -> float:
    """Return the expected score for team A against team B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def actual_score(home_score: int | float, away_score: int | float) -> float:
    """Return the home team's actual ELO score: win=1, draw=0.5, loss=0."""
    if home_score > away_score:
        return 1.0
    if home_score == away_score:
        return 0.5
    return 0.0


def update_ratings(
    home_rating: float,
    away_rating: float,
    home_score: int | float,
    away_score: int | float,
    k_factor: float = 20.0,
) -> tuple[float, float, float, float]:
    """Update two ELO ratings after one match.

    Returns ``new_home_rating``, ``new_away_rating``, ``expected_home`` and the
    home rating delta. The away delta is the inverse of the home delta.
    """
    expected_home = expected_score(home_rating, away_rating)
    home_result = actual_score(home_score, away_score)
    home_delta = k_factor * (home_result - expected_home)
    return (
        home_rating + home_delta,
        away_rating - home_delta,
        expected_home,
        home_delta,
    )


def _recent_average(values: Deque[float], window: int) -> float:
    """Average the latest ``window`` values, returning 0 for empty history."""
    if not values:
        return 0.0
    latest_values = list(values)[-window:]
    return float(sum(latest_values) / len(latest_values))


def add_elo_features(
    matches: pd.DataFrame,
    initial_rating: float = 1500.0,
    k_factor: float = 20.0,
) -> pd.DataFrame:
    """Process matches chronologically and append dynamic ELO features.

    The input must include ``date``, ``home_team``, ``away_team``,
    ``home_score`` and ``away_score``. Ratings stored in the output are
    pre-match values so they are safe to use as modeling features.
    """
    required_columns = {"date", "home_team", "away_team", "home_score", "away_score"}
    missing_columns = required_columns - set(matches.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    enriched = matches.copy()
    enriched["date"] = pd.to_datetime(enriched["date"], errors="coerce")
    if enriched["date"].isna().any():
        raise ValueError("The date column contains values that cannot be parsed.")

    enriched["_original_order"] = range(len(enriched))
    enriched = enriched.sort_values(["date", "_original_order"]).reset_index(drop=True)

    ratings: defaultdict[str, float] = defaultdict(lambda: float(initial_rating))
    rating_deltas: defaultdict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=10))

    elo_home: list[float] = []
    elo_away: list[float] = []
    elo_diff: list[float] = []
    elo_form_5: list[float] = []
    elo_form_10: list[float] = []
    expected_home_values: list[float] = []
    elo_home_after: list[float] = []
    elo_away_after: list[float] = []

    for row in enriched.itertuples(index=False):
        home_team = row.home_team
        away_team = row.away_team
        home_rating = ratings[home_team]
        away_rating = ratings[away_team]

        elo_home.append(home_rating)
        elo_away.append(away_rating)
        elo_diff.append(home_rating - away_rating)
        elo_form_5.append(
            _recent_average(rating_deltas[home_team], 5)
            - _recent_average(rating_deltas[away_team], 5)
        )
        elo_form_10.append(
            _recent_average(rating_deltas[home_team], 10)
            - _recent_average(rating_deltas[away_team], 10)
        )

        new_home_rating, new_away_rating, expected_home, home_delta = update_ratings(
            home_rating=home_rating,
            away_rating=away_rating,
            home_score=row.home_score,
            away_score=row.away_score,
            k_factor=k_factor,
        )
        ratings[home_team] = new_home_rating
        ratings[away_team] = new_away_rating
        rating_deltas[home_team].append(home_delta)
        rating_deltas[away_team].append(-home_delta)

        expected_home_values.append(expected_home)
        elo_home_after.append(new_home_rating)
        elo_away_after.append(new_away_rating)

    enriched["elo_home"] = elo_home
    enriched["elo_away"] = elo_away
    enriched["elo_diff"] = elo_diff
    enriched["elo_form_5"] = elo_form_5
    enriched["elo_form_10"] = elo_form_10
    enriched["elo_expected_home"] = expected_home_values
    enriched["elo_home_after"] = elo_home_after
    enriched["elo_away_after"] = elo_away_after

    return enriched.drop(columns=["_original_order"])


def get_team_elo_history(enriched_matches: pd.DataFrame, team: str) -> pd.DataFrame:
    """Return chronological ELO history for one team from an enriched dataset."""
    home_history = enriched_matches.loc[
        enriched_matches["home_team"].eq(team),
        ["date", "home_team", "away_team", "elo_home", "elo_home_after"],
    ].rename(columns={"home_team": "team", "away_team": "opponent", "elo_home": "elo_pre", "elo_home_after": "elo_after"})
    home_history["venue"] = "home"

    away_history = enriched_matches.loc[
        enriched_matches["away_team"].eq(team),
        ["date", "away_team", "home_team", "elo_away", "elo_away_after"],
    ].rename(columns={"away_team": "team", "home_team": "opponent", "elo_away": "elo_pre", "elo_away_after": "elo_after"})
    away_history["venue"] = "away"

    return (
        pd.concat([home_history, away_history], ignore_index=True)
        .sort_values("date")
        .reset_index(drop=True)
    )


def plot_elo_evolution(
    enriched_matches: pd.DataFrame,
    output_dir: Path | str = DEFAULT_PLOTS_DIR,
    teams: list[str] | None = None,
    top_n: int = 10,
) -> list[Path]:
    """Generate SVG ELO evolution charts and return the written file paths."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df = enriched_matches.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if teams is None:
        latest_home = df[["date", "home_team", "elo_home_after"]].rename(
            columns={"home_team": "team", "elo_home_after": "elo"}
        )
        latest_away = df[["date", "away_team", "elo_away_after"]].rename(
            columns={"away_team": "team", "elo_away_after": "elo"}
        )
        latest = (
            pd.concat([latest_home, latest_away], ignore_index=True)
            .sort_values("date")
            .groupby("team", as_index=False)
            .tail(1)
            .sort_values("elo", ascending=False)
        )
        teams = latest.head(top_n)["team"].tolist()

    written_paths: list[Path] = []

    colors = [
        "#2f6f73",
        "#c44536",
        "#4f5d75",
        "#8f3985",
        "#f28f3b",
        "#33658a",
        "#6a994e",
        "#bc4749",
        "#5e548e",
        "#2a9d8f",
    ]
    width, height = 1200, 700
    margin_left, margin_right, margin_top, margin_bottom = 80, 220, 60, 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    histories = []
    for team in teams:
        history = get_team_elo_history(df, team)
        if history.empty:
            continue
        histories.append((team, history))

    min_date = min(history["date"].min() for _, history in histories)
    max_date = max(history["date"].max() for _, history in histories)
    min_elo = min(history["elo_after"].min() for _, history in histories)
    max_elo = max(history["elo_after"].max() for _, history in histories)
    min_elo = float(min_elo - 25)
    max_elo = float(max_elo + 25)
    date_span = max((max_date - min_date).days, 1)
    elo_span = max(max_elo - min_elo, 1)

    def x_position(date_value: pd.Timestamp) -> float:
        return margin_left + ((date_value - min_date).days / date_span) * plot_width

    def y_position(elo_value: float) -> float:
        return margin_top + (1 - ((float(elo_value) - min_elo) / elo_span)) * plot_height

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_left}" y="35" font-family="Arial" font-size="24" font-weight="700">ELO evolution - top {len(histories)} teams</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#333"/>',
    ]

    for index in range(6):
        y = margin_top + index * plot_height / 5
        value = max_elo - index * elo_span / 5
        svg_lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}" stroke="#ddd"/>'
        )
        svg_lines.append(
            f'<text x="20" y="{y + 5:.1f}" font-family="Arial" font-size="12">{value:.0f}</text>'
        )

    for index, (team, history) in enumerate(histories):
        points = " ".join(
            f"{x_position(row.date):.1f},{y_position(row.elo_after):.1f}"
            for row in history.itertuples(index=False)
        )
        color = colors[index % len(colors)]
        svg_lines.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        legend_y = margin_top + 20 + index * 24
        svg_lines.append(
            f'<rect x="{width - margin_right + 25}" y="{legend_y - 10}" width="14" height="14" fill="{color}"/>'
        )
        svg_lines.append(
            f'<text x="{width - margin_right + 45}" y="{legend_y + 2}" font-family="Arial" font-size="13">{escape(team)}</text>'
        )

    svg_lines.extend(
        [
            f'<text x="{margin_left}" y="{height - 25}" font-family="Arial" font-size="13">{min_date.date()}</text>',
            f'<text x="{width - margin_right - 75}" y="{height - 25}" font-family="Arial" font-size="13">{max_date.date()}</text>',
            f'<text x="{width / 2 - 30}" y="{height - 25}" font-family="Arial" font-size="14">Date</text>',
            '<text transform="translate(20 390) rotate(-90)" font-family="Arial" font-size="14">ELO rating</text>',
            "</svg>",
        ]
    )

    top_chart = output_path / "elo_evolution_top_teams.svg"
    top_chart.write_text("\n".join(svg_lines), encoding="utf-8")
    written_paths.append(top_chart)

    latest_ratings = []
    for team in teams:
        history = get_team_elo_history(df, team)
        if not history.empty:
            latest_ratings.append((team, history.iloc[-1]["elo_after"]))
    latest_df = pd.DataFrame(latest_ratings, columns=["team", "elo"]).sort_values(
        "elo", ascending=True
    )
    bar_width, bar_height = 1000, 620
    left, right, top, bottom = 180, 40, 60, 50
    chart_width = bar_width - left - right
    chart_height = bar_height - top - bottom
    max_rating = max(float(latest_df["elo"].max()), 1)
    row_height = chart_height / max(len(latest_df), 1)
    bar_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{bar_width}" height="{bar_height}" viewBox="0 0 {bar_width} {bar_height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="35" font-family="Arial" font-size="24" font-weight="700">Latest ELO rating</text>',
    ]
    for index, row in enumerate(latest_df.itertuples(index=False)):
        y = top + index * row_height + 6
        width_value = float(row.elo) / max_rating * chart_width
        bar_lines.append(
            f'<text x="20" y="{y + row_height * 0.58:.1f}" font-family="Arial" font-size="13">{escape(row.team)}</text>'
        )
        bar_lines.append(
            f'<rect x="{left}" y="{y:.1f}" width="{width_value:.1f}" height="{max(row_height - 10, 10):.1f}" fill="#2f6f73"/>'
        )
        bar_lines.append(
            f'<text x="{left + width_value + 8:.1f}" y="{y + row_height * 0.58:.1f}" font-family="Arial" font-size="13">{row.elo:.0f}</text>'
        )
    bar_lines.append("</svg>")

    ranking_chart = output_path / "elo_latest_top_teams.svg"
    ranking_chart.write_text("\n".join(bar_lines), encoding="utf-8")
    written_paths.append(ranking_chart)

    return written_paths


def run_elo_pipeline(
    input_path: Path | str = DEFAULT_INPUT_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    plots_dir: Path | str = DEFAULT_PLOTS_DIR,
    initial_rating: float = 1500.0,
    k_factor: float = 20.0,
) -> pd.DataFrame:
    """Load the clean dataset, add ELO features, write CSV and charts."""
    matches = pd.read_csv(input_path)
    enriched = add_elo_features(
        matches=matches,
        initial_rating=initial_rating,
        k_factor=k_factor,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output, index=False)
    plot_elo_evolution(enriched, output_dir=plots_dir)
    return enriched


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--initial-rating", type=float, default=1500.0)
    parser.add_argument("--k-factor", type=float, default=20.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_elo_pipeline(
        input_path=args.input_path,
        output_path=args.output_path,
        plots_dir=args.plots_dir,
        initial_rating=args.initial_rating,
        k_factor=args.k_factor,
    )
    print(f"Rows enriched: {len(result)}")
    print(f"Output: {args.output_path}")
