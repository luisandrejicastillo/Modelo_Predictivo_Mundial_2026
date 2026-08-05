"""Generate a simple dark HTML dashboard for the final match prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bivariate_poisson import score_probability_matrix

SUMMARY_PATH = PROJECT_ROOT / "reports" / "montecarlo_germany_ivory_coast_summary.json"
PROBABILITIES_PATH = PROJECT_ROOT / "reports" / "montecarlo_germany_ivory_coast_probabilities.csv"
EXACT_SCORES_PATH = PROJECT_ROOT / "reports" / "montecarlo_germany_ivory_coast_exact_scores.csv"
BIVARIATE_PARAMS_PATH = PROJECT_ROOT / "reports" / "bivariate_poisson_parameters.csv"
OUTPUT_PATH = PROJECT_ROOT / "dashboard.html"


def percent(value: float) -> str:
    """Format a probability as a percentage."""
    return f"{value * 100:.1f}%"


def load_inputs() -> tuple[dict, pd.DataFrame, pd.DataFrame, float]:
    """Load prediction artifacts."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    probabilities = pd.read_csv(PROBABILITIES_PATH)
    exact_scores = pd.read_csv(EXACT_SCORES_PATH)
    params = pd.read_csv(BIVARIATE_PARAMS_PATH)
    return summary, probabilities, exact_scores, float(params.loc[0, "lambda_shared"])


def probability_lookup(probabilities: pd.DataFrame) -> dict[str, float]:
    """Convert probability table to a dictionary."""
    return dict(zip(probabilities["metric"], probabilities["probability"]))


def build_score_heatmap(summary: dict, lambda_shared: float, max_goals: int = 6) -> go.Figure:
    """Build an interactive exact-score heatmap."""
    matrix = score_probability_matrix(
        summary["expected_home_goals"],
        summary["expected_away_goals"],
        lambda_shared,
        max_goals=max_goals,
    )
    labels = np.array(
        [
            [f"{home}-{away}<br>{matrix[home, away] * 100:.1f}%" for home in range(max_goals + 1)]
            for away in range(max_goals + 1)
        ]
    )
    hover = np.array(
        [
            [
                f"Marcador: {home}-{away}<br>Probabilidad: {matrix[home, away] * 100:.2f}%"
                for home in range(max_goals + 1)
            ]
            for away in range(max_goals + 1)
        ]
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.T * 100,
            x=list(range(max_goals + 1)),
            y=list(range(max_goals + 1)),
            text=labels,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            colorscale="Viridis",
            colorbar={"title": "%"},
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=430,
        margin={"l": 45, "r": 20, "t": 35, "b": 45},
        title="Heatmap de marcadores exactos",
        xaxis_title="Goles Alemania",
        yaxis_title="Goles Costa de Marfil",
    )
    return fig


def build_top_scores_chart(exact_scores: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart for top exact scores."""
    top = exact_scores.head(10).sort_values("probability", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["probability"] * 100,
            y=top["score"],
            orientation="h",
            marker_color="#4cc9f0",
            text=[f"{value * 100:.1f}%" for value in top["probability"]],
            textposition="auto",
            hovertemplate="Marcador %{y}<br>Probabilidad %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=360,
        margin={"l": 60, "r": 25, "t": 35, "b": 40},
        title="Top 10 marcadores más probables",
        xaxis_title="Probabilidad (%)",
        yaxis_title="Marcador",
    )
    return fig


def build_markets_chart(probabilities: dict[str, float]) -> go.Figure:
    """Build a simple horizontal chart for main markets."""
    markets = [
        ("Over 2.5", probabilities["Over 2.5"]),
        ("Under 2.5", probabilities["Under 2.5"]),
        ("BTTS Sí", probabilities["BTTS"]),
        ("BTTS No", 1 - probabilities["BTTS"]),
    ]
    chart = pd.DataFrame(markets, columns=["market", "probability"]).sort_values(
        "probability", ascending=True
    )
    fig = go.Figure(
        go.Bar(
            x=chart["probability"] * 100,
            y=chart["market"],
            orientation="h",
            marker_color=["#f72585", "#7209b7", "#3a86ff", "#06d6a0"],
            text=[f"{value * 100:.1f}%" for value in chart["probability"]],
            textposition="auto",
            hovertemplate="%{y}<br>Probabilidad %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin={"l": 75, "r": 25, "t": 35, "b": 40},
        title="Mercados principales",
        xaxis_title="Probabilidad (%)",
    )
    return fig


def render_dashboard() -> str:
    """Render the final standalone HTML."""
    summary, probability_df, exact_scores, lambda_shared = load_inputs()
    probs = probability_lookup(probability_df)

    home_prob = probs["Victoria Alemania"]
    draw_prob = probs["Empate"]
    away_prob = probs["Victoria Costa de Marfil"]
    winner_name, winner_prob = max(
        [
            ("Alemania", home_prob),
            ("Empate", draw_prob),
            ("Costa de Marfil", away_prob),
        ],
        key=lambda item: item[1],
    )
    most_likely_score = exact_scores.iloc[0]["score"]
    heatmap_html = to_html(build_score_heatmap(summary, lambda_shared), include_plotlyjs=True, full_html=False)
    top_scores_html = to_html(build_top_scores_chart(exact_scores), include_plotlyjs=False, full_html=False)
    markets_html = to_html(build_markets_chart(probs), include_plotlyjs=False, full_html=False)

    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dashboard Predicción - Alemania vs Costa de Marfil</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #121a2d;
      --panel-2: #17213a;
      --text: #f5f7fb;
      --muted: #9aa8c7;
      --green: #06d6a0;
      --blue: #4cc9f0;
      --yellow: #ffd166;
      --red: #ef476f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    .hero {{
      background: linear-gradient(135deg, #16213d, #10182b);
      border: 1px solid #253250;
      border-radius: 14px;
      padding: 24px;
      margin-bottom: 18px;
    }}
    .eyebrow {{ color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: .08em; }}
    h1 {{ margin: 8px 0 8px; font-size: 34px; }}
    .summary {{ color: var(--muted); font-size: 17px; line-height: 1.45; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin: 18px 0;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid #253250;
      border-radius: 14px;
      padding: 20px;
      min-height: 118px;
    }}
    .card .label {{ color: var(--muted); font-size: 14px; }}
    .card .value {{ margin-top: 12px; font-size: 34px; font-weight: 800; }}
    .home .value {{ color: var(--green); }}
    .draw .value {{ color: var(--yellow); }}
    .away .value {{ color: var(--red); }}
    .score .value {{ color: var(--blue); }}
    .grid {{
      display: grid;
      grid-template-columns: 1.25fr .9fr;
      gap: 16px;
      align-items: stretch;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid #253250;
      border-radius: 14px;
      padding: 12px;
      margin-bottom: 16px;
    }}
    .full {{ grid-column: 1 / -1; }}
    @media (max-width: 900px) {{
      .cards, .grid {{ grid-template-columns: 1fr; }}
      .full {{ grid-column: auto; }}
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="hero">
      <div class="eyebrow">Predicción final</div>
      <h1>Alemania vs Costa de Marfil</h1>
      <div class="summary">
        Favorito: <strong>{winner_name}</strong><br>
        Probabilidad de victoria: <strong>{percent(winner_prob)}</strong><br>
        Marcador más probable: <strong>{most_likely_score}</strong><br>
        Over 2.5: <strong>{percent(probs["Over 2.5"])}</strong> ·
        BTTS: <strong>{percent(probs["BTTS"])}</strong>
      </div>
    </section>

    <section class="cards">
      <div class="card home"><div class="label">Probabilidad Local</div><div class="value">{percent(home_prob)}</div></div>
      <div class="card draw"><div class="label">Probabilidad Empate</div><div class="value">{percent(draw_prob)}</div></div>
      <div class="card away"><div class="label">Probabilidad Visitante</div><div class="value">{percent(away_prob)}</div></div>
      <div class="card score"><div class="label">Marcador más probable</div><div class="value">{most_likely_score}</div></div>
    </section>

    <section class="grid">
      <div class="panel">{heatmap_html}</div>
      <div class="panel">{top_scores_html}</div>
      <div class="panel full">{markets_html}</div>
    </section>
  </main>
</body>
</html>"""


def main() -> None:
    """Write dashboard.html."""
    OUTPUT_PATH.write_text(render_dashboard(), encoding="utf-8")
    print(f"Dashboard written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
