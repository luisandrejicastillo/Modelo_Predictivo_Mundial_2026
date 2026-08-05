"""Generate a simple standalone dashboard for Netherlands vs Sweden."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROBABILITIES_PATH = PROJECT_ROOT / "reports" / "netherlands_sweden_probabilities.csv"
SCORE_MATRIX_PATH = PROJECT_ROOT / "reports" / "netherlands_sweden_score_matrix.json"
OUTPUT_PATH = PROJECT_ROOT / "dashboard_netherlands_sweden.html"


def fmt_pct(value: float) -> str:
    """Format probability as a compact percentage."""
    return f"{value * 100:.1f}%"


def load_dashboard_data() -> tuple[pd.DataFrame, dict]:
    """Load probability and score-matrix artifacts."""
    probabilities = pd.read_csv(PROBABILITIES_PATH)
    matrix_payload = json.loads(SCORE_MATRIX_PATH.read_text(encoding="utf-8"))
    return probabilities, matrix_payload


def build_probability_map(probabilities: pd.DataFrame) -> dict[str, float]:
    """Return probability lookup keyed by outcome."""
    return dict(zip(probabilities["outcome"], probabilities["probability"]))


def build_heatmap(matrix_payload: dict) -> str:
    """Build Plotly heatmap HTML."""
    matrix = np.array(matrix_payload["matrix"]["probabilities"], dtype=float)
    home_axis = matrix_payload["matrix"]["home_goals_axis"]
    away_axis = matrix_payload["matrix"]["away_goals_axis"]
    home_team = matrix_payload["match"]["home_team"]
    away_team = matrix_payload["match"]["away_team"]

    text = np.array(
        [
            [f"{home}-{away}<br>{matrix[home, away] * 100:.1f}%" for home in home_axis]
            for away in away_axis
        ]
    )
    hover = np.array(
        [
            [
                f"{home_team} {home}-{away} {away_team}<br>Probabilidad: {matrix[home, away] * 100:.2f}%"
                for home in home_axis
            ]
            for away in away_axis
        ]
    )

    fig = go.Figure(
        go.Heatmap(
            z=matrix.T * 100,
            x=home_axis,
            y=away_axis,
            text=text,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            colorscale="Viridis",
            colorbar={"title": "%"},
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title="Probabilidad por marcador",
        height=470,
        margin={"l": 50, "r": 20, "t": 55, "b": 50},
        xaxis_title=f"Goles {home_team}",
        yaxis_title=f"Goles {away_team}",
    )
    return to_html(fig, include_plotlyjs=True, full_html=False)


def build_top_scores(matrix_payload: dict) -> str:
    """Build the top-five score table HTML."""
    rows = matrix_payload["top_scores"][:5]
    table_rows = "\n".join(
        f"""
        <tr>
          <td>{index}</td>
          <td>{row['score']}</td>
          <td>{row['percentage']:.1f}%</td>
        </tr>
        """
        for index, row in enumerate(rows, start=1)
    )
    return f"""
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Marcador</th>
          <th>Probabilidad</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
    """


def render_dashboard() -> str:
    """Render the standalone HTML dashboard."""
    probabilities, matrix_payload = load_dashboard_data()
    probs = build_probability_map(probabilities)
    home_team = matrix_payload["match"]["home_team"]
    away_team = matrix_payload["match"]["away_team"]

    home_prob = probs["Victoria local"]
    draw_prob = probs["Empate"]
    away_prob = probs["Victoria visitante"]
    favorite, favorite_prob = max(
        [(home_team, home_prob), ("Empate", draw_prob), (away_team, away_prob)],
        key=lambda item: item[1],
    )

    heatmap = build_heatmap(matrix_payload)
    top_scores = build_top_scores(matrix_payload)

    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Netherlands vs Sweden</title>
  <style>
    :root {{
      --bg: #090d18;
      --panel: #11182a;
      --line: #26344f;
      --text: #f4f7fb;
      --muted: #9aa8c7;
      --home: #06d6a0;
      --draw: #ffd166;
      --away: #ef476f;
      --accent: #4cc9f0;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Segoe UI, Arial, sans-serif;
    }}
    main {{
      width: min(1120px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 28px 0;
    }}
    header {{
      background: linear-gradient(135deg, #17213a, #101827);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 24px;
      margin-bottom: 16px;
    }}
    .label {{
      color: var(--muted);
      font-size: 13px;
      letter-spacing: .08em;
      text-transform: uppercase;
    }}
    h1 {{
      margin: 8px 0 12px;
      font-size: 34px;
    }}
    .favorite {{
      color: var(--muted);
      font-size: 18px;
    }}
    .favorite strong {{
      color: var(--accent);
      font-size: 22px;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
      margin-bottom: 16px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 22px;
    }}
    .card .name {{
      color: var(--muted);
      font-size: 15px;
    }}
    .card .value {{
      margin-top: 10px;
      font-size: 38px;
      font-weight: 800;
    }}
    .home .value {{ color: var(--home); }}
    .draw .value {{ color: var(--draw); }}
    .away .value {{ color: var(--away); }}
    .grid {{
      display: grid;
      grid-template-columns: 1.4fr .8fr;
      gap: 16px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
    }}
    th, td {{
      padding: 13px 10px;
      text-align: left;
      border-bottom: 1px solid #24314b;
      font-size: 16px;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    td:nth-child(2) {{
      color: var(--accent);
      font-size: 22px;
      font-weight: 800;
    }}
    @media (max-width: 850px) {{
      .cards, .grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div class="label">Predicción</div>
      <h1>{home_team} vs {away_team}</h1>
      <div class="favorite">Equipo favorito: <strong>{favorite}</strong> ({fmt_pct(favorite_prob)})</div>
    </header>

    <section class="cards">
      <div class="card home">
        <div class="name">{home_team}</div>
        <div class="value">{fmt_pct(home_prob)}</div>
      </div>
      <div class="card draw">
        <div class="name">Empate</div>
        <div class="value">{fmt_pct(draw_prob)}</div>
      </div>
      <div class="card away">
        <div class="name">{away_team}</div>
        <div class="value">{fmt_pct(away_prob)}</div>
      </div>
    </section>

    <section class="grid">
      <div class="panel">{heatmap}</div>
      <div class="panel">
        <h2>Top 5 marcadores</h2>
        {top_scores}
      </div>
    </section>
  </main>
</body>
</html>"""


def main() -> None:
    """Write the dashboard file."""
    OUTPUT_PATH.write_text(render_dashboard(), encoding="utf-8")
    print(f"Dashboard written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
