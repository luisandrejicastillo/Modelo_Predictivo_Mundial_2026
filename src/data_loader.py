"""Utilities to load and profile international football datasets.

The module expects raw CSV files in ``data/raw`` by default:

* ``results.csv``
* ``goalscorers.csv``
* ``shootouts.csv``
* ``former_names.csv``
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_FILES: Mapping[str, str] = {
    "results": "results.csv",
    "goalscorers": "goalscorers.csv",
    "shootouts": "shootouts.csv",
    "former_names": "former_names.csv",
}

EXPECTED_COLUMNS: Mapping[str, set[str]] = {
    "results": {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
        "city",
        "country",
        "neutral",
    },
    "goalscorers": {
        "date",
        "home_team",
        "away_team",
        "team",
        "scorer",
        "minute",
        "own_goal",
        "penalty",
    },
    "shootouts": {"date", "home_team", "away_team", "winner", "first_shooter"},
    "former_names": {"current", "former", "start_date", "end_date"},
}


def load_dataset(name: str, data_dir: Path | str = DEFAULT_RAW_DATA_DIR) -> pd.DataFrame:
    """Load one dataset by logical name and validate its required columns."""
    if name not in DATASET_FILES:
        valid_names = ", ".join(sorted(DATASET_FILES))
        raise ValueError(f"Unknown dataset '{name}'. Valid names: {valid_names}")

    path = Path(data_dir) / DATASET_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    missing_columns = EXPECTED_COLUMNS[name] - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing_columns)}"
        )
    return df


def load_all_datasets(data_dir: Path | str = DEFAULT_RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all raw datasets into a dictionary of pandas DataFrames."""
    return {name: load_dataset(name, data_dir) for name in DATASET_FILES}


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Return a compact quality profile for a DataFrame."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": df.isna().sum().astype(int).to_dict(),
        "missing_percent": (df.isna().mean() * 100).round(4).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def profile_datasets(datasets: Mapping[str, pd.DataFrame]) -> dict[str, dict]:
    """Profile every dataset loaded by :func:`load_all_datasets`."""
    return {name: profile_dataframe(df) for name, df in datasets.items()}


if __name__ == "__main__":
    datasets = load_all_datasets()
    for dataset_name, profile in profile_datasets(datasets).items():
        print(f"\n{dataset_name}")
        print(f"  rows: {profile['rows']}")
        print(f"  columns: {profile['columns']}")
        print(f"  duplicate_rows: {profile['duplicate_rows']}")
        print(f"  missing_values: {profile['missing_values']}")
