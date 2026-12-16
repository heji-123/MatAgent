from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DATA_DIR


def load_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def load_tasks() -> list[dict]:
    return load_json("tasks.json")


def load_splits(plane: str) -> dict:
    return load_json(f"splits_{plane}.json")


def load_features(plane: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"features_{plane}_clean.csv")


def load_adsorption(plane: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"adsorption_{plane}_clean.csv")


def load_corpus() -> list[dict]:
    path = DATA_DIR / "corpus" / "rag_docs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
