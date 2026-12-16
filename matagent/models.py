from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_features, load_splits
from .config import RANDOM_SEED


FEATURE_COLUMNS = ["d_band_width", "d_band_center", "d_spacing"]


class PlanePredictor:
    """Ridge surrogate trained on the fixed split for one crystal facet."""

    def __init__(self, plane: str, alpha: float = 5.0):
        self.plane = plane
        self.frame = load_features(plane).set_index("mp_id")
        splits = load_splits(plane)
        train = self.frame.loc[splits["train"]]
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.model.fit(train[FEATURE_COLUMNS], train["energy"])
        self.test_ids = list(splits["test"])
        self.split = splits

    def predict(self, mp_id: str) -> float:
        if mp_id not in self.frame.index:
            raise KeyError(f"unknown mp-id for ({self.plane}): {mp_id}")
        row = self.frame.loc[[mp_id], FEATURE_COLUMNS]
        return float(self.model.predict(row)[0])

    def rank(self, mp_ids: list[str], top_k: int = 5) -> list[dict]:
        unknown = [m for m in mp_ids if m not in self.frame.index]
        if unknown:
            raise KeyError(f"unknown mp-ids for ({self.plane}): {unknown}")
        scored = [
            {"mp_id": mp_id, "predicted_energy": self.predict(mp_id)}
            for mp_id in mp_ids
        ]
        scored.sort(key=lambda item: item["predicted_energy"])
        return scored[:top_k]

    def test_metrics(self) -> dict:
        test = self.frame.loc[self.test_ids]
        pred = self.model.predict(test[FEATURE_COLUMNS])
        y = test["energy"].to_numpy()
        return {
            "n_train": len(self.split["train"]),
            "n_test": len(self.test_ids),
            "r2": round(float(r2_score(y, pred)), 4),
            "mae": round(float(mean_absolute_error(y, pred)), 4),
            "rmse": round(float(mean_squared_error(y, pred) ** 0.5), 4),
        }


class PropertyPredictor:
    def __init__(self):
        self.planes = {plane: PlanePredictor(plane) for plane in ("111", "100")}

    def predict(self, mp_id: str, plane: str) -> float:
        return self.planes[plane].predict(mp_id)

    def rank(self, mp_ids: list[str], plane: str, top_k: int = 5) -> list[dict]:
        return self.planes[plane].rank(mp_ids, top_k)

    def metrics(self) -> dict:
        return {plane: self.planes[plane].test_metrics() for plane in self.planes}
