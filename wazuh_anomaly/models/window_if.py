"""Isolation Forest scorer for sliding-window features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler

from wazuh_anomaly.features.windows import FEATURE_COLUMNS, feature_matrix


@dataclass
class WindowModelArtifacts:
    model: IForest
    scaler: StandardScaler
    threshold: float
    feature_columns: list[str]


class WindowAnomalyModel:
    def __init__(self, contamination: float = 0.01, n_estimators: int = 200, random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model: IForest | None = None
        self.scaler = StandardScaler()
        self.threshold: float = 0.0

    def fit(self, windows_df, threshold_percentile: float = 99.0) -> WindowModelArtifacts:
        X = feature_matrix(windows_df)
        X_scaled = self.scaler.fit_transform(X)
        self.model = IForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self.model.fit(X_scaled)
        scores = self.decision_scores(windows_df)
        self.threshold = float(np.percentile(scores, threshold_percentile))
        return WindowModelArtifacts(
            model=self.model,
            scaler=self.scaler,
            threshold=self.threshold,
            feature_columns=FEATURE_COLUMNS,
        )

    def decision_scores(self, windows_df) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        X = self.scaler.transform(feature_matrix(windows_df))
        # PyOD: higher score = more anomalous
        return self.model.decision_function(X)

    def predict_flags(self, windows_df) -> np.ndarray:
        scores = self.decision_scores(windows_df)
        return scores >= self.threshold

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            WindowModelArtifacts(
                model=self.model,
                scaler=self.scaler,
                threshold=self.threshold,
                feature_columns=FEATURE_COLUMNS,
            ),
            directory / "window_if.joblib",
        )

    @classmethod
    def load(cls, directory: str | Path) -> WindowAnomalyModel:
        directory = Path(directory)
        artifacts: WindowModelArtifacts = joblib.load(directory / "window_if.joblib")
        obj = cls()
        obj.model = artifacts.model
        obj.scaler = artifacts.scaler
        obj.threshold = artifacts.threshold
        return obj
