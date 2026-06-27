"""End-to-end scoring for events and windows."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wazuh_anomaly.features.sequences import build_sequences
from wazuh_anomaly.features.windows import build_all_window_features
from wazuh_anomaly.models.fusion import FusionConfig, calibrate_threshold, fuse_scores
from wazuh_anomaly.models.seq_autoencoder import SequenceAnomalyModel
from wazuh_anomaly.models.window_if import WindowAnomalyModel


@dataclass
class AnomalyResult:
    entity_id: str
    user: str
    host: str
    timestamp: str
    window_score: float
    sequence_score: float
    fused_score: float
    is_anomaly: bool
    auth_failures: int | None = None
    privilege_events: int | None = None
    max_rule_level: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class AnomalyScorer:
    def __init__(self, artifacts_dir: str | Path, config: dict):
        self.artifacts_dir = Path(artifacts_dir)
        self.config = config
        self.window_model = WindowAnomalyModel.load(self.artifacts_dir)
        self.sequence_model = SequenceAnomalyModel.load(self.artifacts_dir)
        fusion_path = self.artifacts_dir / "fusion.json"
        if fusion_path.exists():
            with fusion_path.open(encoding="utf-8") as f:
                data = json.load(f)
            self.fusion = FusionConfig(**data)
        else:
            fc = config["fusion"]
            self.fusion = FusionConfig(
                window_weight=fc["window_weight"],
                sequence_weight=fc["sequence_weight"],
                rule_level_boost=fc["rule_level_boost"],
                final_threshold=0.5,
            )

    def score_events(self, events: pd.DataFrame) -> list[AnomalyResult]:
        if events.empty:
            return []

        win_cfg = self.config["windows"]
        windows = build_all_window_features(
            events,
            sizes_minutes=win_cfg["sizes_minutes"],
            step_minutes=win_cfg["step_minutes"],
        )
        if windows.empty:
            return []

        window_scores = self.window_model.decision_scores(windows)

        seq_cfg = self.config["sequence_model"]
        et, ips, hosts, rls, _, seq_meta = build_sequences(
            events,
            seq_len=seq_cfg["seq_len"],
            vocabs=self.sequence_model.vocabs,
            min_events_per_entity=1,
        )

        if len(seq_meta) == 0:
            sequence_scores = np.zeros(len(windows))
        else:
            raw_seq_scores = self.sequence_model.reconstruction_scores(et, ips, hosts, rls)
            seq_df = seq_meta.copy()
            seq_df["sequence_score"] = raw_seq_scores
            # Align latest sequence score per entity to each window row
            latest = seq_df.sort_values("sequence_end").groupby("entity_id").tail(1)
            seq_map = latest.set_index("entity_id")["sequence_score"].to_dict()
            sequence_scores = windows["entity_id"].map(seq_map).fillna(0.0).values

        fused = fuse_scores(
            window_scores,
            sequence_scores,
            windows["max_rule_level"].values,
            self.fusion,
        )
        flags = fused >= self.fusion.final_threshold

        results: list[AnomalyResult] = []
        for idx, row in windows.reset_index(drop=True).iterrows():
            results.append(
                AnomalyResult(
                    entity_id=row["entity_id"],
                    user=row["user"],
                    host=row["host"],
                    timestamp=pd.Timestamp(row["window_end"]).isoformat(),
                    window_score=float(window_scores[idx]),
                    sequence_score=float(sequence_scores[idx]),
                    fused_score=float(fused[idx]),
                    is_anomaly=bool(flags[idx]),
                    auth_failures=int(row["auth_failures"]),
                    privilege_events=int(row["privilege_events"]),
                    max_rule_level=int(row["max_rule_level"]),
                )
            )
        return results

    def top_anomalies(self, events: pd.DataFrame, top_k: int = 20) -> list[AnomalyResult]:
        scored = self.score_events(events)
        scored.sort(key=lambda r: r.fused_score, reverse=True)
        return [r for r in scored if r.is_anomaly][:top_k]


def save_fusion_config(path: str | Path, fusion: FusionConfig) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(fusion), f, indent=2)
