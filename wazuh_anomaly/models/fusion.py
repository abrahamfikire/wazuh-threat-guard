"""Fuse window and sequence anomaly scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FusionConfig:
    window_weight: float = 0.4
    sequence_weight: float = 0.6
    rule_level_boost: float = 0.15
    final_threshold: float = 0.0


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    lo, hi = np.min(scores), np.max(scores)
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def fuse_scores(
    window_scores: np.ndarray,
    sequence_scores: np.ndarray,
    max_rule_levels: np.ndarray,
    config: FusionConfig,
) -> np.ndarray:
    w = normalize_scores(window_scores)
    s = normalize_scores(sequence_scores)
    rule_boost = np.clip(max_rule_levels / 15.0, 0.0, 1.0) * config.rule_level_boost
    fused = config.window_weight * w + config.sequence_weight * s + rule_boost
    return np.clip(fused, 0.0, 1.0)


def calibrate_threshold(fused_scores: np.ndarray, percentile: float = 99.0) -> float:
    if len(fused_scores) == 0:
        return 1.0
    return float(np.percentile(fused_scores, percentile))
