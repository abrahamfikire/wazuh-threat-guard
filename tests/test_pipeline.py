"""Basic tests for schema normalization and feature builders."""

import pandas as pd

from wazuh_anomaly.features.windows import build_all_window_features
from wazuh_anomaly.ingest.sample_data import generate_sample_events
from wazuh_anomaly.ingest.schema import normalize_alert


def test_normalize_auth_failure():
    alert = {
        "timestamp": "2025-01-01T12:00:00Z",
        "rule": {
            "id": "5710",
            "level": 5,
            "description": "sshd: authentication failed",
            "groups": ["authentication_failed", "sshd"],
        },
        "agent": {"name": "web-01"},
        "data": {"dstuser": "alice", "srcip": "10.0.0.1"},
    }
    row = normalize_alert(alert)
    assert row is not None
    assert row["event_type"] == "auth_failure"
    assert row["is_failure"] is True
    assert row["entity_id"] == "alice@web-01"


def test_window_features_non_empty():
    df = generate_sample_events(n_days=3)
    windows = build_all_window_features(df, sizes_minutes=[5, 60], step_minutes=5)
    assert not windows.empty
    assert "auth_failures" in windows.columns
    assert windows["auth_failures"].max() >= 1
