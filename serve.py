#!/usr/bin/env python3
"""FastAPI service for real-time anomaly scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from wazuh_anomaly.config import load_config
from wazuh_anomaly.ingest.schema import normalize_alerts, filter_event_groups
from wazuh_anomaly.scoring import AnomalyScorer

CONFIG_PATH = Path("config.yaml")
config = load_config(CONFIG_PATH)
ARTIFACTS_DIR = Path(config["paths"]["models_dir"])

app = FastAPI(
    title="Wazuh Anomaly Detection",
    description="Score Wazuh security events for behavioral anomalies",
    version="0.1.0",
)

_scorer: AnomalyScorer | None = None


def get_scorer() -> AnomalyScorer:
    global _scorer
    if _scorer is None:
        if not ARTIFACTS_DIR.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Models not trained. Run train.py first (expected: {ARTIFACTS_DIR})",
            )
        _scorer = AnomalyScorer(ARTIFACTS_DIR, config)
    return _scorer


class AlertBatch(BaseModel):
    alerts: list[dict[str, Any]] = Field(..., description="Raw Wazuh alert documents")
    top_k: int = Field(20, ge=1, le=500)


class EventBatch(BaseModel):
    events: list[dict[str, Any]] = Field(..., description="Pre-normalized event records")
    top_k: int = Field(20, ge=1, le=500)


@app.get("/health")
def health():
    trained = ARTIFACTS_DIR.exists() and (ARTIFACTS_DIR / "window_if.joblib").exists()
    return {"status": "ok", "models_loaded": trained}


@app.post("/score/alerts")
def score_alerts(batch: AlertBatch):
    scorer = get_scorer()
    df = normalize_alerts(batch.alerts)
    df = filter_event_groups(df, config.get("event_groups", []))
    if df.empty:
        return {"results": [], "count": 0}
    results = scorer.top_anomalies(df, top_k=batch.top_k)
    return {"results": [r.to_dict() for r in results], "count": len(results)}


@app.post("/score/events")
def score_events(batch: EventBatch):
    scorer = get_scorer()
    if not batch.events:
        return {"results": [], "count": 0}
    df = pd.DataFrame(batch.events)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    results = scorer.top_anomalies(df, top_k=batch.top_k)
    return {"results": [r.to_dict() for r in results], "count": len(results)}


def main():
    serve_cfg = config["serve"]
    uvicorn.run(
        "serve:app",
        host=serve_cfg["host"],
        port=serve_cfg["port"],
        reload=False,
    )


if __name__ == "__main__":
    main()
