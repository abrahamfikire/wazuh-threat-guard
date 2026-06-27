#!/usr/bin/env python3
"""Score Wazuh events and print anomalies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wazuh_anomaly.config import load_config
from wazuh_anomaly.ingest.opensearch import fetch_events, load_events, load_events_from_jsonl
from wazuh_anomaly.ingest.sample_data import generate_sample_events
from wazuh_anomaly.ingest.schema import filter_event_groups
from wazuh_anomaly.scoring import AnomalyScorer


def load_scoring_events(args: argparse.Namespace, config: dict):
    if args.sample:
        return generate_sample_events(n_days=args.sample_days)

    if args.from_jsonl:
        df = load_events_from_jsonl(args.from_jsonl)
        return filter_event_groups(df, config.get("event_groups", []))

    if args.events:
        return load_events(args.events)

    if args.opensearch:
        return fetch_events(config)

    # Default: score against cached training data
    raw = config["paths"]["raw_events"]
    if Path(raw).exists():
        return load_events(raw)
    return generate_sample_events(n_days=14)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Wazuh events for anomalies")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--artifacts", help="Models directory (default: config paths.models_dir)")
    parser.add_argument("--events", help="Parquet file of normalized events")
    parser.add_argument("--from-jsonl", help="Raw Wazuh alerts JSONL")
    parser.add_argument("--opensearch", action="store_true")
    parser.add_argument("--sample", action="store_true", help="Use synthetic data")
    parser.add_argument("--sample-days", type=int, default=14)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", help="Write JSON results to file")
    parser.add_argument("--all", action="store_true", help="Return all scored windows, not just top anomalies")
    args = parser.parse_args()

    config = load_config(args.config)
    artifacts = args.artifacts or config["paths"]["models_dir"]
    if not Path(artifacts).exists():
        print(f"Models not found at {artifacts}. Run train.py first.", file=sys.stderr)
        return 1

    events = load_scoring_events(args, config)
    if events.empty:
        print("No events to score.", file=sys.stderr)
        return 1

    scorer = AnomalyScorer(artifacts, config)
    if args.all:
        results = scorer.score_events(events)
        results.sort(key=lambda r: r.fused_score, reverse=True)
    else:
        results = scorer.top_anomalies(events, top_k=args.top_k)

    payload = [r.to_dict() for r in results]
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Wrote {len(payload)} results to {args.output}")
    else:
        print(text)

    anomalies = sum(1 for r in results if r.is_anomaly)
    print(f"\n{anomalies} anomalous windows (of {len(results)} returned)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
