#!/usr/bin/env python3
"""Train window + sequence anomaly models from Wazuh events."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from wazuh_anomaly.config import ensure_dirs, load_config
from wazuh_anomaly.features.sequences import build_sequences, save_sequences
from wazuh_anomaly.features.windows import build_all_window_features
from wazuh_anomaly.ingest.opensearch import fetch_events, load_events, save_events
from wazuh_anomaly.ingest.sample_data import write_sample_jsonl
from wazuh_anomaly.ingest.schema import filter_event_groups, normalize_alerts
from wazuh_anomaly.models.fusion import FusionConfig, calibrate_threshold, fuse_scores
from wazuh_anomaly.models.seq_autoencoder import SequenceAnomalyModel
from wazuh_anomaly.models.window_if import WindowAnomalyModel
from wazuh_anomaly.scoring import save_fusion_config


def load_training_events(args: argparse.Namespace, config: dict) -> pd.DataFrame:
    paths = config["paths"]
    raw_path = Path(paths["raw_events"])

    if args.sample:
        print("Generating sample training data...")
        sample_jsonl = Path(paths["data_dir"]) / "sample_alerts.jsonl"
        df = write_sample_jsonl(sample_jsonl, n_days=args.sample_days)
        save_events(df, raw_path)
        return df

    if args.from_jsonl:
        from wazuh_anomaly.ingest.opensearch import load_events_from_jsonl

        print(f"Loading events from {args.from_jsonl}")
        df = load_events_from_jsonl(args.from_jsonl)
        df = filter_event_groups(df, config.get("event_groups", []))
        save_events(df, raw_path)
        return df

    if raw_path.exists() and not args.refresh:
        print(f"Loading cached events from {raw_path}")
        return load_events(str(raw_path))

    if args.opensearch:
        print("Fetching events from OpenSearch...")
        df = fetch_events(config)
        save_events(df, raw_path)
        return df

    # Default: sample data for first-run experience
    print("No data source specified; generating sample data (use --opensearch for live data).")
    sample_jsonl = Path(paths["data_dir"]) / "sample_alerts.jsonl"
    df = write_sample_jsonl(sample_jsonl, n_days=config["opensearch"]["lookback_days"] // 2 or 14)
    save_events(df, raw_path)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Wazuh anomaly detection models")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--sample", action="store_true", help="Use synthetic sample data")
    parser.add_argument("--sample-days", type=int, default=14, help="Days of sample data")
    parser.add_argument("--opensearch", action="store_true", help="Pull from Wazuh Indexer")
    parser.add_argument("--from-jsonl", help="Load raw alerts from JSONL file")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached raw events")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    paths = config["paths"]
    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    events = load_training_events(args, config)
    if events.empty:
        print("No events to train on.", file=sys.stderr)
        return 1

    print(f"Training on {len(events):,} events ({events['entity_id'].nunique()} entities)")

    # Window features + Isolation Forest
    win_cfg = config["windows"]
    windows = build_all_window_features(
        events,
        sizes_minutes=win_cfg["sizes_minutes"],
        step_minutes=win_cfg["step_minutes"],
    )
    windows.to_parquet(paths["features_windows"], index=False)
    print(f"Built {len(windows):,} window feature rows")

    wm_cfg = config["window_model"]
    window_model = WindowAnomalyModel(
        contamination=wm_cfg["contamination"],
        n_estimators=wm_cfg["n_estimators"],
        random_state=wm_cfg["random_state"],
    )
    window_model.fit(windows, threshold_percentile=wm_cfg["threshold_percentile"])
    window_model.save(models_dir)
    window_scores = window_model.decision_scores(windows)
    print(f"Window model threshold: {window_model.threshold:.4f}")

    # Sequences + autoencoder
    seq_cfg = config["sequence_model"]
    et, ips, hosts, rls, vocabs, seq_meta = build_sequences(
        events,
        seq_len=seq_cfg["seq_len"],
        min_events_per_entity=seq_cfg["min_events_per_entity"],
    )
    save_sequences(
        paths["features_sequences"],
        et,
        ips,
        hosts,
        rls,
        seq_meta,
    )
    print(f"Built {len(seq_meta):,} training sequences")

    if len(seq_meta) == 0:
        print("Warning: not enough sequences for autoencoder; window model only.", file=sys.stderr)
        fusion = FusionConfig(
            window_weight=1.0,
            sequence_weight=0.0,
            rule_level_boost=config["fusion"]["rule_level_boost"],
            final_threshold=calibrate_threshold(
                fuse_scores(
                    window_scores,
                    np.zeros_like(window_scores),
                    windows["max_rule_level"].values,
                    FusionConfig(
                        window_weight=1.0,
                        sequence_weight=0.0,
                        rule_level_boost=config["fusion"]["rule_level_boost"],
                    ),
                ),
                config["fusion"]["final_threshold_percentile"],
            ),
        )
        save_fusion_config(models_dir / "fusion.json", fusion)
        print("Training complete (window model only).")
        return 0

    seq_model = SequenceAnomalyModel(vocabs=vocabs, **{
        k: seq_cfg[k]
        for k in ("embed_dim", "hidden_dim", "num_layers", "latent_dim", "dropout")
        if k in seq_cfg
    })
    seq_model.fit(
        et,
        ips,
        hosts,
        rls,
        seq_len=seq_cfg["seq_len"],
        batch_size=seq_cfg["batch_size"],
        epochs=seq_cfg["epochs"],
        lr=seq_cfg["learning_rate"],
        threshold_percentile=seq_cfg["threshold_percentile"],
    )
    seq_model.save(models_dir)
    seq_scores = seq_model.reconstruction_scores(et, ips, hosts, rls)
    print(f"Sequence model threshold: {seq_model.threshold:.4f}")

    # Calibrate fusion on aligned subset (latest window per entity vs latest sequence)
    latest_windows = windows.sort_values("window_end").groupby("entity_id").tail(1).reset_index(drop=True)
    lw_scores = window_model.decision_scores(latest_windows)
    seq_df = seq_meta.copy()
    seq_df["sequence_score"] = seq_scores
    latest_seq = seq_df.sort_values("sequence_end").groupby("entity_id").tail(1)
    merged = latest_windows.merge(
        latest_seq[["entity_id", "sequence_score"]],
        on="entity_id",
        how="left",
    )
    merged["sequence_score"] = merged["sequence_score"].fillna(0.0)
    fc = config["fusion"]
    fusion_cfg = FusionConfig(
        window_weight=fc["window_weight"],
        sequence_weight=fc["sequence_weight"],
        rule_level_boost=fc["rule_level_boost"],
    )
    fused = fuse_scores(
        lw_scores,
        merged["sequence_score"].values,
        merged["max_rule_level"].values,
        fusion_cfg,
    )
    fusion_cfg.final_threshold = calibrate_threshold(
        fused, fc["final_threshold_percentile"]
    )
    save_fusion_config(models_dir / "fusion.json", fusion_cfg)
    print(f"Fusion threshold: {fusion_cfg.final_threshold:.4f}")
    print(f"Artifacts saved to {models_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
