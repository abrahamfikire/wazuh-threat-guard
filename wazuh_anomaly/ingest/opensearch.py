"""Pull alerts from Wazuh Indexer (OpenSearch)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from opensearchpy import OpenSearch

from wazuh_anomaly.ingest.schema import filter_event_groups, normalize_alerts


def build_client(
    host: str,
    username: str,
    password: str,
    verify_certs: bool,
    timeout: int = 300,
) -> OpenSearch:
    auth = (username, password) if username and password else None
    return OpenSearch(
        hosts=[host],
        http_auth=auth,
        use_ssl=host.startswith("https"),
        verify_certs=verify_certs,
        ssl_show_warn=False,
        timeout=timeout,
        max_retries=3,
        retry_on_timeout=True,
    )


def _scroll_search(
    client: OpenSearch,
    index: str,
    query: dict[str, Any],
    max_events: int,
) -> list[dict[str, Any]]:
    body = {"query": query, "sort": [{"timestamp": "asc"}]}
    page = client.search(index=index, body=body, scroll="2m", size=1000)
    scroll_id = page["_scroll_id"]
    hits = page["hits"]["hits"]
    alerts: list[dict[str, Any]] = [h["_source"] for h in hits]
    print(f"  fetched {len(alerts):,} alerts...", flush=True)

    while len(alerts) < max_events and hits:
        page = client.scroll(scroll_id=scroll_id, scroll="5m", request_timeout=300)
        scroll_id = page["_scroll_id"]
        hits = page["hits"]["hits"]
        alerts.extend(h["_source"] for h in hits)
        if len(alerts) % 10000 < 1000:
            print(f"  fetched {len(alerts):,} alerts...", flush=True)

    try:
        client.clear_scroll(scroll_id=scroll_id)
    except Exception:
        pass

    return alerts[:max_events]


def fetch_events(
    config: dict[str, Any],
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    os_cfg = config["opensearch"]
    end = end or datetime.now(timezone.utc)
    start = start or (end - timedelta(days=os_cfg["lookback_days"]))

    client = build_client(
        os_cfg["host"],
        os_cfg.get("username", ""),
        os_cfg.get("password", ""),
        os_cfg.get("verify_certs", False),
        timeout=os_cfg.get("timeout", 300),
    )

    filters: list[dict[str, Any]] = [
        {"range": {"timestamp": {"gte": start.isoformat(), "lte": end.isoformat()}}},
    ]
    groups = config.get("event_groups") or []
    if groups:
        filters.append({"terms": {"rule.groups": groups}})

    query: dict[str, Any] = {"bool": {"filter": filters}}

    print(
        f"Querying {os_cfg['index_pattern']} "
        f"({start.date()} → {end.date()}, max {os_cfg['max_events']:,} events)...",
        flush=True,
    )

    raw = _scroll_search(client, os_cfg["index_pattern"], query, os_cfg["max_events"])
    df = normalize_alerts(raw)
    return filter_event_groups(df, config.get("event_groups", []))


def save_events(df: pd.DataFrame, path: str) -> None:
    df.to_parquet(path, index=False)


def load_events(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def load_events_from_jsonl(path: str) -> pd.DataFrame:
    """Load raw Wazuh alert JSON lines (for offline / sample data)."""
    alerts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(json.loads(line))
    return normalize_alerts(alerts)
