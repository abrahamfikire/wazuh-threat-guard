"""Normalize Wazuh alerts into a common event schema."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

# Map Wazuh rule groups / descriptions to canonical event types
EVENT_TYPE_PATTERNS: list[tuple[str, str]] = [
    (r"authentication_failed|auth_failed|failed.*login|invalid user", "auth_failure"),
    (r"authentication_success|auth_success|accepted|session opened", "auth_success"),
    (r"sudo|elevation|privilege", "privilege"),
    (r"pam", "pam"),
    (r"sshd|ssh", "ssh"),
    (r"win_authentication|logon", "win_auth"),
]

PRIVILEGE_KEYWORDS = re.compile(r"sudo|su |runas|elevat|privilege", re.I)


def _first_match(text: str, patterns: list[tuple[str, str]], default: str) -> str:
    lowered = text.lower()
    for pattern, label in patterns:
        if re.search(pattern, lowered):
            return label
    return default


def normalize_alert(alert: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a raw Wazuh/OpenSearch alert document to a flat event record."""
    rule = alert.get("rule") or {}
    data = alert.get("data") or {}
    agent = alert.get("agent") or {}

    groups = rule.get("groups") or []
    group_str = " ".join(groups) if isinstance(groups, list) else str(groups)
    description = rule.get("description") or ""
    full_text = f"{group_str} {description}"

    event_type = _first_match(full_text, EVENT_TYPE_PATTERNS, "other")

    user = (
        data.get("dstuser")
        or data.get("srcuser")
        or data.get("uid")
        or data.get("win")
        or alert.get("user")
        or "unknown"
    )
    if isinstance(user, dict):
        user = user.get("name") or user.get("id") or "unknown"

    src_ip = (
        data.get("srcip")
        or data.get("src_ip")
        or alert.get("srcip")
        or data.get("win", {}).get("eventdata", {}).get("ipAddress")
        or "0.0.0.0"
    )
    if isinstance(src_ip, dict):
        src_ip = src_ip.get("address") or "0.0.0.0"

    ts = alert.get("timestamp") or alert.get("@timestamp")
    if ts is None:
        return None

    host = agent.get("name") or agent.get("id") or "unknown"
    rule_level = int(rule.get("level") or 0)
    rule_id = str(rule.get("id") or "")

    is_privilege = event_type == "privilege" or bool(PRIVILEGE_KEYWORDS.search(full_text))
    is_failure = event_type == "auth_failure"

    return {
        "timestamp": pd.to_datetime(ts, utc=True),
        "user": str(user).lower(),
        "src_ip": str(src_ip),
        "host": str(host).lower(),
        "event_type": event_type,
        "rule_id": rule_id,
        "rule_level": rule_level,
        "is_failure": is_failure,
        "is_privilege": is_privilege,
        "entity_id": f"{str(user).lower()}@{str(host).lower()}",
    }


def normalize_alerts(alerts: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for alert in alerts:
        row = normalize_alert(alert)
        if row is not None:
            rows.append(row)
    if not rows:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "user",
                "src_ip",
                "host",
                "event_type",
                "rule_id",
                "rule_level",
                "is_failure",
                "is_privilege",
                "entity_id",
            ]
        )
    df = pd.DataFrame(rows)
    return df.sort_values("timestamp").reset_index(drop=True)


def filter_event_groups(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    allowed = set(groups)
    # Keep rows whose event_type maps to allowed groups or privilege/failure events
    type_map = {
        "auth_failure": "authentication_failed",
        "auth_success": "authentication_success",
        "privilege": "sudo",
        "pam": "pam",
        "ssh": "sshd",
        "win_auth": "win_authentication",
    }
    df = df.copy()
    df["_group"] = df["event_type"].map(type_map).fillna("other")
    mask = df["_group"].isin(allowed) | df["is_failure"] | df["is_privilege"]
    return df.loc[mask].drop(columns=["_group"]).reset_index(drop=True)
