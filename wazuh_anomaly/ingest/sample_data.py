"""Generate synthetic Wazuh-like events for local development."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from wazuh_anomaly.ingest.schema import normalize_alerts

USERS = ["alice", "bob", "carol", "svc_deploy", "admin"]
HOSTS = ["web-01", "db-01", "app-02"]
IPS_NORMAL = ["10.0.1.10", "10.0.1.11", "10.0.2.5"]
IPS_RARE = ["203.0.113.50", "198.51.100.99"]


def _make_alert(
    ts: datetime,
    user: str,
    host: str,
    src_ip: str,
    event: str,
    rule_level: int = 3,
) -> dict:
    if event == "auth_failure":
        groups = ["authentication_failed", "sshd"]
        desc = "sshd: authentication failed"
        level = max(rule_level, 5)
    elif event == "auth_success":
        groups = ["authentication_success", "sshd"]
        desc = "sshd: authentication success"
        level = rule_level
    elif event == "privilege":
        groups = ["sudo", "pam"]
        desc = "sudo: command executed"
        level = max(rule_level, 7)
    else:
        groups = ["sshd"]
        desc = "sshd: session event"
        level = rule_level

    return {
        "timestamp": ts.isoformat(),
        "@timestamp": ts.isoformat(),
        "rule": {"id": "5503", "level": level, "description": desc, "groups": groups},
        "agent": {"name": host, "id": host},
        "data": {"dstuser": user, "srcip": src_ip},
    }


def generate_sample_events(n_days: int = 14, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=n_days)
    alerts = []
    ts = start

    while ts < end:
        user = random.choice(USERS)
        host = random.choice(HOSTS)
        ip = random.choice(IPS_NORMAL)

        # Normal business hours bias
        hour = ts.hour
        if 8 <= hour <= 18 and random.random() < 0.7:
            alerts.append(_make_alert(ts, user, host, ip, "auth_success"))
            if random.random() < 0.05:
                alerts.append(_make_alert(ts, user, host, ip, "privilege"))
        elif random.random() < 0.3:
            alerts.append(_make_alert(ts, user, host, ip, "auth_success"))

        ts += timedelta(minutes=random.randint(1, 20))

    # Inject anomalies: brute force + privilege escalation
    anomaly_base = end - timedelta(hours=6)
    victim = "alice"
    target_host = "web-01"
    attacker_ip = IPS_RARE[0]
    for i in range(25):
        alerts.append(
            _make_alert(
                anomaly_base + timedelta(minutes=i),
                victim,
                target_host,
                attacker_ip,
                "auth_failure",
                rule_level=8,
            )
        )
    alerts.append(
        _make_alert(
            anomaly_base + timedelta(minutes=26),
            victim,
            target_host,
            attacker_ip,
            "auth_success",
            rule_level=5,
        )
    )
    alerts.append(
        _make_alert(
            anomaly_base + timedelta(minutes=27),
            victim,
            target_host,
            attacker_ip,
            "privilege",
            rule_level=10,
        )
    )

    # Off-hours admin sudo from rare IP
    off_hours = end - timedelta(hours=2)
    alerts.append(
        _make_alert(off_hours, "admin", "db-01", IPS_RARE[1], "auth_success", rule_level=5)
    )
    alerts.append(
        _make_alert(
            off_hours + timedelta(minutes=1),
            "admin",
            "db-01",
            IPS_RARE[1],
            "privilege",
            rule_level=10,
        )
    )

    df = normalize_alerts(alerts)
    return df.sort_values("timestamp").reset_index(drop=True)


def write_sample_jsonl(path: str | Path, n_days: int = 14) -> pd.DataFrame:
    df = generate_sample_events(n_days=n_days)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Reconstruct minimal alerts for jsonl from normalized rows is lossy;
    # regenerate alerts list instead
    random.seed(42)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=n_days)
    alerts = []
    ts = start
    while ts < end:
        user = random.choice(USERS)
        host = random.choice(HOSTS)
        ip = random.choice(IPS_NORMAL)
        hour = ts.hour
        if 8 <= hour <= 18 and random.random() < 0.7:
            alerts.append(_make_alert(ts, user, host, ip, "auth_success"))
            if random.random() < 0.05:
                alerts.append(_make_alert(ts, user, host, ip, "privilege"))
        elif random.random() < 0.3:
            alerts.append(_make_alert(ts, user, host, ip, "auth_success"))
        ts += timedelta(minutes=random.randint(1, 20))

    anomaly_base = end - timedelta(hours=6)
    for i in range(25):
        alerts.append(
            _make_alert(
                anomaly_base + timedelta(minutes=i),
                "alice",
                "web-01",
                IPS_RARE[0],
                "auth_failure",
                rule_level=8,
            )
        )
    alerts.append(
        _make_alert(
            anomaly_base + timedelta(minutes=26),
            "alice",
            "web-01",
            IPS_RARE[0],
            "auth_success",
        )
    )
    alerts.append(
        _make_alert(
            anomaly_base + timedelta(minutes=27),
            "alice",
            "web-01",
            IPS_RARE[0],
            "privilege",
            rule_level=10,
        )
    )
    off_hours = end - timedelta(hours=2)
    alerts.append(_make_alert(off_hours, "admin", "db-01", IPS_RARE[1], "auth_success"))
    alerts.append(
        _make_alert(
            off_hours + timedelta(minutes=1),
            "admin",
            "db-01",
            IPS_RARE[1],
            "privilege",
            rule_level=10,
        )
    )

    with path.open("w", encoding="utf-8") as f:
        for alert in alerts:
            f.write(json.dumps(alert) + "\n")

    return normalize_alerts(alerts)
