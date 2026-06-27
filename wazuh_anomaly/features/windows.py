"""Sliding-window tabular features for Isolation Forest."""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPE_CODES = {
    "auth_failure": 0,
    "auth_success": 1,
    "privilege": 2,
    "pam": 3,
    "ssh": 4,
    "win_auth": 5,
    "other": 6,
}


def _cyclical(series: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    angle = 2 * np.pi * series / period
    return np.sin(angle), np.cos(angle)


def build_window_features(
    events: pd.DataFrame,
    window_minutes: int,
    step_minutes: int,
) -> pd.DataFrame:
    """Aggregate rolling windows per entity_id."""
    if events.empty:
        return pd.DataFrame()

    df = events.sort_values("timestamp").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    rows: list[dict] = []
    step = pd.Timedelta(minutes=step_minutes)
    window = pd.Timedelta(minutes=window_minutes)

    for entity_id, group in df.groupby("entity_id", sort=False):
        group = group.sort_values("timestamp")
        t_min = group["timestamp"].min()
        t_max = group["timestamp"].max()
        cursor = t_min + window

        while cursor <= t_max + step:
            w_start = cursor - window
            mask = (group["timestamp"] > w_start) & (group["timestamp"] <= cursor)
            chunk = group.loc[mask]
            if not chunk.empty:
                hour = cursor.hour
                dow = cursor.dayofweek
                sin_h, cos_h = _cyclical(pd.Series([hour]), 24)
                sin_d, cos_d = _cyclical(pd.Series([dow]), 7)
                failures = int(chunk["is_failure"].sum())
                successes = int((chunk["event_type"] == "auth_success").sum())
                privileges = int(chunk["is_privilege"].sum())
                unique_ips = chunk["src_ip"].nunique()
                total = len(chunk)
                user = chunk["user"].iloc[-1]
                host = chunk["host"].iloc[-1]
                max_rule = int(chunk["rule_level"].max())
                fail_ratio = failures / total if total else 0.0

                rows.append(
                    {
                        "window_end": cursor,
                        "entity_id": entity_id,
                        "user": user,
                        "host": host,
                        "window_minutes": window_minutes,
                        "event_count": total,
                        "auth_failures": failures,
                        "auth_successes": successes,
                        "privilege_events": privileges,
                        "unique_src_ips": unique_ips,
                        "fail_ratio": fail_ratio,
                        "max_rule_level": max_rule,
                        "hour_sin": float(sin_h.iloc[0]),
                        "hour_cos": float(cos_h.iloc[0]),
                        "dow_sin": float(sin_d.iloc[0]),
                        "dow_cos": float(cos_d.iloc[0]),
                    }
                )
            cursor += step

    return pd.DataFrame(rows)


def build_all_window_features(
    events: pd.DataFrame,
    sizes_minutes: list[int],
    step_minutes: int,
) -> pd.DataFrame:
    frames = [
        build_window_features(events, w, step_minutes) for w in sizes_minutes
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["entity_id", "window_end"]).reset_index(drop=True)


FEATURE_COLUMNS = [
    "event_count",
    "auth_failures",
    "auth_successes",
    "privilege_events",
    "unique_src_ips",
    "fail_ratio",
    "max_rule_level",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "window_minutes",
]


def feature_matrix(windows: pd.DataFrame) -> np.ndarray:
    return windows[FEATURE_COLUMNS].astype(float).values
