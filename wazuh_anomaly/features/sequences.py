"""Build fixed-length event sequences for the autoencoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wazuh_anomaly.features.windows import EVENT_TYPE_CODES

PAD_TOKEN = 0
UNK_TOKEN = 1


@dataclass
class Vocabularies:
    event_type: dict[str, int]
    src_ip: dict[str, int]
    host: dict[str, int]

    def save(self, path: str) -> None:
        import json

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "event_type": self.event_type,
                    "src_ip": self.src_ip,
                    "host": self.host,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> Vocabularies:
        import json

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            event_type=data["event_type"],
            src_ip=data["src_ip"],
            host=data["host"],
        )


def build_vocabularies(events: pd.DataFrame, min_freq: int = 1) -> Vocabularies:
    def _vocab(series: pd.Series) -> dict[str, int]:
        counts = series.value_counts()
        tokens = counts[counts >= min_freq].index.tolist()
        mapping = {t: i + 2 for i, t in enumerate(tokens)}  # 0=pad, 1=unk
        return mapping

    return Vocabularies(
        event_type=_vocab(events["event_type"]),
        src_ip=_vocab(events["src_ip"]),
        host=_vocab(events["host"]),
    )


def _encode(series: pd.Series, vocab: dict[str, int]) -> np.ndarray:
    return series.map(lambda x: vocab.get(x, UNK_TOKEN)).astype(np.int64).values


def build_sequences(
    events: pd.DataFrame,
    seq_len: int,
    vocabs: Vocabularies | None = None,
    min_events_per_entity: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Vocabularies, pd.DataFrame]:
    """
    Returns:
        event_types: (N, seq_len)
        src_ips: (N, seq_len)
        hosts: (N, seq_len)
        rule_levels: (N, seq_len) float
        meta: DataFrame with entity_id, sequence_end per row
    """
    if events.empty:
        empty = np.zeros((0, seq_len), dtype=np.int64)
        empty_f = np.zeros((0, seq_len), dtype=np.float32)
        vocabs = vocabs or Vocabularies({}, {}, {})
        return empty, empty, empty, empty_f, vocabs, pd.DataFrame()

    df = events.sort_values("timestamp").copy()
    if vocabs is None:
        vocabs = build_vocabularies(df)

    et_list, ip_list, host_list, rl_list = [], [], [], []
    meta_rows = []

    for entity_id, group in df.groupby("entity_id", sort=False):
        if len(group) < min_events_per_entity:
            continue
        group = group.sort_values("timestamp")
        et = _encode(group["event_type"], vocabs.event_type)
        ips = _encode(group["src_ip"], vocabs.src_ip)
        hosts = _encode(group["host"], vocabs.host)
        rls = group["rule_level"].astype(np.float32).values

        for end_idx in range(seq_len, len(group) + 1):
            start = end_idx - seq_len
            et_list.append(et[start:end_idx])
            ip_list.append(ips[start:end_idx])
            host_list.append(hosts[start:end_idx])
            rl_list.append(rls[start:end_idx])
            meta_rows.append(
                {
                    "entity_id": entity_id,
                    "sequence_end": group["timestamp"].iloc[end_idx - 1],
                    "user": group["user"].iloc[end_idx - 1],
                    "host": group["host"].iloc[end_idx - 1],
                }
            )

    if not et_list:
        empty = np.zeros((0, seq_len), dtype=np.int64)
        empty_f = np.zeros((0, seq_len), dtype=np.float32)
        return empty, empty, empty, empty_f, vocabs, pd.DataFrame()

    return (
        np.stack(et_list),
        np.stack(ip_list),
        np.stack(host_list),
        np.stack(rl_list),
        vocabs,
        pd.DataFrame(meta_rows),
    )


def save_sequences(
    path: str,
    event_types: np.ndarray,
    src_ips: np.ndarray,
    hosts: np.ndarray,
    rule_levels: np.ndarray,
    meta: pd.DataFrame,
) -> None:
    np.savez_compressed(
        path,
        event_types=event_types,
        src_ips=src_ips,
        hosts=hosts,
        rule_levels=rule_levels,
        meta_json=meta.to_json(orient="records"),
    )


def load_sequences(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    data = np.load(path, allow_pickle=False)
    meta = pd.read_json(data["meta_json"].item())
    return (
        data["event_types"],
        data["src_ips"],
        data["hosts"],
        data["rule_levels"],
        meta,
    )
