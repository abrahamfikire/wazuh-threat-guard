"""BiLSTM sequence autoencoder for behavioral anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from wazuh_anomaly.features.sequences import Vocabularies


class SequenceDataset(Dataset):
    def __init__(
        self,
        event_types: np.ndarray,
        src_ips: np.ndarray,
        hosts: np.ndarray,
        rule_levels: np.ndarray,
    ):
        self.event_types = torch.from_numpy(event_types.astype(np.int64))
        self.src_ips = torch.from_numpy(src_ips.astype(np.int64))
        self.hosts = torch.from_numpy(hosts.astype(np.int64))
        self.rule_levels = torch.from_numpy(rule_levels.astype(np.float32))

    def __len__(self) -> int:
        return len(self.event_types)

    def __getitem__(self, idx: int):
        return (
            self.event_types[idx],
            self.src_ips[idx],
            self.hosts[idx],
            self.rule_levels[idx],
        )


class SequenceAutoencoder(nn.Module):
    def __init__(
        self,
        n_event_types: int,
        n_src_ips: int,
        n_hosts: int,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        latent_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.event_embed = nn.Embedding(n_event_types + 2, embed_dim, padding_idx=0)
        self.ip_embed = nn.Embedding(n_src_ips + 2, embed_dim, padding_idx=0)
        self.host_embed = nn.Embedding(n_hosts + 2, embed_dim, padding_idx=0)
        input_dim = embed_dim * 3 + 1  # + rule_level

        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.to_latent = nn.Linear(hidden_dim * 2, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim * 2)

        self.decoder = nn.LSTM(
            hidden_dim * 2,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.event_out = nn.Linear(hidden_dim * 2, n_event_types + 2)
        self.ip_out = nn.Linear(hidden_dim * 2, n_src_ips + 2)
        self.host_out = nn.Linear(hidden_dim * 2, n_hosts + 2)
        self.rule_out = nn.Linear(hidden_dim * 2, 1)

    def _compose_input(
        self,
        event_types: torch.Tensor,
        src_ips: torch.Tensor,
        hosts: torch.Tensor,
        rule_levels: torch.Tensor,
    ) -> torch.Tensor:
        e = self.event_embed(event_types)
        i = self.ip_embed(src_ips)
        h = self.host_embed(hosts)
        r = rule_levels.unsqueeze(-1)
        return torch.cat([e, i, h, r], dim=-1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, _ = self.encoder(x)
        # Use last timestep representation
        last = enc_out[:, -1, :]
        return self.to_latent(last)

    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        hidden = self.from_latent(latent).unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(hidden)
        return dec_out

    def forward(
        self,
        event_types: torch.Tensor,
        src_ips: torch.Tensor,
        hosts: torch.Tensor,
        rule_levels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._compose_input(event_types, src_ips, hosts, rule_levels)
        latent = self.encode(x)
        dec = self.decode(latent, event_types.size(1))
        return (
            self.event_out(dec),
            self.ip_out(dec),
            self.host_out(dec),
            self.rule_out(dec).squeeze(-1),
        )


@dataclass
class SequenceModelConfig:
    embed_dim: int
    hidden_dim: int
    num_layers: int
    latent_dim: int
    dropout: float
    seq_len: int
    threshold: float


class SequenceAnomalyModel:
    def __init__(
        self,
        vocabs: Vocabularies,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        latent_dim: int = 32,
        dropout: float = 0.1,
        device: str | None = None,
    ):
        self.vocabs = vocabs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = SequenceAutoencoder(
            n_event_types=len(vocabs.event_type),
            n_src_ips=len(vocabs.src_ip),
            n_hosts=len(vocabs.host),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            latent_dim=latent_dim,
            dropout=dropout,
        ).to(self.device)
        self.threshold: float = 0.0
        self.seq_len: int = 64
        self.config: SequenceModelConfig | None = None

    def _loss(
        self,
        event_types,
        src_ips,
        hosts,
        rule_levels,
        event_logits,
        ip_logits,
        host_logits,
        rule_pred,
    ) -> torch.Tensor:
        ce = nn.CrossEntropyLoss(ignore_index=0)
        mse = nn.MSELoss()
        loss = (
            ce(event_logits.reshape(-1, event_logits.size(-1)), event_types.reshape(-1))
            + ce(ip_logits.reshape(-1, ip_logits.size(-1)), src_ips.reshape(-1))
            + ce(host_logits.reshape(-1, host_logits.size(-1)), hosts.reshape(-1))
            + mse(rule_pred, rule_levels)
        )
        return loss / 4.0

    def fit(
        self,
        event_types: np.ndarray,
        src_ips: np.ndarray,
        hosts: np.ndarray,
        rule_levels: np.ndarray,
        seq_len: int,
        batch_size: int = 256,
        epochs: int = 20,
        lr: float = 1e-3,
        threshold_percentile: float = 99.0,
    ) -> SequenceModelConfig:
        self.seq_len = seq_len
        dataset = SequenceDataset(event_types, src_ips, hosts, rule_levels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        optim = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.net.train()

        for _ in range(epochs):
            for et, ips, h, rl in loader:
                et, ips, h, rl = et.to(self.device), ips.to(self.device), h.to(self.device), rl.to(self.device)
                optim.zero_grad()
                out = self.net(et, ips, h, rl)
                loss = self._loss(et, ips, h, rl, *out)
                loss.backward()
                optim.step()

        scores = self.reconstruction_scores(event_types, src_ips, hosts, rule_levels)
        self.threshold = float(np.percentile(scores, threshold_percentile)) if len(scores) else 0.0
        self.config = SequenceModelConfig(
            embed_dim=self.net.event_embed.embedding_dim,
            hidden_dim=self.net.encoder.hidden_size,
            num_layers=self.net.encoder.num_layers,
            latent_dim=self.net.to_latent.out_features,
            dropout=0.1,
            seq_len=seq_len,
            threshold=self.threshold,
        )
        return self.config

    @torch.no_grad()
    def reconstruction_scores(
        self,
        event_types: np.ndarray,
        src_ips: np.ndarray,
        hosts: np.ndarray,
        rule_levels: np.ndarray,
        batch_size: int = 512,
    ) -> np.ndarray:
        self.net.eval()
        dataset = SequenceDataset(event_types, src_ips, hosts, rule_levels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        scores: list[float] = []
        ce = nn.CrossEntropyLoss(ignore_index=0, reduction="none")
        mse = nn.MSELoss(reduction="none")

        for et, ips, h, rl in loader:
            et, ips, h, rl = et.to(self.device), ips.to(self.device), h.to(self.device), rl.to(self.device)
            el, il, hl, rp = self.net(et, ips, h, rl)
            # Per-timestep error averaged over sequence
            b, t = et.shape
            et_loss = ce(el.reshape(b * t, -1), et.reshape(b * t)).reshape(b, t)
            ip_loss = ce(il.reshape(b * t, -1), ips.reshape(b * t)).reshape(b, t)
            h_loss = ce(hl.reshape(b * t, -1), h.reshape(b * t)).reshape(b, t)
            rl_loss = mse(rp, rl)
            seq_score = (et_loss + ip_loss + h_loss + rl_loss).mean(dim=1)
            scores.extend(seq_score.cpu().numpy().tolist())

        return np.array(scores, dtype=np.float32)

    def predict_flags(
        self,
        event_types: np.ndarray,
        src_ips: np.ndarray,
        hosts: np.ndarray,
        rule_levels: np.ndarray,
    ) -> np.ndarray:
        scores = self.reconstruction_scores(event_types, src_ips, hosts, rule_levels)
        return scores >= self.threshold

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.vocabs.save(str(directory / "vocabs.json"))
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "threshold": self.threshold,
                "seq_len": self.seq_len,
                "config": self.config.__dict__ if self.config else {},
            },
            directory / "seq_autoencoder.pt",
        )

    @classmethod
    def load(cls, directory: str | Path, device: str | None = None) -> SequenceAnomalyModel:
        directory = Path(directory)
        vocabs = Vocabularies.load(str(directory / "vocabs.json"))
        checkpoint = torch.load(directory / "seq_autoencoder.pt", map_location=device or "cpu", weights_only=False)
        cfg = checkpoint.get("config") or {}
        obj = cls(
            vocabs=vocabs,
            embed_dim=cfg.get("embed_dim", 32),
            hidden_dim=cfg.get("hidden_dim", 128),
            num_layers=cfg.get("num_layers", 2),
            latent_dim=cfg.get("latent_dim", 32),
            dropout=cfg.get("dropout", 0.1),
            device=device,
        )
        obj.net.load_state_dict(checkpoint["state_dict"])
        obj.threshold = float(checkpoint["threshold"])
        obj.seq_len = int(checkpoint["seq_len"])
        if cfg:
            obj.config = SequenceModelConfig(**cfg)
        return obj
