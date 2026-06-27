# Wazuh Anomaly Detection

Unsupervised anomaly detection for Wazuh security events using a **hybrid model**:

- **Isolation Forest** on sliding-window features (failed logins, privilege bursts, IP diversity)
- **BiLSTM sequence autoencoder** (PyTorch) for behavioral access patterns
- **Score fusion** with optional boost from Wazuh rule severity

## Quick start

```bash
bash install.sh          # creates .venv, installs CPU PyTorch + deps
source .venv/bin/activate

# Train on synthetic sample data (no Wazuh cluster required)
python train.py --sample

# Score and show top anomalies
python score.py --sample --top-k 10
```

## Train on live Wazuh data

1. Edit `config.yaml` with your Indexer URL and credentials:

```yaml
opensearch:
  host: "https://wazuh-indexer:9200"
  username: "admin"
  password: "your-password"
  verify_certs: true
  index_pattern: "wazuh-alerts-*"
```

2. Pull and train:

```bash
python train.py --opensearch --refresh
```

Or export alerts to JSONL and train offline:

```bash
python train.py --from-jsonl offline/alerts.jsonl
```

## Score events

```bash
# Cached or sample data
python score.py --top-k 20

# Live pull
python score.py --opensearch --top-k 20

# Write JSON for downstream SIEM enrichment
python score.py --sample --output results.json
```

## API server

```bash
python serve.py
```

Endpoints:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/score/alerts` | Raw Wazuh alert JSON batch |
| POST | `/score/events` | Pre-normalized event records |

Example:

```bash
curl -s http://localhost:8080/score/alerts \
  -H "Content-Type: application/json" \
  -d '{"alerts": [...], "top_k": 10}'
```

## Project layout

```
wazuhai/
├── config.yaml              # Indexer, windows, model hyperparameters
├── train.py                 # End-to-end training
├── score.py                 # CLI scoring
├── serve.py                 # FastAPI service
├── wazuh_anomaly/
│   ├── ingest/              # OpenSearch pull, schema normalization, sample data
│   ├── features/            # Window + sequence feature builders
│   ├── models/              # IF, autoencoder, fusion
│   └── scoring.py           # Production scorer
├── data/                    # Cached events & features (gitignored)
└── artifacts/               # Trained models (gitignored)
```

## Integration with your pipeline

1. **Batch**: Run `score.py --opensearch` on a cron schedule; push `results.json` to your SOAR or enrich Wazuh Indexer documents with `ml.anomaly_score`.
2. **Streaming**: Call `POST /score/alerts` from a log shipper or Wazuh integration module whenever new alerts arrive.
3. **Feedback loop**: Retrain weekly with `train.py --opensearch --refresh`; tune `contamination` and fusion weights in `config.yaml`.

## What gets flagged

Injected sample anomalies include:

- **Brute force**: 25 failed SSH attempts from a rare IP, followed by success and `sudo`
- **Off-hours privilege use**: Admin login + sudo from an unusual IP at night

The fused scorer should rank these windows among the top anomalies.

## Configuration highlights

| Key | Purpose |
|-----|---------|
| `windows.sizes_minutes` | Rolling windows (5m, 1h, 24h) |
| `window_model.contamination` | Expected anomaly rate for Isolation Forest |
| `sequence_model.seq_len` | Events per sequence for the autoencoder |
| `fusion.window_weight` / `sequence_weight` | Balance tabular vs sequence scores |

## Requirements

- Python 3.10+
- PyTorch, PyOD, scikit-learn, FastAPI, opensearch-py

See `requirements.txt` for pinned minimum versions.
