# Real-Time Fraud Detection with Qdrant + Apache Flink

Detect unusual credit-card transactions using a k-nearest-neighbour anomaly score. Qdrant stores only legitimate reference transactions; Flink compares each incoming transaction with that reference and emits an alert when its mean distance to the nearest neighbours exceeds a validation-calibrated threshold.

**Dataset:** [ULB Credit-Card Fraud](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection)
— 284,807 real European card transactions (492 fraud). Each row has 28 PCA features
(`V1..V28`) plus `Amount`, `Time`, `Class`. The 28 PCA features are used directly as
the similarity vector.

## How it works

- **Qdrant** is the vector search engine, it holds the 70% legitimate reference transactions (130K+) as 28-dimensional vectors and answers each incoming transaction's k-nearest-neighbour query, returning the distances used to compute the anomaly score.
- **Apache Flink** is the streaming engine: it consumes transactions from Kafka, queries Qdrant per event, averages the nearest-neighbour distances, and emits a fraud alert whenever that mean distance exceeds the calibrated threshold.

```
creditcard.csv
   │  random 70% legit (index)      disjoint 20% (streamed test)
   ▼                                        ▼
Qdrant ──► Flink anomaly scorer ◄── Kafka "transactions" ◄── scheduled-producer
(normal    │                         (features only)          │
reference) │                                                  └──► Kafka "ground-truth"
           ▼                                                                │
    Kafka "fraud-scored" ──► results-sink ◄────────────────────────────────┘
                              │
                              ▼
                    SQLite ──► Streamlit UI
```

The dataset is split into three disjoint partitions so the reference index and the streamed test set come from the same distribution and the model generalizes (rather than being tested across a time gap): 

- 70% supplies legitimate reference points,
- 10% is a calibration slice whose known labels select the distance threshold by maximum F1, 
- and the remaining disjoint 20% is streamed once as the held-out test set at the dataset's original class prevalence. 

Ground-truth labels travel on a separate Kafka topic directly to the evaluation sink; Flink never receives labels. The
calibration slice is not reported as test performance. 

## Stack (all in Docker)

| Service | Image | Port |
|---|---|---|
| Qdrant | `qdrant/qdrant:v1.12.4` | 6333 |
| Kafka (KRaft, single node) | `apache/kafka:3.8.0` | 9092 |
| Flink JobManager + TaskManager (PyFlink + qdrant-client baked in) | built from `Dockerfile.flink` | 8081 |

## Setup guide

> When replacing the previous model, stop its producer and cancel any running Flink job before reseeding. Reseeding replaces the Qdrant collection.

```bash
docker compose stop producer
docker compose exec jobmanager flink list
docker compose exec jobmanager flink cancel <job-id>
```

Run the cancel command only for an old running job shown by `flink list`.

```bash
uv sync   

# 1. load the data
./scripts/download_data.sh

# 2. start infrastructure producer is held back until the calibrated model and Flink job are ready
docker compose up -d --build qdrant kafka jobmanager taskmanager results-sink

# 3. build the legitimate reference index and calibrate its anomaly threshold
uv run scripts/seed_qdrant.py

# 4. submit Flink before starting the producer so it begins at the stream's first row
docker compose exec jobmanager flink run -d --python /opt/flink/usrlib/fraud_job.py

# 5. start the one-pass, original-prevalence held-out stream
docker compose --profile stream up -d producer

# 6. launch the UI
uv run streamlit run app/streamlit_app.py
```

- Flink dashboard: http://localhost:8081
- Qdrant dashboard: http://localhost:6333/dashboard
- Demo UI: http://localhost:8501

## Troubleshooting

**Flink job won't start — `Failed to create directory for shared state:
file:/opt/flink/checkpoints/.../shared`.** The checkpoint volume is owned by `root`
but Flink runs as the `flink` user. The image now creates that directory with the
right ownership, so rebuilding fixes a fresh start:

```bash
docker compose up -d --build jobmanager taskmanager
```

If an old root-owned volume is still mounted (created before the fix), chown it in
place — no rebuild, no data loss — then resubmit the job:

```bash
docker compose exec jobmanager chown -R flink:flink /opt/flink/checkpoints
docker compose exec jobmanager flink run -d --python /opt/flink/usrlib/fraud_job.py
```

## Shut down

```bash
docker compose down        # keep data + checkpoints
docker compose down -v     # also wipe Qdrant + checkpoints (re-seed on next start)
```
