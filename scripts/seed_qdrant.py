import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from data_split import CALIBRATION, TRAIN, split_of
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, QueryRequest, VectorParams

CSV = os.environ.get("DATA_CSV", "data/creditcard.csv")
K = int(os.environ.get("KNN_K", "20"))
COLLECTION = os.environ.get("QDRANT_COLLECTION", "transactions")
HOST = os.environ.get("QDRANT_HOST", "localhost")
CONFIG_PATH = Path(os.environ.get("ANOMALY_CONFIG_PATH", "data/anomaly_config.json"))
BATCH = 128
UPSERT_BATCH = 2000
VCOLS = [f"V{i}" for i in range(1, 29)]


def wait_for_qdrant(client, attempts=10, delay=3.0):
    # Give Qdrant a chance to accept connections if seeding runs right after
    # `docker compose up`. Bounded, then re-raise so a dead server fails loudly.
    for attempt in range(1, attempts + 1):
        try:
            client.get_collections()
            return
        except Exception as exc:  # noqa: BLE001 - surface any connect error
            if attempt == attempts:
                raise
            print(f"qdrant not ready ({attempt}/{attempts}): {exc}; retrying in {delay:.0f}s")
            time.sleep(delay)


def mean_knn_distance(points, vector_count):
    return float(np.mean([point.score for point in points[:vector_count]]))


def choose_threshold(scores, labels):
    order = np.argsort(scores)[::-1]
    ordered_scores = scores[order]
    ordered_labels = labels[order].astype(np.int64)
    true_positives = np.cumsum(ordered_labels)
    predicted_positives = np.arange(1, len(scores) + 1)
    false_positives = predicted_positives - true_positives
    total_positives = int(ordered_labels.sum())
    precision = true_positives / predicted_positives
    recall = true_positives / max(total_positives, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    last_of_tie = np.r_[ordered_scores[:-1] != ordered_scores[1:], True]
    candidates = np.flatnonzero(last_of_tie)
    best = candidates[int(np.argmax(f1[candidates]))]
    return float(ordered_scores[best]), float(precision[best]), float(recall[best])


def main():
    # Random (not chronological) split over the FULL dataset so the reference
    # index and the streamed test set come from the same distribution. The three
    # partitions are disjoint, so train/calibration never leak into the test set.
    df = pd.read_csv(CSV)
    partition = df.index.to_series().map(split_of)
    reference = df[partition == TRAIN]
    calibration = df[partition == CALIBRATION]
    normal_reference = reference[reference["Class"] == 0]

    if len(normal_reference) < K or calibration.empty:
        raise ValueError("Need at least K normal reference rows and calibration rows")
    if calibration["Class"].nunique() < 2:
        raise ValueError("Calibration split must contain both normal and fraud rows")

    client = QdrantClient(host=HOST, port=6333, timeout=30)
    wait_for_qdrant(client)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=len(VCOLS), distance=Distance.EUCLID),
    )

    vectors = normal_reference[VCOLS].to_numpy(dtype=np.float32)
    amounts = normal_reference["Amount"].to_numpy()
    times = normal_reference["Time"].to_numpy()
    for start in range(0, len(vectors), UPSERT_BATCH):
        end = start + UPSERT_BATCH
        client.upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=int(row_id),
                    vector=vectors[i].tolist(),
                    payload={
                        "amount": float(amounts[i]),
                        "time": float(times[i]),
                        "reference_class": "legitimate",
                    },
                )
                for i, row_id in enumerate(normal_reference.index[start:end], start)
            ],
        )

    calibration_vectors = calibration[VCOLS].to_numpy(dtype=np.float32)
    calibration_labels = calibration["Class"].to_numpy(dtype=np.int64)
    scores = []
    for start in range(0, len(calibration_vectors), BATCH):
        vectors_batch = calibration_vectors[start : start + BATCH]
        requests = [
            QueryRequest(query=vector.tolist(), limit=K, with_payload=False)
            for vector in vectors_batch
        ]
        responses = client.query_batch_points(COLLECTION, requests=requests)
        scores.extend(
            mean_knn_distance(response.points, K) for response in responses
        )

    threshold, precision, recall = choose_threshold(
        np.asarray(scores, dtype=np.float64), calibration_labels
    )
    model_spec = {
        "reference_rows": int(len(normal_reference)),
        "calibration_rows": int(len(calibration)),
        "calibration_fraud_rate": float(calibration_labels.mean()),
        "k": K,
        "threshold": threshold,
        "validation_precision": precision,
        "validation_recall": recall,
        "score": "mean_euclidean_distance_to_k_legitimate_neighbors",
    }
    model_spec["model_version"] = hashlib.sha256(
        json.dumps(model_spec, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(model_spec, indent=2) + "\n")

    print(
        f"reference={len(normal_reference):,} legitimate points; "
        f"calibration={len(calibration):,} rows at "
        f"{calibration_labels.mean():.4%} fraud; k={K}; "
        f"distance threshold={threshold:.6f}; "
        f"validation precision={precision:.3f}; recall={recall:.3f}; "
        f"model={model_spec['model_version']}"
    )
    print(f"wrote {CONFIG_PATH}")


if __name__ == "__main__":
    main()
