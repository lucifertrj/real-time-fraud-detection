import json
import os
import time

import pandas as pd
from data_split import TEST, split_of
from kafka import KafkaProducer
from kafka_setup import ensure_topics

CSV = os.environ.get("DATA_CSV", "/data/creditcard.csv")
BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092")
TXN_PER_SEC = float(os.environ.get("TXN_PER_SEC", "5"))
CONFIG_PATH = os.environ.get("ANOMALY_CONFIG_PATH", "/data/anomaly_config.json")
VCOLS = [f"V{i}" for i in range(1, 29)]


def main():
    ensure_topics(BOOTSTRAP)
    with open(CONFIG_PATH, encoding="utf-8") as config_file:
        model_version = json.load(config_file)["model_version"]
    # Stream only the disjoint TEST partition — the same random split the seed
    # script used, so these rows were never indexed into Qdrant (no leakage).
    df = pd.read_csv(CSV)
    df = df[df.index.to_series().map(split_of) == TEST]
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
    )
    delay = 1.0 / TXN_PER_SEC if TXN_PER_SEC > 0 else 0.0
    frauds = int(df["Class"].sum())
    print(
        f"streaming held-out TEST rows once at {TXN_PER_SEC}/s; "
        f"rows={len(df):,}; frauds={frauds:,}; "
        f"prevalence={frauds / max(len(df), 1):.4%}; model={model_version}",
        flush=True,
    )
    for index, row in df.iterrows():
        event = {
            "id": f"{model_version}:{index}",
            "model_version": model_version,
            "time": float(row["Time"]),
            "amount": float(row["Amount"]),
            "v": [float(row[column]) for column in VCOLS],
        }
        producer.send("transactions", event)
        producer.send(
            "ground-truth",
            {
                "id": event["id"],
                "model_version": model_version,
                "actual_fraud": int(row["Class"]),
            },
        )
        if index % 50 == 49:
            producer.flush()
        if delay:
            time.sleep(delay)
    producer.flush()
    producer.close()
    print("held-out stream completed", flush=True)


if __name__ == "__main__":
    main()
