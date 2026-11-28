import json
import os
import pathlib
import sqlite3
import time

import requests
from kafka import KafkaConsumer
from kafka_setup import ensure_topics

DB = os.environ.get("RESULTS_DB", "/data/results.db")
BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092")
WEBHOOK = os.environ.get("ALERT_WEBHOOK_URL", "")
SUMMARY_EVERY = float(os.environ.get("SUMMARY_EVERY", "10"))


def init_db():
    pathlib.Path(DB).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=10)
    con.execute("PRAGMA busy_timeout=10000")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """CREATE TABLE IF NOT EXISTS results (
            id TEXT PRIMARY KEY,
            model_version TEXT,
            amount REAL,
            anomaly_score REAL,
            anomaly_threshold REAL,
            predicted INTEGER,
            actual INTEGER,
            lookup_ms REAL,
            confidence TEXT,
            ts REAL
        )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS ground_truth (
            id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            actual INTEGER NOT NULL,
            PRIMARY KEY (id, model_version)
        )"""
    )
    # Migrate a pre-existing DB (host bind-mount survives `down -v`) that lacks
    # the window/latency columns, so the named INSERT below never hits a missing one.
    existing = {r[1] for r in con.execute("PRAGMA table_info(results)")}
    for col, decl in (
        ("model_version", "TEXT"),
        ("anomaly_score", "REAL"),
        ("anomaly_threshold", "REAL"),
        ("lookup_ms", "REAL"),
        ("confidence", "TEXT"),
    ):
        if col not in existing:
            con.execute(f"ALTER TABLE results ADD COLUMN {col} {decl}")
    con.execute(
        """CREATE TABLE IF NOT EXISTS webhook_outbox (
            id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            next_attempt REAL NOT NULL DEFAULT 0,
            last_error TEXT,
            delivered_at REAL
        )"""
    )
    con.commit()
    return con


def summary(con):
    model_version = con.execute(
        "SELECT model_version FROM results WHERE model_version IS NOT NULL ORDER BY ts DESC LIMIT 1"
    ).fetchone()
    if not model_version:
        return
    row = con.execute(
        """SELECT
            COUNT(*), SUM(predicted=1 AND actual=1),
            SUM(predicted=1 AND actual=0), SUM(predicted=0 AND actual=1)
           FROM results WHERE model_version=?""",
        model_version,
    ).fetchone()
    total, tp, fp, fn = (row[0] or 0, row[1] or 0, row[2] or 0, row[3] or 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    avg_ms = con.execute(
        "SELECT AVG(lookup_ms) FROM results WHERE model_version=?", model_version
    ).fetchone()[0] or 0.0
    print(
        f"[summary] model={model_version[0]} scored={total} TP={tp} FP={fp} FN={fn} "
        f"precision={precision:.3f} recall={recall:.3f} "
        f"qdrant_lookup_avg={avg_ms:.1f}ms",
        flush=True,
    )


def deliver_webhooks(con):
    if not WEBHOOK:
        return
    due = con.execute(
        """SELECT id, payload, attempts FROM webhook_outbox
           WHERE delivered_at IS NULL AND next_attempt <= ?
           ORDER BY next_attempt LIMIT 20""",
        (time.time(),),
    ).fetchall()
    for event_id, payload, attempts in due:
        try:
            response = requests.post(
                WEBHOOK,
                json=json.loads(payload),
                headers={"Idempotency-Key": event_id},
                timeout=3,
            )
            response.raise_for_status()
            con.execute(
                "UPDATE webhook_outbox SET delivered_at=?, last_error=NULL WHERE id=?",
                (time.time(), event_id),
            )
        except requests.RequestException as e:
            retry_at = time.time() + min(2 ** min(attempts, 10), 3600)
            con.execute(
                """UPDATE webhook_outbox
                   SET attempts=attempts+1, next_attempt=?, last_error=? WHERE id=?""",
                (retry_at, str(e)[:1000], event_id),
            )
            print(f"webhook retry scheduled for {event_id}: {e}", flush=True)
        con.commit()


def main():
    ensure_topics(BOOTSTRAP)
    con = init_db()
    consumer = KafkaConsumer(
        "fraud-scored",
        "ground-truth",
        bootstrap_servers=BOOTSTRAP,
        group_id="results-sink",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    last = time.time()
    while True:
        batches = consumer.poll(timeout_ms=1000, max_records=1000)
        processed = False
        for records in batches.values():
            for rec in records:
                processed = True
                r = rec.value
                if rec.topic == "ground-truth":
                    if not r.get("model_version"):
                        continue
                    con.execute(
                        "INSERT OR REPLACE INTO ground_truth VALUES (?,?,?)",
                        (r["id"], r["model_version"], int(r["actual_fraud"])),
                    )
                    con.execute(
                        """UPDATE results SET actual=?
                           WHERE id=? AND model_version=?""",
                        (int(r["actual_fraud"]), r["id"], r["model_version"]),
                    )
                    continue
                if not r.get("model_version"):
                    continue
                actual = con.execute(
                    "SELECT actual FROM ground_truth WHERE id=? AND model_version=?",
                    (r["id"], r["model_version"]),
                ).fetchone()
                inserted = con.execute(
                    """INSERT OR IGNORE INTO results
                       (id, model_version, amount, anomaly_score, anomaly_threshold,
                        actual, predicted, lookup_ms, confidence, ts)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        r["id"],
                        r["model_version"],
                        r["amount"],
                        r["anomaly_score"],
                        r["anomaly_threshold"],
                        actual[0] if actual else None,
                        int(r["predicted_fraud"]),
                        r.get("lookup_ms"),
                        r.get("confidence"),
                        time.time(),
                    ),
                )
                if WEBHOOK and r["predicted_fraud"] and inserted.rowcount == 1:
                    con.execute(
                        "INSERT OR IGNORE INTO webhook_outbox (id, payload) VALUES (?, ?)",
                        (r["id"], json.dumps(r)),
                    )
        if processed:
            con.commit()
            consumer.commit()
        deliver_webhooks(con)
        if time.time() - last >= SUMMARY_EVERY:
            summary(con)
            last = time.time()


if __name__ == "__main__":
    main()
