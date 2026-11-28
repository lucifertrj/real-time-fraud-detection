import json
import os
import sqlite3
import time

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "transactions")
DB = os.environ.get("RESULTS_DB", "data/results.db")
MODEL_CONFIG_PATH = os.environ.get("ANOMALY_CONFIG_PATH", "data/anomaly_config.json")
st.set_page_config(page_title="Flink + Qdrant Fraud Detection", layout="wide")


@st.cache_resource
def qdrant():
    return QdrantClient(host=QDRANT_HOST, port=6333)


def model_config():
    if not os.path.exists(MODEL_CONFIG_PATH):
        return {}
    with open(MODEL_CONFIG_PATH, encoding="utf-8") as config_file:
        return json.load(config_file)


def read_results(version):
    if not os.path.exists(DB) or not version:
        return {"status": "waiting"}
    con = None
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5)
        total, tp, fp, fn = con.execute(
            """SELECT COUNT(*),
                      SUM(predicted=1 AND actual=1),
                      SUM(predicted=1 AND actual=0),
                      SUM(predicted=0 AND actual=1)
               FROM results WHERE model_version=? AND anomaly_score IS NOT NULL""",
            (version,),
        ).fetchone()
        now = time.time()
        per_min = con.execute(
            """SELECT COUNT(*) FROM results
               WHERE model_version=? AND anomaly_score IS NOT NULL AND ts>=?""",
            (version, now - 60),
        ).fetchone()[0]
        last_ts = con.execute(
            "SELECT MAX(ts) FROM results WHERE model_version=?", (version,)
        ).fetchone()[0]
        avg_ms = con.execute(
            """SELECT AVG(lookup_ms) FROM results
               WHERE model_version=? AND ts>=?""",
            (version, now - 60),
        ).fetchone()[0]
        flagged, pending = con.execute(
            """SELECT SUM(predicted=1), SUM(actual IS NULL)
               FROM results WHERE model_version=? AND anomaly_score IS NOT NULL""",
            (version,),
        ).fetchone()
        alerts = con.execute(
            """SELECT id, amount, anomaly_score, confidence, actual, ts
               FROM results WHERE model_version=? AND predicted=1
               ORDER BY (actual=1) DESC, ts DESC LIMIT 15""",
            (version,),
        ).fetchall()
        recent = con.execute(
            """SELECT id, amount, anomaly_score, predicted, actual, ts
               FROM results WHERE model_version=? AND anomaly_score IS NOT NULL
               ORDER BY ts DESC""",
            (version,),
        ).fetchall()
    except sqlite3.Error as error:
        return {"status": "error", "detail": str(error)}
    finally:
        if con is not None:
            con.close()
    return {
        "status": "ok",
        "total": total or 0,
        "flagged": flagged or 0,
        "tp": tp or 0,
        "fp": fp or 0,
        "fn": fn or 0,
        "per_min": per_min or 0,
        "last_ts": last_ts,
        "avg_ms": avg_ms or 0.0,
        "alerts": alerts,
        "recent": recent,
        "now": now,
    }


def relative_time(timestamp, now):
    if timestamp is None:
        return "—"
    seconds = max(0, int(now - timestamp))
    if seconds < 2:
        return "just now"
    if seconds < 60:
        return f"{seconds}s ago"
    return f"{seconds // 60}m ago"


st.title("Fraud Detection")


@st.fragment(run_every="2s")
def live_panel():
    config = model_config()
    version = config.get("model_version")
    try:
        reference_count = qdrant().count(COLLECTION).count
        st.success(
            f"Online · Qdrant reference has {reference_count:,} legitimate transactions",
            icon="🟢",
        )
    except Exception:
        st.error("Scoring service is unavailable.", icon="🔴")

    data = read_results(version)
    if data["status"] == "waiting":
        st.info(
            "Waiting for the calibrated model and scored transactions. Seed Qdrant, "
            "submit the Flink job, then start the producer."
        )
        return
    if data["status"] == "error":
        st.error(f"Cannot read scored results: {data['detail']}")
        return

    total = data["total"]
    flagged = data["flagged"]
    passed = total - flagged
    alert_count = data["tp"] + data["fp"]
    precision = data["tp"] / alert_count if alert_count else None
    recall_denominator = data["tp"] + data["fn"]
    recall = data["tp"] / recall_denominator if recall_denominator else None
    columns = st.columns(4)
    columns[0].metric("Transactions scored", f"{total:,}")
    columns[1].metric("Flagged as fraud", f"{flagged:,}")
    columns[2].metric(
        "Observed precision",
        "—" if precision is None else f"{precision:.2%}",
        "no alerts yet" if not alert_count else f"{data['tp']}/{alert_count} flags were real",
    )
    columns[3].metric(
        "Recall",
        "—" if recall is None else f"{recall:.2%}",
        f"{data['tp']}/{recall_denominator} frauds caught",
    )
    # Reconciliation so every number traces back to the total (prediction-based,
    # so it always adds up regardless of how many labels have joined yet).
    st.caption(
        f"{total:,} scored = {passed:,} passed as legit + {flagged:,} flagged. "
        f"Of flagged (labelled so far): {data['tp']} real fraud, {data['fp']} false alarm. "
        f"Known frauds: {recall_denominator} ({data['tp']} caught, {data['fn']} missed)."
    )

    def status(predicted, actual):
        # Full confusion matrix. A correctly-passed legit txn is a true negative
        # ("legit"), NOT a false alarm. Rows whose label has not joined yet return
        # None and are left out of the tables.
        if actual is None:
            return None
        if predicted == 1 and actual == 1:
            return "🔴 fraud"
        if predicted == 1 and actual == 0:
            return "🟡 false alarm"
        if predicted == 0 and actual == 1:
            return "🟠 missed fraud"
        return "🟢 legit"

    st.subheader("Recent fraud alerts")
    if data["alerts"]:
        alerts = pd.DataFrame(
            data["alerts"],
            columns=["id", "amount", "anomaly_score", "confidence", "actual", "ts"],
        )
        alerts["status"] = alerts["actual"].map(lambda actual: status(1, actual))
        alerts = alerts[alerts["status"].notna()]
    if data["alerts"] and not alerts.empty:
        alerts["time"] = alerts["ts"].map(lambda value: relative_time(value, data["now"]))
        alerts["transaction"] = alerts["id"].str.slice(0, 20)
        alerts["amount"] = alerts["amount"].map(lambda value: f"${value:,.2f}")
        alerts["distance"] = alerts["anomaly_score"].map(lambda value: f"{value:.4f}")
        st.dataframe(
            alerts[["time", "transaction", "amount", "distance", "status"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No confirmed alerts yet.")

    st.subheader("All transactions")
    if data["recent"]:
        recent = pd.DataFrame(
            data["recent"],
            columns=["id", "amount", "anomaly_score", "predicted", "actual", "ts"],
        )
        recent["status"] = [
            status(predicted, actual)
            for predicted, actual in zip(recent["predicted"], recent["actual"])
        ]
        recent = recent[recent["status"].notna()]
    if data["recent"] and not recent.empty:
        recent["time"] = recent["ts"].map(lambda value: relative_time(value, data["now"]))
        recent["transaction"] = recent["id"].str.slice(0, 20)
        recent["amount"] = recent["amount"].map(lambda value: f"${value:,.2f}")
        recent["distance"] = recent["anomaly_score"].map(lambda value: f"{value:.4f}")
        choices = ["All", "🔴 fraud", "🟡 false alarm", "🟠 missed fraud", "🟢 legit"]
        selected = st.selectbox("Filter", choices, key="txn_filter")
        view = recent if selected == "All" else recent[recent["status"] == selected]
        st.caption(
            f"Showing {len(view):,} of {len(recent):,} labelled transactions (newest first)"
        )
        st.dataframe(
            view[["time", "transaction", "amount", "distance", "status"]],
            use_container_width=True,
            hide_index=True,
            height=420,
        )
    else:
        st.info("No transactions scored yet.")


live_panel()
