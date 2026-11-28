import json
import os
import time

from pyflink.common import Types, WatermarkStrategy
from pyflink.common.restart_strategy import RestartStrategies
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    DeliveryGuarantee,
    KafkaOffsetsInitializer,
    KafkaRecordSerializationSchema,
    KafkaSink,
    KafkaSource,
)
from pyflink.datastream.functions import MapFunction
from qdrant_client import QdrantClient


def percentile(sorted_values, quantile):
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(quantile * len(sorted_values)))
    return sorted_values[index]


class FraudScorer(MapFunction):
    def open(self, runtime_context):
        config_path = os.environ.get("ANOMALY_CONFIG_PATH", "/data/anomaly_config.json")
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
        self.collection = os.environ.get("QDRANT_COLLECTION", "transactions")
        self.k = int(config["k"])
        self.threshold = float(config["threshold"])
        self.model_version = config["model_version"]
        # Explicit per-request timeout (the client default is 5s). Kept generous
        # so a transiently slow Qdrant throttles the stream rather than failing
        # the query and tripping the job's restart strategy.
        self.client = QdrantClient(
            host=os.environ.get("QDRANT_HOST", "qdrant"), port=6333, timeout=30
        )
        self._wait_for_qdrant()
        self.latencies = []

    def _wait_for_qdrant(self, attempts=10, delay=3.0):
        # qdrant-client has no built-in connection retry, and a subtask can open()
        # before Qdrant finishes starting. Probe connectivity with a lightweight
        # call (not the collection, so startup isn't coupled to seeding), then let
        # the job's fixed-delay restart strategy be the outer safety net.
        for attempt in range(1, attempts + 1):
            try:
                self.client.get_collections()
                return
            except Exception as exc:  # noqa: BLE001 - surface any connect error
                if attempt == attempts:
                    raise
                print(
                    f"[qdrant-connect] not ready (attempt {attempt}/{attempts}): "
                    f"{exc}; retrying in {delay:.0f}s"
                )
                time.sleep(delay)

    def _log_latency(self, lookup_ms):
        self.latencies.append(lookup_ms)
        if len(self.latencies) == 200:
            values = sorted(self.latencies)
            print(
                f"[qdrant-latency] n={len(values)} "
                f"p50={percentile(values, 0.50):.1f}ms "
                f"p99={percentile(values, 0.99):.1f}ms "
                f"max={values[-1]:.1f}ms"
            )
            self.latencies = []

    def map(self, value):
        txn = json.loads(value)
        started = time.perf_counter()
        neighbors = self.client.query_points(
            collection_name=self.collection,
            query=txn["v"],
            limit=self.k,
            with_payload=False,
        ).points
        lookup_ms = (time.perf_counter() - started) * 1000.0
        self._log_latency(lookup_ms)
        anomaly_score = (
            sum(point.score for point in neighbors) / len(neighbors)
            if neighbors
            else 0.0
        )
        predicted = bool(neighbors) and anomaly_score >= self.threshold
        return json.dumps(
            {
                "id": txn["id"],
                "model_version": self.model_version,
                "amount": txn["amount"],
                "anomaly_score": round(anomaly_score, 6),
                "anomaly_threshold": self.threshold,
                "predicted_fraud": predicted,
                "lookup_ms": round(lookup_ms, 2),
                "confidence": "high" if anomaly_score >= self.threshold * 1.5 else "medium" if predicted else "low",
            }
        )


def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(2)
    env.enable_checkpointing(30_000)
    env.get_checkpoint_config().set_min_pause_between_checkpoints(10_000)
    env.get_checkpoint_config().set_checkpoint_timeout(120_000)
    env.set_restart_strategy(RestartStrategies.fixed_delay_restart(3, 10_000))
    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092"))
        .set_topics("transactions")
        .set_group_id("flink-fraud")
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )
    sink = (
        KafkaSink.builder()
        .set_bootstrap_servers(os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092"))
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic("fraud-scored")
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .set_delivery_guarantee(DeliveryGuarantee.AT_LEAST_ONCE)
        .build()
    )
    stream = env.from_source(
        source, WatermarkStrategy.no_watermarks(), "transactions-source"
    )
    stream.map(FraudScorer(), output_type=Types.STRING()).sink_to(sink)
    env.execute("fraud-detection")


if __name__ == "__main__":
    main()
