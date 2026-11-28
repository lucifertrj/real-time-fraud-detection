import time

from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import NoBrokersAvailable, TopicAlreadyExistsError

TOPICS = ["transactions", "fraud-scored", "ground-truth"]


def ensure_topics(bootstrap):
    while True:
        try:
            admin = KafkaAdminClient(bootstrap_servers=bootstrap)
            break
        except NoBrokersAvailable:
            print("waiting for kafka ...", flush=True)
            time.sleep(2)
    for name in TOPICS:
        try:
            admin.create_topics(
                [NewTopic(name, num_partitions=2, replication_factor=1)]
            )
            print(f"created topic '{name}'", flush=True)
        except TopicAlreadyExistsError:
            pass
    admin.close()
