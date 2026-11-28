import os

from kafka_setup import ensure_topics

if __name__ == "__main__":
    ensure_topics(os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
