"""Deterministic train / calibration / test split shared by the seed script and
the producer, so the Qdrant reference index and the streamed test set are drawn
from the SAME distribution (a random split) rather than two different time
periods. This removes temporal drift and lets the model generalize, while still
keeping the three partitions disjoint (no leakage).

Both scripts call ``split_of(row_index)`` on the original CSV row index, so they
agree on the partition of every row without sharing a file.
"""

import hashlib

TRAIN = "train"
CALIBRATION = "calibration"
TEST = "test"

# Partition weights, in percent (must sum to 100).
_TRAIN_PCT = 70
_CALIBRATION_PCT = 10
# remaining 20% -> test


def split_of(row_index):
    bucket = int(hashlib.md5(str(row_index).encode("utf-8")).hexdigest(), 16) % 100
    if bucket < _TRAIN_PCT:
        return TRAIN
    if bucket < _TRAIN_PCT + _CALIBRATION_PCT:
        return CALIBRATION
    return TEST
