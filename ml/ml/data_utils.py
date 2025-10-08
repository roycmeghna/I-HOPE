import csv
import math
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Dataset:
    features: List[List[float]]
    targets: List[float]


def read_csv_dataset(path: str, has_header: bool = True, target_col: int = -1) -> Dataset:
    rows: List[List[float]] = []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader):
            if idx == 0 and has_header:
                continue
            if not row:
                continue
            values = [float(x) for x in row]
            rows.append(values)

    if not rows:
        return Dataset(features=[], targets=[])

    num_cols = len(rows[0])
    if target_col < 0:
        target_idx = num_cols + target_col
    else:
        target_idx = target_col

    features: List[List[float]] = []
    targets: List[float] = []
    for r in rows:
        targets.append(r[target_idx])
        features.append([r[c] for c in range(num_cols) if c != target_idx])

    return Dataset(features=features, targets=targets)


def train_test_split(
    features: List[List[float]],
    targets: List[float],
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[List[float]], List[List[float]], List[float], List[float]]:
    assert 0 < test_size < 1, "test_size must be in (0,1)"
    assert len(features) == len(targets), "features and targets length mismatch"

    rng = random.Random(seed)
    indices = list(range(len(features)))
    rng.shuffle(indices)
    split = int(math.floor((1.0 - test_size) * len(indices)))
    train_idx = indices[:split]
    test_idx = indices[split:]

    X_train = [features[i] for i in train_idx]
    X_test = [features[i] for i in test_idx]
    y_train = [targets[i] for i in train_idx]
    y_test = [targets[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def add_bias_term(features: List[List[float]]) -> List[List[float]]:
    return [[1.0] + row for row in features]
