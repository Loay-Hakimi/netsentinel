"""Helpers to synthesise tiny, valid NSL-KDD-format files for hermetic tests.

A raw NSL-KDD row is 43 comma-separated fields: 41 features, the attack label,
and a difficulty score. We generate rows with a learnable signal (attacks send
far more bytes) so a classifier trained on the synthetic set actually separates
the classes, without any network access.
"""

from __future__ import annotations

import os
import random

from netsentinel.data import CATEGORICAL_COLUMNS, FEATURE_COLUMNS

_PROTO = ["tcp", "udp", "icmp"]
_SERVICE = ["http", "private", "domain_u", "smtp", "ftp_data"]
_FLAG = ["SF", "S0", "REJ", "RSTR"]

# A representative label from each category, plus an "unseen" test attack.
_LABELS = {
    "normal": "Normal",
    "neptune": "DoS",
    "satan": "Probe",
    "guess_passwd": "R2L",
    "buffer_overflow": "U2R",
}


def _row(label: str, rng: random.Random) -> list[str]:
    attack = label != "normal"
    values: dict[str, object] = {}
    for col in FEATURE_COLUMNS:
        if col == "protocol_type":
            values[col] = rng.choice(_PROTO)
        elif col == "service":
            values[col] = rng.choice(_SERVICE)
        elif col == "flag":
            values[col] = rng.choice(_FLAG)
        elif col == "src_bytes":
            # Signal: attacks send more bytes.
            values[col] = rng.randint(5000, 9000) if attack else rng.randint(0, 500)
        elif col in {"count", "srv_count", "dst_host_count"}:
            values[col] = rng.randint(0, 255)
        elif col.endswith("_rate"):
            values[col] = round(rng.random(), 2)
        else:
            values[col] = rng.randint(0, 3)
    ordered = [str(values[c]) for c in FEATURE_COLUMNS]
    return ordered + [label, str(rng.randint(0, 21))]


def write_split(path: str, n_per_label: int = 40, seed: int = 0) -> None:
    rng = random.Random(seed)
    lines = []
    for label in _LABELS:
        for _ in range(n_per_label):
            lines.append(",".join(_row(label, rng)))
    rng.shuffle(lines)
    with open(path, "w", newline="") as fh:
        fh.write("\n".join(lines) + "\n")


def make_dataset_dir(directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    write_split(os.path.join(directory, "KDDTrain+.txt"), n_per_label=60, seed=1)
    write_split(os.path.join(directory, "KDDTest+.txt"), n_per_label=20, seed=2)
    return directory


# Sanity: the module and the real schema agree on the categorical columns.
assert set(CATEGORICAL_COLUMNS) <= set(FEATURE_COLUMNS)
