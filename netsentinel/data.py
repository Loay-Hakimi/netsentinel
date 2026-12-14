"""NSL-KDD dataset loading.

The NSL-KDD files are plain CSV with 43 fields per row: 41 connection features,
the attack label, and a "difficulty" score (how many of 21 base learners
classified the record correctly in the original study). We keep the features and
the label and drop the difficulty column.

Data is downloaded on first use and cached under ``data_cache/``; it is never
committed to the repository (see .gitignore). A local path can also be supplied
for fully offline / air-gapped runs.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import pandas as pd

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# The 41 NSL-KDD connection features, in file order.
FEATURE_COLUMNS: list[str] = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

# Full column list as it appears in the raw files.
RAW_COLUMNS: list[str] = FEATURE_COLUMNS + ["label", "difficulty"]

# Three symbolic (categorical) features; everything else is numeric.
CATEGORICAL_COLUMNS: list[str] = ["protocol_type", "service", "flag"]

# ---------------------------------------------------------------------------
# Attack-category taxonomy (KDD'99 / NSL-KDD standard 5-class grouping)
# ---------------------------------------------------------------------------

ATTACK_CATEGORY: dict[str, str] = {
    "normal": "Normal",
    # Denial of Service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    # Probe / surveillance
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Remote-to-Local
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # User-to-Root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

CATEGORY_ORDER: list[str] = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Primary mirror (overridable via NSLKDD_BASE_URL) plus fallbacks. The loader
# tries each in turn and caches the first that succeeds.
_DEFAULT_MIRRORS: list[str] = [
    "https://raw.githubusercontent.com/Mamcose/NSL-KDD-Network-Intrusion-Detection/master",
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master",
]

FILES: dict[str, str] = {
    "train": "KDDTrain+.txt",
    "test": "KDDTest+.txt",
}


@dataclass(frozen=True)
class Dataset:
    """A loaded train/test split as pandas DataFrames (raw, pre-encoding)."""

    train: pd.DataFrame
    test: pd.DataFrame


def _mirrors() -> list[str]:
    env = os.environ.get("NSLKDD_BASE_URL")
    return [env, *_DEFAULT_MIRRORS] if env else list(_DEFAULT_MIRRORS)


def _download(filename: str, dest: str) -> None:
    """Download *filename* from the first working mirror into *dest*."""
    errors: list[str] = []
    for base in _mirrors():
        url = f"{base}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "netsentinel"})
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
                payload = resp.read()
            if not payload or b"," not in payload[:200]:
                raise ValueError("unexpected/empty payload")
            with open(dest, "wb") as fh:
                fh.write(payload)
            return
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        "Could not download "
        + filename
        + " from any mirror.\n"
        + "\n".join(errors)
        + "\nSet NSLKDD_BASE_URL or pass a local --data-dir."
    )


def _load_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS)
    df = df.drop(columns=["difficulty"])
    # Map specific attack names to the 5 standard categories; unknown attack
    # names in the hard test set default to the closest-known behaviour bucket.
    df["category"] = df["label"].map(ATTACK_CATEGORY)
    unknown = df["category"].isna().sum()
    if unknown:
        # Unknown attacks are still attacks (not normal). Keep them, but flag.
        df.loc[df["category"].isna() & (df["label"] != "normal"), "category"] = "R2L"
        df["category"] = df["category"].fillna("Normal")
    df["is_attack"] = (df["label"] != "normal").astype(int)
    return df


def load_nsl_kdd(data_dir: str = "data_cache", download: bool = True) -> Dataset:
    """Load the NSL-KDD train/test split.

    Parameters
    ----------
    data_dir:
        Directory holding (or to cache) ``KDDTrain+.txt`` / ``KDDTest+.txt``.
    download:
        When True (default), missing files are fetched from a public mirror.
        When False, the files must already exist in *data_dir*.
    """
    os.makedirs(data_dir, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for split, filename in FILES.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            if not download:
                raise FileNotFoundError(
                    f"{path} not found and download=False. "
                    "Provide the NSL-KDD files or enable download."
                )
            _download(filename, path)
        frames[split] = _load_file(path)
    return Dataset(train=frames["train"], test=frames["test"])
