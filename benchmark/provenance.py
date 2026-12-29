"""Integrity checks for the files published with the single-circle benchmark."""

import csv
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent
REFERENCE = P / "reference"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file {path}")
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_csv(name):
    with (REFERENCE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_inputs():
    """Verify the public inputs and reference data before a fresh run."""
    checks = json.loads((REFERENCE / "checksums.json").read_text(encoding="utf-8"))
    for name, digest in checks.items():
        verify_file(P / name, digest)
    data = P / "data"
    index = json.loads((data / "formal_index.json").read_text(encoding="utf-8"))
    for name, digest in index.items():
        verify_file(data / name, digest)
