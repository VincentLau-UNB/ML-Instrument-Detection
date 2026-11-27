"""Dataset entry point: local NDJSON sampling only; custom Ultralytics Dataset parses labels in memory."""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import TypeVar

T = TypeVar('T')


def stable_sample(items: list[T], fraction: float, seed: int, split: str) -> list[T]:
    """Independent reproducible draw per original split, maintaining original order."""
    digest = hashlib.sha256(split.encode('ascii')).digest()
    salt = int.from_bytes(digest[:8], 'big')
    rng = random.Random(int(seed) ^ salt)
    count = min(len(items), max(1, math.ceil(len(items) * fraction)))
    indices = set(rng.sample(range(len(items)), count))
    return [item for i, item in enumerate(items) if i in indices]


def prepare_dataset(cfg: dict, run_dir: Path, reuse_manifest: Path | None = None) -> dict:
    from .ndjson_data import prepare_ndjson_dataset
    return prepare_ndjson_dataset(cfg, run_dir, reuse_manifest)
