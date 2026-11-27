"""Shared filesystem, telemetry and serialization helpers."""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_native(value: Any) -> Any:
    """Convert numpy/torch scalar-like data to JSON-safe native values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(x) for x in value]
    if hasattr(value, "tolist"):
        return to_native(value.tolist())
    if hasattr(value, "item"):
        return to_native(value.item())
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), -float("inf")) else None
    return value


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids truncated experiment metadata after interruption.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as fh:
        json.dump(to_native(data), fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
        tmp = Path(fh.name)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: to_native(v) for k, v in row.items()} for row in rows])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"created_at": utc_now(), "python": sys.version, "platform": platform.platform()}
    try:
        import torch
        info.update({"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                     "cuda_version": torch.version.cuda})
        if torch.cuda.is_available():
            info["gpu"] = [{"name": torch.cuda.get_device_name(i),
                            "total_vram_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 3)}
                           for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        info["ultralytics"] = "not installed"
    return info


def require_ultralytics():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError as e:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -r requirements.txt") from e
