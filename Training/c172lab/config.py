"""Typed configuration loading and validation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import yaml

MODES = {"full": 0, "backbone_frozen": 11, "head_only": 23}


def resolve_path(value: str, base: Path) -> Path:
    p = Path(value).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise FileNotFoundError(f"Configuration not found: {file}")
    cfg = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping")
    cfg = deepcopy(cfg)
    for key in ("dataset", "sampling", "model", "training", "augmentation", "evaluation", "output"):
        if not isinstance(cfg.get(key), dict):
            raise ValueError(f"Missing configuration section: {key}")
    if cfg["dataset"].get("format", "ndjson") != "ndjson":
        raise ValueError("Only NDJSON is supported; dataset.format must be ndjson")
    for key in ("source_ndjson", "images_dir"):
        cfg["dataset"][key] = str(resolve_path(cfg["dataset"][key], file.parent))
    cfg["output"]["root"] = str(resolve_path(cfg["output"]["root"], file.parent))
    cfg["_config_file"] = str(file)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    s, t, d, a = cfg["sampling"], cfg["training"], cfg["dataset"], cfg["augmentation"]
    if d.get("format", "ndjson") != "ndjson":
        raise ValueError("Only NDJSON datasets are supported")
    if t["mode"] not in MODES:
        raise ValueError(f"training.mode must be one of {list(MODES)}")
    for key in ("train_fraction", "val_fraction", "test_fraction"):
        if not 0 < float(s[key]) <= 1:
            raise ValueError(f"sampling.{key} must be in (0, 1]")
    for key in ("epochs", "batch", "patience", "workers"):
        if key == "workers":
            if int(t[key]) < 0: raise ValueError("workers must be >=0")
        elif key == "patience":
            if int(t[key]) < 0: raise ValueError("patience must be >=0")
        elif int(t[key]) <= 0:
            raise ValueError(f"training.{key} must be >0")
    if int(t.get("close_mosaic", 0)) != 0:
        raise ValueError("training.close_mosaic must be 0 when augmentation.mosaic is disabled")
    if int(t.get("nbs", 64)) <= 0:
        raise ValueError("training.nbs must be positive")
    if int(d["width"]) != 1280 or int(d["height"]) != 720:
        raise ValueError("This project is configured for source RGB PNG 1280x720; do not change the source dimensions")
    if int(t["imgsz"]) != 1280:
        raise ValueError("imgsz must remain 1280 for the fixed full-frame input")
    if not t["rect"]:
        raise ValueError("rect must be true to minimize internal stride padding")
    if t.get("multi_scale", 0):
        raise ValueError("multi_scale must be 0 to avoid dynamic resizing")
    if int(t["save_period"]) == 0 or int(t["save_period"]) < -1:
        raise ValueError("save_period must be -1 or >=1")
    for key in ("degrees", "translate", "scale", "shear", "perspective", "fliplr", "flipud", "mosaic", "mixup", "cutmix"):
        if float(a.get(key, 0)) != 0:
            raise ValueError(f"Geometric or image mixing augmentation {key} must remain 0")
    extra = a.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("augmentation.extra must be a mapping")
    for option in ("brightness_contrast", "gaussian_blur", "gaussian_noise", "jpeg_compression"):
        if not 0 <= float(extra.get(option, 0.0)) <= 1:
            raise ValueError(f"augmentation.extra.{option} must be in [0,1]")
    if "sampling_seed" not in s:
        raise ValueError("sampling_seed is required")
    if int(cfg["evaluation"]["failure_max_per_category"]) < 0:
        raise ValueError("failure_max_per_category must be >=0")
