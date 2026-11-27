"""Separate standard YOLO validation/test; no extra Train metrics during model training."""
from __future__ import annotations

from pathlib import Path
import math
import yaml

import numpy as np

from .utils import read_json, require_ultralytics, utc_now, write_csv, write_json
from .direct_loader import ultralytics_components


def run_config(run_dir: Path) -> dict:
    path = run_dir / "config.resolved.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Run config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_split(split: str, confirm_final_test: bool = False, allow_train: bool = False) -> None:
    if split not in ("val", "test", "train"):
        raise ValueError("split must be val, test or train")
    if split == "test" and not confirm_final_test:
        raise ValueError("TEST is locked against accidental tuning; supply --confirm-final-test")
    if split == "train" and not allow_train:
        raise ValueError("Train metrics are deliberately OFF by default. Supply --allow-train-metrics explicitly.")


def choose_confidence_from_curves(metrics) -> dict | None:
    """Reuse the validator's existing F1 vs confidence arrays; no extra model inference."""
    try:
        # Official Ultralytics Metric.curves_results[1]: [px, f1_curve, 'Confidence', 'F1']
        curves = metrics.curves_results
        x, y = np.asarray(curves[1][0]), np.asarray(curves[1][1])
        if x.ndim != 1 or not x.size or y.size == 0:
            return None
        if y.ndim == 1:
            avg = y
        elif y.shape[-1] == x.size:
            avg = np.nanmean(y, axis=0)
        elif y.shape[0] == x.size:
            avg = np.nanmean(y, axis=1)
        else:
            return None
        index = int(np.nanargmax(avg))
        return {"confidence": float(x[index]), "mean_f1_at_threshold": float(avg[index]),
                "source": "Ultralytics validation F1-confidence curve; no additional inference",
                "note": "Threshold is optimized on validation only. Do not tune it against Test."}
    except (AttributeError, IndexError, ValueError, TypeError, FloatingPointError):
        return None


def evaluate(run_dir: Path, split: str = "val", checkpoint: str = "best.pt",
             confirm_final_test: bool = False, allow_train: bool = False, plots: bool | None = None) -> Path:
    """Run standalone native evaluator; permitted only on explicit command."""
    run_dir = run_dir.expanduser().resolve()
    validate_split(split, confirm_final_test, allow_train)
    config = run_config(run_dir)
    ckpt = Path(checkpoint)
    if not ckpt.is_absolute() and ckpt.parent == Path("."):
        ckpt = run_dir / "weights" / ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    data_yaml = run_dir / "dataset" / "loader.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing sampled dataset definition: {data_yaml}")
    YOLO = require_ultralytics()
    model = YOLO(str(ckpt))
    settings = config["evaluation"]
    make_plots = bool(settings["plots"]) if plots is None else plots
    # Native validator computes P/R/mAP, confusion matrix, PR curve and F1 curve.
    # No custom passes are made over the images here.
    _, _, Validator = ultralytics_components()
    results = model.val(data=str(data_yaml), split=split, validator=Validator,
                    imgsz=int(config["training"]["imgsz"]), rect=True,
                    batch=int(config["training"]["batch"]),
                    device=config["training"]["device"],
                    conf=float(settings["val_conf"]), iou=float(settings["nms_iou"]),
                    plots=make_plots, project=str(run_dir / "evaluation"),
                    name=split, exist_ok=True)
    dst = run_dir / "evaluation" / split
    dst.mkdir(parents=True, exist_ok=True)
    box = results.box
    standard = {k: float(v) for k, v in results.results_dict.items()
                if isinstance(v, (int, float, np.integer, np.floating))}
    scalar = {"precision": float(box.mp), "recall": float(box.mr),
              "map50": float(box.map50), "map75": float(box.map75),
              "map50_95": float(box.map),
              "f1_mean": float(np.mean(box.f1)) if len(box.f1) else None}
    records = results.summary(normalize=True, decimals=6)
    write_csv(dst / "per_class.csv", records)
    chosen = choose_confidence_from_curves(results) if bool(settings.get("select_confidence", True)) and split == "val" else None
    if chosen:
        write_json(dst / "selected_confidence.json", chosen)
    summary = {"evaluated_at": utc_now(), "split": split, "checkpoint": str(ckpt),
               "standard_metrics": standard, "scalars": scalar,
               "per_class": records, "selected_confidence": chosen,
               "note": "Ultralytics native detection metrics; these are not classification accuracy."}
    write_json(dst / "summary.json", summary)
    print(f"{split} metrics saved: {dst / 'summary.json'}")
    return dst
