"""Pure post-processing of saved experiment logs and English coursework report scaffolds."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .evaluation import run_config
from .utils import read_csv, read_json, utc_now, write_csv, write_json


def _safe_float(v: Any) -> float | None:
    try:
        value = float(v)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _best_epoch_row(run_dir: Path) -> dict:
    src = run_dir / "results.csv"
    if not src.is_file():
        return {}
    rows = [{k.strip(): v for k, v in r.items()} for r in read_csv(src)]
    if not rows:
        return {}
    metric = "metrics/mAP50-95(B)"
    return max(rows, key=lambda x: _safe_float(x.get(metric)) or -1.0)


def _create_learning_plots(run_dir: Path) -> None:
    """Draw graphs ONLY from saved CSV, with no image loading or GPU use."""
    source = run_dir / "results.csv"
    if not source.is_file():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [{k.strip(): v for k, v in r.items()} for r in read_csv(source)]
    if not rows: return
    epochs = list(range(1, len(rows) + 1))
    charts = run_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    for filename, title, names in [
        ("loss.png", "YOLO loss components (Train / Val)",
         ["train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss", "train/dfl_loss", "val/dfl_loss"]),
        ("detection_metrics.png", "Validation detection metrics", ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]),
    ]:
        present = [k for k in names if k in rows[0]]
        if not present: continue
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for k in present:
            vals = [_safe_float(r.get(k)) for r in rows]
            ax.plot(epochs, [np.nan if x is None else x for x in vals], label=k)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(charts / filename, dpi=150)
        plt.close(fig)


def _summary_for_run(run_dir: Path) -> dict:
    cfg = run_config(run_dir)
    row = _best_epoch_row(run_dir)
    eval_path = run_dir / "evaluation" / "val" / "summary.json"
    val = read_json(eval_path) if eval_path.exists() else None
    status_path = run_dir / "run_status.json"
    status = read_json(status_path) if status_path.is_file() else {}
    layer_path = run_dir / "model_layers.json"
    layers = read_json(layer_path) if layer_path.is_file() else {}
    telemetry_path = run_dir / "logs" / "epoch_telemetry.csv"
    telemetry = read_csv(telemetry_path) if telemetry_path.exists() else []
    peaks = [_safe_float(r.get("peak_reserved_gib")) for r in telemetry]
    peak = max((x for x in peaks if x is not None), default=None)
    mean_seconds = np.mean([v for r in telemetry if (v := _safe_float(r.get("elapsed_seconds"))) is not None]) if telemetry else None
    metrics = val["scalars"] if val is not None else {
        "precision": _safe_float(row.get("metrics/precision(B)")),
        "recall": _safe_float(row.get("metrics/recall(B)")),
        "map50": _safe_float(row.get("metrics/mAP50(B)")),
        "map50_95": _safe_float(row.get("metrics/mAP50-95(B)"))}
    return {"run": str(run_dir), "mode": cfg["training"]["mode"],
            "batch": cfg["training"]["batch"], "epochs_requested": cfg["training"]["epochs"],
            "best_epoch": row.get("epoch", "unknown"), "precision": metrics.get("precision"),
            "recall": metrics.get("recall"), "f1": metrics.get("f1_mean"),
            "map50": metrics.get("map50"), "map50_95": metrics.get("map50_95"),
            "time_sec": status.get("elapsed_seconds"), "mean_epoch_sec": float(mean_seconds) if mean_seconds is not None else None,
            "peak_vram_gib": peak, "trainable_parameters": layers.get("trainable_parameters")}


def compare_runs(paths: list[Path], out: Path) -> Path:
    """Fast CPU-only comparison; the model and dataset are never reloaded."""
    if len(paths) < 2:
        raise ValueError("Comparison needs at least two run directories")
    out.mkdir(parents=True, exist_ok=True)
    rows = [_summary_for_run(p.expanduser().resolve()) for p in paths]
    write_csv(out / "comparison.csv", rows)
    write_json(out / "comparison.json", {"created_at": utc_now(), "runs": rows})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [f"{Path(x['run']).name}\n{x['mode']}" for x in rows]
    vals = [x["map50_95"] if x["map50_95"] is not None else float("nan") for x in rows]
    ax.bar(labels, vals)
    ax.set_ylabel("Validation mAP50-95")
    ax.set_title("Freezing strategy comparison (same dataset manifest required)")
    ax.tick_params(axis="x", labelrotation=10)
    fig.tight_layout()
    fig.savefig(out / "comparison_map.png", dpi=150)
    plt.close(fig)
    # Guard against an unfair comparison: do not silently mix different sample manifests.
    manifest_hashes = set()
    import hashlib
    for p in paths:
        manifest = read_json(p / "dataset" / "manifest.json")
        identity = tuple((split, tuple(entry["image"] for entry in manifest["splits"][split]["files"]))
                         for split in ("train", "val", "test"))
        manifest_hashes.add(hashlib.sha256(repr(identity).encode()).hexdigest())
    note = "Same exact sampled images" if len(manifest_hashes) == 1 else "WARNING: DIFFERENT SAMPLES; freeze results are not a controlled comparison"
    (out / "comparison_notes.md").write_text(f"# Experiment comparison\n\n**Dataset comparability:** {note}.\n\nValidation metrics only. Test must remain held out.\n", encoding="utf-8")
    return out


def _f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "[To be measured]"
    v = _safe_float(value)
    return f"{v:.{digits}f}" if v is not None else str(value)


def generate_report(run_dir: Path) -> Path:
    """Fill only verifiable metadata; leave analysis/claims that require interpretation blank."""
    run_dir = run_dir.expanduser().resolve()
    _create_learning_plots(run_dir)
    cfg = run_config(run_dir)
    manifest = read_json(run_dir / "dataset" / "manifest.json")
    info = _summary_for_run(run_dir)
    evalval = run_dir / "evaluation" / "val" / "summary.json"
    val = read_json(evalval) if evalval.exists() else None
    testfile = run_dir / "evaluation" / "test" / "summary.json"
    test = read_json(testfile) if testfile.exists() else None
    failure = run_dir / "analysis" / "val" / "summary.json"
    failure_info = read_json(failure) if failure.exists() else None
    names = manifest["names"]
    counts = manifest["splits"]
    split_table = "\n".join(f"| {k} | {s['original_count']} | {s['sampled_count']} | {s['fraction_realized']:.3f} |"
                             for k, s in counts.items())
    lines = f"""# X-Plane C172 — YOLO26s Coursework Report (Draft)

> Generated {utc_now()}. All bracketed placeholders require real evidence or author input.
> **Do not treat validation scores as independent test scores.**

## 1. Methodology

### 1.1 Model Selection and Justification (2 marks)

**1.1.1 Selected model.** We selected the pretrained YOLO26s object detector, initialized from `{cfg['model']['weights']}`. Its compatible visual and bounding-box weights were transferred from general-object detection pretraining; classification outputs were adapted to {len(names)} target classes: {', '.join(names)}. Unlike an image-level classifier, YOLO predicts multiple classes and bounding boxes per image.

**1.1.2 Expected advantages.** Transfer learning can reuse edges, textures and higher-level patterns, avoiding random initialization of the entire detector. The YOLO26s model size was selected as a compromise between model capacity and the 16–20 GiB GPU memory budget. **[Add your own reasons/limitations of using one simulator/aircraft here.]**

### 1.2 Data Preparation (2 marks)

**1.2.1 Collection and preprocessing.** Approximately 10,000 RGB PNG screenshots were collected from the X-Plane Cessna 172 at 1280 × 720; the actual original/selected sample counts are below. Existing six-class bounding-box annotations were reused unchanged. No extra resizing/cropping/tiling or geometric augmentation was applied. YOLO may add minimal stride-alignment padding; the RGB input is normalized by the standard loader.

**Actual data collection variation:** [Specify verified camera poses, lighting, gauge readings, and collection procedure].

**Augmentation actually configured:** HSV h={cfg['augmentation']['hsv_h']}, s={cfg['augmentation']['hsv_s']}, v={cfg['augmentation']['hsv_v']}; geometric augmentations disabled.

**1.2.2 Data partitioning.** Original Train/Validation/Test splits were preserved; sampling was independent within each split, using seed {manifest['sampling_seed']}.

| Split | Original images | Experiment images | Realized fraction |
|---|---:|---:|---:|
{split_table}

The exact image list is archived in `dataset/manifest.json`. **[Describe how the original partitions were created and whether near-duplicate temporal frames might span splits.]**

### 1.3 Training and Fine-tuning (2 marks)

**1.3.1 Training procedure.** Training mode `{cfg['training']['mode']}` was used (freeze { {'full': 0, 'backbone_frozen': 11, 'head_only': 23}[cfg['training']['mode']] } top-level modules). The original 80-class detection outputs were adjusted to six classes. The existing trainable portions were optimized and validation run each epoch.

**1.3.2 Hyperparameters and tuning.** YOLO26s, AdamW (or actual optimizer: `{cfg['training']['optimizer']}`), initial LR {cfg['training']['lr0']}, cosine LR={cfg['training']['cos_lr']}, Batch {cfg['training']['batch']}, maximum {cfg['training']['epochs']} epochs, patience {cfg['training']['patience']}, AMP={cfg['training']['amp']}, weight decay {cfg['training']['weight_decay']}, seed {cfg['training']['seed']}. Best validation checkpoint and last checkpoint are retained, with periodic snapshots every {cfg['training']['save_period']} epochs.

**Tuning procedure:** [Describe which freeze settings / learning rates / batch sizes were actually tested and confirm all comparisons used identical samples].

## 2. Model Performance (5 marks)

Object detection uses standard **Precision, Recall, F1, mAP50 and mAP50-95** instead of classification-style accuracy. Higher mAP50-95 indicates better performance under stricter IoU thresholds. ROC is omitted in favor of the standard Precision–Recall curve.

| Metric | Validation | Independent Test |
|---|---:|---:|
| Precision | {_f(info['precision'])} | {_f(test['scalars']['precision']) if test else '[Not executed]'} |
| Recall | {_f(info['recall'])} | {_f(test['scalars']['recall']) if test else '[Not executed]'} |
| Mean F1 | {_f(info['f1'])} | {_f(test['scalars']['f1_mean']) if test else '[Not executed]'} |
| mAP50 | {_f(info['map50'])} | {_f(test['scalars']['map50']) if test else '[Not executed]'} |
| mAP50-95 | {_f(info['map50_95'])} | {_f(test['scalars']['map50_95']) if test else '[Not executed]'} |

**Efficiency:** trainable parameters={_f(info['trainable_parameters'], 0)}; elapsed training sec={_f(info['time_sec'], 1)}; peak CUDA reserved GiB={_f(info['peak_vram_gib'], 2)}. [Explain early stopping and the observed learning curves.]

**Supplemental center error (correct same-class detections only):** Validation mean={_f(failure_info['center_mean_px']) if failure_info else '[Run optional analyze command]'} pixels; P95={_f(failure_info['center_p95_px']) if failure_info else '[Run optional analyze command]'} pixels. Misses and classification errors must be discussed separately.

### 2.1 Figures

- Training/validation Loss: `charts/loss.png` (generated from existing results.csv)
- Validation Precision/Recall/mAP: `charts/detection_metrics.png`
- Native confusion matrix, PR and F1-confidence curves: `evaluation/val/` (after explicit evaluation)
- GT vs predicted cases: `analysis/val/` (after optional analysis)

### 2.2 Results explanation

- **Convergence:** [Discuss epoch trends with evidence.]
- **Generalization:** [Discuss Train vs Val loss and overfitting cautiously.]
- **Per-class difficulties:** [Refer to evaluation/val/per_class.csv and confusion matrix.]
- **Freeze strategy comparison:** [Insert comparison.csv from separate experiments.]
- **Localization:** [Discuss center-point error and remaining misses.]
- **Limitations:** All current images originate from the X-Plane C172. Cross-aircraft or real-cockpit generalization is not established.

## 3. Reproducibility

- Resolved config: `config.resolved.yaml`
- Original/sampled data and class instance counts: `dataset/manifest.json`
- GPU/software versions: `environment.json`
- Training losses and validation scores: `results.csv`
- Trainable/frozen modules: `model_layers.json`
- Training speed and GPU memory: `logs/epoch_telemetry.csv`
- Chosen confidence (validation only): `evaluation/val/selected_confidence.json`
- Best/last/periodic model files: `weights/`

**Reminder:** Numbers and conclusions must be checked before submission; bracketed fields are not fabricated results.
"""
    target = run_dir / "report.md"
    target.write_text(lines, encoding="utf-8")
    return target
