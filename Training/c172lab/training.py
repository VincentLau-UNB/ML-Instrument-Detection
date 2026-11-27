"""Ultralytics-native training with verified freeze boundaries, checkpoints and low-cost logging."""
from __future__ import annotations

import csv
import logging
from contextlib import contextmanager
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .config import MODES
from .data import prepare_dataset
from .direct_loader import ultralytics_components
from .utils import environment_info, require_ultralytics, utc_now, write_json


def _run_name(mode: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{mode}"


def _base_model(trainer: Any):
    model = trainer.model
    if hasattr(model, "module"):
        model = model.module
    return model


def _modules(trainer: Any):
    model = _base_model(trainer)
    modules = getattr(model, "model", None)
    if modules is None:
        raise RuntimeError("Could not locate Ultralytics model.model modules")
    return modules


def _verify_model(trainer: Any, expected_nclasses: int, freeze_n: int, path: Path) -> None:
    modules = _modules(trainer)
    if len(modules) != 24 or type(modules[23]).__name__ != "Detect":
        raise RuntimeError(f"Expected a 24-module YOLO26 detector (Detect at 23), got {len(modules)} layers and {type(modules[-1]).__name__}. Refusing unsafe freeze indices.")
    if getattr(modules[23], "nc", None) != expected_nclasses:
        raise RuntimeError(f"Model Detect.nc must be {expected_nclasses}, got {getattr(modules[23], 'nc', None)}")
    rows = []
    for i, module in enumerate(modules):
        parameters = list(module.parameters())
        total = sum(p.numel() for p in parameters)
        trainable = sum(p.numel() for p in parameters if p.requires_grad)
        if i < freeze_n and trainable:
            raise RuntimeError(f"Layer {i} is expected to be frozen but has {trainable} trainable parameters")
        rows.append({"index": i, "type": type(module).__name__,
                     "region": "backbone" if i <= 10 else "neck" if i <= 22 else "head",
                     "total_parameters": total, "trainable_parameters": trainable})
    summary = {"checked_at": utc_now(), "expected_classes": expected_nclasses, "freeze_count": freeze_n,
               "total_parameters": sum(x["total_parameters"] for x in rows),
               "trainable_parameters": sum(x["trainable_parameters"] for x in rows),
               "layers": rows}
    if not summary["trainable_parameters"]:
        raise RuntimeError("No trainable parameters remain: this run cannot learn")
    write_json(path, summary)


def _set_frozen_bn_eval(trainer: Any, freeze_n: int) -> None:
    """Prevent running mean/variance updates in frozen modules (not just frozen weights)."""
    if freeze_n <= 0:
        return
    from torch.nn.modules.batchnorm import _BatchNorm
    for module in list(_modules(trainer))[:freeze_n]:
        for submodule in module.modules():
            if isinstance(submodule, _BatchNorm):
                submodule.eval()


def _callbacks(run_dir: Path, cfg: dict, expected_classes: int, freeze_n: int, resume: bool = False):
    strict_bn = bool(cfg["model"].get("strict_frozen_batchnorm", True))
    telemetry = run_dir / "logs" / "epoch_telemetry.csv"
    telemetry.parent.mkdir(parents=True, exist_ok=True)
    initialized = False
    start_epoch: float | None = None
    last_logged_epoch = -1

    def on_train_epoch_start(trainer):
        nonlocal initialized, start_epoch
        if not initialized:
            _verify_model(trainer, expected_classes, freeze_n, run_dir / "model_layers.json")
            loader = getattr(trainer, "train_loader", None)
            sampler = getattr(loader, "sampler", None)
            batch_sampler = getattr(loader, "batch_sampler", None)
            dataset = getattr(loader, "dataset", None)
            shapes = getattr(dataset, "batch_shapes", None)
            unique_shapes = None
            if shapes is not None:
                import numpy as np
                unique_shapes = np.unique(shapes, axis=0).tolist()
            if type(sampler).__name__ == "SequentialSampler":
                print("WARNING: train DataLoader uses SequentialSampler; requested shuffle may be disabled by this Ultralytics version.")
            write_json(run_dir / "logs" / "data_loader.json", {
                "sampler_class": type(sampler).__name__ if sampler is not None else None,
                "unique_batch_shapes_hw": unique_shapes,
                "batch_sampler_class": type(batch_sampler).__name__ if batch_sampler is not None else None,
                "dataset_rect": getattr(getattr(loader, "dataset", None), "rect", None),
                "batch_size": getattr(loader, "batch_size", None),
                "shuffle_note": "Verify effective shuffle in your installed Ultralytics; uniform image shapes permit rectangular batches with shuffling in modern versions."})
            initialized = True
        if strict_bn:
            _set_frozen_bn_eval(trainer, freeze_n)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        start_epoch = time.perf_counter()

    def on_fit_epoch_end(trainer):
        nonlocal last_logged_epoch
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        # Ultralytics may call this callback once again after final best-model validation.
        if epoch <= last_logged_epoch:
            return
        last_logged_epoch = epoch
        sec = round(time.perf_counter() - start_epoch, 3) if start_epoch is not None else None
        peak_gb = None
        try:
            import torch
            if torch.cuda.is_available():
                peak_gb = round(torch.cuda.max_memory_reserved() / 2**30, 4)
        except Exception:
            pass
        row = {"epoch": epoch, "elapsed_seconds": sec, "peak_reserved_gib": peak_gb,
               "fitness": getattr(trainer, "best_fitness", None)}
        with telemetry.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)

    return {"on_train_epoch_start": on_train_epoch_start, "on_fit_epoch_end": on_fit_epoch_end}


def _extra_pixel_augmentations(cfg: dict) -> list:
    """Explicit empty list suppresses Ultralytics' otherwise implicit 1% Albumentations transforms.

    Only PIXEL transforms are permitted. They affect Train only, never Val or Test.
    """
    extra = cfg["augmentation"].get("extra", {})
    if not extra.get("enabled", False):
        return []
    try:
        import albumentations as A
    except ImportError as e:
        raise RuntimeError("Optional pixel augmentation needs: pip install 'albumentations>=2.0'") from e
    transforms = []
    for key, builder in (
        ("brightness_contrast", lambda p: A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=p)),
        ("gaussian_blur", lambda p: A.GaussianBlur(blur_limit=(3, 3), p=p)),
        ("gaussian_noise", lambda p: A.GaussNoise(p=p)),
        ("jpeg_compression", lambda p: A.ImageCompression(quality_range=(85, 100), p=p)),
    ):
        probability = float(extra.get(key, 0.0))
        if probability > 0:
            transforms.append(builder(probability))
    return transforms


def _training_kwargs(cfg: dict, run_dir: Path) -> dict:
    t = cfg["training"]
    a = cfg["augmentation"]
    keys = ("imgsz", "rect", "epochs", "patience", "batch", "device", "workers", "amp", "seed",
            "deterministic", "optimizer", "lr0", "lrf", "cos_lr", "warmup_epochs", "weight_decay", "nbs", "multi_scale", "save_period")
    args = {k: t[k] for k in keys}
    args["close_mosaic"] = int(t.get("close_mosaic", 0))  # Explicit in YAML; already forwarded in uploaded version.
    args.update({k: a[k] for k in ("degrees", "translate", "scale", "shear", "perspective", "fliplr", "flipud", "mosaic", "mixup", "cutmix", "hsv_h", "hsv_s", "hsv_v")})
    args["augmentations"] = _extra_pixel_augmentations(cfg)
    args.update({"data": str((run_dir / "dataset" / "loader.yaml").resolve()),
                 "project": str(run_dir.parent), "name": run_dir.name, "exist_ok": True,
                 "save": True, "plots": False, "val": True, "freeze": MODES[t["mode"]]})
    return args


@contextmanager
def _ultralytics_file_logger(run_dir: Path):
    """Save native Ultralytics LOGGER messages without costly batch-level callbacks."""
    from ultralytics.utils import LOGGER
    file = run_dir / "logs" / "training.log"
    file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    try:
        yield
    finally:
        LOGGER.removeHandler(handler)
        handler.close()


def train(cfg: dict, name: str | None = None, manifest: Path | None = None) -> Path:
    if bool(cfg["training"].get("train_metrics_enabled", False)):
        print("NOTICE: train_metrics_enabled=true does NOT trigger extra Train metrics during training. Use 'evaluate --split train' separately when desired.")
    run_dir = Path(cfg["output"]["root"]) / (name or _run_name(cfg["training"]["mode"]))
    if run_dir.exists():
        raise FileExistsError(f"Run directory exists; never overwrite a run: {run_dir}")
    run_dir.mkdir(parents=True)
    try:
        info = prepare_dataset(cfg, run_dir, manifest)
        (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        write_json(run_dir / "environment.json", environment_info())
        write_json(run_dir / "run_status.json", {"status": "prepared", "time": utc_now(), "mode": cfg["training"]["mode"]})
        YOLO = require_ultralytics()
        model = YOLO(cfg["model"]["weights"])
        freeze_n = MODES[cfg["training"]["mode"]]
        for event, callback in _callbacks(run_dir, cfg, len(info["names"]), freeze_n).items():
            model.add_callback(event, callback)
        write_json(run_dir / "run_status.json", {"status": "training", "started_at": utc_now(),
                                                 "mode": cfg["training"]["mode"]})
        start = time.perf_counter()
        _, Trainer, _ = ultralytics_components()
        with _ultralytics_file_logger(run_dir):
            model.train(trainer=Trainer, **_training_kwargs(cfg, run_dir))
        write_json(run_dir / "run_status.json", {"status": "completed", "finished_at": utc_now(),
                                                 "elapsed_seconds": round(time.perf_counter()-start, 2),
                                                 "best_checkpoint": str(run_dir / "weights" / "best.pt")})
    except Exception as e:
        write_json(run_dir / "run_status.json", {"status": "failed", "time": utc_now(),
                                                 "exception": f"{type(e).__name__}: {e}"})
        raise
    return run_dir


def resume(run_dir: Path) -> Path:
    """Restore optimizer, scheduler and epoch from last.pt; do NOT generate a new sample."""
    run_dir = run_dir.expanduser().resolve()
    ckpt = run_dir / "weights" / "last.pt"
    conf = run_dir / "config.resolved.yaml"
    manifest = run_dir / "dataset" / "manifest.json"
    if not (ckpt.is_file() and conf.is_file() and manifest.is_file()):
        raise FileNotFoundError("Resume needs weights/last.pt, config.resolved.yaml and dataset/manifest.json")
    cfg = yaml.safe_load(conf.read_text(encoding="utf-8"))
    freeze_n = MODES[cfg["training"]["mode"]]
    YOLO = require_ultralytics()
    model = YOLO(str(ckpt))
    callbacks = _callbacks(run_dir, cfg, len(__import__("json").loads(manifest.read_text(encoding="utf-8"))["names"]), freeze_n, True)
    for event, callback in callbacks.items():
        model.add_callback(event, callback)
    write_json(run_dir / "run_status.json", {"status": "resuming", "time": utc_now(), "checkpoint": str(ckpt)})
    # IMPORTANT: resume=True uses the checkpoint's ORIGINAL train args (including data paths).
    # This also restores optimizer/LR schedule; passing new hyperparameters would invalidate resume.
    try:
        _, Trainer, _ = ultralytics_components()
        with _ultralytics_file_logger(run_dir):
            model.train(resume=True, trainer=Trainer)
        write_json(run_dir / "run_status.json", {"status": "completed", "time": utc_now(), "resumed": True})
    except Exception as e:
        write_json(run_dir / "run_status.json", {"status": "failed_during_resume", "time": utc_now(), "error": str(e)})
        raise
    return run_dir
