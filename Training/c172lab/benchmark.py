"""Batch=1 latency check for the instrument-detection application.

Times CPU BGR frame -> Ultralytics preprocessing -> GPU inference -> NMS ->
CPU bounding-box coordinates.  Disk decoding and video/simulator capture are
EXCLUDED; measure capture-to-result latency inside the deployed C# application.
This command never trains or changes model weights.
"""
from __future__ import annotations

import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import run_config, validate_split
from .utils import read_json, require_ultralytics, utc_now, write_json


def latency_summary(milliseconds: list[float]) -> dict:
    """Pure Python latency summary to allow CPU-only tests."""
    if not milliseconds or any((not math.isfinite(x) or x <= 0) for x in milliseconds):
        raise ValueError("Latency measurements must be finite positive numbers")
    ordered = sorted(milliseconds)
    index = 0.95 * (len(ordered) - 1)
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    avg = statistics.mean(milliseconds)
    return {"samples": len(milliseconds), "mean_ms": avg,
            "median_ms": statistics.median(milliseconds), "p95_ms": p95,
            "min_ms": ordered[0], "max_ms": ordered[-1],
            "fps_estimate_from_mean_latency": 1000.0 / avg}


def benchmark_latency(run_dir: Path, split: str = "val", *, samples: int = 30,
                      warmup: int = 10, repeat: int = 3,
                      confirm_final_test: bool = False) -> Path:
    """Run real sequential batch-1 predictions using pre-decoded source images."""
    validate_split(split, confirm_final_test=confirm_final_test)
    if split == "train":
        raise ValueError("Use val (or confirmed test) for application latency benchmarking")
    if samples < 1 or warmup < 0 or repeat < 1:
        raise ValueError("samples and repeat must be >0, and warmup must be >=0")
    run_dir = run_dir.expanduser().resolve()
    config = run_config(run_dir)
    ckpt = run_dir / "weights" / "best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing best checkpoint: {ckpt}")
    manifest = read_json(run_dir / "dataset" / "manifest.json")
    files = manifest["splits"][split]["files"]
    if not files:
        raise ValueError(f"No images in {split}")
    count = min(samples, len(files))
    # Deterministic spread across the fixed source split; no dataset mutation.
    entries = [files[i * len(files) // count] for i in range(count)]
    import cv2
    import torch
    arrays = [cv2.imread(entry["image"], cv2.IMREAD_COLOR) for entry in entries]
    if any(frame is None for frame in arrays):
        raise FileNotFoundError("At least one selected PNG could not be decoded")
    YOLO = require_ultralytics()
    model = YOLO(str(ckpt))
    device = config["training"]["device"]
    conf = float(config["evaluation"]["prediction_conf"])
    selected = run_dir / "evaluation" / "val" / "selected_confidence.json"
    if selected.is_file():
        conf = float(read_json(selected)["confidence"])
    if not (0 <= conf <= 1):
        raise ValueError("Invalid prediction confidence")
    img_size = int(config["training"]["imgsz"])
    nms_iou = float(config["evaluation"]["nms_iou"])

    def predict(frame):
        result = model.predict(source=frame, device=device, imgsz=img_size,
                               rect=True, half=True, conf=conf, iou=nms_iou,
                               batch=1, verbose=False, save=False)[0]
        # Materialize the output on CPU: this is part of application latency.
        coords = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return result, (coords, classes, scores)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for i in range(warmup):
        predict(arrays[i % len(arrays)])
    sync()
    timings: list[float] = []
    speed = {"preprocess": [], "inference": [], "postprocess": []}
    for _ in range(repeat):
        for frame in arrays:
            sync()
            start = time.perf_counter()
            result, _ = predict(frame)
            sync()
            timings.append((time.perf_counter() - start) * 1000)
            for name in speed:
                v = result.speed.get(name) if hasattr(result, "speed") else None
                if v is not None:
                    speed[name].append(float(v))
    out = run_dir / "benchmark" / split
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = out / f"latency_{stamp}.json"
    summary = {"created_at": utc_now(), "split": split, "checkpoint": str(ckpt),
               "image_size": img_size, "batch": 1, "fp16": True,
               "device": str(device), "confidence": conf, "nms_iou": nms_iou,
               "unique_images": count, "warmup_calls": warmup, "repeats": repeat,
               "elapsed": latency_summary(timings),
               "ultralytics_speed_mean_ms": {name: (statistics.mean(v) if v else None)
                                              for name, v in speed.items()},
               "scope": "Sequential predecoded BGR CPU frame -> PyTorch/Ultralytics preprocessing, "
                        "transfer, forward, NMS, result boxes transferred to CPU. "
                        "Excludes PNG decoding, frame capture, C# interop and display. "
                        "This is NOT cockpit end-to-end capture latency.",
               "notes": "Run on final target hardware under realistic GPU load; FPS is 1000/mean latency "
                        "for this sequential test, not measured application FPS."}
    write_json(path, summary)
    print(f"Batch=1 latency benchmark saved: {path}")
    print(f"Mean={summary['elapsed']['mean_ms']:.2f} ms, P95={summary['elapsed']['p95_ms']:.2f} ms")
    return path
