"""Optional *post-training* failure analysis and geometric center-error summary."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluation import run_config, validate_split
from .ndjson_data import sampled_boxes
from .utils import read_json, require_ultralytics, utc_now, write_json


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    l = max(float(a[0]), float(b[0]))
    t = max(float(a[1]), float(b[1]))
    r = min(float(a[2]), float(b[2]))
    d = min(float(a[3]), float(b[3]))
    inter = max(0.0, r - l) * max(0.0, d - t)
    aa = max(0.0, float(a[2]-a[0])) * max(0.0, float(a[3]-a[1]))
    bb = max(0.0, float(b[2]-b[0])) * max(0.0, float(b[3]-b[1]))
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def match_and_measure(truth: list[dict], predicted: list[dict], threshold: float) -> dict:
    """One-to-one IoU matching for DIAGNOSTICS, not a replacement for standard YOLO AP."""
    candidates = [(box_iou(t["box"], p["box"]), i, j)
                  for i, t in enumerate(truth) for j, p in enumerate(predicted)]
    used_t: set[int] = set()
    used_p: set[int] = set()
    matched: list[dict] = []
    errors: list[float] = []
    confusion = 0
    for iou, i, j in sorted(candidates, reverse=True):
        if iou < threshold:
            break
        if i in used_t or j in used_p:
            continue
        used_t.add(i); used_p.add(j)
        correct = truth[i]["cls"] == predicted[j]["cls"]
        if correct:
            a, b = truth[i]["box"], predicted[j]["box"]
            d = float(np.linalg.norm([(a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2]))
            errors.append(d)
        else:
            d = None
            confusion += 1
        matched.append({"ground_truth_id": i, "prediction_id": j,
                        "iou": float(iou), "same_class": correct, "center_error_px": d})
    # A duplicate is an *unmatched* prediction of the correct class that
    # overlaps a GT object which already has a correct-class match.  It is a
    # subset of false positives, never an additional false positive.
    correct_gt = {m["ground_truth_id"] for m in matched if m["same_class"]}
    duplicates = sum(
        any(
            predicted[j]["cls"] == truth[i]["cls"]
            and box_iou(truth[i]["box"], predicted[j]["box"]) >= threshold
            for i in correct_gt
        )
        for j in range(len(predicted)) if j not in used_p
    )
    return {"matched": matched, "correct_matches": len(errors),
            "misclassified": confusion, "missed": len(truth)-len(used_t),
            "missing_correct_class": len(truth)-len(errors),
            "false_positive": len(predicted)-len(used_p),
            "duplicate_predictions": duplicates,
            "center_errors": errors,
            "max_center_error_px": max(errors) if errors else None}


def summarize_application_metrics(per_image: list[dict], expected_classes: int) -> dict:
    """Aggregate frame-level diagnostics at the chosen deployment confidence.

    Requires a one-to-one IoU match per frame (see match_and_measure).
    These are application metrics, *not* standard AP, P or R.
    """
    if expected_classes <= 0:
        raise ValueError("expected_classes must be positive")
    total = len(per_image)
    complete = 0
    frames_missing = 0
    frames_duplicates = 0
    frames_extra = 0
    missing_objects = 0
    duplicate_objects = 0
    for item in per_image:
        truth = item["ground_truth"]
        predicted = item["predictions"]
        stats = item["diagnostics"]
        expected = set(range(expected_classes))
        six_unique_truth = (len(truth) == expected_classes
                            and {int(t["cls"]) for t in truth} == expected)
        ok = (six_unique_truth
              and stats["correct_matches"] == expected_classes
              and len(predicted) == expected_classes
              and stats["missed"] == stats["misclassified"] == stats["false_positive"] == 0)
        complete += bool(ok)
        missing = int(stats["missing_correct_class"])
        duplicates = int(stats["duplicate_predictions"])
        missing_objects += missing
        duplicate_objects += duplicates
        frames_missing += missing > 0
        frames_duplicates += duplicates > 0
        frames_extra += int(stats["false_positive"]) > 0
        item["complete_frame"] = bool(ok)
        item["missing_expected_instruments"] = missing
        item["duplicate_predictions"] = duplicates
    return {
        "expected_instruments_per_frame": expected_classes,
        "complete_frames": complete,
        "complete_frame_detection_rate": complete / total if total else None,
        "frames_with_missing_instruments": frames_missing,
        "frame_missing_detection_rate": frames_missing / total if total else None,
        "missing_expected_instruments_total": missing_objects,
        "frames_with_duplicate_predictions": frames_duplicates,
        "frame_duplicate_detection_rate": frames_duplicates / total if total else None,
        "duplicate_predictions_total": duplicate_objects,
        "frames_with_unmatched_predictions": frames_extra,
        "frame_unmatched_prediction_rate": frames_extra / total if total else None,
        "note": "Rates are fractions in [0,1] at the analysis confidence; missing includes misclassified instruments. "
                "Duplicates are same-class extra boxes overlapping an already correctly matched GT at matching_iou. "
                "Duplicates are included in false positives, not added on top."
    }


def _annotated(image_path: Path, truths: list[dict], predictions: list[dict], names: list[str], dst: Path) -> None:
    import cv2
    im = cv2.imread(str(image_path))
    if im is None:
        return
    for box in truths:
        x1, y1, x2, y2 = map(int, box["box"])
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(im, f"GT {names[box['cls']]}", (x1, max(18, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 200, 0), 1)
    for box in predictions:
        x1, y1, x2, y2 = map(int, box["box"])
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(im, f"P {names[box['cls']]} {box['confidence']:.2f}",
                    (x1, min(im.shape[0]-5, y2+14)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
    cv2.imwrite(str(dst), im)


def analyze_failures(run_dir: Path, split: str = "val", confirm_final_test: bool = False,
                     confidence: float | None = None, max_per_category: int | None = None) -> Path:
    """Explicit optional pass, using batched image inference; NEVER called by train()."""
    validate_split(split, confirm_final_test=confirm_final_test)
    run_dir = run_dir.expanduser().resolve()
    cfg = run_config(run_dir)
    settings = cfg["evaluation"]
    manifest = read_json(run_dir / "dataset" / "manifest.json")
    files = manifest["splits"][split]["files"]
    box_lookup = sampled_boxes(run_dir / "dataset" / "sampled.ndjson")
    names = manifest["names"]
    if confidence is None:
        selected = run_dir / "evaluation" / "val" / "selected_confidence.json"
        confidence = float(read_json(selected)["confidence"]) if selected.is_file() else float(settings["prediction_conf"])
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0,1]")
    limit = int(settings["failure_max_per_category"] if max_per_category is None else max_per_category)
    if limit < 0:
        raise ValueError("max_per_category cannot be negative")
    out = run_dir / "analysis" / split
    out.mkdir(parents=True, exist_ok=True)
    YOLO = require_ultralytics()
    checkpoint = run_dir / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing best checkpoint: {checkpoint}")
    model = YOLO(str(checkpoint))
    import cv2
    per_image: list[dict] = []
    errors: list[float] = []
    category_scores: dict[str, list[tuple[float, int]]] = {"missed": [], "misclassified": [], "localization": [], "correct": []}
    count = int(settings["analysis_batch"])
    if count <= 0: raise ValueError("analysis_batch must be positive")
    for start in range(0, len(files), count):
        batch = files[start:start+count]
        arrays = [cv2.imread(f["image"]) for f in batch]
        if any(v is None for v in arrays):
            raise ValueError(f"Could not load an image in batch starting at offset {start}")
        preds = model.predict(source=arrays, imgsz=int(cfg["training"]["imgsz"]),
                              rect=True, conf=confidence, iou=float(settings["nms_iou"]),
                              batch=len(arrays), device=cfg["training"]["device"],
                              verbose=False, save=False)
        for local, (entry, im, result) in enumerate(zip(batch, arrays, preds)):
            height, width = im.shape[:2]
            truth = []
            for c, x, y, w, h in box_lookup[Path(entry["image"]).name]:
                truth.append({"cls": int(c), "box": np.array([(x-w/2)*width, (y-h/2)*height,
                                                                 (x+w/2)*width, (y+h/2)*height], dtype=np.float64)})
            boxes = result.boxes
            predicted = [{"cls": int(c), "confidence": float(v), "box": np.asarray(b, dtype=np.float64)}
                         for b, c, v in zip(boxes.xyxy.cpu().numpy(),
                                             boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy())]
            stats = match_and_measure(truth, predicted, float(settings["matching_iou"]))
            errors.extend(stats["center_errors"])
            index = start + local
            per_image.append({"image": entry["image"], "predictions": [{"cls": p["cls"], "confidence": p["confidence"], "box": p["box"].tolist()}
                                              for p in predicted],
                              "ground_truth": [{"cls": t["cls"], "box": t["box"].tolist()} for t in truth],
                              "diagnostics": stats})
            if (truth and stats["correct_matches"] == len(truth) == len(predicted)
                    and not stats["misclassified"] and not stats["missed"] and not stats["false_positive"]):
                category_scores["correct"].append((float(np.mean([m["iou"] for m in stats["matched"]])), index))
            if stats["missed"]:
                category_scores["missed"].append((float(stats["missed"]), index))
            if stats["misclassified"]:
                category_scores["misclassified"].append((float(stats["misclassified"]), index))
            if stats["max_center_error_px"] is not None:
                category_scores["localization"].append((float(stats["max_center_error_px"]), index))
    # Draw only top hard examples AFTER inference; no second GPU inference needed.
    selected_counts = {}
    for category, rank in category_scores.items():
        folder = out / category
        folder.mkdir(exist_ok=True)
        choices = sorted(rank, reverse=True)[:limit]
        selected_counts[category] = len(choices)
        for rank_id, (_, index) in enumerate(choices, start=1):
            item = per_image[index]
            path = Path(item["image"])
            truths = [{"cls": x["cls"], "box": np.asarray(x["box"])} for x in item["ground_truth"]]
            predictions = [{"cls": x["cls"], "confidence": x["confidence"], "box": np.asarray(x["box"])} for x in item["predictions"]]
            _annotated(path, truths, predictions, names, folder / f"{rank_id:03d}_{path.stem}.jpg")
    application_metrics = summarize_application_metrics(per_image, expected_classes=len(names))
    a = np.asarray(errors, dtype=np.float64)
    summary = {"created_at": utc_now(), "split": split, "checkpoint": str(checkpoint),
               "confidence": confidence, "matching_iou": float(settings["matching_iou"]),
               "images": len(files), "center_error_units": "pixels at ORIGINAL image resolution",
               "matched_correct_objects": len(errors),
               "center_mean_px": float(a.mean()) if a.size else None,
               "center_median_px": float(np.median(a)) if a.size else None,
               "center_p95_px": float(np.percentile(a, 95)) if a.size else None,
               "center_max_px": float(a.max()) if a.size else None,
               "missed": sum(x["diagnostics"]["missed"] for x in per_image),
               "misclassified": sum(x["diagnostics"]["misclassified"] for x in per_image),
               "false_positive": sum(x["diagnostics"]["false_positive"] for x in per_image),
               "application_metrics": application_metrics,
               "drawn_cases": selected_counts,
               "note": "These are supplemental diagnostics, not standard Ultralytics AP, precision or recall. Only same-class IoU-matched boxes contribute to center errors."}
    # Strip raw center_errors to avoid redundant huge JSON volume, while keeping per-image counts.
    for item in per_image:
        item["diagnostics"].pop("center_errors", None)
    write_json(out / "summary.json", summary)
    write_json(out / "per_image.json", per_image)
    print(f"Optional failure analysis saved: {out}")
    return out
