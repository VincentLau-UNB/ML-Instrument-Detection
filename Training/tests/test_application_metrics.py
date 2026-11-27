"""CPU-only checks for downstream six-instrument diagnostics and latency math."""
from __future__ import annotations

import numpy as np
import pytest

from c172lab.analysis import match_and_measure, summarize_application_metrics
from c172lab.benchmark import latency_summary
from c172lab.cli import build_parser
from c172lab.config import validate_config
from c172lab.training import _training_kwargs


def _truth():
    return [{"cls": i, "box": np.asarray([
        10. + 30 * (i % 3), 10. + 30 * (i // 3),
        28. + 30 * (i % 3), 28. + 30 * (i // 3)], dtype=float)}
        for i in range(6)]


def _preds(truth):
    return [{"cls": t["cls"], "box": t["box"].copy(), "confidence": .99} for t in truth]


def _frame(truth, preds):
    diagnostics = match_and_measure(truth, preds, 0.50)
    return {"ground_truth": [{"cls": t["cls"], "box": t["box"].tolist()} for t in truth],
            "predictions": [{"cls": p["cls"], "box": p["box"].tolist()} for p in preds],
            "diagnostics": diagnostics}


def test_perfect_complete_frame():
    truth = _truth()
    rows = [_frame(truth, _preds(truth))]
    out = summarize_application_metrics(rows, 6)
    assert out["complete_frame_detection_rate"] == 1.0
    assert out["frame_missing_detection_rate"] == 0
    assert out["frame_duplicate_detection_rate"] == 0
    assert rows[0]["complete_frame"]


def test_duplicate_and_missing_are_not_double_counted():
    truth = _truth()
    predictions = _preds(truth)
    predictions.append(dict(predictions[0]))
    dup = _frame(truth, predictions)
    assert dup["diagnostics"]["false_positive"] == 1
    assert dup["diagnostics"]["duplicate_predictions"] == 1
    missing = _frame(truth, _preds(truth)[:-1])
    assert missing["diagnostics"]["missing_correct_class"] == 1
    rows = [dup, missing]
    out = summarize_application_metrics(rows, 6)
    assert out["complete_frame_detection_rate"] == 0
    assert out["frame_missing_detection_rate"] == 0.5
    assert out["frame_duplicate_detection_rate"] == 0.5
    assert out["duplicate_predictions_total"] == 1


def test_misclassification_is_missing_correct_class():
    truth = _truth()
    preds = _preds(truth)
    preds[2]["cls"] = 0
    stats = match_and_measure(truth, preds, .5)
    assert stats["misclassified"] == 1
    assert stats["missing_correct_class"] == 1
    assert stats["false_positive"] == 0
    out = summarize_application_metrics([_frame(truth, preds)], 6)
    assert out["frame_missing_detection_rate"] == 1


def test_latency_statistics():
    result = latency_summary([10, 15, 20, 25])
    assert result["mean_ms"] == pytest.approx(17.5)
    assert result["p95_ms"] == pytest.approx(24.25)
    assert result["fps_estimate_from_mean_latency"] == pytest.approx(1000 / 17.5)
    with pytest.raises(ValueError):
        latency_summary([])


def test_benchmark_cli():
    args = build_parser().parse_args(["benchmark", "--run", "/tmp/model", "--samples", "50"])
    assert args.command == "benchmark" and args.samples == 50


def test_close_mosaic_passed_and_checked(tmp_path):
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/default.yaml").read_text())
    args = _training_kwargs(cfg, tmp_path / "new_run")
    assert args["close_mosaic"] == 0
    assert args["epochs"] == 40
    assert args["patience"] == 10
    assert args["warmup_epochs"] == 1.0
    assert args["nbs"] == 64
    assert args["batch"] == 16
    cfg["training"]["close_mosaic"] = 1
    with pytest.raises(ValueError, match="close_mosaic"):
        validate_config(cfg)
