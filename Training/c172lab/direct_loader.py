"""Direct flat-folder NDJSON integration for Ultralytics object detection.

One NDJSON with train/val/test splits is the sole annotation source. The only
custom dataset code parses normalized boxes into Ultralytics' in-memory label
records; it reads the original PNG paths directly. No image copying/links, no
per-image TXT, no .cache label files, and no HTTP server.

The training framework and standard detection metrics remain Ultralytics'.
Based on its official COCO-JSON no-conversion custom trainer example.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


def load_split_labels(ndjson_path: Path, images_dir: Path, split: str) -> list[dict]:
    """Read validated, previously sampled NDJSON into label dictionaries.

    Import numpy lazily so `prepare` works without a training installation.
    """
    import numpy as np

    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown NDJSON split: {split}")
    if not ndjson_path.is_file():
        raise FileNotFoundError(ndjson_path)
    labels: list[dict] = []
    names = None
    with ndjson_path.open("r", encoding="utf-8-sig") as file:
        for line_no, raw_line in enumerate(file, 1):
            if not raw_line.strip():
                continue
            r = json.loads(raw_line)
            if r["type"] == "dataset":
                if line_no != 1:
                    raise ValueError("Dataset header must be the first line")
                names = r["class_names"]
                continue
            if r.get("type") != "image" or r.get("split") != split:
                continue
            # Images live in one directory. No URLs are consulted or downloaded.
            name = r["file"]
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Image filename must be a basename, line {line_no}: {name!r}")
            path = (images_dir / name).resolve()
            if not path.is_file() or path.parent != images_dir.resolve():
                raise FileNotFoundError(f"Cannot find image for line {line_no}: {path}")
            annotations = np.asarray(r["annotations"]["boxes"], dtype=np.float32)
            if annotations.size == 0:
                annotations = np.empty((0, 5), dtype=np.float32)
            annotations = annotations.reshape(-1, 5)
            labels.append({
                "im_file": str(path),
                "shape": (int(r["height"]), int(r["width"])),
                "cls": annotations[:, 0:1].copy(),
                "bboxes": annotations[:, 1:5].copy(),
                "segments": [],
                "normalized": True,
                "bbox_format": "xywh",
            })
    if names is None:
        raise ValueError("NDJSON missing dataset header")
    if not labels:
        raise ValueError(f"NDJSON contains no records for split={split!r}")
    return labels


@lru_cache(maxsize=1)
def ultralytics_components():
    """Return version-dependent subclasses; importing this module itself is cheap."""
    try:
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
        from ultralytics.utils import colorstr
    except ImportError as exc:
        raise RuntimeError("Please install ultralytics from requirements.txt") from exc

    class NDJSONYOLODataset(YOLODataset):
        """YOLODataset with labels loaded from flat NDJSON instead of TXT."""

        def __init__(self, *args, ndjson_file: str, images_dir: str, split: str, **kwargs):
            self.ndjson_file = Path(ndjson_file)
            self.images_dir = Path(images_dir)
            self.ndjson_split = split
            # YOLODataset uses this data dict for channels and class settings.
            super().__init__(*args, data={"channels": 3}, **kwargs)

        def get_img_files(self, img_path):
            # The source of truth is the NDJSON, not a directory scan.
            # Subsampling has already been completed by the separate prepare step.
            self.fraction = 1.0
            return []

        def get_labels(self):
            labels = load_split_labels(self.ndjson_file, self.images_dir, self.ndjson_split)
            self.im_files = [label["im_file"] for label in labels]
            return labels

    def dataset_for(obj, mode: str, batch: int | None = None):
        """The same factory is used by training and standalone val/test."""
        data = obj.data
        args = obj.args
        split = "train" if mode == "train" else data.get("active_ndjson_split", "val")
        # In training, validator always uses val; standalone validation chooses
        # the split from args.split. Do not read TEST during training.
        if mode != "train":
            split = getattr(args, "split", None) or "val"
            if split not in ("train", "val", "test"):
                split = "val"
        model = getattr(obj, "model", None)
        stride = getattr(model, "stride", None)
        stride = int(stride.max()) if stride is not None else int(getattr(obj, "stride", 32))
        return NDJSONYOLODataset(
            img_path=data["path"],
            ndjson_file=data["c172_ndjson"],
            images_dir=data["path"],
            split=split,
            imgsz=args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=args,
            rect=bool(args.rect) or mode != "train",
            cache=False,  # never cache/copy decoded PNG images on disk
            single_cls=bool(getattr(args, "single_cls", False)),
            stride=max(stride, 32),
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{split}: "),
            task=args.task,
            classes=getattr(args, "classes", None),
            fraction=1.0,
        )

    class NDJSONDetectionTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            return dataset_for(self, mode, batch)

    class NDJSONDetectionValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return dataset_for(self, mode, batch)

    return NDJSONYOLODataset, NDJSONDetectionTrainer, NDJSONDetectionValidator
