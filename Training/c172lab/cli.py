"""Command-line entry point: python -m c172lab ..."""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from .config import MODES, load_config
from .data import prepare_dataset
from .utils import environment_info, utc_now, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="C172 YOLO26 — six-instrument detection and downstream application metrics")
    actions = parser.add_subparsers(dest="command", required=True)

    def with_config(p):
        p.add_argument("--config", default="configs/default.yaml", help="YAML config file")
        p.add_argument("--name", help="Unique experiment name (default generated)")
        p.add_argument("--manifest", type=Path, help="Reuse previous experiment's dataset/manifest.json")
    prep = actions.add_parser("prepare", help="Prepare sampled NDJSON + manifest WITHOUT training")
    with_config(prep)
    tr = actions.add_parser("train", help="Train via direct NDJSON Dataset and three freeze modes")
    with_config(tr)
    tr.add_argument("--mode", choices=MODES, help="Override training mode")
    tr.add_argument("--batch", type=int, help="Override physical batch")
    tr.add_argument("--epochs", type=int, help="Override epoch limit")
    rs = actions.add_parser("resume", help="Resume optimizer/scheduler/epoch from original last.pt")
    rs.add_argument("--run", type=Path, required=True)
    ev = actions.add_parser("evaluate", help="Standard Ultralytics metrics; TRAIN OFF BY DEFAULT")
    ev.add_argument("--run", type=Path, required=True)
    ev.add_argument("--split", choices=("val", "test", "train"), default="val")
    ev.add_argument("--checkpoint", default="best.pt")
    ev.add_argument("--confirm-final-test", action="store_true")
    ev.add_argument("--allow-train-metrics", action="store_true", help="Explicit extra Train P/R/mAP pass (SLOW)")
    an = actions.add_parser("analyze", help="Optional post-training center errors + limited failure images")
    an.add_argument("--run", type=Path, required=True)
    an.add_argument("--split", choices=("val", "test"), default="val")
    an.add_argument("--confirm-final-test", action="store_true")
    an.add_argument("--confidence", type=float)
    an.add_argument("--max-per-category", type=int)
    bm = actions.add_parser("benchmark", help="Batch=1 sequential CPU-frame to result latency, no training")
    bm.add_argument("--run", type=Path, required=True)
    bm.add_argument("--split", choices=("val", "test"), default="val")
    bm.add_argument("--confirm-final-test", action="store_true")
    bm.add_argument("--samples", type=int, default=30, help="Unique predecoded images (default 30)")
    bm.add_argument("--warmup", type=int, default=10, help="Warmup predictions (default 10)")
    bm.add_argument("--repeat", type=int, default=3, help="Repeated passes (default 3)")
    co = actions.add_parser("compare", help="Compare completed runs using saved metrics only")
    co.add_argument("--runs", type=Path, nargs="+", required=True)
    co.add_argument("--output", type=Path, required=True)
    rp = actions.add_parser("report", help="Generate evidence-linked Methodology/Performance draft")
    rp.add_argument("--run", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ("prepare", "train"):
        cfg = load_config(args.config)
        if args.command == "train":
            if args.mode: cfg["training"]["mode"] = args.mode
            if args.batch is not None:
                if args.batch <= 0: raise ValueError("batch must be positive")
                cfg["training"]["batch"] = args.batch
            if args.epochs is not None:
                if args.epochs <= 0: raise ValueError("epochs must be positive")
                cfg["training"]["epochs"] = args.epochs
            from .training import train
            output = train(cfg, name=args.name, manifest=args.manifest)
        else:
            from .training import _run_name
            output = Path(cfg["output"]["root"]) / (args.name or "prepared_" + _run_name(cfg["training"]["mode"]))
            if output.exists(): raise FileExistsError(output)
            info = prepare_dataset(cfg, output, args.manifest)
            (output / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            write_json(output / "environment.json", environment_info())
            write_json(output / "run_status.json", {"status": "prepared", "time": utc_now()})
        print(f"Run directory: {output}")
    elif args.command == "resume":
        from .training import resume
        print(f"Resumed run: {resume(args.run)}")
    elif args.command == "evaluate":
        from .evaluation import evaluate
        evaluate(args.run, args.split, args.checkpoint, args.confirm_final_test, args.allow_train_metrics)
    elif args.command == "analyze":
        from .analysis import analyze_failures
        analyze_failures(args.run, args.split, args.confirm_final_test, args.confidence, args.max_per_category)
    elif args.command == "benchmark":
        from .benchmark import benchmark_latency
        benchmark_latency(args.run, args.split, samples=args.samples, warmup=args.warmup,
                          repeat=args.repeat, confirm_final_test=args.confirm_final_test)
    elif args.command == "compare":
        from .reporting import compare_runs
        print(f"Comparison: {compare_runs(args.runs, args.output)}")
    elif args.command == "report":
        from .reporting import generate_report
        print(f"Report: {generate_report(args.run)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
