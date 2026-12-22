"""YOLOv8s fine-tuning script for PVEL-AD (smoke test and full training)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
PHASE2_OUT = ROOT / "outputs" / "phase2"


def ensure_base_weights() -> Path:
    """Ensure base yolov8s.pt exists in weights/."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target = WEIGHTS_DIR / "yolov8s.pt"
    if target.exists():
        return target

    # Load by name so Ultralytics downloads into CWD or cache, then move/copy to weights/.
    model = YOLO("yolov8s.pt")
    cwd_copy = Path("yolov8s.pt")
    if cwd_copy.exists() and cwd_copy.resolve() != target.resolve():
        shutil.move(str(cwd_copy), str(target))
        return target
    ckpt_path = getattr(model, "ckpt_path", None)
    if ckpt_path and Path(ckpt_path).exists():
        shutil.copy2(str(ckpt_path), str(target))
        return target
    return Path("yolov8s.pt")


def extract_val_metrics(results: Any) -> dict[str, float | None]:
    """Safely extract box detection metrics from Ultralytics train/val results."""
    metrics: dict[str, float | None] = {
        "mAP50": None,
        "mAP50_95": None,
        "precision": None,
        "recall": None,
    }
    if results is None:
        return metrics

    box = getattr(results, "box", None)
    if box is not None:
        for attr, key in (
            ("map50", "mAP50"),
            ("map", "mAP50_95"),
            ("mp", "precision"),
            ("mr", "recall"),
        ):
            val = getattr(box, attr, None)
            if val is not None:
                metrics[key] = round(float(val), 6)
        if any(v is not None for v in metrics.values()):
            return metrics

    rdict = getattr(results, "results_dict", None) or {}
    key_map = {
        "metrics/mAP50(B)": "mAP50",
        "metrics/mAP50-95(B)": "mAP50_95",
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
    }
    for src_k, dst_k in key_map.items():
        if src_k in rdict and rdict[src_k] is not None:
            metrics[dst_k] = round(float(rdict[src_k]), 6)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8s on PVEL-AD.")
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epochs = args.epochs if args.epochs is not None else (5 if args.mode == "smoke" else 40)
    run_name = args.name or (f"yolov8s_{args.mode}")
    data_yaml = (
        ROOT / "data" / "pvel_yolo_smoke" / "smoke.yaml"
        if args.mode == "smoke"
        else ROOT / "data" / "pvel_yolo" / "data.yaml"
    )
    assert data_yaml.exists(), f"Missing dataset yaml: {data_yaml}"

    project_dir = ROOT / "outputs" / "runs" / "yolo"
    project_dir.mkdir(parents=True, exist_ok=True)
    PHASE2_OUT.mkdir(parents=True, exist_ok=True)

    if args.resume:
        last_pt = project_dir / run_name / "weights" / "last.pt"
        assert last_pt.exists(), f"Cannot resume; missing {last_pt}"
        model = YOLO(str(last_pt))
    else:
        base_pt = ensure_base_weights()
        model = YOLO(str(base_pt))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        save_period=args.save_period,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        seed=42,
        amp=True,
        cache=False,
        resume=args.resume,
    )
    elapsed_sec = time.perf_counter() - t0

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    run_dir = project_dir / run_name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    # Count actual completed epochs from results.csv if early stopped
    completed_epochs = epochs
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        lines = [ln for ln in results_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) > 1:
            completed_epochs = len(lines) - 1

    metrics = extract_val_metrics(results)
    summary: dict[str, Any] = {
        "mode": args.mode,
        "run_name": run_name,
        "data_yaml": str(data_yaml.relative_to(ROOT)).replace("\\", "/"),
        "requested_epochs": epochs,
        "completed_epochs": completed_epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "device": args.device,
        "total_time_sec": round(elapsed_sec, 2),
        "sec_per_epoch": round(elapsed_sec / max(1, completed_epochs), 2),
        "peak_vram_mb": peak_vram_mb,
        "metrics": metrics,
        "best_pt": str(best_pt.relative_to(ROOT)).replace("\\", "/") if best_pt.exists() else None,
        "last_pt": str(last_pt.relative_to(ROOT)).replace("\\", "/") if last_pt.exists() else None,
    }

    if args.mode == "full" and best_pt.exists():
        final_dst = WEIGHTS_DIR / "model_b_yolov8s.pt"
        shutil.copy2(str(best_pt), str(final_dst))
        summary["exported_model_b"] = str(final_dst.relative_to(ROOT)).replace("\\", "/")

    out_json = PHASE2_OUT / f"yolo_{args.mode}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"YOLO {args.mode} training finished:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
