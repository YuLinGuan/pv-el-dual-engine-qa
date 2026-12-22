"""Offline CPU smoke test for dual-engine inference (YOLO + PatchCore + Fusion) on samples/."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Force offline & isolated torch home BEFORE importing torch/ultralytics/anomalib
empty_torch_home = ROOT / "outputs" / "runs" / "empty_torch_home"
empty_torch_home.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(empty_torch_home)
os.environ["TORCH_HUB"] = str(empty_torch_home)

from core.anomaly_engine import AnomalyEngine
from core.config import DEFAULT_PATCHCORE_THRESHOLD, SAMPLES_DIR, check_model_available
from core.fusion import STATUS_NG_KNOWN, STATUS_OK, STATUS_SUSPECT_UNKNOWN, fuse_results
from core.yolo_engine import YoloEngine

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main() -> None:
    sample_files = sorted(
        [p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    assert sample_files, f"No sample images found in {SAMPLES_DIR}"

    yolo_engine = YoloEngine("model_a", device="cpu")
    anomaly_engine = AnomalyEngine(device="cpu")

    # Warmup once before timing
    _ = yolo_engine.predict(sample_files[0])
    _ = anomaly_engine.predict(sample_files[0])

    rows: list[dict] = []
    status_counts = {STATUS_OK: 0, STATUS_NG_KNOWN: 0, STATUS_SUSPECT_UNKNOWN: 0}

    header = (
        f"{'filename':38s} | {'boxes':>5s} | {'classes':24s} | {'pc_score':>8s} | "
        f"{'peak_region':8s} | {'status':15s} | {'yolo_ms':>7s} | {'pc_ms':>7s}"
    )
    print(header)
    print("-" * len(header))

    for p in sample_files:
        y_res = yolo_engine.predict(p)
        a_res = anomaly_engine.predict(p)
        f_res = fuse_results(y_res, a_res, anomaly_threshold=DEFAULT_PATCHCORE_THRESHOLD)
        status_counts[f_res.status] = status_counts.get(f_res.status, 0) + 1

        cls_str = ",".join(sorted({d.cls_name for d in y_res.detections})) or "-"
        if len(cls_str) > 24:
            cls_str = cls_str[:21] + "..."
        print(
            f"{p.name:38s} | {f_res.yolo_count:5d} | {cls_str:24s} | {f_res.anomaly_score:8.4f} | "
            f"{a_res.peak_region:8s} | {f_res.status:15s} | {y_res.elapsed_ms:7.1f} | {a_res.elapsed_ms:7.1f}"
        )
        rows.append(f_res.to_payload(filename=p.name))

    out_dir = ROOT / "outputs" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "device": "cpu",
        "offline_env": {"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"), "TORCH_HOME": str(empty_torch_home)},
        "model_a_available": check_model_available("model_a")[0],
        "model_b_available": check_model_available("model_b")[0],
        "threshold": DEFAULT_PATCHCORE_THRESHOLD,
        "total_samples": len(sample_files),
        "status_counts": status_counts,
        "results": rows,
    }
    out_path = out_dir / "smoke_inference.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nStatus counts:", status_counts)
    print("Saved summary to:", out_path)

    assert len(rows) == len(sample_files)
    assert status_counts[STATUS_NG_KNOWN] >= 4, f"Expected >=4 NG_KNOWN, got {status_counts}"
    assert status_counts[STATUS_SUSPECT_UNKNOWN] >= 2, f"Expected >=2 SUSPECT_UNKNOWN, got {status_counts}"
    assert status_counts[STATUS_OK] >= 2, f"Expected >=2 OK, got {status_counts}"
    print("Offline CPU smoke inference PASSED all assertions!")


if __name__ == "__main__":
    main()
