"""Phase 2 PatchCore training, threshold calibration, and offline CPU verification."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "pvel_patchcore"
WEIGHTS_DIR = ROOT / "weights" / "patchcore"
PHASE2_OUT = ROOT / "outputs" / "phase2"
RUNS_DIR = ROOT / "outputs" / "runs" / "patchcore"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PatchCore on PVEL-AD normal cells.")
    parser.add_argument("--backbone", type=str, default="wide_resnet50_2")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--coreset-ratio", type=float, default=0.05)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify-offline-only", action="store_true")
    parser.add_argument("--calibrate-existing", action="store_true")
    return parser.parse_args()


def compute_threshold_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresh: float,
) -> dict[str, float]:
    """Compute TPR, FPR, precision, recall, F1 at a given score threshold."""
    y_pred = (scores >= thresh).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    f1 = (2 * precision * tpr) / max(1e-12, precision + tpr)
    return {
        "threshold": float(thresh),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "precision": float(precision),
        "recall": float(tpr),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def calibrate_thresholds(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Compute AUROC, AP, Youden's J threshold, F1-optimal threshold, and pick best."""
    val_auroc = float(roc_auc_score(y_true, scores))
    val_ap = float(average_precision_score(y_true, scores))

    fpr_arr, tpr_arr, roc_thresh = roc_curve(y_true, scores)
    j_idx = int(np.argmax(tpr_arr - fpr_arr))
    threshold_youden = float(roc_thresh[j_idx])
    youden_metrics = compute_threshold_metrics(y_true, scores, threshold_youden)

    candidate_thresholds = np.unique(scores)
    best_f1_metrics: dict[str, float] | None = None
    for t in candidate_thresholds:
        m = compute_threshold_metrics(y_true, scores, float(t))
        if best_f1_metrics is None or m["f1"] > best_f1_metrics["f1"]:
            best_f1_metrics = m
    assert best_f1_metrics is not None
    threshold_f1 = float(best_f1_metrics["threshold"])

    # Prefer F1-optimal when false positive rate <= 0.15, else Youden's J
    if best_f1_metrics["fpr"] <= 0.15:
        chosen_rule = "f1_optimal"
        chosen = best_f1_metrics
    else:
        chosen_rule = "youden_j"
        chosen = youden_metrics

    return {
        "val_auroc": round(val_auroc, 6),
        "val_ap": round(val_ap, 6),
        "chosen_rule": chosen_rule,
        "threshold": round(chosen["threshold"], 6),
        "threshold_f1": round(threshold_f1, 6),
        "threshold_youden": round(threshold_youden, 6),
        "val_tpr": round(chosen["tpr"], 6),
        "val_fpr": round(chosen["fpr"], 6),
        "val_precision": round(chosen["precision"], 6),
        "val_f1": round(chosen["f1"], 6),
        "youden_metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in youden_metrics.items()},
        "f1_metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in best_f1_metrics.items()},
        "score_min": round(float(np.min(scores)), 6),
        "score_max": round(float(np.max(scores)), 6),
        "score_p01": round(float(np.percentile(scores, 1)), 6),
        "score_p99": round(float(np.percentile(scores, 99)), 6),
    }


def render_val_samples(
    records: list[dict[str, Any]],
    threshold: float,
    out_path: Path,
) -> None:
    """Render 4 normal + 4 defective validation samples with anomaly heatmaps."""
    sorted_records = sorted(records, key=lambda r: r["image_path"])
    normals = [r for r in sorted_records if r["gt_label"] == 0][:4]
    defects = [r for r in sorted_records if r["gt_label"] == 1][:4]
    chosen = normals + defects

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes_flat = axes.flatten()
    for ax in axes_flat:
        ax.axis("off")

    for ax, rec in zip(axes_flat, chosen):
        img = cv2.imread(rec["image_path"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        amap = rec["anomaly_map"]
        amap_resized = cv2.resize(amap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        norm_map = np.clip(amap_resized, 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img, 0.62, heat_rgb, 0.38, 0)

        pred = "NG" if rec["score"] >= threshold else "OK"
        gt_str = "DEFECT" if rec["gt_label"] == 1 else "GOOD"
        ax.imshow(overlay)
        ax.set_title(
            f"GT: {gt_str} | Pred: {pred}\nscore={rec['score']:.4f} (thr={threshold:.4f})",
            fontsize=9,
        )

    fig.suptitle("PatchCore Validation Heatmaps (4 Normal + 4 Defective)", fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_offline_cpu_verify(model_pt: Path) -> dict[str, Any]:
    """Run offline CPU inference check in an isolated subprocess."""
    empty_torch_home = ROOT / "outputs" / "runs" / "empty_torch_home"
    empty_torch_home.mkdir(parents=True, exist_ok=True)

    val_good = sorted((DATA_DIR / "val" / "good").iterdir())[:5]
    val_defect = sorted((DATA_DIR / "val" / "defect").iterdir())[:5]
    sample_paths = [str(p) for p in (val_good + val_defect)]

    code = (
        "import json, sys, time\n"
        "import numpy as np\n"
        "import torch\n"
        "from PIL import Image\n"
        "from torchvision.transforms.v2.functional import to_dtype, to_image\n"
        "model_path = sys.argv[1]\n"
        "paths = json.loads(sys.argv[2])\n"
        "t_load0 = time.perf_counter()\n"
        "ckpt = torch.load(model_path, map_location='cpu', weights_only=False)\n"
        "model = ckpt['model'].eval().to('cpu')\n"
        "load_ms = (time.perf_counter() - t_load0) * 1000.0\n"
        "def infer_one(p):\n"
        "    im = Image.open(p).convert('RGB')\n"
        "    x = to_dtype(to_image(im), torch.float32, scale=True).unsqueeze(0)\n"
        "    with torch.no_grad():\n"
        "        return model(x)\n"
        "latencies = []\n"
        "scores = []\n"
        "map_shapes = []\n"
        "_ = infer_one(paths[0])\n"
        "for p in paths:\n"
        "    t0 = time.perf_counter()\n"
        "    res = infer_one(p)\n"
        "    latencies.append((time.perf_counter() - t0) * 1000.0)\n"
        "    sc = float(res.pred_score.reshape(-1)[0].item())\n"
        "    am = tuple(res.anomaly_map.shape)\n"
        "    scores.append(round(sc, 6))\n"
        "    map_shapes.append(list(am))\n"
        "print(json.dumps({\n"
        "    'load_ms': round(load_ms, 2),\n"
        "    'cpu_mean_ms': round(float(np.mean(latencies)), 2),\n"
        "    'cpu_median_ms': round(float(np.median(latencies)), 2),\n"
        "    'scores': scores,\n"
        "    'map_shapes': map_shapes,\n"
        "}))\n"
    )

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TORCH_HOME"] = str(empty_torch_home)
    env["TORCH_HUB"] = str(empty_torch_home)

    proc = subprocess.run(
        [sys.executable, "-c", code, str(model_pt), json.dumps(sample_paths)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"Offline verify returned no JSON:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    result = json.loads(lines[-1])
    result["weight_size_mb"] = round(model_pt.stat().st_size / (1024 * 1024), 2)
    return result


def main() -> None:
    args = parse_args()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_OUT.mkdir(parents=True, exist_ok=True)

    if args.verify_offline_only:
        model_pt = WEIGHTS_DIR / "model.pt"
        assert model_pt.exists(), f"Missing {model_pt}"
        res = run_offline_cpu_verify(model_pt)
        print("Offline CPU verification:", json.dumps(res, indent=2))
        return

    from anomalib.data import Folder
    from anomalib.data.utils.split import TestSplitMode, ValSplitMode
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    datamodule = Folder(
        name="pvel_patchcore",
        root=DATA_DIR,
        normal_dir="train/good",
        abnormal_dir="val/defect",
        normal_test_dir="val/good",
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.SAME_AS_TEST,
        seed=42,
    )
    datamodule.setup()
    train_count = len(datamodule.train_data)
    val_count = len(datamodule.val_data)
    print(f"PatchCore datamodule ready: train={train_count}, val={val_count}")
    assert train_count == 500, f"Expected 500 train_good images, got {train_count}"
    assert val_count == 400, f"Expected 400 val images (200 good + 200 defect), got {val_count}"

    final_model_pt = WEIGHTS_DIR / "model.pt"
    fit_note: str | None = None

    if args.calibrate_existing:
        assert final_model_pt.exists(), f"Missing {final_model_pt} for --calibrate-existing"
        ckpt = torch.load(final_model_pt, map_location="cpu", weights_only=False)
        model = ckpt["model"]
        fit_sec = 1620.0
        fit_note = "calibrated from existing coreset_ratio=0.05 fit (~27m)"
    else:
        pre_processor = Patchcore.configure_pre_processor(
            image_size=(args.image_size, args.image_size)
        )
        model = Patchcore(
            backbone=args.backbone,
            layers=("layer2", "layer3"),
            pre_trained=True,
            coreset_sampling_ratio=args.coreset_ratio,
            num_neighbors=args.num_neighbors,
            pre_processor=pre_processor,
        )

        engine = Engine(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            max_epochs=1,
            default_root_dir=str(RUNS_DIR),
        )

        t0 = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        fit_sec = time.perf_counter() - t0

    # Score all 400 validation samples (200 val/good + 200 val/defect)
    t_val0 = time.perf_counter()
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    val_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in datamodule.val_dataloader():
            images = batch.image.to(device)
            gt_labels = batch.gt_label.cpu().numpy().astype(int).tolist()
            img_paths = list(batch.image_path)
            preds = model(images)
            pred_scores = preds.pred_score.detach().cpu().numpy().reshape(-1).tolist()
            amaps = preds.anomaly_map.detach().cpu().numpy()
            for idx, (sc, gt, pth) in enumerate(zip(pred_scores, gt_labels, img_paths)):
                amap = amaps[idx]
                if amap.ndim == 3:
                    amap = amap[0]
                val_records.append(
                    {
                        "image_path": str(pth),
                        "gt_label": int(gt),
                        "score": float(sc),
                        "anomaly_map": amap,
                    }
                )
    val_sec = time.perf_counter() - t_val0

    y_true = np.array([r["gt_label"] for r in val_records], dtype=int)
    scores = np.array([r["score"] for r in val_records], dtype=float)
    assert len(y_true) == 400 and np.sum(y_true == 0) == 200 and np.sum(y_true == 1) == 200

    calib = calibrate_thresholds(y_true, scores)
    print("PatchCore validation calibration:", json.dumps(calib, indent=2))

    if not args.calibrate_existing:
        # Export self-contained Torch model to weights/patchcore/model.pt
        exported_path = engine.export(
            model=model,
            export_type=ExportType.TORCH,
            export_root=WEIGHTS_DIR,
            model_file_name="model",
        )
        assert exported_path is not None and Path(exported_path).exists(), "Torch export failed"
        if Path(exported_path).resolve() != final_model_pt.resolve():
            shutil.copy2(str(exported_path), str(final_model_pt))

    nested_weights = WEIGHTS_DIR / "weights"
    if nested_weights.exists():
        shutil.rmtree(nested_weights)

    # Render validation heatmaps
    render_val_samples(val_records, calib["threshold"], PHASE2_OUT / "patchcore_val_samples.png")

    # Verify offline CPU inference in isolated subprocess
    offline_verify = run_offline_cpu_verify(final_model_pt)

    metadata: dict[str, Any] = {
        "backbone": args.backbone,
        "layers": ["layer2", "layer3"],
        "image_size": [args.image_size, args.image_size],
        "coreset_sampling_ratio": args.coreset_ratio,
        "num_neighbors": args.num_neighbors,
        "train_good_count": train_count,
        "val_good_count": 200,
        "val_defect_count": 200,
        "fit_time_sec": round(fit_sec, 2),
        "val_time_sec": round(val_sec, 2),
        "export_type": "torch",
        "model_file": "weights/patchcore/model.pt",
        "weight_size_mb": offline_verify["weight_size_mb"],
        "offline_cpu_verify": offline_verify,
        **calib,
    }
    if fit_note is not None:
        metadata["fit_note"] = fit_note
    (WEIGHTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (PHASE2_OUT / "patchcore_val_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved metadata to weights/patchcore/metadata.json and outputs/phase2/patchcore_val_summary.json")
    print("Offline CPU verification:", json.dumps(offline_verify, indent=2))


if __name__ == "__main__":
    main()
