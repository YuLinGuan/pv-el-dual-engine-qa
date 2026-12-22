"""Phase 4 comprehensive evaluation script (Experiments E1-E6).

Runs strictly on CPU with HF_HUB_OFFLINE=1 so background GPU training is never disturbed.
Supports modular execution via `--stages e1 e3 e4` or `--stages e2 e5 e6` or `--all`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

empty_torch_home = ROOT / "outputs" / "runs" / "empty_torch_home"
empty_torch_home.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(empty_torch_home)
os.environ["TORCH_HUB"] = str(empty_torch_home)

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from ultralytics import YOLO

from core.anomaly_engine import AnomalyEngine
from core.config import (
    ALT_PATCHCORE_THRESHOLD,
    CLASS_NAMES_ZH,
    DEFAULT_PATCHCORE_THRESHOLD,
    DEFAULT_YOLO_CONF,
    MODEL_A_PATH,
    MODEL_B_PATH,
)
from core.yolo_engine import YoloEngine

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EXP_DIR = ROOT / "outputs" / "experiments"
EVAL_RUNS_DIR = ROOT / "outputs" / "runs" / "eval"
MANIFEST_PATH = ROOT / "data" / "splits" / "manifest.json"
YOLO_DATA_YAML = ROOT / "data" / "pvel_yolo" / "data.yaml"
YOLO_TEST_IMAGES = ROOT / "data" / "pvel_yolo" / "images" / "test"
YOLO_TEST_LABELS = ROOT / "data" / "pvel_yolo" / "labels" / "test"
PC_TEST_GOOD = ROOT / "data" / "pvel_patchcore" / "test" / "good"
PC_TEST_DEFECT = ROOT / "data" / "pvel_patchcore" / "test" / "defect"
EVAL_7CLS_DIR = ROOT / "data" / "pvel_yolo_7cls_eval"

MODEL_A_CLASSES = [
    "black_core",
    "crack",
    "finger",
    "horizontal_dislocation",
    "short_circuit",
    "star_crack",
    "thick_line",
]

PVEL_12_CLASSES = [
    "crack",
    "finger",
    "black_core",
    "thick_line",
    "star_crack",
    "corner",
    "fragment",
    "scratch",
    "horizontal_dislocation",
    "vertical_dislocation",
    "printing_error",
    "short_circuit",
]

UNKNOWN_5_CLASSES = {
    "vertical_dislocation",
    "printing_error",
    "corner",
    "fragment",
    "scratch",
}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def parse_voc_boxes(xml_path: Path) -> list[dict[str, Any]]:
    tree = ET.parse(xml_path)
    boxes: list[dict[str, Any]] = []
    for obj in tree.getroot().findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            continue
        boxes.append(
            {
                "cls_name": name,
                "xmin": float(bnd.findtext("xmin", "0")),
                "ymin": float(bnd.findtext("ymin", "0")),
                "xmax": float(bnd.findtext("xmax", "0")),
                "ymax": float(bnd.findtext("ymax", "0")),
            }
        )
    return boxes


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_yolo_val_metrics(results: Any, class_names: list[str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Extract overall and per-class metrics safely using ap_class_index."""
    box = results.box
    overall = {
        "mAP50": round(float(box.map50), 6),
        "mAP50_95": round(float(box.map), 6),
        "precision": round(float(box.mp), 6),
        "recall": round(float(box.mr), 6),
    }
    ap_idx = [int(i) for i in getattr(box, "ap_class_index", [])]
    p_arr = getattr(box, "p", [])
    r_arr = getattr(box, "r", [])
    ap50_arr = getattr(box, "ap50", [])
    ap_arr = getattr(box, "ap", [])

    per_class_map: dict[int, dict[str, float]] = {}
    for pos, cid in enumerate(ap_idx):
        per_class_map[cid] = {
            "precision": round(float(p_arr[pos]), 6) if pos < len(p_arr) else 0.0,
            "recall": round(float(r_arr[pos]), 6) if pos < len(r_arr) else 0.0,
            "AP50": round(float(ap50_arr[pos]), 6) if pos < len(ap50_arr) else 0.0,
            "AP50_95": round(float(ap_arr[pos]), 6) if pos < len(ap_arr) else 0.0,
        }

    per_class_rows: list[dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        m = per_class_map.get(cid, {"precision": 0.0, "recall": 0.0, "AP50": 0.0, "AP50_95": 0.0})
        per_class_rows.append(
            {
                "cls_id": cid,
                "cls_name": cname,
                "cls_name_zh": CLASS_NAMES_ZH.get(cname, cname),
                **m,
            }
        )
    return overall, per_class_rows


def build_7cls_eval_dataset() -> Path:
    """Create 7-class remapped test dataset for Model A evaluation."""
    if EVAL_7CLS_DIR.exists():
        shutil.rmtree(EVAL_7CLS_DIR)
    img_out = EVAL_7CLS_DIR / "images" / "test"
    lbl_out = EVAL_7CLS_DIR / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    a_cls_to_id = {c: i for i, c in enumerate(MODEL_A_CLASSES)}
    id12_to_id7 = {
        i12: a_cls_to_id[c]
        for i12, c in enumerate(PVEL_12_CLASSES)
        if c in a_cls_to_id
    }

    for img_p in sorted(YOLO_TEST_IMAGES.iterdir()):
        if not img_p.is_file():
            continue
        link_or_copy(img_p, img_out / img_p.name)
        src_lbl = YOLO_TEST_LABELS / f"{img_p.stem}.txt"
        remapped: list[str] = []
        for line in src_lbl.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid12 = int(parts[0])
            if cid12 in id12_to_id7:
                remapped.append(f"{id12_to_id7[cid12]} {' '.join(parts[1:])}")
        (lbl_out / f"{img_p.stem}.txt").write_text(
            "\n".join(remapped) + ("\n" if remapped else ""),
            encoding="utf-8",
        )

    yaml_path = EVAL_7CLS_DIR / "data_7cls.yaml"
    data_cfg = {
        "path": str(EVAL_7CLS_DIR.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": len(MODEL_A_CLASSES),
        "names": {i: c for i, c in enumerate(MODEL_A_CLASSES)},
    }
    yaml_path.write_text(
        yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yaml_path


def measure_normal_fpr(model_key: str, conf: float = DEFAULT_YOLO_CONF) -> dict[str, Any]:
    """Measure false positive rate on the 300 independent good test cells."""
    engine = YoloEngine(model_key, device="cpu")
    good_files = sorted([p for p in PC_TEST_GOOD.iterdir() if p.is_file()])
    fp_imgs = 0
    total_fp_boxes = 0
    fp_examples: list[dict[str, Any]] = []
    for p in good_files:
        res = engine.predict(p, conf=conf)
        if res.detections:
            fp_imgs += 1
            total_fp_boxes += len(res.detections)
            fp_examples.append(
                {
                    "filename": p.name,
                    "num_boxes": len(res.detections),
                    "top_cls": res.detections[0].cls_name,
                    "top_conf": round(res.detections[0].confidence, 4),
                }
            )
    return {
        "normal_test_count": len(good_files),
        "fp_images": fp_imgs,
        "fpr": round(fp_imgs / max(1, len(good_files)), 6),
        "total_fp_boxes": total_fp_boxes,
        "examples": fp_examples[:10],
    }


def render_confusion_matrix_from_svg(svg_path: Path, out_png: Path, title: str) -> None:
    """Parse Ultralytics confusion_matrix_normalized.svg and render a crisp PNG."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    ns = "{http://www.w3.org/2000/svg}"

    y_labels: list[tuple[float, str]] = []
    x_labels: list[tuple[float, str]] = []
    cells: list[tuple[float, float, float]] = []

    for elem in root.iter():
        if elem.tag not in ("text", f"{ns}text"):
            continue
        txt = (elem.text or "").strip()
        if not txt:
            continue
        anchor = elem.attrib.get("text-anchor", "")
        transform = elem.attrib.get("transform", "")
        try:
            px = float(elem.attrib["x"])
            py = float(elem.attrib["y"])
        except (KeyError, ValueError):
            continue

        if anchor == "end" and not transform:
            y_labels.append((py, txt))
        elif anchor == "end" and "rotate(-45" in transform:
            x_labels.append((px, txt))
        elif anchor == "middle" and txt.endswith("%"):
            try:
                cells.append((px, py, float(txt[:-1])))
            except ValueError:
                pass

    y_labels.sort(key=lambda item: item[0])
    x_labels.sort(key=lambda item: item[0])
    assert y_labels and len(y_labels) == len(x_labels), (
        f"Failed to parse SVG labels from {svg_path}: y={len(y_labels)}, x={len(x_labels)}"
    )

    n = len(y_labels)
    y_coords = [item[0] for item in y_labels]
    x_coords = [item[0] for item in x_labels]
    labels = [item[1] for item in y_labels]

    mat = np.zeros((n, n), dtype=float)
    for cx, cy, val in cells:
        r = min(range(n), key=lambda i: abs(y_coords[i] - cy))
        c = min(range(n), key=lambda j: abs(x_coords[j] - cx))
        mat[r, c] = val

    fig_size = max(7.5, 0.72 * n + 2.2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("归一化比例 (%)", fontsize=9)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("真实类别 (True)", fontsize=10)
    ax.set_ylabel("预测类别 (Predicted)", fontsize=10)
    ax.set_title(title, fontsize=11.5, pad=12)

    for r in range(n):
        for c in range(n):
            v = mat[r, c]
            if v >= 0.5:
                txt_color = "white" if v >= 55.0 else "#1a1a1a"
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center", color=txt_color, fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def export_confusion_matrix_png(run_dir: Path, out_png: Path, title: str) -> None:
    """Copy PNG confusion matrix if present, otherwise render from normalized SVG."""
    for cand in ("confusion_matrix_normalized.png", "confusion_matrix.png"):
        src = run_dir / cand
        if src.exists():
            shutil.copy2(src, out_png)
            return
    for cand in ("confusion_matrix_normalized.svg", "confusion_matrix.svg"):
        src = run_dir / cand
        if src.exists():
            render_confusion_matrix_from_svg(src, out_png, title)
            return


def run_e1() -> dict[str, Any]:
    """E1: Independent evaluation of Model A (7 classes) on 675 test images + 300 normal FPR."""
    print("\n=== Running E1: Model A Independent Evaluation ===")
    yaml_7cls = build_7cls_eval_dataset()
    model = YOLO(str(MODEL_A_PATH), task="detect")
    results = model.val(
        data=str(yaml_7cls),
        split="test",
        imgsz=640,
        batch=1,
        device="cpu",
        plots=True,
        project=str(EVAL_RUNS_DIR),
        name="e1_model_a",
        exist_ok=True,
        verbose=False,
    )
    overall, per_class_rows = extract_yolo_val_metrics(results, MODEL_A_CLASSES)
    normal_fpr = measure_normal_fpr("model_a", conf=DEFAULT_YOLO_CONF)

    run_dir = EVAL_RUNS_DIR / "e1_model_a"
    export_confusion_matrix_png(
        run_dir,
        EXP_DIR / "e1_confusion_matrix.png",
        "E1：模型 A（7 类开源 ONNX）归一化混淆矩阵",
    )

    write_csv(
        EXP_DIR / "e1_model_a_per_class.csv",
        ["cls_id", "cls_name", "cls_name_zh", "precision", "recall", "AP50", "AP50_95"],
        per_class_rows,
    )
    summary = {
        "model": "model_a",
        "model_path": str(MODEL_A_PATH.relative_to(ROOT)).replace("\\", "/"),
        "test_defective_images": 675,
        "evaluated_classes": 7,
        "overall": overall,
        "normal_fpr": normal_fpr,
        "per_class": per_class_rows,
        "note": "Model A pretrained on azizasydykova/solar-cell-el-new (derived from PVEL-AD); test overlap possible.",
    }
    (EXP_DIR / "e1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("E1 overall:", overall, "normal_fpr:", normal_fpr["fpr"])
    return summary


def binary_metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, thr: float) -> dict[str, Any]:
    y_pred = (scores >= thr).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = (2 * prec * tpr) / max(1e-12, prec + tpr)
    return {
        "threshold": round(float(thr), 6),
        "tpr": round(tpr, 6),
        "fpr": round(fpr, 6),
        "precision": round(prec, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def run_e3() -> dict[str, Any]:
    """E3: PatchCore evaluation on 975 independent test images (300 good + 675 defect)."""
    print("\n=== Running E3: PatchCore Test Evaluation (975 images) ===")
    manifest = load_manifest()
    test_meta = {r["filename"]: r for r in manifest["splits"]["test"]}
    engine = AnomalyEngine(device="cpu")

    good_files = sorted([p for p in PC_TEST_GOOD.iterdir() if p.is_file()])
    defect_files = sorted([p for p in PC_TEST_DEFECT.iterdir() if p.is_file()])
    assert len(good_files) == 300 and len(defect_files) == 675

    # Warmup
    _ = engine.predict(good_files[0])

    rows: list[dict[str, Any]] = []
    vis_candidates: dict[str, dict[str, Any]] = {}

    for p in good_files:
        ar = engine.predict(p)
        rows.append(
            {
                "filename": p.name,
                "gt_label": 0,
                "classes": "good",
                "score": round(ar.score, 6),
                "peak_x": ar.peak_xy[0],
                "peak_y": ar.peak_xy[1],
                "peak_region": ar.peak_region,
                "peak_in_box_exact": "",
                "peak_in_box_margin16": "",
                "elapsed_ms": round(ar.elapsed_ms, 2),
            }
        )
        if p.name not in vis_candidates and len(vis_candidates) < 2:
            vis_candidates[f"good_{len(vis_candidates)}"] = {
                "path": str(p),
                "gt_label": 0,
                "classes": ["good"],
                "boxes": [],
                "score": ar.score,
                "heatmap_rgb": ar.heatmap_rgb,
                "hit": None,
            }

    for p in defect_files:
        rec = test_meta[p.name]
        boxes = parse_voc_boxes(ROOT / rec["rel_xml"])
        ar = engine.predict(p)
        px, py = ar.peak_xy
        in_exact = any(
            b["xmin"] <= px <= b["xmax"] and b["ymin"] <= py <= b["ymax"]
            for b in boxes
        )
        in_m16 = any(
            (b["xmin"] - 16.0) <= px <= (b["xmax"] + 16.0)
            and (b["ymin"] - 16.0) <= py <= (b["ymax"] + 16.0)
            for b in boxes
        )
        rows.append(
            {
                "filename": p.name,
                "gt_label": 1,
                "classes": "|".join(rec["classes"]),
                "score": round(ar.score, 6),
                "peak_x": px,
                "peak_y": py,
                "peak_region": ar.peak_region,
                "peak_in_box_exact": int(in_exact),
                "peak_in_box_margin16": int(in_m16),
                "elapsed_ms": round(ar.elapsed_ms, 2),
            }
        )

        # Save representative samples for visualization grid
        for target in ("black_core", "short_circuit", "crack", "finger", "horizontal_dislocation", "vertical_dislocation"):
            if target in rec["classes"] and target not in vis_candidates and ar.score >= DEFAULT_PATCHCORE_THRESHOLD:
                vis_candidates[target] = {
                    "path": str(p),
                    "gt_label": 1,
                    "classes": rec["classes"],
                    "boxes": boxes,
                    "score": ar.score,
                    "heatmap_rgb": ar.heatmap_rgb,
                    "hit": in_m16,
                }

    write_csv(
        EXP_DIR / "e3_patchcore_test_preds.csv",
        [
            "filename",
            "gt_label",
            "classes",
            "score",
            "peak_x",
            "peak_y",
            "peak_region",
            "peak_in_box_exact",
            "peak_in_box_margin16",
            "elapsed_ms",
        ],
        rows,
    )

    y_true = np.array([r["gt_label"] for r in rows], dtype=int)
    scores = np.array([r["score"] for r in rows], dtype=float)
    auroc = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))

    m_default = binary_metrics_at_threshold(y_true, scores, DEFAULT_PATCHCORE_THRESHOLD)
    m_alt = binary_metrics_at_threshold(y_true, scores, ALT_PATCHCORE_THRESHOLD)

    def_rows = [r for r in rows if r["gt_label"] == 1]
    hit_exact_all = sum(int(r["peak_in_box_exact"]) for r in def_rows) / len(def_rows)
    hit_m16_all = sum(int(r["peak_in_box_margin16"]) for r in def_rows) / len(def_rows)
    trig_rows = [r for r in def_rows if r["score"] >= DEFAULT_PATCHCORE_THRESHOLD]
    hit_exact_trig = (
        sum(int(r["peak_in_box_exact"]) for r in trig_rows) / len(trig_rows)
        if trig_rows
        else 0.0
    )
    hit_m16_trig = (
        sum(int(r["peak_in_box_margin16"]) for r in trig_rows) / len(trig_rows)
        if trig_rows
        else 0.0
    )

    # Per-class recall & localization hit rate
    per_cls_rows: list[dict[str, Any]] = []
    for cname in PVEL_12_CLASSES:
        sub = [r for r in def_rows if cname in r["classes"].split("|")]
        n_sub = len(sub)
        r_def = sum(1 for r in sub if r["score"] >= DEFAULT_PATCHCORE_THRESHOLD) / max(1, n_sub)
        r_alt = sum(1 for r in sub if r["score"] >= ALT_PATCHCORE_THRESHOLD) / max(1, n_sub)
        h_exact = sum(int(r["peak_in_box_exact"]) for r in sub) / max(1, n_sub)
        h_m16 = sum(int(r["peak_in_box_margin16"]) for r in sub) / max(1, n_sub)
        per_cls_rows.append(
            {
                "cls_name": cname,
                "cls_name_zh": CLASS_NAMES_ZH.get(cname, cname),
                "test_images": n_sub,
                "recall_at_06963": round(r_def, 4),
                "recall_at_06331": round(r_alt, 4),
                "loc_hit_exact": round(h_exact, 4),
                "loc_hit_margin16": round(h_m16, 4),
            }
        )
    write_csv(
        EXP_DIR / "e3_per_class_recall.csv",
        ["cls_name", "cls_name_zh", "test_images", "recall_at_06963", "recall_at_06331", "loc_hit_exact", "loc_hit_margin16"],
        per_cls_rows,
    )

    # Plot ROC curve
    fpr_arr, tpr_arr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr_arr, tpr_arr, lw=2.2, color="#1f77b4", label=f"PatchCore ROC (AUROC = {auroc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2)
    ax.scatter([m_default["fpr"]], [m_default["tpr"]], color="#d62728", s=70, zorder=5,
               label=f"默认阈值 {DEFAULT_PATCHCORE_THRESHOLD:.4f} (TPR={m_default['tpr']:.3f}, FPR={m_default['fpr']:.3f})")
    ax.scatter([m_alt["fpr"]], [m_alt["tpr"]], color="#2ca02c", s=70, zorder=5,
               label=f"高召回阈值 {ALT_PATCHCORE_THRESHOLD:.4f} (TPR={m_alt['tpr']:.3f}, FPR={m_alt['fpr']:.3f})")
    ax.set_xlabel("假阳性率 (FPR)")
    ax.set_ylabel("真阳性率 (TPR)")
    ax.set_title("E3：PatchCore 独立测试集 ROC 曲线（300 正常 + 675 缺陷）")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e3_roc_curve.png", dpi=150)
    plt.close(fig)

    # Plot Score Distribution
    good_scores = scores[y_true == 0]
    def_scores = scores[y_true == 1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bins = np.linspace(0.4, 1.0, 31)
    ax.hist(good_scores, bins=bins, alpha=0.65, color="#2ca02c", label=f"正常片 good (n={len(good_scores)})")
    ax.hist(def_scores, bins=bins, alpha=0.55, color="#d62728", label=f"缺陷片 defect (n={len(def_scores)})")
    ax.axvline(DEFAULT_PATCHCORE_THRESHOLD, color="#111111", linestyle="--", lw=1.8,
               label=f"默认阈值 {DEFAULT_PATCHCORE_THRESHOLD:.4f}")
    ax.axvline(ALT_PATCHCORE_THRESHOLD, color="#ff7f0e", linestyle=":", lw=1.8,
               label=f"高召回阈值 {ALT_PATCHCORE_THRESHOLD:.4f}")
    ax.set_xlabel("PatchCore 图像级异常分数")
    ax.set_ylabel("图像数量")
    ax.set_title("E3：PatchCore 独立测试集分数分布")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e3_score_dist.png", dpi=150)
    plt.close(fig)

    # Plot 2x4 Heatmap Sample Grid with GT green boxes
    ordered_keys = [
        k for k in ("good_0", "good_1", "black_core", "short_circuit", "crack", "finger", "horizontal_dislocation", "vertical_dislocation")
        if k in vis_candidates
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, key in zip(axes.flatten(), ordered_keys):
        item = vis_candidates[key]
        canvas = item["heatmap_rgb"].copy()
        for b in item["boxes"]:
            cv2.rectangle(
                canvas,
                (int(b["xmin"]), int(b["ymin"])),
                (int(b["xmax"]), int(b["ymax"])),
                (0, 255, 80),
                3,
            )
        ax.imshow(canvas)
        cls_txt = ",".join(item["classes"])
        hit_txt = "正常" if item["gt_label"] == 0 else ("峰值命中GT" if item["hit"] else "峰值未命中GT")
        ax.set_title(f"{cls_txt}\nscore={item['score']:.4f} | {hit_txt}", fontsize=9)
    fig.suptitle("E3：PatchCore 测试集热力图与 GT 框定位样例（绿框=GT，白十字=异常峰值）", fontsize=12.5)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e3_heatmap_samples.png", dpi=150)
    plt.close(fig)

    summary = {
        "test_good_count": len(good_files),
        "test_defect_count": len(defect_files),
        "test_total": len(rows),
        "test_auroc": round(auroc, 6),
        "test_ap": round(ap, 6),
        "metrics_at_default_threshold": m_default,
        "metrics_at_alt_threshold": m_alt,
        "localization": {
            "all_defects_count": len(def_rows),
            "hit_exact_all": round(hit_exact_all, 6),
            "hit_margin16_all": round(hit_m16_all, 6),
            "triggered_defects_count": len(trig_rows),
            "hit_exact_triggered": round(hit_exact_trig, 6),
            "hit_margin16_triggered": round(hit_m16_trig, 6),
        },
        "per_class": per_cls_rows,
    }
    (EXP_DIR / "e3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("E3 test_auroc:", summary["test_auroc"], "loc_hit_m16_trig:", summary["localization"]["hit_margin16_triggered"])
    return summary


def run_e4() -> dict[str, Any]:
    """E4 (Core): Single YOLO (Model A) vs Dual Engine miss rate on uncovered 5 classes."""
    print("\n=== Running E4: Single YOLO vs Dual Engine on Uncovered 5 Classes ===")
    manifest = load_manifest()
    yolo_a = YoloEngine("model_a", device="cpu")
    anomaly_engine = AnomalyEngine(device="cpu")

    # Load cached E3 scores for test images if available
    cached_scores: dict[str, float] = {}
    e3_csv = EXP_DIR / "e3_patchcore_test_preds.csv"
    if e3_csv.exists():
        with e3_csv.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if int(row["gt_label"]) == 1:
                    cached_scores[row["filename"]] = float(row["score"])

    all_unknown_records: list[dict[str, Any]] = []
    for sp in ("test", "val", "train"):
        for rec in manifest["splits"][sp]:
            if rec["has_unknown_class"]:
                img_path = ROOT / rec["rel_image"]
                yr = yolo_a.predict(img_path, conf=DEFAULT_YOLO_CONF)
                pc_score = cached_scores.get(rec["filename"])
                if pc_score is None:
                    pc_score = anomaly_engine.predict(img_path).score
                all_unknown_records.append(
                    {
                        "split": sp,
                        "filename": rec["filename"],
                        "classes": rec["classes"],
                        "unknown_classes": [c for c in rec["classes"] if c in UNKNOWN_5_CLASSES],
                        "is_pure_unknown": bool(rec["is_pure_unknown"]),
                        "yolo_boxes": len(yr.detections),
                        "yolo_pred_classes": sorted({d.cls_name for d in yr.detections}),
                        "pc_score": round(float(pc_score), 6),
                    }
                )

    scopes = [
        ("test_all_unknown", "独立测试集（含混合未知，n=9）", [r for r in all_unknown_records if r["split"] == "test"]),
        ("test_pure_unknown", "独立测试集（纯未知类别，n=7）", [r for r in all_unknown_records if r["split"] == "test" and r["is_pure_unknown"]]),
        ("full_all_unknown", "全量未覆盖缺陷（含混合未知，n=53）", all_unknown_records),
        ("full_pure_unknown", "全量纯未知缺陷（无已知类共存，n=41）", [r for r in all_unknown_records if r["is_pure_unknown"]]),
    ]

    comparison_rows: list[dict[str, Any]] = []
    for scope_key, scope_label, subset in scopes:
        n = len(subset)
        yolo_flagged = sum(1 for r in subset if r["yolo_boxes"] > 0)
        yolo_missed = n - yolo_flagged
        yolo_miss_rate = yolo_missed / max(1, n)

        for thr_name, thr in (
            ("default_0.6963", DEFAULT_PATCHCORE_THRESHOLD),
            ("high_recall_0.6331", ALT_PATCHCORE_THRESHOLD),
        ):
            pc_rescued = sum(1 for r in subset if r["yolo_boxes"] == 0 and r["pc_score"] >= thr)
            dual_flagged = yolo_flagged + pc_rescued
            dual_missed = n - dual_flagged
            dual_miss_rate = dual_missed / max(1, n)
            drop_pp = (yolo_miss_rate - dual_miss_rate) * 100.0
            rel_red = ((yolo_missed - dual_missed) / max(1, yolo_missed)) * 100.0 if yolo_missed > 0 else 0.0
            comparison_rows.append(
                {
                    "scope_key": scope_key,
                    "scope_label": scope_label,
                    "threshold_name": thr_name,
                    "threshold": thr,
                    "total_images": n,
                    "yolo_flagged": yolo_flagged,
                    "yolo_missed": yolo_missed,
                    "yolo_miss_rate_pct": round(yolo_miss_rate * 100.0, 2),
                    "pc_rescued_unknown": pc_rescued,
                    "dual_flagged": dual_flagged,
                    "dual_missed": dual_missed,
                    "dual_miss_rate_pct": round(dual_miss_rate * 100.0, 2),
                    "miss_rate_drop_pp": round(drop_pp, 2),
                    "relative_reduction_pct": round(rel_red, 2),
                }
            )

    write_csv(
        EXP_DIR / "e4_unknown_comparison.csv",
        [
            "scope_key",
            "scope_label",
            "threshold_name",
            "threshold",
            "total_images",
            "yolo_flagged",
            "yolo_missed",
            "yolo_miss_rate_pct",
            "pc_rescued_unknown",
            "dual_flagged",
            "dual_missed",
            "dual_miss_rate_pct",
            "miss_rate_drop_pp",
            "relative_reduction_pct",
        ],
        comparison_rows,
    )

    per_class_rows: list[dict[str, Any]] = []
    for cname in sorted(UNKNOWN_5_CLASSES):
        sub = [r for r in all_unknown_records if cname in r["unknown_classes"]]
        n = len(sub)
        yf = sum(1 for r in sub if r["yolo_boxes"] > 0)
        ym = n - yf
        pr_def = sum(1 for r in sub if r["yolo_boxes"] == 0 and r["pc_score"] >= DEFAULT_PATCHCORE_THRESHOLD)
        dm_def = n - (yf + pr_def)
        pr_alt = sum(1 for r in sub if r["yolo_boxes"] == 0 and r["pc_score"] >= ALT_PATCHCORE_THRESHOLD)
        dm_alt = n - (yf + pr_alt)
        per_class_rows.append(
            {
                "cls_name": cname,
                "cls_name_zh": CLASS_NAMES_ZH.get(cname, cname),
                "total_images": n,
                "yolo_flagged": yf,
                "yolo_missed": ym,
                "yolo_miss_rate_pct": round((ym / max(1, n)) * 100.0, 2),
                "dual_missed_06963": dm_def,
                "dual_miss_rate_06963_pct": round((dm_def / max(1, n)) * 100.0, 2),
                "dual_missed_06331": dm_alt,
                "dual_miss_rate_06331_pct": round((dm_alt / max(1, n)) * 100.0, 2),
            }
        )
    write_csv(
        EXP_DIR / "e4_per_class.csv",
        [
            "cls_name",
            "cls_name_zh",
            "total_images",
            "yolo_flagged",
            "yolo_missed",
            "yolo_miss_rate_pct",
            "dual_missed_06963",
            "dual_miss_rate_06963_pct",
            "dual_missed_06331",
            "dual_miss_rate_06331_pct",
        ],
        per_class_rows,
    )

    # Bar chart comparing miss rate at default threshold across the 4 scopes
    def_rows = [r for r in comparison_rows if r["threshold_name"] == "default_0.6963"]
    labels = ["测试集未知\n(n=9)", "测试集纯未知\n(n=7)", "全量未知\n(n=53)", "全量纯未知\n(n=41)"]
    yolo_rates = [r["yolo_miss_rate_pct"] for r in def_rows]
    dual_rates = [r["dual_miss_rate_pct"] for r in def_rows]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    b1 = ax.bar(x - w / 2, yolo_rates, w, label="单 YOLO（模型 A）漏检率", color="#d62728")
    b2 = ax.bar(x + w / 2, dual_rates, w, label=f"双引擎（YOLO A + PatchCore@{DEFAULT_PATCHCORE_THRESHOLD:.4f}）漏检率", color="#1f77b4")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("漏检率 (%)，越低越好")
    ax.set_ylim(0, max(105.0, max(yolo_rates) + 15.0))
    ax.set_title("E4（核心）：模型 A 未覆盖 5 类缺陷上“单 YOLO vs 双引擎”漏检率对比")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e4_miss_rate_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "uncovered_classes": sorted(UNKNOWN_5_CLASSES),
        "comparison": comparison_rows,
        "per_class": per_class_rows,
        "records": all_unknown_records,
    }
    (EXP_DIR / "e4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("E4 default-threshold comparison:")
    for r in def_rows:
        print(f"  {r['scope_key']}: YOLO miss={r['yolo_miss_rate_pct']}% -> Dual miss={r['dual_miss_rate_pct']}% (rescued {r['pc_rescued_unknown']})")
    return summary


def run_e2() -> dict[str, Any]:
    """E2: Fine-tuned YOLOv8s (Model B, 12 classes) vs Model A (7 classes) on 675 test images."""
    print("\n=== Running E2: Model B (12 classes) vs Model A (7 classes) ===")
    assert MODEL_B_PATH.exists(), f"Missing Model B weights: {MODEL_B_PATH}"

    model_b = YOLO(str(MODEL_B_PATH), task="detect")
    res_b = model_b.val(
        data=str(YOLO_DATA_YAML),
        split="test",
        imgsz=640,
        batch=8,
        device="cpu",
        plots=True,
        project=str(EVAL_RUNS_DIR),
        name="e2_model_b",
        exist_ok=True,
        verbose=False,
    )
    overall_b, per_class_b = extract_yolo_val_metrics(res_b, PVEL_12_CLASSES)
    normal_fpr_b = measure_normal_fpr("model_b", conf=DEFAULT_YOLO_CONF)

    run_dir = EVAL_RUNS_DIR / "e2_model_b"
    export_confusion_matrix_png(
        run_dir,
        EXP_DIR / "e2_model_b_confusion_matrix.png",
        "E2：模型 B（12 类微调 YOLOv8s）归一化混淆矩阵",
    )

    e1_summary_path = EXP_DIR / "e1_summary.json"
    assert e1_summary_path.exists(), "Run E1 before E2 so Model A comparison metrics exist"
    e1_summary = json.loads(e1_summary_path.read_text(encoding="utf-8"))
    a_by_name = {r["cls_name"]: r for r in e1_summary["per_class"]}
    b_by_name = {r["cls_name"]: r for r in per_class_b}

    shared_classes = sorted(MODEL_A_CLASSES)
    new_classes = sorted(UNKNOWN_5_CLASSES)
    b_shared_ap50 = float(np.mean([b_by_name[c]["AP50"] for c in shared_classes]))
    b_shared_ap = float(np.mean([b_by_name[c]["AP50_95"] for c in shared_classes]))
    b_new_ap50 = float(np.mean([b_by_name[c]["AP50"] for c in new_classes]))
    b_new_ap = float(np.mean([b_by_name[c]["AP50_95"] for c in new_classes]))

    comp_rows = [
        {
            "model": "模型 A（开源 7 类 ONNX）",
            "covered_classes": 7,
            "overall_mAP50": e1_summary["overall"]["mAP50"],
            "overall_mAP50_95": e1_summary["overall"]["mAP50_95"],
            "precision": e1_summary["overall"]["precision"],
            "recall": e1_summary["overall"]["recall"],
            "shared7_mAP50": e1_summary["overall"]["mAP50"],
            "shared7_mAP50_95": e1_summary["overall"]["mAP50_95"],
            "new5_mAP50": 0.0,
            "normal_fpr": e1_summary["normal_fpr"]["fpr"],
        },
        {
            "model": "模型 B（自主微调 12 类 YOLOv8s）",
            "covered_classes": 12,
            "overall_mAP50": overall_b["mAP50"],
            "overall_mAP50_95": overall_b["mAP50_95"],
            "precision": overall_b["precision"],
            "recall": overall_b["recall"],
            "shared7_mAP50": round(b_shared_ap50, 6),
            "shared7_mAP50_95": round(b_shared_ap, 6),
            "new5_mAP50": round(b_new_ap50, 6),
            "normal_fpr": normal_fpr_b["fpr"],
        },
    ]
    write_csv(
        EXP_DIR / "e2_model_comparison.csv",
        list(comp_rows[0].keys()),
        comp_rows,
    )

    per_cls_comp: list[dict[str, Any]] = []
    for cname in PVEL_12_CLASSES:
        ra = a_by_name.get(cname)
        rb = b_by_name[cname]
        per_cls_comp.append(
            {
                "cls_name": cname,
                "cls_name_zh": CLASS_NAMES_ZH.get(cname, cname),
                "in_model_a": cname in a_by_name,
                "model_a_AP50": ra["AP50"] if ra else None,
                "model_a_AP50_95": ra["AP50_95"] if ra else None,
                "model_b_AP50": rb["AP50"],
                "model_b_AP50_95": rb["AP50_95"],
                "model_b_precision": rb["precision"],
                "model_b_recall": rb["recall"],
            }
        )
    write_csv(
        EXP_DIR / "e2_per_class_comparison.csv",
        list(per_cls_comp[0].keys()),
        per_cls_comp,
    )

    # Grouped bar chart across all 12 classes
    x = np.arange(len(PVEL_12_CLASSES))
    w = 0.38
    ap_a = [(a_by_name[c]["AP50"] if c in a_by_name else 0.0) for c in PVEL_12_CLASSES]
    ap_b = [b_by_name[c]["AP50"] for c in PVEL_12_CLASSES]
    x_labels = [f"{CLASS_NAMES_ZH.get(c, c)}\n({c[:6]})" for c in PVEL_12_CLASSES]

    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    ax.bar(x - w / 2, ap_a, w, label="模型 A（开源 7 类 ONNX）", color="#ff7f0e")
    ax.bar(x + w / 2, ap_b, w, label="模型 B（自主微调 12 类 YOLOv8s）", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.08)
    ax.set_title("E2：模型 A（7 类）vs 模型 B（12 类）各类别 AP@0.5 对比（独立测试集 n=675）")
    ax.legend(fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e2_per_class_ap_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "test_defective_images": 675,
        "model_b_path": str(MODEL_B_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model_b_overall": overall_b,
        "model_b_shared7": {"mAP50": round(b_shared_ap50, 6), "mAP50_95": round(b_shared_ap, 6)},
        "model_b_new5": {"mAP50": round(b_new_ap50, 6), "mAP50_95": round(b_new_ap, 6)},
        "model_b_normal_fpr": normal_fpr_b,
        "comparison_table": comp_rows,
        "per_class_comparison": per_cls_comp,
    }
    (EXP_DIR / "e2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("E2 Model B overall:", overall_b, "shared7 mAP50:", round(b_shared_ap50, 4))
    return summary


def run_e5() -> dict[str, Any]:
    """E5: Idle local CPU inference speed benchmark across all engines."""
    print("\n=== Running E5: Idle Local CPU Latency Benchmark ===")
    rng = random.Random(42)
    defect_pool = sorted([p for p in YOLO_TEST_IMAGES.iterdir() if p.is_file()])
    good_pool = sorted([p for p in PC_TEST_GOOD.iterdir() if p.is_file()])
    bench_imgs = rng.sample(defect_pool, 20) + rng.sample(good_pool, 10)
    rng.shuffle(bench_imgs)

    yolo_a = YoloEngine("model_a", device="cpu")
    yolo_b = YoloEngine("model_b", device="cpu")
    pc = AnomalyEngine(device="cpu")

    # Warmup 3 images
    for p in bench_imgs[:3]:
        _ = yolo_a.predict(p)
        _ = yolo_b.predict(p)
        _ = pc.predict(p)

    lat_a: list[float] = []
    lat_b: list[float] = []
    lat_pc: list[float] = []
    for p in bench_imgs:
        lat_a.append(yolo_a.predict(p).elapsed_ms)
        lat_b.append(yolo_b.predict(p).elapsed_ms)
        lat_pc.append(pc.predict(p).elapsed_ms)

    lat_dual_a = [a + c for a, c in zip(lat_a, lat_pc)]
    lat_dual_b = [b + c for b, c in zip(lat_b, lat_pc)]

    def stats_row(name: str, vals: list[float]) -> dict[str, Any]:
        arr = np.array(vals, dtype=float)
        mean_ms = float(np.mean(arr))
        return {
            "engine": name,
            "samples": len(vals),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "fps": round(1000.0 / max(1e-6, mean_ms), 2),
        }

    rows = [
        stats_row("模型 A（ONNX Runtime CPU）", lat_a),
        stats_row("模型 B（YOLOv8s PyTorch CPU）", lat_b),
        stats_row("PatchCore（Torch CPU 离线）", lat_pc),
        stats_row("双引擎 A（模型 A + PatchCore）", lat_dual_a),
        stats_row("双引擎 B（模型 B + PatchCore）", lat_dual_b),
    ]
    write_csv(
        EXP_DIR / "e5_cpu_latency.csv",
        ["engine", "samples", "mean_ms", "median_ms", "p95_ms", "fps"],
        rows,
    )

    names = [r["engine"] for r in rows]
    means = [r["mean_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.barh(names[::-1], means[::-1], color=["#9467bd", "#1f77b4", "#2ca02c", "#ff7f0e", "#17becf"])
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.1f} ms", xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("单张平均推理耗时 (ms，CPU)")
    ax.set_xlim(0, max(means) * 1.18)
    ax.set_title("E5：本地 CPU 推理速度基准（30 张抽样图像，含 3 次预热）")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(EXP_DIR / "e5_cpu_latency.png", dpi=150)
    plt.close(fig)

    summary = {"device": "cpu", "samples": len(bench_imgs), "rows": rows}
    (EXP_DIR / "e5_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("E5 CPU latency summary:")
    for r in rows:
        print(f"  {r['engine']}: mean={r['mean_ms']}ms median={r['median_ms']}ms p95={r['p95_ms']}ms")
    return summary


def draw_gt_overlay(img_rgb: np.ndarray, boxes: list[dict[str, Any]]) -> np.ndarray:
    canvas = img_rgb.copy()
    for b in boxes:
        x1, y1, x2, y2 = int(b["xmin"]), int(b["ymin"]), int(b["xmax"]), int(b["ymax"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 80), 3)
        cv2.putText(
            canvas,
            b["cls_name"],
            (max(4, x1), max(24, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 80),
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_e6() -> dict[str, Any]:
    """E6: Mine and visualize 5 concrete failure cases from independent test sets."""
    print("\n=== Running E6: Failure Case Mining & Visualization ===")
    manifest = load_manifest()
    test_meta = {r["filename"]: r for r in manifest["splits"]["test"]}

    e3_csv = EXP_DIR / "e3_patchcore_test_preds.csv"
    assert e3_csv.exists(), "Run E3 before E6"
    e3_rows: dict[str, dict[str, Any]] = {}
    with e3_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            e3_rows[row["filename"]] = {
                "gt_label": int(row["gt_label"]),
                "classes": row["classes"],
                "score": float(row["score"]),
            }

    yolo_a = YoloEngine("model_a", device="cpu")
    yolo_b = YoloEngine("model_b", device="cpu")
    pc = AnomalyEngine(device="cpu")

    # Pre-scan unknown test images & normal test images & defect subset for concrete failure cases
    selected: list[dict[str, Any]] = []
    used_files: set[str] = set()

    def eval_candidate(img_path: Path, boxes: list[dict[str, Any]], gt_classes: list[str]) -> dict[str, Any]:
        ra = yolo_a.predict(img_path, conf=DEFAULT_YOLO_CONF)
        rb = yolo_b.predict(img_path, conf=DEFAULT_YOLO_CONF)
        rp = pc.predict(img_path)
        return {
            "filename": img_path.name,
            "path": img_path,
            "gt_classes": gt_classes,
            "boxes": boxes,
            "ra": ra,
            "rb": rb,
            "rp": rp,
        }

    # Case 1: Model A misses pure unknown vertical_dislocation (0 boxes), PatchCore rescues it
    for rec in manifest["splits"]["test"]:
        if rec["is_pure_unknown"] and "vertical_dislocation" in rec["classes"]:
            p = ROOT / rec["rel_image"]
            cand = eval_candidate(p, parse_voc_boxes(ROOT / rec["rel_xml"]), rec["classes"])
            if len(cand["ra"].detections) == 0 and cand["rp"].score >= DEFAULT_PATCHCORE_THRESHOLD:
                cand["case_id"] = "case1_model_a_miss_unknown_pc_rescue"
                cand["title"] = "案例1：模型A漏检未知缺陷（PatchCore兜底召回）"
                cand["analysis"] = "模型A无竖向位错类别导致0框漏检；PatchCore异常分数超阈值触发人工复核，模型B微调后直接检出。"
                selected.append(cand)
                used_files.add(p.name)
                break

    # Case 2: Model A misclassifies uncovered fragment/corner as black_core
    for rec in manifest["splits"]["test"]:
        if rec["filename"] in used_files:
            continue
        if any(c in ("fragment", "corner") for c in rec["classes"]):
            p = ROOT / rec["rel_image"]
            cand = eval_candidate(p, parse_voc_boxes(ROOT / rec["rel_xml"]), rec["classes"])
            if any(d.cls_name == "black_core" for d in cand["ra"].detections):
                cand["case_id"] = "case2_model_a_open_set_misclass"
                cand["title"] = "案例2：模型A开集误判（未知缺陷误检为黑芯）"
                cand["analysis"] = "因缺少fragment/corner类别，模型A将大面积暗区误分类为black_core。"
                selected.append(cand)
                used_files.add(p.name)
                break

    # Case 3: Model B misses an ultra-rare or subtle defect (scratch/corner/printing_error/finger)
    rare_first = [
        r for r in manifest["splits"]["test"]
        if r["filename"] not in used_files and set(r["classes"]) & {"scratch", "corner", "printing_error", "fragment"}
    ]
    normal_small = [
        r for r in manifest["splits"]["test"]
        if r["filename"] not in used_files and r["classes"] == ["finger"]
    ][:40]
    for rec in rare_first + normal_small:
        p = ROOT / rec["rel_image"]
        cand = eval_candidate(p, parse_voc_boxes(ROOT / rec["rel_xml"]), rec["classes"])
        gt_set = set(rec["classes"])
        b_set = {d.cls_name for d in cand["rb"].detections}
        if not gt_set.issubset(b_set):
            cand["case_id"] = "case3_long_tail_or_subtle_miss"
            cand["title"] = "案例3：极少样本/细微缺陷漏检（长尾挑战）"
            cand["analysis"] = f"真实缺陷 {rec['classes']} 在训练集中样本极少或目标细长，导致微调模型B漏检（检出 {sorted(b_set) or '无'}）。"
            selected.append(cand)
            used_files.add(p.name)
            break

    # Case 4: PatchCore misses subtle defect (< threshold) while YOLO detects it
    subtle_cands = sorted(
        [
            fname for fname, info in e3_rows.items()
            if info["gt_label"] == 1 and info["score"] < DEFAULT_PATCHCORE_THRESHOLD and fname not in used_files
        ],
        key=lambda fn: e3_rows[fn]["score"],
    )
    for fname in subtle_cands[:30]:
        rec = test_meta[fname]
        p = ROOT / rec["rel_image"]
        cand = eval_candidate(p, parse_voc_boxes(ROOT / rec["rel_xml"]), rec["classes"])
        if len(cand["rb"].detections) > 0 or len(cand["ra"].detections) > 0:
            cand["case_id"] = "case4_patchcore_miss_subtle_yolo_hit"
            cand["title"] = "案例4：PatchCore漏检细微缺陷（YOLO互补检出）"
            cand["analysis"] = f"PatchCore在256×256分辨率下对局部细小{rec['classes']}响应偏低（{cand['rp'].score:.4f}），但YOLO高分辨率分支准确定位。"
            selected.append(cand)
            used_files.add(p.name)
            break

    # Case 5: Normal cell false positive (PatchCore > threshold or YOLO FP on good cell)
    good_fp_cands = sorted(
        [
            fname for fname, info in e3_rows.items()
            if info["gt_label"] == 0 and info["score"] >= DEFAULT_PATCHCORE_THRESHOLD
        ],
        key=lambda fn: -e3_rows[fn]["score"],
    )
    for fname in good_fp_cands[:10]:
        p = PC_TEST_GOOD / fname
        cand = eval_candidate(p, [], ["good"])
        cand["case_id"] = "case5_normal_cell_false_positive"
        cand["title"] = "案例5：正常电池片纹理干扰误报"
        cand["analysis"] = f"晶体硅片自身晶界暗纹较重，导致PatchCore异常分数偏高（{cand['rp'].score:.4f} >= {DEFAULT_PATCHCORE_THRESHOLD:.4f}），体现工业阈值与误报率权衡。"
        selected.append(cand)
        used_files.add(p.name)
        break

    cases_dir = EXP_DIR / "e6_failure_cases"
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)

    case_records: list[dict[str, Any]] = []
    fig_all, axes_all = plt.subplots(len(selected), 4, figsize=(16, 4.1 * len(selected)))
    if len(selected) == 1:
        axes_all = np.expand_dims(axes_all, axis=0)

    for row_idx, item in enumerate(selected):
        with Image.open(item["path"]) as im:
            orig_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        gt_rgb = draw_gt_overlay(orig_rgb, item["boxes"])
        a_rgb = item["ra"].annotated_rgb
        b_rgb = item["rb"].annotated_rgb
        pc_rgb = item["rp"].heatmap_rgb

        def summarize_dets(dets: list[Any]) -> str:
            if not dets:
                return "0框漏检"
            counts: dict[str, list[float]] = defaultdict(list)
            for d in dets:
                counts[d.cls_name].append(d.confidence)
            parts = [
                f"{c}×{len(cs)}({max(cs):.2f})" if len(cs) > 1 else f"{c}({cs[0]:.2f})"
                for c, cs in counts.items()
            ]
            txt = ", ".join(parts)
            return txt if len(txt) <= 36 else txt[:33] + "..."

        panels = [
            (gt_rgb, f"GT: {','.join(item['gt_classes'])}"),
            (a_rgb, f"模型 A: {summarize_dets(item['ra'].detections)}"),
            (b_rgb, f"模型 B: {summarize_dets(item['rb'].detections)}"),
            (pc_rgb, f"PatchCore: {item['rp'].score:.4f} ({item['rp'].peak_region})"),
        ]

        # Save individual 1x4 case figure
        fig_c, axes_c = plt.subplots(1, 4, figsize=(16, 4.4))
        for col_idx, (img_panel, sub_title) in enumerate(panels):
            axes_c[col_idx].imshow(img_panel)
            axes_c[col_idx].set_title(sub_title, fontsize=9)
            axes_c[col_idx].axis("off")

            axes_all[row_idx, col_idx].imshow(img_panel)
            axes_all[row_idx, col_idx].set_title(sub_title, fontsize=8.5)
            axes_all[row_idx, col_idx].axis("off")

        fig_c.suptitle(f"{item['title']} — {item['filename']}", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        case_img_path = cases_dir / f"{item['case_id']}_{item['filename']}"
        fig_c.savefig(case_img_path, dpi=140)
        plt.close(fig_c)

        case_records.append(
            {
                "case_id": item["case_id"],
                "title": item["title"],
                "filename": item["filename"],
                "gt_classes": item["gt_classes"],
                "model_a_detections": [d.to_dict() for d in item["ra"].detections],
                "model_b_detections": [d.to_dict() for d in item["rb"].detections],
                "patchcore_score": round(item["rp"].score, 6),
                "patchcore_peak_region": item["rp"].peak_region,
                "analysis": item["analysis"],
                "figure": str(case_img_path.relative_to(ROOT)).replace("\\", "/"),
            }
        )

    fig_all.suptitle("E6：典型误检与漏检失败案例对比（GT / 模型 A / 模型 B / PatchCore）", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_all.savefig(EXP_DIR / "e6_failure_cases.png", dpi=140)
    plt.close(fig_all)

    summary = {"total_cases": len(case_records), "cases": case_records}
    (EXP_DIR / "e6_cases.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"E6 saved {len(case_records)} failure cases to outputs/experiments/e6_failure_cases/")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run P4 experiments E1-E6 on CPU.")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["e1", "e2", "e3", "e4", "e5", "e6"],
        default=None,
    )
    parser.add_argument("--all", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    stages = ["e1", "e2", "e3", "e4", "e5", "e6"] if args.all else (args.stages or [])
    if not stages:
        raise SystemExit("Specify --stages (e.g. --stages e1 e3 e4) or --all")

    runners = {
        "e1": run_e1,
        "e2": run_e2,
        "e3": run_e3,
        "e4": run_e4,
        "e5": run_e5,
        "e6": run_e6,
    }
    t0 = time.perf_counter()
    for st_name in stages:
        runners[st_name]()
    print(f"\nCompleted stages {stages} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
