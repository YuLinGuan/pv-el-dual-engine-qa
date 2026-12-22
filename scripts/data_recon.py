"""Phase 1 PVEL-AD dataset reconnaissance script.

Scans dataset directory structure, detects annotation format (Pascal VOC XML,
YOLO txt, or COCO JSON), counts images/boxes per class and split, checks
defect-free images and test-set labels, renders 20 random ground-truth samples
plus a 4x5 grid, and saves summary statistics and charts to outputs/phase1/.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

EXPECTED_PVEL_CLASSES = [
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

NORMAL_DIR_KEYWORDS = {
    "normal",
    "good",
    "ok",
    "defect_free",
    "defect-free",
    "no_defect",
    "no-defect",
    "negative",
    "normal_cell",
    "normal_cells",
}

PALETTE = [
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 52),
    (0, 212, 187),
    (44, 153, 168),
    (0, 194, 255),
]


def infer_split(rel_path: Path) -> str:
    """Infer dataset split from relative path components."""
    parts = [p.lower() for p in rel_path.parts[:-1]]
    for idx, part in enumerate(parts):
        if part == "othertypes" and idx + 1 < len(parts):
            return f"othertypes/{parts[idx + 1]}"
        if part == "trainval":
            return "trainval"
        if part in {"train", "training"}:
            return "train"
        if part in {"val", "valid", "validation"}:
            return "val"
        if part in {"test", "testing"}:
            return "test"
    for part in parts:
        if "train" in part:
            return "train"
        if "val" in part:
            return "val"
        if "test" in part:
            return "test"
    return "unspecified"


def is_normal_folder(rel_path: Path) -> bool:
    """Check if any parent directory indicates defect-free/normal samples."""
    return any(p.lower() in NORMAL_DIR_KEYWORDS for p in rel_path.parts[:-1])


def parse_voc_xml(xml_path: Path) -> list[dict[str, Any]]:
    """Parse bounding boxes from a Pascal VOC XML file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or not (name_el.text or "").strip():
            continue
        cls_name = name_el.text.strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = int(float(bnd.findtext("xmin", "0")))
            ymin = int(float(bnd.findtext("ymin", "0")))
            xmax = int(float(bnd.findtext("xmax", "0")))
            ymax = int(float(bnd.findtext("ymax", "0")))
        except ValueError:
            continue
        boxes.append({"class": cls_name, "bbox": [xmin, ymin, xmax, ymax]})
    return boxes


def load_yolo_names(data_dir: Path) -> dict[int, str]:
    """Load class names for YOLO format from data.yaml or classes.txt if available."""
    for yaml_name in ("data.yaml", "dataset.yaml"):
        yp = data_dir / yaml_name
        if yp.exists():
            import yaml

            cfg = yaml.safe_load(yp.read_text(encoding="utf-8", errors="ignore"))
            names = cfg.get("names") if isinstance(cfg, dict) else None
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
    for txt_name in ("classes.txt", "labels.txt"):
        tp = data_dir / txt_name
        if tp.exists():
            lines = [ln.strip() for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return {i: ln for i, ln in enumerate(lines)}
    return {}


def parse_yolo_txt(
    txt_path: Path, width: int, height: int, id_to_name: dict[int, str]
) -> list[dict[str, Any]]:
    """Parse normalized bounding boxes from a YOLO txt file."""
    boxes: list[dict[str, Any]] = []
    content = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return boxes
    for line in content.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        xmin = int((xc - bw / 2.0) * width)
        ymin = int((yc - bh / 2.0) * height)
        xmax = int((xc + bw / 2.0) * width)
        ymax = int((yc + bh / 2.0) * height)
        cls_name = id_to_name.get(cls_id, str(cls_id))
        boxes.append({"class": cls_name, "bbox": [xmin, ymin, xmax, ymax]})
    return boxes


def summarize_tree(data_dir: Path, max_depth: int = 3) -> list[dict[str, Any]]:
    """Summarize directory tree up to max_depth."""
    rows = []
    for d in sorted([data_dir, *[p for p in data_dir.rglob("*") if p.is_dir()]]):
        rel = d.relative_to(data_dir)
        depth = len(rel.parts)
        if depth > max_depth:
            continue
        direct_files = [f for f in d.iterdir() if f.is_file()]
        ext_counts = Counter(f.suffix.lower() for f in direct_files)
        rows.append(
            {
                "path": "." if str(rel) == "." else str(rel).replace("\\", "/"),
                "depth": depth,
                "direct_files": len(direct_files),
                "ext_counts": dict(ext_counts),
            }
        )
    return rows


def draw_gt_boxes(img_path: Path, boxes: list[dict[str, Any]], class_to_idx: dict[str, int]) -> np.ndarray:
    """Read image and draw ground-truth bounding boxes with labels."""
    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    for b in boxes:
        cls_name = b["class"]
        x1, y1, x2, y2 = b["bbox"]
        color = PALETTE[class_to_idx.get(cls_name, 0) % len(PALETTE)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = cls_name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 4, ty1 + th + 6), color, -1)
        cv2.putText(
            img,
            label,
            (x1 + 2, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return img


def save_grid(images: list[np.ndarray], out_path: Path, cols: int = 5, rows: int = 4) -> None:
    """Save up to rows*cols images as a single overview grid."""
    if not images:
        return
    tile_w, tile_h = 320, 320
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, im in enumerate(images[: rows * cols]):
        r, c = divmod(idx, cols)
        resized = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    cv2.imwrite(str(out_path), canvas)


def plot_class_distribution(
    class_counts_by_split: dict[str, Counter[str]], out_png: Path
) -> None:
    """Plot bar chart of bounding box counts per class."""
    total_counter: Counter[str] = Counter()
    for cnt in class_counts_by_split.values():
        total_counter.update(cnt)

    if not total_counter:
        return

    classes = [c for c, _ in total_counter.most_common()]
    counts = [total_counter[c] for c in classes]

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.45 * len(classes) + 1.5)))
    y_pos = np.arange(len(classes))
    bars = ax.barh(y_pos, counts, color="#2b6cb0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes)
    ax.invert_yaxis()
    ax.set_xlabel("Bounding Box Count")
    ax.set_title("PVEL-AD Bounding Box Distribution by Class")
    for bar, val in zip(bars, counts):
        ax.text(val + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def run_recon(data_dir: Path, output_dir: Path, num_vis: int, seed: int) -> dict[str, Any]:
    """Execute full reconnaissance on data_dir and write artifacts to output_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "gt_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_files = [p for p in data_dir.rglob("*") if p.is_file()]
    ext_counts = Counter(p.suffix.lower() for p in all_files)

    images = sorted([p for p in all_files if p.suffix.lower() in IMAGE_EXTS])
    xml_files = sorted([p for p in all_files if p.suffix.lower() == ".xml"])
    txt_files = sorted(
        [
            p
            for p in all_files
            if p.suffix.lower() == ".txt" and p.name.lower() not in {"classes.txt", "labels.txt", "readme.txt"}
        ]
    )
    json_files = sorted([p for p in all_files if p.suffix.lower() == ".json"])

    if xml_files and len(xml_files) >= len(txt_files):
        ann_format = "voc_xml"
    elif txt_files:
        ann_format = "yolo_txt"
    elif json_files:
        ann_format = "coco_json"
    else:
        ann_format = "none_detected"

    # Build annotation lookup maps by stem (and split-aware stem if duplicates exist)
    xml_by_stem: dict[str, list[Path]] = defaultdict(list)
    for xp in xml_files:
        xml_by_stem[xp.stem].append(xp)

    txt_by_stem: dict[str, list[Path]] = defaultdict(list)
    for tp in txt_files:
        txt_by_stem[tp.stem].append(tp)

    yolo_names = load_yolo_names(data_dir) if ann_format == "yolo_txt" else {}

    coco_boxes_by_filename: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if ann_format == "coco_json":
        for jp in json_files:
            try:
                coco = json.loads(jp.read_text(encoding="utf-8"))
                if not isinstance(coco, dict) or "images" not in coco or "annotations" not in coco:
                    continue
                cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
                img_map = {im["id"]: im["file_name"] for im in coco.get("images", [])}
                for ann in coco.get("annotations", []):
                    fname = img_map.get(ann["image_id"])
                    if not fname:
                        continue
                    x, y, w, h = ann["bbox"]
                    coco_boxes_by_filename[Path(fname).name].append(
                        {"class": cat_map.get(ann["category_id"], str(ann["category_id"])), "bbox": [int(x), int(y), int(x + w), int(y + h)]}
                    )
            except Exception:
                continue

    split_image_counts: Counter[str] = Counter()
    split_annotated_image_counts: Counter[str] = Counter()
    split_zero_box_counts: Counter[str] = Counter()
    split_unlabeled_counts: Counter[str] = Counter()
    split_normal_folder_counts: Counter[str] = Counter()
    class_counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    resolution_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    annotated_records: list[dict[str, Any]] = []
    boxes_per_image: list[int] = []

    def match_ann(candidates: list[Path], img_split: str) -> Path | None:
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        for c in candidates:
            if infer_split(c.relative_to(data_dir)) == img_split:
                return c
        return candidates[0]

    for img_path in images:
        rel = img_path.relative_to(data_dir)
        split = infer_split(rel)
        split_image_counts[split] += 1

        try:
            with Image.open(img_path) as im:
                w, h = im.size
                mode = im.mode
            resolution_counts[f"{w}x{h}"] += 1
            mode_counts[mode] += 1
        except Exception:
            w, h = 0, 0

        if is_normal_folder(rel):
            split_normal_folder_counts[split] += 1

        boxes: list[dict[str, Any]] = []
        has_ann_file = False

        if ann_format == "voc_xml":
            ann_path = match_ann(xml_by_stem.get(img_path.stem, []), split)
            if ann_path is not None:
                has_ann_file = True
                boxes = parse_voc_xml(ann_path)
        elif ann_format == "yolo_txt":
            ann_path = match_ann(txt_by_stem.get(img_path.stem, []), split)
            if ann_path is not None and w > 0 and h > 0:
                has_ann_file = True
                boxes = parse_yolo_txt(ann_path, w, h, yolo_names)
        elif ann_format == "coco_json":
            if img_path.name in coco_boxes_by_filename:
                has_ann_file = True
                boxes = coco_boxes_by_filename[img_path.name]

        if has_ann_file:
            split_annotated_image_counts[split] += 1
            boxes_per_image.append(len(boxes))
            if len(boxes) == 0:
                split_zero_box_counts[split] += 1
            else:
                for b in boxes:
                    class_counts_by_split[split][b["class"]] += 1
                annotated_records.append({"img_path": img_path, "split": split, "boxes": boxes})
        else:
            split_unlabeled_counts[split] += 1

    all_classes_counter: Counter[str] = Counter()
    for cnt in class_counts_by_split.values():
        all_classes_counter.update(cnt)

    observed_classes = set(all_classes_counter.keys())
    expected_set = set(EXPECTED_PVEL_CLASSES)

    # Render random GT visualizations
    rng = random.Random(seed)
    vis_samples = rng.sample(annotated_records, min(num_vis, len(annotated_records)))
    class_to_idx = {c: i for i, c in enumerate(sorted(observed_classes))}
    vis_images: list[np.ndarray] = []
    vis_saved: list[str] = []
    for idx, rec in enumerate(vis_samples):
        plotted = draw_gt_boxes(rec["img_path"], rec["boxes"], class_to_idx)
        vis_images.append(plotted)
        out_img = vis_dir / f"gt_{idx:02d}_{rec['split']}_{rec['img_path'].stem}.jpg"
        cv2.imwrite(str(out_img), plotted)
        vis_saved.append(str(out_img.relative_to(output_dir)).replace("\\", "/"))

    if vis_images:
        save_grid(vis_images, vis_dir / "grid_20.png", cols=5, rows=4)

    # Save CSV
    splits_order = sorted(split_image_counts.keys())
    csv_path = output_dir / "class_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", *splits_order, "total"])
        for cls_name in sorted(observed_classes, key=lambda c: -all_classes_counter[c]):
            row = [cls_name, *[class_counts_by_split[s][cls_name] for s in splits_order], all_classes_counter[cls_name]]
            writer.writerow(row)

    # Save chart
    plot_class_distribution(class_counts_by_split, output_dir / "class_distribution.png")

    stats = {
        "data_dir": str(data_dir),
        "annotation_format": ann_format,
        "total_files": len(all_files),
        "file_extensions": dict(ext_counts),
        "directory_tree": summarize_tree(data_dir),
        "total_images": len(images),
        "images_by_split": dict(split_image_counts),
        "annotated_images_by_split": dict(split_annotated_image_counts),
        "zero_box_annotated_images_by_split": dict(split_zero_box_counts),
        "unlabeled_images_by_split": dict(split_unlabeled_counts),
        "normal_folder_images_by_split": dict(split_normal_folder_counts),
        "total_boxes": sum(all_classes_counter.values()),
        "class_counts_total": dict(all_classes_counter.most_common()),
        "class_counts_by_split": {s: dict(cnt) for s, cnt in class_counts_by_split.items()},
        "expected_12_classes_present": sorted(expected_set & observed_classes),
        "expected_12_classes_missing": sorted(expected_set - observed_classes),
        "unexpected_extra_classes": sorted(observed_classes - expected_set),
        "top_resolutions": dict(resolution_counts.most_common(15)),
        "image_modes": dict(mode_counts),
        "boxes_per_annotated_image": {
            "min": min(boxes_per_image) if boxes_per_image else 0,
            "max": max(boxes_per_image) if boxes_per_image else 0,
            "mean": round(sum(boxes_per_image) / len(boxes_per_image), 3) if boxes_per_image else 0,
        },
        "test_set_has_labels": split_annotated_image_counts.get("test", 0) > 0,
        "gt_vis_count": len(vis_saved),
        "gt_vis_files": vis_saved,
    }

    stats_path = output_dir / "data_recon_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="PVEL-AD dataset reconnaissance.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "pvel-ad")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "phase1")
    parser.add_argument("--num-vis", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = run_recon(args.data_dir, args.output_dir, args.num_vis, args.seed)
    print(json.dumps({k: stats[k] for k in ("annotation_format", "total_images", "total_boxes", "images_by_split", "test_set_has_labels")}, indent=2, ensure_ascii=False))
    print(f"Saved stats to {args.output_dir / 'data_recon_stats.json'}")


if __name__ == "__main__":
    main()
