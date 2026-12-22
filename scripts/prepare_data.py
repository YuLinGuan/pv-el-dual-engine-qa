"""Phase 2 data preparation script for PVEL-AD.

Performs:
1. Stratified 70/15/15 split of the 4,500 labeled images in trainval/.
2. Disjoint sampling of normal (good) images from othertypes/good/.
3. Pascal VOC XML -> YOLO .txt label conversion and population of:
   - data/pvel_yolo/ (full 12-class dataset + 300 normal bg images in train)
   - data/pvel_yolo_smoke/ (10% stratified smoke-test subset)
   - data/pvel_patchcore/ (train/good, val/{good,defect}, test/{good,defect})
4. Manifest export (data/splits/manifest.json, outputs/phase2/split_summary.json),
   label bounds validation, and 2x5 visual check grid (outputs/phase2/yolo_label_check.png).
"""

from __future__ import annotations

import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent.parent

SEED = 42
PVEL_ROOT = ROOT / "data" / "pvel-ad" / "solar_cell_EL_image" / "PVELAD" / "EL2021"
TRAINVAL_DIR = PVEL_ROOT / "trainval"
ANNOTATIONS_DIR = TRAINVAL_DIR / "Annotations"
JPEG_DIR = TRAINVAL_DIR / "JPEGImages"
GOOD_DIR = PVEL_ROOT / "othertypes" / "good"
CLASSES_FILE = PVEL_ROOT / "annotation_classes.txt"

YOLO_DIR = ROOT / "data" / "pvel_yolo"
SMOKE_DIR = ROOT / "data" / "pvel_yolo_smoke"
PATCHCORE_DIR = ROOT / "data" / "pvel_patchcore"
SPLITS_DIR = ROOT / "data" / "splits"
PHASE2_OUT = ROOT / "outputs" / "phase2"

EXPECTED_CLASSES = [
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

MODEL_A_CLASSES = {
    "black_core",
    "crack",
    "finger",
    "horizontal_dislocation",
    "short_circuit",
    "star_crack",
    "thick_line",
}
UNKNOWN_CLASSES = set(EXPECTED_CLASSES) - MODEL_A_CLASSES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink src to dst on same filesystem, falling back to shutil.copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def reset_dir(path: Path) -> None:
    """Remove and recreate directory cleanly for idempotent runs."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_classes() -> list[str]:
    """Load and verify the 12 official PVEL-AD class names."""
    classes = [
        line.strip()
        for line in CLASSES_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert classes == EXPECTED_CLASSES, f"Unexpected classes: {classes}"
    return classes


def parse_voc_record(
    xml_path: Path,
    img_path: Path,
    cls_to_id: dict[str, int],
) -> dict[str, Any]:
    """Parse one VOC XML annotation and validate box bounds against image size."""
    root = ET.parse(xml_path).getroot()
    with Image.open(img_path) as im:
        width, height = im.size

    boxes: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in cls_to_id:
            raise ValueError(f"Unknown class '{name}' in {xml_path}")
        bnd = obj.find("bndbox")
        if bnd is None:
            raise ValueError(f"Missing bndbox in {xml_path}")
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        xmin = max(0.0, min(float(width), xmin))
        ymin = max(0.0, min(float(height), ymin))
        xmax = max(0.0, min(float(width), xmax))
        ymax = max(0.0, min(float(height), ymax))
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid box ({xmin},{ymin},{xmax},{ymax}) in {xml_path}")
        boxes.append(
            {
                "cls_id": cls_to_id[name],
                "cls_name": name,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )

    if not boxes:
        raise ValueError(f"Zero boxes in {xml_path}")

    return {
        "stem": xml_path.stem,
        "img_path": img_path,
        "xml_path": xml_path,
        "width": width,
        "height": height,
        "boxes": boxes,
        "classes": sorted({b["cls_name"] for b in boxes}),
    }


def stratified_split(
    records: list[dict[str, Any]],
    cls_to_id: dict[str, int],
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Stratify labeled records into 70/15/15 train/val/test by rarest class per image."""
    img_cls_freq: Counter[str] = Counter()
    for rec in records:
        for c in rec["classes"]:
            img_cls_freq[c] += 1

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        rarest_cls = min(
            rec["classes"],
            key=lambda c: (img_cls_freq[c], cls_to_id[c]),
        )
        rec["stratum"] = rarest_cls
        strata[rarest_cls].append(rec)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for cls_name in sorted(strata.keys(), key=lambda c: (img_cls_freq[c], cls_to_id[c])):
        group = sorted(strata[cls_name], key=lambda r: r["stem"])
        rng.shuffle(group)
        n = len(group)
        if n == 2:
            n_train, n_val, n_test = 1, 0, 1
        elif n == 3:
            n_train, n_val, n_test = 1, 1, 1
        else:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
            n_train = n - n_val - n_test
        assert n_train + n_val + n_test == n and n_train >= 1 and n_test >= 1
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for split_name in splits:
        splits[split_name].sort(key=lambda r: r["stem"])

    train_stems = {r["stem"] for r in splits["train"]}
    val_stems = {r["stem"] for r in splits["val"]}
    test_stems = {r["stem"] for r in splits["test"]}
    assert len(train_stems) + len(val_stems) + len(test_stems) == len(records)
    assert not (train_stems & val_stems)
    assert not (train_stems & test_stems)
    assert not (val_stems & test_stems)

    for split_name in ("train", "test"):
        present = {c for r in splits[split_name] for c in r["classes"]}
        missing = set(EXPECTED_CLASSES) - present
        assert not missing, f"Split {split_name} missing classes: {missing}"

    return splits


def stratified_subset(
    records: list[dict[str, Any]],
    target_n: int,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Pick a stratified subset of ~target_n records preserving rare strata."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_stratum[rec["stratum"]].append(rec)

    ratio = target_n / max(1, len(records))
    chosen: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum.keys()):
        group = list(by_stratum[stratum])
        rng.shuffle(group)
        k = max(1, round(len(group) * ratio))
        chosen.extend(group[: min(k, len(group))])

    if len(chosen) > target_n:
        chosen_set = set()
        # Keep at least 1 from every stratum, trim excess from largest strata
        kept: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in chosen:
            grouped[r["stratum"]].append(r)
        for s in sorted(grouped.keys()):
            kept.append(grouped[s][0])
            chosen_set.add(grouped[s][0]["stem"])
        rest = [r for r in chosen if r["stem"] not in chosen_set]
        rng.shuffle(rest)
        need = max(0, target_n - len(kept))
        chosen = kept + rest[:need]

    chosen.sort(key=lambda r: r["stem"])
    return chosen


def write_yolo_label(rec: dict[str, Any], dst_txt: Path) -> list[tuple[int, float, float, float, float]]:
    """Convert VOC boxes to normalized YOLO lines and write to dst_txt."""
    w_img = float(rec["width"])
    h_img = float(rec["height"])
    lines: list[str] = []
    parsed: list[tuple[int, float, float, float, float]] = []
    for box in rec["boxes"]:
        bw = max(0.0, min(1.0, (box["xmax"] - box["xmin"]) / w_img))
        bh = max(0.0, min(1.0, (box["ymax"] - box["ymin"]) / h_img))
        cx = max(0.0, min(1.0, ((box["xmin"] + box["xmax"]) * 0.5) / w_img))
        cy = max(0.0, min(1.0, ((box["ymin"] + box["ymax"]) * 0.5) / h_img))
        assert bw > 0.0 and bh > 0.0, f"Zero-area YOLO box in {rec['stem']}"
        cls_id = int(box["cls_id"])
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        parsed.append((cls_id, cx, cy, bw, bh))
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    dst_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return parsed


def validate_yolo_labels(yolo_root: Path, nc: int = 12) -> dict[str, int]:
    """Validate all YOLO label files under yolo_root for bounds and image pairing."""
    stats: dict[str, int] = {}
    for split_dir in sorted((yolo_root / "images").iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        img_files = sorted([p for p in split_dir.iterdir() if p.is_file()])
        lbl_dir = yolo_root / "labels" / split
        total_boxes = 0
        empty_labels = 0
        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            assert lbl_p.exists(), f"Missing label for {img_p}"
            content = lbl_p.read_text(encoding="utf-8").strip()
            if not content:
                empty_labels += 1
                continue
            for line in content.splitlines():
                parts = line.split()
                assert len(parts) == 5, f"Bad line in {lbl_p}: {line}"
                cls_id = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                assert 0 <= cls_id < nc, f"Bad class {cls_id} in {lbl_p}"
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0, f"Center OOB in {lbl_p}"
                assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0, f"Size OOB in {lbl_p}"
                total_boxes += 1
        stats[f"{split}_images"] = len(img_files)
        stats[f"{split}_empty_labels"] = empty_labels
        stats[f"{split}_boxes"] = total_boxes
    return stats


def render_yolo_check_grid(
    yolo_root: Path,
    classes: list[str],
    out_path: Path,
    seed: int = SEED,
) -> None:
    """Render a 2x5 visual check grid of 10 labeled YOLO train/val images."""
    rng = random.Random(seed)
    candidates = []
    for split in ("train", "val"):
        lbl_dir = yolo_root / "labels" / split
        img_dir = yolo_root / "images" / split
        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            if lbl_p.read_text(encoding="utf-8").strip():
                img_p = next(
                    (p for p in img_dir.glob(f"{lbl_p.stem}.*") if p.suffix.lower() in IMAGE_EXTS),
                    None,
                )
                if img_p is not None:
                    candidates.append((split, img_p, lbl_p))

    chosen = rng.sample(candidates, min(10, len(candidates)))
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes_flat = axes.flatten()
    for ax in axes_flat:
        ax.axis("off")

    for ax, (split, img_p, lbl_p) in zip(axes_flat, chosen):
        img = cv2.imread(str(img_p))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        cls_names = []
        for line in lbl_p.read_text(encoding="utf-8").strip().splitlines():
            cid, cx, cy, bw, bh = line.split()
            cid_i = int(cid)
            cx_f, cy_f, bw_f, bh_f = float(cx), float(cy), float(bw), float(bh)
            x1 = int((cx_f - bw_f * 0.5) * w)
            y1 = int((cy_f - bh_f * 0.5) * h)
            x2 = int((cx_f + bw_f * 0.5) * w)
            y2 = int((cy_f + bh_f * 0.5) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 80), 3)
            label = classes[cid_i]
            cls_names.append(label)
            cv2.putText(
                img,
                label,
                (max(4, x1), max(24, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 220, 0),
                2,
                cv2.LINE_AA,
            )
        ax.imshow(img)
        ax.set_title(f"{split}: {img_p.stem}\n{', '.join(sorted(set(cls_names)))}", fontsize=9)

    fig.suptitle("YOLO Label Verification Grid (10 Random Converted Samples)", fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_splits(
    splits: dict[str, list[dict[str, Any]]],
    classes: list[str],
) -> dict[str, Any]:
    """Compute per-class image and box counts across train/val/test."""
    per_class: dict[str, dict[str, dict[str, int]]] = {}
    for cls_name in classes:
        per_class[cls_name] = {}
        for split_name in ("train", "val", "test"):
            recs = splits[split_name]
            img_cnt = sum(1 for r in recs if cls_name in r["classes"])
            box_cnt = sum(
                1 for r in recs for b in r["boxes"] if b["cls_name"] == cls_name
            )
            per_class[cls_name][split_name] = {"images": img_cnt, "boxes": box_cnt}

    unknown_summary: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        recs = splits[split_name]
        any_unk = [r for r in recs if set(r["classes"]) & UNKNOWN_CLASSES]
        pure_unk = [r for r in recs if set(r["classes"]) <= UNKNOWN_CLASSES]
        mixed_unk = [r for r in any_unk if not (set(r["classes"]) <= UNKNOWN_CLASSES)]
        unknown_summary[split_name] = {
            "any_unknown_images": len(any_unk),
            "pure_unknown_images": len(pure_unk),
            "mixed_unknown_images": len(mixed_unk),
        }

    return {
        "defective_split_images": {k: len(v) for k, v in splits.items()},
        "defective_split_boxes": {
            k: sum(len(r["boxes"]) for r in v) for k, v in splits.items()
        },
        "per_class": per_class,
        "unknown_defect_summary": unknown_summary,
    }


def main() -> None:
    classes = load_classes()
    cls_to_id = {c: i for i, c in enumerate(classes)}

    xml_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))
    img_map = {
        p.stem: p for p in JPEG_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    assert len(xml_files) == 4500, f"Expected 4500 XMLs, got {len(xml_files)}"
    assert len(img_map) == 4500, f"Expected 4500 images, got {len(img_map)}"

    records = [parse_voc_record(x, img_map[x.stem], cls_to_id) for x in xml_files]
    splits = stratified_split(records, cls_to_id, seed=SEED)

    # Disjoint normal (good) image sampling
    good_files = sorted(
        [p for p in GOOD_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    assert len(good_files) >= 1300, f"Not enough good images: {len(good_files)}"
    rng = random.Random(SEED)
    rng.shuffle(good_files)

    normal_alloc = {
        "yolo_train_bg": good_files[0:300],
        "patchcore_train_good": good_files[300:800],
        "patchcore_val_good": good_files[800:1000],
        "patchcore_test_good": good_files[1000:1300],
    }
    all_normal_stems = [p.name for group in normal_alloc.values() for p in group]
    assert len(all_normal_stems) == len(set(all_normal_stems)) == 1300

    # 1. Populate data/pvel_yolo/
    reset_dir(YOLO_DIR)
    for split_name in ("train", "val", "test"):
        img_out = YOLO_DIR / "images" / split_name
        lbl_out = YOLO_DIR / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in splits[split_name]:
            link_or_copy(rec["img_path"], img_out / rec["img_path"].name)
            write_yolo_label(rec, lbl_out / f"{rec['stem']}.txt")

    for p in normal_alloc["yolo_train_bg"]:
        dst_name = f"good_{p.name}"
        link_or_copy(p, YOLO_DIR / "images" / "train" / dst_name)
        (YOLO_DIR / "labels" / "train" / f"good_{p.stem}.txt").write_text("", encoding="utf-8")

    data_yaml = {
        "path": str(YOLO_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: c for i, c in enumerate(classes)},
    }
    (YOLO_DIR / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 2. Populate data/pvel_yolo_smoke/ (10% stratified subset)
    reset_dir(SMOKE_DIR)
    smoke_train = stratified_subset(splits["train"], target_n=315, seed=SEED)
    smoke_val = stratified_subset(splits["val"], target_n=100, seed=SEED)
    smoke_bg = normal_alloc["yolo_train_bg"][:30]

    for split_name, subset in (("train", smoke_train), ("val", smoke_val)):
        img_out = SMOKE_DIR / "images" / split_name
        lbl_out = SMOKE_DIR / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in subset:
            link_or_copy(rec["img_path"], img_out / rec["img_path"].name)
            write_yolo_label(rec, lbl_out / f"{rec['stem']}.txt")

    for p in smoke_bg:
        link_or_copy(p, SMOKE_DIR / "images" / "train" / f"good_{p.name}")
        (SMOKE_DIR / "labels" / "train" / f"good_{p.stem}.txt").write_text("", encoding="utf-8")

    smoke_yaml = {
        "path": str(SMOKE_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": {i: c for i, c in enumerate(classes)},
    }
    (SMOKE_DIR / "smoke.yaml").write_text(
        yaml.safe_dump(smoke_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 3. Populate data/pvel_patchcore/
    reset_dir(PATCHCORE_DIR)
    patchcore_val_defect = stratified_subset(splits["val"], target_n=200, seed=SEED)
    patchcore_test_defect = splits["test"]

    for p in normal_alloc["patchcore_train_good"]:
        link_or_copy(p, PATCHCORE_DIR / "train" / "good" / p.name)
    for p in normal_alloc["patchcore_val_good"]:
        link_or_copy(p, PATCHCORE_DIR / "val" / "good" / p.name)
    for rec in patchcore_val_defect:
        link_or_copy(rec["img_path"], PATCHCORE_DIR / "val" / "defect" / rec["img_path"].name)
    for p in normal_alloc["patchcore_test_good"]:
        link_or_copy(p, PATCHCORE_DIR / "test" / "good" / p.name)
    for rec in patchcore_test_defect:
        link_or_copy(rec["img_path"], PATCHCORE_DIR / "test" / "defect" / rec["img_path"].name)

    # 4. Validate YOLO labels & render visual check grid
    yolo_stats = validate_yolo_labels(YOLO_DIR, nc=len(classes))
    smoke_stats = validate_yolo_labels(SMOKE_DIR, nc=len(classes))
    PHASE2_OUT.mkdir(parents=True, exist_ok=True)
    render_yolo_check_grid(YOLO_DIR, classes, PHASE2_OUT / "yolo_label_check.png", seed=SEED)

    # 5. Save manifest.json and split_summary.json
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    def rec_entry(r: dict[str, Any]) -> dict[str, Any]:
        cls_set = set(r["classes"])
        has_unknown = bool(cls_set & UNKNOWN_CLASSES)
        is_pure_unknown = bool(cls_set <= UNKNOWN_CLASSES)
        return {
            "stem": r["stem"],
            "filename": r["img_path"].name,
            "rel_image": str(r["img_path"].relative_to(ROOT)).replace("\\", "/"),
            "rel_xml": str(r["xml_path"].relative_to(ROOT)).replace("\\", "/"),
            "classes": r["classes"],
            "stratum": r["stratum"],
            "num_boxes": len(r["boxes"]),
            "has_unknown_class": has_unknown,
            "is_pure_unknown": is_pure_unknown,
        }

    manifest = {
        "seed": SEED,
        "classes": classes,
        "model_a_covered_classes": sorted(MODEL_A_CLASSES),
        "unknown_classes": sorted(UNKNOWN_CLASSES),
        "splits": {
            s: [rec_entry(r) for r in splits[s]] for s in ("train", "val", "test")
        },
        "smoke": {
            "train": [r["stem"] for r in smoke_train],
            "val": [r["stem"] for r in smoke_val],
            "train_bg": [p.name for p in smoke_bg],
        },
        "normal_alloc": {
            k: [str(p.relative_to(ROOT)).replace("\\", "/") for p in v]
            for k, v in normal_alloc.items()
        },
        "patchcore": {
            "train_good": [p.name for p in normal_alloc["patchcore_train_good"]],
            "val_good": [p.name for p in normal_alloc["patchcore_val_good"]],
            "val_defect": [r["img_path"].name for r in patchcore_val_defect],
            "test_good": [p.name for p in normal_alloc["patchcore_test_good"]],
            "test_defect": [r["img_path"].name for r in patchcore_test_defect],
        },
    }
    (SPLITS_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = summarize_splits(splits, classes)
    summary["seed"] = SEED
    summary["normal_alloc_counts"] = {k: len(v) for k, v in normal_alloc.items()}
    summary["yolo_validation"] = yolo_stats
    summary["yolo_smoke_validation"] = smoke_stats
    summary["patchcore_counts"] = {
        "train_good": len(normal_alloc["patchcore_train_good"]),
        "val_good": len(normal_alloc["patchcore_val_good"]),
        "val_defect": len(patchcore_val_defect),
        "test_good": len(normal_alloc["patchcore_test_good"]),
        "test_defect": len(patchcore_test_defect),
    }
    (PHASE2_OUT / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Prepared PVEL-AD splits successfully.")
    print("Defective split images:", summary["defective_split_images"])
    print("Defective split boxes:", summary["defective_split_boxes"])
    print("YOLO validation:", yolo_stats)
    print("YOLO smoke validation:", smoke_stats)
    print("PatchCore counts:", summary["patchcore_counts"])
    print("Unknown defect summary:", summary["unknown_defect_summary"])


if __name__ == "__main__":
    main()
