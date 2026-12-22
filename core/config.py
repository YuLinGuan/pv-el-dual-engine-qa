"""Centralized configuration for paths, models, thresholds, and LLM defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

WEIGHTS_DIR = PROJECT_ROOT / "weights"
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATA_DIR = PROJECT_ROOT / "data"
FEEDBACK_DIR = DATA_DIR / "feedback"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DB_PATH = DATA_DIR / "inspections.db"

MODEL_A_PATH = WEIGHTS_DIR / "model_a_el.onnx"
MODEL_B_PATH = WEIGHTS_DIR / "model_b_yolov8s.pt"
PATCHCORE_MODEL_PATH = WEIGHTS_DIR / "patchcore" / "model.pt"
PATCHCORE_META_PATH = WEIGHTS_DIR / "patchcore" / "metadata.json"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "model_a": {
        "key": "model_a",
        "label": "模型 A：开源 7 类 EL 模型 (ONNX)",
        "path": MODEL_A_PATH,
        "num_classes": 7,
        "source": "azizasyd/yolov11-el-fault-detector / avinashreddy09/solar-defect-models",
        "description": "开源预训练 7 类光伏 EL 检测模型（未覆盖竖向位错、印刷错误、断角、碎片、划痕）。",
    },
    "model_b": {
        "key": "model_b",
        "label": "模型 B：自主微调 12 类 YOLOv8s",
        "path": MODEL_B_PATH,
        "num_classes": 12,
        "source": "基于 ultralytics yolov8s.pt 在 PVEL-AD 12 类上自主微调",
        "description": "覆盖 PVEL-AD 全部 12 类缺陷的自主微调 YOLOv8s 模型。",
    },
}

CLASS_NAMES_ZH: dict[str, str] = {
    "crack": "隐裂",
    "finger": "断栅",
    "black_core": "黑芯",
    "thick_line": "粗线",
    "star_crack": "星形裂纹",
    "corner": "断角",
    "fragment": "碎片",
    "scratch": "划痕",
    "horizontal_dislocation": "横向位错",
    "vertical_dislocation": "竖向位错",
    "printing_error": "印刷错误",
    "short_circuit": "短路",
}

DEFAULT_DEVICE = "cpu"
DEFAULT_YOLO_CONF = 0.25
DEFAULT_YOLO_IOU = 0.45
DEFAULT_YOLO_IMGSZ = 640

_FALLBACK_PATCHCORE_META: dict[str, Any] = {
    "backbone": "wide_resnet50_2",
    "image_size": [256, 256],
    "threshold": 0.696274,
    "threshold_f1": 0.63314,
    "threshold_youden": 0.696274,
    "val_auroc": 0.74695,
    "val_ap": 0.814701,
}


def load_patchcore_metadata() -> dict[str, Any]:
    """Load PatchCore calibration metadata safely with built-in defaults."""
    meta = dict(_FALLBACK_PATCHCORE_META)
    if PATCHCORE_META_PATH.exists():
        try:
            loaded = json.loads(PATCHCORE_META_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta.update(loaded)
        except Exception:
            pass
    return meta


_PATCHCORE_META = load_patchcore_metadata()
DEFAULT_PATCHCORE_THRESHOLD = float(_PATCHCORE_META.get("threshold", 0.696274))
ALT_PATCHCORE_THRESHOLD = float(_PATCHCORE_META.get("threshold_f1", 0.63314))

# LLM configuration defaults (P5: DeepSeek primary, Gemini optional)
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek").strip().lower() or "deepseek"
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
HTTPS_PROXY = os.getenv("HTTPS_PROXY", "").strip()

_REGION_GRID = (
    ("左上角", "中上部", "右上角"),
    ("左侧中部", "中心区域", "右侧中部"),
    ("左下角", "中下部", "右下角"),
)


def describe_region(cx_norm: float, cy_norm: float, area_ratio: float = 0.0) -> str:
    """Convert normalized box/peak coordinates into a concise Chinese region label."""
    if area_ratio >= 0.45:
        return "大面积覆盖"
    cx = max(0.0, min(0.9999, float(cx_norm)))
    cy = max(0.0, min(0.9999, float(cy_norm)))
    col = min(2, int(cx * 3.0))
    row = min(2, int(cy * 3.0))
    return _REGION_GRID[row][col]


def check_model_available(model_key: str) -> tuple[bool, Path, str]:
    """Return (available, path, chinese_status_message) for a configured YOLO model."""
    if model_key not in MODEL_SPECS:
        return False, WEIGHTS_DIR, f"未知模型标识：{model_key}"
    spec = MODEL_SPECS[model_key]
    path = Path(spec["path"])
    if path.exists():
        size_mb = path.stat().st_size / (1024 * 1024)
        return True, path, f"{spec['label']} 已就绪（{size_mb:.1f} MB）"
    if model_key == "model_b":
        return (
            False,
            path,
            f"模型 B 权重尚未就绪（缺少 `{path.relative_to(PROJECT_ROOT)}`），可能仍在后台训练中，请先使用模型 A。",
        )
    return (
        False,
        path,
        f"模型权重缺失：`{path.relative_to(PROJECT_ROOT)}`，请确认权重文件已放置到 weights/ 目录。",
    )


def ensure_rgb_image(image: Any) -> tuple[Any, Any]:
    """Normalize Path/str/PIL.Image/RGB ndarray into (PIL.Image RGB, uint8 RGB ndarray)."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"图像文件不存在：{path}")
        with Image.open(path) as im:
            pil_img = im.convert("RGB")
        return pil_img, np.asarray(pil_img, dtype=np.uint8)

    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
        return pil_img, np.asarray(pil_img, dtype=np.uint8)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"不支持的图像数组形状：{arr.shape}")
        if arr.dtype != np.uint8:
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        return pil_img, arr

    raise TypeError(f"不支持的图像输入类型：{type(image).__name__}")

