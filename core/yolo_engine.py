"""Engine 1: YOLO defect detection engine supporting Model A (ONNX) and Model B (YOLOv8s)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from core.config import (
    CLASS_NAMES_ZH,
    DEFAULT_DEVICE,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IMGSZ,
    DEFAULT_YOLO_IOU,
    MODEL_SPECS,
    check_model_available,
    describe_region,
    ensure_rgb_image,
)

# Distinct RGB colors for up to 12 classes
_PALETTE_RGB: list[tuple[int, int, int]] = [
    (255, 75, 75),
    (255, 165, 0),
    (60, 179, 255),
    (255, 215, 0),
    (186, 85, 211),
    (0, 230, 118),
    (255, 105, 180),
    (0, 206, 209),
    (255, 127, 80),
    (124, 252, 0),
    (138, 43, 226),
    (255, 255, 102),
]


@dataclass
class Detection:
    """Single detected defect bounding box."""

    cls_id: int
    cls_name: str
    cls_name_zh: str
    confidence: float
    bbox_xyxy: list[float]
    area_ratio: float
    region: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cls_id": self.cls_id,
            "cls_name": self.cls_name,
            "cls_name_zh": self.cls_name_zh,
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": [round(v, 1) for v in self.bbox_xyxy],
            "area_ratio": round(self.area_ratio, 4),
            "region": self.region,
        }


@dataclass
class YoloResult:
    """Full YOLO inference output including structured boxes and annotated RGB image."""

    model_key: str
    model_label: str
    detections: list[Detection]
    annotated_rgb: np.ndarray
    elapsed_ms: float
    image_size: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_label": self.model_label,
            "count": len(self.detections),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "image_size": list(self.image_size),
            "detections": [d.to_dict() for d in self.detections],
        }


class YoloEngine:
    """Unified wrapper around Model A (open-source ONNX) and Model B (fine-tuned YOLOv8s)."""

    def __init__(self, model_key: str = "model_a", device: str = DEFAULT_DEVICE) -> None:
        ok, weight_path, msg = check_model_available(model_key)
        if not ok:
            raise FileNotFoundError(msg)
        self.model_key = model_key
        self.model_label = str(MODEL_SPECS[model_key]["label"])
        self.weight_path = weight_path
        self.device = device
        self.model = YOLO(str(weight_path), task="detect")

    def predict(
        self,
        image: str | Path | Image.Image | np.ndarray,
        conf: float = DEFAULT_YOLO_CONF,
        iou: float = DEFAULT_YOLO_IOU,
        imgsz: int = DEFAULT_YOLO_IMGSZ,
    ) -> YoloResult:
        """Run object detection on an EL image and return structured detections + RGB visualization."""
        pil_img, orig_rgb = ensure_rgb_image(image)
        img_h, img_w = orig_rgb.shape[:2]
        img_area = max(1.0, float(img_w * img_h))

        t0 = time.perf_counter()
        results = self.model.predict(
            source=pil_img,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        names_map = res.names or getattr(self.model, "names", {}) or {}
        detections: list[Detection] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.detach().cpu().numpy()
            conf_arr = res.boxes.conf.detach().cpu().numpy()
            cls_arr = res.boxes.cls.detach().cpu().numpy().astype(int)

            for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
                x1 = float(max(0.0, min(float(img_w), box[0])))
                y1 = float(max(0.0, min(float(img_h), box[1])))
                x2 = float(max(0.0, min(float(img_w), box[2])))
                y2 = float(max(0.0, min(float(img_h), box[3])))
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area_ratio = (bw * bh) / img_area
                cx_norm = ((x1 + x2) * 0.5) / max(1.0, float(img_w))
                cy_norm = ((y1 + y2) * 0.5) / max(1.0, float(img_h))

                if isinstance(names_map, dict):
                    cls_name = str(names_map.get(cid, f"class_{cid}"))
                elif isinstance(names_map, (list, tuple)) and 0 <= cid < len(names_map):
                    cls_name = str(names_map[cid])
                else:
                    cls_name = f"class_{cid}"

                detections.append(
                    Detection(
                        cls_id=int(cid),
                        cls_name=cls_name,
                        cls_name_zh=CLASS_NAMES_ZH.get(cls_name, cls_name),
                        confidence=float(score),
                        bbox_xyxy=[x1, y1, x2, y2],
                        area_ratio=area_ratio,
                        region=describe_region(cx_norm, cy_norm, area_ratio),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        annotated_rgb = self._draw_boxes(orig_rgb, detections)

        return YoloResult(
            model_key=self.model_key,
            model_label=self.model_label,
            detections=detections,
            annotated_rgb=annotated_rgb,
            elapsed_ms=elapsed_ms,
            image_size=(img_w, img_h),
        )

    @staticmethod
    def _draw_boxes(orig_rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Render bounding boxes and readable labels onto a copy of orig_rgb."""
        canvas = orig_rgb.copy()
        img_h, img_w = canvas.shape[:2]
        thickness = max(2, int(round(min(img_w, img_h) / 360.0)))
        font_scale = max(0.55, min(img_w, img_h) / 1100.0)

        for det in detections:
            color = _PALETTE_RGB[det.cls_id % len(_PALETTE_RGB)]
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            label = f"{det.cls_name} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
            )
            ly_top = max(0, y1 - th - baseline - 6)
            ly_bot = ly_top + th + baseline + 6
            lx_right = min(img_w, x1 + tw + 8)
            cv2.rectangle(canvas, (x1, ly_top), (lx_right, ly_bot), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ly_bot - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (15, 15, 15),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        return canvas
