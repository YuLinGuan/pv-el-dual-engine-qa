"""Engine 2: Offline PatchCore unsupervised anomaly detection engine."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2.functional import to_dtype, to_image

from core.config import (
    DEFAULT_DEVICE,
    PATCHCORE_MODEL_PATH,
    describe_region,
    ensure_rgb_image,
)


@dataclass
class AnomalyResult:
    """PatchCore inference output including image score, heatmap overlay, and peak location."""

    score: float
    anomaly_map: np.ndarray
    heatmap_rgb: np.ndarray
    peak_xy: tuple[int, int]
    peak_norm_xy: tuple[float, float]
    peak_region: str
    peak_value: float
    elapsed_ms: float
    image_size: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "peak_xy": list(self.peak_xy),
            "peak_norm_xy": [round(self.peak_norm_xy[0], 4), round(self.peak_norm_xy[1], 4)],
            "peak_region": self.peak_region,
            "peak_value": round(self.peak_value, 4),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "image_size": list(self.image_size),
        }


class AnomalyEngine:
    """Strictly offline PatchCore wrapper using exported Torch model checkpoint."""

    def __init__(
        self,
        model_path: Path = PATCHCORE_MODEL_PATH,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"PatchCore 权重缺失：{self.model_path}，请先运行训练/导出脚本生成模型。"
            )
        self.device = device
        target_dev = torch.device(self.device)
        ckpt = torch.load(str(self.model_path), map_location=target_dev, weights_only=False)
        model = ckpt["model"]
        # Reset cached device attributes (e.g. torchmetrics _device='cuda:0') for CPU-only torch builds
        for mod in model.modules():
            if hasattr(mod, "_device"):
                mod._device = target_dev
            if "device" in getattr(mod, "__dict__", {}):
                mod.__dict__["device"] = target_dev
        self.model = model.eval().to(target_dev)

    def predict(self, image: str | Path | Image.Image | np.ndarray) -> AnomalyResult:
        """Compute anomaly score, global-scaled [0,1] heatmap overlay, and peak coordinates."""
        pil_img, orig_rgb = ensure_rgb_image(image)
        img_h, img_w = orig_rgb.shape[:2]

        x = to_dtype(to_image(pil_img), torch.float32, scale=True).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        score = float(out.pred_score.reshape(-1)[0].item())
        amap = out.anomaly_map.detach().cpu().numpy().squeeze()
        if amap.ndim != 2:
            amap = amap.reshape(amap.shape[-2], amap.shape[-1])

        amap_resized = cv2.resize(
            amap.astype(np.float32),
            (img_w, img_h),
            interpolation=cv2.INTER_LINEAR,
        )

        flat_idx = int(np.argmax(amap_resized))
        py, px = np.unravel_index(flat_idx, amap_resized.shape)
        peak_xy = (int(px), int(py))
        peak_norm_xy = (float(px) / max(1.0, float(img_w)), float(py) / max(1.0, float(img_h)))
        peak_region = describe_region(peak_norm_xy[0], peak_norm_xy[1], area_ratio=0.0)
        peak_value = float(amap_resized[py, px])

        heatmap_rgb = self._render_heatmap(orig_rgb, amap_resized, peak_xy)

        return AnomalyResult(
            score=score,
            anomaly_map=amap_resized,
            heatmap_rgb=heatmap_rgb,
            peak_xy=peak_xy,
            peak_norm_xy=peak_norm_xy,
            peak_region=peak_region,
            peak_value=peak_value,
            elapsed_ms=elapsed_ms,
            image_size=(img_w, img_h),
        )

    @staticmethod
    def _render_heatmap(
        orig_rgb: np.ndarray,
        amap_resized: np.ndarray,
        peak_xy: tuple[int, int],
    ) -> np.ndarray:
        """Overlay anomaly map clipped globally to [0.0, 1.0] and mark peak crosshair."""
        norm_map = np.clip(amap_resized, 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_rgb, 0.62, heat_rgb, 0.38, 0)

        img_h, img_w = overlay.shape[:2]
        px, py = peak_xy
        radius = max(8, int(round(min(img_w, img_h) * 0.018)))
        arm = radius + 6
        cv2.circle(overlay, (px, py), radius, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(overlay, (max(0, px - arm), py), (min(img_w - 1, px + arm), py), (255, 255, 255), 2)
        cv2.line(overlay, (px, max(0, py - arm)), (px, min(img_h - 1, py + arm)), (255, 255, 255), 2)
        return overlay
