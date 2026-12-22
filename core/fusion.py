"""Dual-engine fusion decision logic combining YOLO detections and PatchCore score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.anomaly_engine import AnomalyResult
from core.config import DEFAULT_PATCHCORE_THRESHOLD
from core.yolo_engine import YoloResult

STATUS_OK = "OK"
STATUS_NG_KNOWN = "NG_KNOWN"
STATUS_SUSPECT_UNKNOWN = "SUSPECT_UNKNOWN"


@dataclass
class FusionResult:
    """Three-state industrial inspection decision produced by dual-engine fusion."""

    status: str
    status_label: str
    reason: str
    needs_review: bool
    threshold_used: float
    yolo_count: int
    anomaly_score: float
    total_elapsed_ms: float
    yolo_result: YoloResult
    anomaly_result: AnomalyResult

    def to_payload(self, filename: str = "") -> dict[str, Any]:
        """Serialize structured inspection summary for P5 DeepSeek & SQLite storage."""
        return {
            "filename": filename,
            "status": self.status,
            "status_label": self.status_label,
            "reason": self.reason,
            "needs_review": self.needs_review,
            "threshold_used": round(self.threshold_used, 6),
            "yolo_count": self.yolo_count,
            "anomaly_score": round(self.anomaly_score, 6),
            "total_elapsed_ms": round(self.total_elapsed_ms, 2),
            "yolo": self.yolo_result.to_dict(),
            "patchcore": self.anomaly_result.to_dict(),
        }


def fuse_results(
    yolo_result: YoloResult,
    anomaly_result: AnomalyResult,
    anomaly_threshold: float = DEFAULT_PATCHCORE_THRESHOLD,
) -> FusionResult:
    """Fuse YOLO known-defect boxes and PatchCore anomaly score into OK / NG / SUSPECT_UNKNOWN."""
    yolo_count = len(yolo_result.detections)
    score = float(anomaly_result.score)
    total_ms = float(yolo_result.elapsed_ms) + float(anomaly_result.elapsed_ms)

    if yolo_count > 0:
        unique_zh: list[str] = []
        for det in yolo_result.detections:
            tag = f"{det.cls_name_zh}({det.cls_name})"
            if tag not in unique_zh:
                unique_zh.append(tag)
        cls_summary = "、".join(unique_zh)
        pc_note = (
            f"同时 PatchCore 异常分数 {score:.4f} >= 阈值 {anomaly_threshold:.4f}。"
            if score >= anomaly_threshold
            else f"PatchCore 异常分数 {score:.4f}（未超阈值 {anomaly_threshold:.4f}，以细粒度框检出为主）。"
        )
        return FusionResult(
            status=STATUS_NG_KNOWN,
            status_label="NG（已知缺陷）",
            reason=f"YOLO 检出 {yolo_count} 处已知缺陷：{cls_summary}。{pc_note}",
            needs_review=False,
            threshold_used=float(anomaly_threshold),
            yolo_count=yolo_count,
            anomaly_score=score,
            total_elapsed_ms=total_ms,
            yolo_result=yolo_result,
            anomaly_result=anomaly_result,
        )

    if score >= anomaly_threshold:
        return FusionResult(
            status=STATUS_SUSPECT_UNKNOWN,
            status_label="疑似未知缺陷（待人工复核）",
            reason=(
                f"YOLO 未检出已知缺陷框，但 PatchCore 异常分数 {score:.4f} >= 阈值 {anomaly_threshold:.4f}，"
                f"异常热点位于{anomaly_result.peak_region}，建议转入人工复核队列。"
            ),
            needs_review=True,
            threshold_used=float(anomaly_threshold),
            yolo_count=0,
            anomaly_score=score,
            total_elapsed_ms=total_ms,
            yolo_result=yolo_result,
            anomaly_result=anomaly_result,
        )

    return FusionResult(
        status=STATUS_OK,
        status_label="OK（合格）",
        reason=(
            f"YOLO 未检出已知缺陷，且 PatchCore 异常分数 {score:.4f} < 阈值 {anomaly_threshold:.4f}，"
            "电池片外观质量合格。"
        ),
        needs_review=False,
        threshold_used=float(anomaly_threshold),
        yolo_count=0,
        anomaly_score=score,
        total_elapsed_ms=total_ms,
        yolo_result=yolo_result,
        anomaly_result=anomaly_result,
    )
