"""Base LLM client with JSON validation, single retry, and rule-based offline fallback."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from core.llm.prompts import build_messages
from core.rag import retrieve_clauses

_REQUIRED_KEYS = (
    "summary",
    "defect_description",
    "severity_grade",
    "possible_causes",
    "recommendations",
    "cited_clauses",
    "conclusion",
)
_VALID_GRADES = {"A", "B", "C", "OK"}


@dataclass
class LLMReportResult:
    """Normalized outcome of generating an AI inspection report."""

    success: bool
    provider: str
    model: str
    report: dict[str, Any] | None
    raw_text: str
    is_fallback: bool
    message: str
    elapsed_ms: float


def _strip_json_fences(raw: str) -> str:
    txt = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", txt, re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        return txt[start : end + 1]
    return txt


def parse_and_validate_report(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse and normalize JSON report against fixed QA schema."""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        return None, "模型返回内容为空"
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"JSON 解析失败：{exc}"

    if not isinstance(data, dict):
        return None, "JSON 根节点不是对象"

    missing = [k for k in _REQUIRED_KEYS if k not in data]
    if missing:
        return None, f"缺少必要字段：{', '.join(missing)}"

    grade_raw = str(data.get("severity_grade", "B")).strip().upper()
    if grade_raw.startswith("A"):
        grade = "A"
    elif grade_raw.startswith("B"):
        grade = "B"
    elif grade_raw.startswith("C"):
        grade = "C"
    elif "OK" in grade_raw or grade_raw in ("合格", "无"):
        grade = "OK"
    else:
        return None, f"非法 severity_grade：{data.get('severity_grade')}"

    def _to_str_list(val: Any) -> list[str]:
        if isinstance(val, list):
            return [str(v).strip() for v in val if str(v).strip()]
        if isinstance(val, str) and val.strip():
            return [val.strip()]
        return []

    normalized = {
        "summary": str(data["summary"]).strip(),
        "defect_description": str(data["defect_description"]).strip(),
        "severity_grade": grade,
        "possible_causes": _to_str_list(data["possible_causes"]),
        "recommendations": _to_str_list(data["recommendations"]),
        "cited_clauses": _to_str_list(data["cited_clauses"]),
        "conclusion": str(data["conclusion"]).strip(),
    }
    if not normalized["summary"] or not normalized["conclusion"]:
        return None, "summary 或 conclusion 为空"
    return normalized, ""


def _extract_handbook_bullets(clause_content: str, heading_prefix: str) -> list[str]:
    """Extract concise lines from a handbook section under a specific bullet prefix."""
    lines = clause_content.splitlines()
    capture = False
    collected: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith(heading_prefix):
            val = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            if val:
                collected.append(val)
                break
            capture = True
            continue
        if capture:
            if stripped.startswith("- ") and not stripped.startswith("- A") and not stripped.startswith("- B") and not stripped.startswith("- C"):
                break
            if stripped:
                collected.append(stripped.lstrip("- ").strip())
    return collected


def build_rule_fallback_report(
    payload: dict[str, Any],
    rag_clauses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a deterministic structured Chinese inspection report without calling an LLM."""
    clauses = rag_clauses if rag_clauses is not None else retrieve_clauses(payload, top_k=3)
    status = str(payload.get("status") or "OK")
    detections = (payload.get("yolo") or {}).get("detections") or []
    pc_info = payload.get("patchcore") or {}
    score = float(payload.get("anomaly_score") or 0.0)
    thr = float(payload.get("threshold_used") or 0.696274)
    peak_region = str(pc_info.get("peak_region") or "未知区域")
    cited = [f"[{c['code']}] {c['title']}" for c in clauses]

    if status == "OK":
        return {
            "summary": "双引擎检测未发现异常，判定为合格片（OK）。",
            "defect_description": (
                f"YOLO 未检出已知缺陷框（0 处），PatchCore 无监督异常分数为 {score:.4f}，"
                f"低于判定阈值 {thr:.4f}（热力图局部最高点位于{peak_region}，属正常晶粒纹理波动）。"
            ),
            "severity_grade": "OK",
            "possible_causes": ["电池片发光均匀，未发现明显工艺或结构异常。"],
            "recommendations": ["可正常放行进入下一道封装/分选工序。"],
            "cited_clauses": cited or ["常规合格放行规范"],
            "conclusion": "建议放行（OK）。",
        }

    if status == "SUSPECT_UNKNOWN":
        causes = ["产线出现训练集未覆盖的新型缺陷或极少样本长尾缺陷（如竖向位错、碎片、划痕等）。"]
        recs = [
            f"请人工复核员重点检查电池片【{peak_region}】及热力图高亮区域。",
            "确认缺陷类别或误报后，提交至“人工复核”页面并写入 data/feedback/ 用于后续增量微调。",
        ]
        return {
            "summary": "YOLO 未检出已知框，PatchCore 捕获未知异常，待人工复核。",
            "defect_description": (
                f"YOLO 已知缺陷检测输出 0 框，但 PatchCore 异常分数达到 {score:.4f}"
                f"（超过阈值 {thr:.4f}），异常热力图峰值位于【{peak_region}】（坐标 {pc_info.get('peak_xy')}）。"
            ),
            "severity_grade": "B",
            "possible_causes": causes,
            "recommendations": recs,
            "cited_clauses": cited or ["[EL-13] 疑似未知异常（suspect_unknown）"],
            "conclusion": "拦截放行，转入人工复核队列确认。",
        }

    # NG_KNOWN
    total_area_pct = sum(float(d.get("area_ratio", 0.0)) for d in detections) * 100.0
    cls_names = [str(d.get("cls_name") or "") for d in detections]
    severe_classes = {"short_circuit", "fragment", "black_core", "star_crack", "printing_error"}
    if any(c in severe_classes for c in cls_names) or total_area_pct >= 10.0 or len(detections) >= 5:
        grade = "A"
    elif len(detections) >= 2 or total_area_pct >= 1.5:
        grade = "B"
    else:
        grade = "C"

    det_desc_parts = [
        f"{d.get('cls_name_zh')}({d.get('cls_name')}, 置信度 {float(d.get('confidence', 0)):.2f}, "
        f"位于{d.get('region')}, 占比 {float(d.get('area_ratio', 0))*100:.2f}%)"
        for d in detections[:5]
    ]
    if len(detections) > 5:
        det_desc_parts.append(f"等共 {len(detections)} 处")

    causes: list[str] = []
    recs: list[str] = []
    for c in clauses:
        causes.extend(_extract_handbook_bullets(c["content"], "- 可能成因"))
        recs.extend(_extract_handbook_bullets(c["content"], "- 处理建议"))
    if not causes:
        causes = ["需结合对应缺陷工位（丝网印刷、焊接或传输机械手）核查工艺参数。"]
    if not recs:
        recs = ["建议拦截该电池片并复核前道工序设备状态。"]

    unique_zh = "、".join(dict.fromkeys(str(d.get("cls_name_zh") or "") for d in detections))
    return {
        "summary": f"检出 {len(detections)} 处已知缺陷（{unique_zh}），定级 {grade} 级。",
        "defect_description": (
            f"YOLO 检出 {len(detections)} 处已知缺陷：" + "；".join(det_desc_parts)
            + f"。累计面积占比约 {total_area_pct:.2f}%；PatchCore 异常分数为 {score:.4f}（峰值位于{peak_region}）。"
        ),
        "severity_grade": grade,
        "possible_causes": causes[:4],
        "recommendations": recs[:4],
        "cited_clauses": cited or ["参见《EL 缺陷判定手册》对应缺陷条款"],
        "conclusion": (
            f"判定为 NG（{grade} 级缺陷），建议{'直接拦截报废/降级' if grade == 'A' else '隔离复核并排查对应工位'}。"
        ),
    }


class BaseLLMClient(ABC):
    """Abstract AI Quality Inspector client with schema validation, 1x retry, and safe fallback."""

    provider_name: str = "base"

    def __init__(self, model_name: str, api_key: str) -> None:
        self.model_name = model_name
        self.api_key = api_key

    @abstractmethod
    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        image_rgb: Any = None,
    ) -> str:
        """Execute provider HTTP request and return raw text response."""

    def generate_report(
        self,
        payload: dict[str, Any],
        image_rgb: Any = None,
        rag_clauses: list[dict[str, Any]] | None = None,
    ) -> LLMReportResult:
        t0 = time.perf_counter()
        clauses = rag_clauses if rag_clauses is not None else retrieve_clauses(payload, top_k=3)

        if not self.api_key:
            fallback = build_rule_fallback_report(payload, clauses)
            return LLMReportResult(
                success=True,
                provider=self.provider_name,
                model=self.model_name,
                report=fallback,
                raw_text="",
                is_fallback=True,
                message=f"未配置 {self.provider_name.upper()} API Key，已自动启用本地规则兜底（可在 .env 填入 Key 开启 AI 报告）。",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        system_prompt, user_prompt = build_messages(payload, clauses)
        last_raw = ""
        last_err = ""

        for attempt in range(2):
            prompt_to_send = user_prompt
            if attempt == 1:
                prompt_to_send = (
                    user_prompt
                    + f"\n\n[纠错重试] 你上一次返回的内容未能通过 JSON 校验（原因：{last_err}）。"
                    "请严格仅输出一个符合 Schema 的合法 JSON 对象，不要包含任何额外说明文字或 Markdown 标记。"
                )
            try:
                last_raw = self._call_api(system_prompt, prompt_to_send, image_rgb=image_rgb)
            except Exception as exc:
                fallback = build_rule_fallback_report(payload, clauses)
                return LLMReportResult(
                    success=True,
                    provider=self.provider_name,
                    model=self.model_name,
                    report=fallback,
                    raw_text="",
                    is_fallback=True,
                    message=f"{self.provider_name.upper()} 接口调用失败（{exc}），已自动降级为本地规则兜底报告。",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            parsed, err = parse_and_validate_report(last_raw)
            if parsed is not None:
                return LLMReportResult(
                    success=True,
                    provider=self.provider_name,
                    model=self.model_name,
                    report=parsed,
                    raw_text=last_raw,
                    is_fallback=False,
                    message=f"已由 {self.provider_name.upper()}（{self.model_name}）生成结构化质检报告"
                    + ("（重试后校验通过）" if attempt == 1 else "。"),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            last_err = err

        return LLMReportResult(
            success=False,
            provider=self.provider_name,
            model=self.model_name,
            report=None,
            raw_text=last_raw,
            is_fallback=False,
            message=f"{self.provider_name.upper()} 连续两次返回未能通过 JSON 校验（{last_err}），已保留原文展示。",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
