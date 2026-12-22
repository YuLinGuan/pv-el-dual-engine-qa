"""Prompt templates and structured JSON schema for the AI Quality Inspector."""

from __future__ import annotations

import json
from typing import Any

REPORT_SCHEMA_DOC = """{
  "summary": "一句话总结质检结论（中文，不超过40字）",
  "defect_description": "结合缺陷类别、数量、置信度、位置区域、占比及 PatchCore 异常分数与热力图峰值的详细描述",
  "severity_grade": "A | B | C | OK（A=严重报废/拦截，B=一般缺陷/需复核，C=轻微可放行/关注，OK=合格）",
  "possible_causes": ["可能工艺成因1", "可能工艺成因2"],
  "recommendations": ["可执行处置与工艺排查建议1", "建议2"],
  "cited_clauses": ["[EL-01] 隐裂（crack）"],
  "conclusion": "最终质检放行/拦截/人工复核明确结论"
}"""


def build_messages(
    payload: dict[str, Any],
    rag_clauses: list[dict[str, Any]],
) -> tuple[str, str]:
    """Build system and user prompts containing rich geometric, dual-engine, and RAG context."""
    system_prompt = (
        "你是光伏电池片 EL（电致发光）产线资深 AI 质检员。"
        "你必须严格依据输入的双引擎检测结果（YOLO 已知缺陷检测 + PatchCore 无监督异常检测）"
        "以及给定的《光伏电池片 EL 缺陷判定与成因手册》条款，输出专业、客观、可落地的中文质检报告。\n"
        "硬性要求：\n"
        "1. 只能输出一个合法 JSON 对象，禁止输出 Markdown 代码块标记或多余解释。\n"
        "2. 严禁编造输入中不存在的缺陷框、类别或分数。\n"
        "3. 输出必须严格匹配以下 JSON 结构：\n"
        f"{REPORT_SCHEMA_DOC}"
    )

    yolo_info = payload.get("yolo") or {}
    pc_info = payload.get("patchcore") or {}
    detections = yolo_info.get("detections") or []

    det_lines: list[str] = []
    for idx, d in enumerate(detections, start=1):
        area_pct = float(d.get("area_ratio", 0.0)) * 100.0
        det_lines.append(
            f"  {idx}. 类别={d.get('cls_name_zh')}({d.get('cls_name')}) | "
            f"置信度={d.get('confidence')} | 位置区域={d.get('region')} | "
            f"占片面积比={area_pct:.2f}% | 坐标={d.get('bbox_xyxy')}"
        )
    det_block = "\n".join(det_lines) if det_lines else "  （无 YOLO 检出框）"

    clause_lines: list[str] = []
    for c in rag_clauses:
        clause_lines.append(f"[{c['code']}] {c['title']}\n{c['content']}")
    clause_block = "\n\n".join(clause_lines) if clause_lines else "（无特定缺陷条款匹配，按常规合格片/产线巡检规范处理）"

    user_prompt = (
        "请对以下光伏电池片 EL 检测结果生成结构化质检报告 JSON：\n\n"
        f"- 文件名：{payload.get('filename') or '未命名图像'}\n"
        f"- 使用模型：{yolo_info.get('model_label')}（{yolo_info.get('model_key')}）\n"
        f"- 融合判定：{payload.get('status_label')}（status={payload.get('status')}）\n"
        f"- 融合说明：{payload.get('reason')}\n"
        f"- YOLO 检出数量：{payload.get('yolo_count', 0)} 处\n"
        f"- YOLO 检出明细：\n{det_block}\n"
        f"- PatchCore 异常分数：{payload.get('anomaly_score')}（判定阈值：{payload.get('threshold_used')}）\n"
        f"- PatchCore 热力图峰值区域：{pc_info.get('peak_region')}，像素坐标={pc_info.get('peak_xy')}，局部峰值={pc_info.get('peak_value')}\n"
        f"- 参考质检手册条款：\n{clause_block}\n\n"
        f"原始检测载荷参考：\n{json.dumps(payload, ensure_ascii=False)}"
    )
    return system_prompt, user_prompt
