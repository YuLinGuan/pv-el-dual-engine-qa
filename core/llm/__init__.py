"""Unified entrypoint for the AI Quality Inspector (DeepSeek primary, Gemini optional)."""

from __future__ import annotations

import os
from typing import Any

from core.config import DEFAULT_LLM_PROVIDER
from core.llm.base import LLMReportResult, build_rule_fallback_report
from core.llm.deepseek import DeepSeekClient
from core.llm.gemini import GeminiClient
from core.rag import retrieve_clauses


def get_llm_status() -> dict[str, Any]:
    """Return runtime availability status of configured LLM providers without exposing keys."""
    ds_key = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    gm_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "default_provider": os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower() or "deepseek",
        "deepseek_configured": ds_key,
        "gemini_configured": gm_key,
    }


def generate_ai_report(
    payload: dict[str, Any],
    provider: str | None = None,
    image_rgb: Any = None,
) -> LLMReportResult:
    """Generate structured QA report using DeepSeek (default), Gemini, or offline rule fallback."""
    chosen = (provider or os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER) or "deepseek").strip().lower()
    clauses = retrieve_clauses(payload, top_k=3)

    if chosen == "rule_fallback":
        return LLMReportResult(
            success=True,
            provider="rule_fallback",
            model="local-rag-rules",
            report=build_rule_fallback_report(payload, clauses),
            raw_text="",
            is_fallback=True,
            message="已使用本地规则引擎 + EL 缺陷手册生成质检报告（零联网依赖）。",
            elapsed_ms=0.0,
        )

    if chosen == "gemini":
        client = GeminiClient(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        return client.generate_report(payload, image_rgb=image_rgb, rag_clauses=clauses)

    # Default: DeepSeek
    client = DeepSeekClient(api_key=os.getenv("DEEPSEEK_API_KEY", "").strip())
    return client.generate_report(payload, image_rgb=image_rgb, rag_clauses=clauses)


__all__ = [
    "DeepSeekClient",
    "GeminiClient",
    "LLMReportResult",
    "build_rule_fallback_report",
    "generate_ai_report",
    "get_llm_status",
]
