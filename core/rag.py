"""Lightweight keyword-based RAG over docs/knowledge/el_defect_handbook.md."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT

HANDBOOK_PATH = PROJECT_ROOT / "docs" / "knowledge" / "el_defect_handbook.md"
_SECTION_RE = re.compile(r"^##\s+\[(EL-\d+)\]\s+(.+?)\s*$", re.MULTILINE)


@lru_cache(maxsize=1)
def load_handbook_clauses(handbook_path: Path = HANDBOOK_PATH) -> list[dict[str, Any]]:
    """Parse numbered [EL-XX] clauses from the EL defect handbook."""
    if not handbook_path.exists():
        return []
    text = handbook_path.read_text(encoding="utf-8")
    matches = list(_SECTION_RE.finditer(text))
    clauses: list[dict[str, Any]] = []
    for idx, m in enumerate(matches):
        code = m.group(1)
        title = m.group(2)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        keywords: list[str] = []
        for line in body.splitlines():
            if line.strip().startswith("- 关键词:"):
                raw_kw = line.split(":", 1)[1]
                keywords = [k.strip().lower() for k in raw_kw.split(",") if k.strip()]
                break
        clauses.append(
            {
                "code": code,
                "title": title,
                "keywords": keywords,
                "content": body,
            }
        )
    return clauses


def retrieve_clauses(payload: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
    """Retrieve matching EL handbook clauses by detected defect classes and fusion status."""
    clauses = load_handbook_clauses()
    if not clauses:
        return []

    status = str(payload.get("status") or "")
    detections = (payload.get("yolo") or {}).get("detections") or []
    search_tokens: list[str] = []
    for det in detections:
        if det.get("cls_name"):
            search_tokens.append(str(det["cls_name"]).lower())
        if det.get("cls_name_zh"):
            search_tokens.append(str(det["cls_name_zh"]).lower())
    if status == "SUSPECT_UNKNOWN":
        search_tokens.extend(["suspect_unknown", "未知异常", "patchcore"])

    scored: list[tuple[int, dict[str, Any]]] = []
    for clause in clauses:
        score = 0
        kw_set = set(clause["keywords"])
        haystack = f"{clause['title']} {clause['content']}".lower()
        for tok in search_tokens:
            if tok in kw_set:
                score += 5
            elif tok in haystack:
                score += 2
        if score > 0:
            scored.append((score, clause))

    scored.sort(key=lambda item: (-item[0], item[1]["code"]))
    return [c for _, c in scored[:top_k]]
