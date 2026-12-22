"""SQLite persistence layer and human-review feedback loop for EL inspections."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from core.config import CLASS_NAMES_ZH, DATA_DIR, DB_PATH, FEEDBACK_DIR, PROJECT_ROOT
from core.fusion import STATUS_NG_KNOWN, STATUS_OK, STATUS_SUSPECT_UNKNOWN, FusionResult

UPLOADS_DIR = DATA_DIR / "uploads"


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create inspections table and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                image_rel_path TEXT,
                model_key TEXT NOT NULL,
                model_label TEXT NOT NULL,
                status TEXT NOT NULL,
                status_label TEXT NOT NULL,
                yolo_count INTEGER NOT NULL,
                detections_json TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                anomaly_threshold REAL NOT NULL,
                peak_region TEXT,
                elapsed_ms REAL NOT NULL,
                llm_provider TEXT,
                llm_report_json TEXT,
                review_status TEXT NOT NULL DEFAULT 'NONE',
                review_label TEXT,
                review_note TEXT,
                reviewed_at TEXT,
                feedback_path TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status, review_status)"
        )
        conn.commit()


def _safe_filename(name: str) -> str:
    stem = Path(name).stem or "sample"
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "sample"
    return f"{clean}.jpg"


def _to_rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["detections"] = json.loads(d.get("detections_json") or "[]")
    except json.JSONDecodeError:
        d["detections"] = []
    raw_report = d.get("llm_report_json")
    if raw_report:
        try:
            d["llm_report"] = json.loads(raw_report)
        except json.JSONDecodeError:
            d["llm_report"] = None
    else:
        d["llm_report"] = None
    return d


def save_inspection(
    fusion_res: FusionResult,
    filename: str,
    image_rgb: Any = None,
    llm_report: dict[str, Any] | None = None,
    llm_provider: str | None = None,
    db_path: Path = DB_PATH,
    uploads_dir: Path | None = None,
) -> int:
    """Persist one dual-engine inspection record and optional RGB preview copy."""
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    target_uploads = uploads_dir or (db_path.parent / "uploads")
    target_uploads.mkdir(parents=True, exist_ok=True)

    image_rel_path: str | None = None
    if image_rgb is not None:
        safe_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}_{_safe_filename(filename)}"
        dst_img = target_uploads / safe_name
        pil_im = image_rgb if isinstance(image_rgb, Image.Image) else Image.fromarray(image_rgb)
        pil_im.convert("RGB").save(dst_img, format="JPEG", quality=92)
        image_rel_path = _to_rel_path(dst_img)

    detections = [det.to_dict() for det in fusion_res.yolo_result.detections]
    review_status = "PENDING" if fusion_res.status == STATUS_SUSPECT_UNKNOWN else "NONE"

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                created_at, filename, image_rel_path,
                model_key, model_label,
                status, status_label,
                yolo_count, detections_json,
                anomaly_score, anomaly_threshold, peak_region,
                elapsed_ms, llm_provider, llm_report_json,
                review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                filename,
                image_rel_path,
                fusion_res.yolo_result.model_key,
                fusion_res.yolo_result.model_label,
                fusion_res.status,
                fusion_res.status_label,
                fusion_res.yolo_count,
                json.dumps(detections, ensure_ascii=False),
                round(float(fusion_res.anomaly_score), 6),
                round(float(fusion_res.threshold_used), 6),
                fusion_res.anomaly_result.peak_region,
                round(float(fusion_res.total_elapsed_ms), 2),
                llm_provider,
                json.dumps(llm_report, ensure_ascii=False) if llm_report is not None else None,
                review_status,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_llm_report(
    record_id: int,
    report_dict: dict[str, Any] | None,
    provider: str,
    db_path: Path = DB_PATH,
) -> None:
    """Attach or update AI inspector JSON report on an existing inspection row."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE inspections SET llm_provider = ?, llm_report_json = ? WHERE id = ?",
            (
                provider,
                json.dumps(report_dict, ensure_ascii=False) if report_dict is not None else None,
                int(record_id),
            ),
        )
        conn.commit()


def get_inspection(record_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (int(record_id),)).fetchone()
        return _decode_row(row) if row is not None else None


def list_inspections(
    limit: int = 200,
    status: str | None = None,
    model_key: str | None = None,
    search: str | None = None,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Query inspection history with optional filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if status and status != "ALL":
        clauses.append("status = ?")
        params.append(status)
    if model_key and model_key != "ALL":
        clauses.append("model_key = ?")
        params.append(model_key)
    if search and search.strip():
        clauses.append("filename LIKE ?")
        params.append(f"%{search.strip()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM inspections {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_decode_row(r) for r in rows]


def get_dashboard_stats(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Aggregate KPIs, class frequencies, and daily trends from SQLite."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT created_at, status, detections_json, anomaly_score, elapsed_ms, review_status FROM inspections ORDER BY id ASC"
        ).fetchall()

    total = len(rows)
    status_counts = Counter(r["status"] for r in rows)
    ok_cnt = status_counts.get(STATUS_OK, 0)
    ng_cnt = status_counts.get(STATUS_NG_KNOWN, 0)
    suspect_cnt = status_counts.get(STATUS_SUSPECT_UNKNOWN, 0)

    pending_review = sum(1 for r in rows if r["review_status"] == "PENDING")
    reviewed_cnt = sum(1 for r in rows if r["review_status"] in ("CONFIRMED_DEFECT", "CONFIRMED_OK"))

    cls_counts: Counter[str] = Counter()
    daily: dict[str, Counter[str]] = defaultdict(Counter)
    latencies: list[float] = []

    for r in rows:
        day = str(r["created_at"])[:10]
        daily[day][r["status"]] += 1
        latencies.append(float(r["elapsed_ms"] or 0.0))
        try:
            dets = json.loads(r["detections_json"] or "[]")
        except json.JSONDecodeError:
            dets = []
        for det in dets:
            cname = det.get("cls_name") or "unknown"
            cls_counts[cname] += 1

    class_distribution = [
        {
            "cls_name": k,
            "cls_name_zh": CLASS_NAMES_ZH.get(k, k),
            "count": v,
        }
        for k, v in cls_counts.most_common()
    ]

    daily_trend = []
    for day in sorted(daily.keys()):
        c = daily[day]
        daily_trend.append(
            {
                "date": day,
                "OK": c.get(STATUS_OK, 0),
                "NG_KNOWN": c.get(STATUS_NG_KNOWN, 0),
                "SUSPECT_UNKNOWN": c.get(STATUS_SUSPECT_UNKNOWN, 0),
                "total": sum(c.values()),
            }
        )

    return {
        "total": total,
        "ok_count": ok_cnt,
        "ng_count": ng_cnt,
        "suspect_count": suspect_cnt,
        "yield_rate": round((ok_cnt / total) * 100.0, 2) if total else 0.0,
        "defect_rate": round(((ng_cnt + suspect_cnt) / total) * 100.0, 2) if total else 0.0,
        "avg_elapsed_ms": round(sum(latencies) / total, 1) if total else 0.0,
        "pending_review": pending_review,
        "reviewed_count": reviewed_cnt,
        "class_distribution": class_distribution,
        "daily_trend": daily_trend,
    }


def list_review_queue(
    include_reviewed: bool = False,
    include_ng: bool = False,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Return records eligible for human review (SUSPECT_UNKNOWN first)."""
    init_db(db_path)
    statuses = [STATUS_SUSPECT_UNKNOWN]
    if include_ng:
        statuses.append(STATUS_NG_KNOWN)

    placeholders = ",".join("?" for _ in statuses)
    sql = f"SELECT * FROM inspections WHERE status IN ({placeholders})"
    params: list[Any] = list(statuses)
    if not include_reviewed:
        sql += " AND review_status IN ('PENDING', 'NONE')"
    sql += " ORDER BY CASE WHEN review_status = 'PENDING' THEN 0 ELSE 1 END, id DESC"

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_decode_row(r) for r in rows]


def submit_human_review(
    record_id: int,
    is_defect: bool,
    confirmed_class: str,
    review_note: str = "",
    db_path: Path = DB_PATH,
    feedback_dir: Path = FEEDBACK_DIR,
) -> dict[str, Any]:
    """Confirm human label, export image + annotation metadata to data/feedback/, and update SQLite."""
    rec = get_inspection(record_id, db_path=db_path)
    if rec is None:
        raise ValueError(f"未找到编号为 {record_id} 的检测记录")

    label_clean = re.sub(r"[^A-Za-z0-9_-]+", "_", (confirmed_class or "unknown").strip()).strip("_")
    target_class = label_clean if is_defect and label_clean else ("good" if not is_defect else "unknown_defect")
    review_status = "CONFIRMED_DEFECT" if is_defect else "CONFIRMED_OK"
    reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    img_dir = feedback_dir / "images" / target_class
    ann_dir = feedback_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    safe_img_name = f"rec{record_id:05d}_{_safe_filename(rec['filename'])}"
    copied_img_rel: str | None = None
    src_rel = rec.get("image_rel_path")
    if src_rel:
        src_path = Path(src_rel)
        if not src_path.is_absolute():
            src_path = PROJECT_ROOT / src_path
        if src_path.exists():
            dst_img = img_dir / safe_img_name
            shutil.copy2(src_path, dst_img)
            copied_img_rel = _to_rel_path(dst_img)

    ann_payload = {
        "record_id": int(record_id),
        "filename": rec["filename"],
        "created_at": rec["created_at"],
        "reviewed_at": reviewed_at,
        "original_status": rec["status"],
        "model_key": rec["model_key"],
        "anomaly_score": rec["anomaly_score"],
        "anomaly_threshold": rec["anomaly_threshold"],
        "peak_region": rec.get("peak_region"),
        "original_detections": rec.get("detections", []),
        "review_status": review_status,
        "is_defect": bool(is_defect),
        "confirmed_class": target_class,
        "confirmed_class_zh": "正常片" if not is_defect else CLASS_NAMES_ZH.get(target_class, target_class),
        "review_note": review_note.strip(),
        "feedback_image": copied_img_rel,
        "ready_for_retrain": True,
    }
    ann_path = ann_dir / f"rec{record_id:05d}_{Path(safe_img_name).stem}.json"
    ann_rel = _to_rel_path(ann_path)
    ann_payload["feedback_path"] = ann_rel
    ann_path.write_text(json.dumps(ann_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    index_path = feedback_dir / "feedback_index.jsonl"
    with index_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ann_payload, ensure_ascii=False) + "\n")

    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE inspections
            SET review_status = ?, review_label = ?, review_note = ?, reviewed_at = ?, feedback_path = ?
            WHERE id = ?
            """,
            (review_status, target_class, review_note.strip(), reviewed_at, ann_rel, int(record_id)),
        )
        conn.commit()

    return ann_payload


def get_feedback_summary(feedback_dir: Path = FEEDBACK_DIR) -> dict[str, Any]:
    """Summarize confirmed feedback samples stored in data/feedback/annotations/."""
    ann_dir = feedback_dir / "annotations"
    if not ann_dir.exists():
        return {"total": 0, "by_class": []}
    counts: Counter[str] = Counter()
    for p in sorted(ann_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            counts[str(data.get("confirmed_class") or "unknown")] += 1
        except Exception:
            continue
    return {
        "total": sum(counts.values()),
        "by_class": [
            {
                "class_name": k,
                "class_name_zh": "正常片" if k == "good" else CLASS_NAMES_ZH.get(k, k),
                "count": v,
            }
            for k, v in counts.most_common()
        ],
    }
