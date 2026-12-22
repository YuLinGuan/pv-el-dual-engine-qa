"""Phase 5 end-to-end verification: inference -> SQLite -> AI report (fallback/mock/retry) -> dashboard -> review feedback."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

empty_torch_home = ROOT / "outputs" / "runs" / "empty_torch_home"
empty_torch_home.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(empty_torch_home)
os.environ["TORCH_HUB"] = str(empty_torch_home)

import numpy as np
from PIL import Image

from core.anomaly_engine import AnomalyEngine
from core.config import DEFAULT_PATCHCORE_THRESHOLD, SAMPLES_DIR
from core.db import (
    get_dashboard_stats,
    get_feedback_summary,
    get_inspection,
    init_db,
    list_review_queue,
    save_inspection,
    submit_human_review,
    update_llm_report,
)
from core.fusion import STATUS_NG_KNOWN, STATUS_OK, STATUS_SUSPECT_UNKNOWN, fuse_results
from core.llm import DeepSeekClient, generate_ai_report, get_llm_status
from core.yolo_engine import YoloEngine


def main() -> None:
    p5_out = ROOT / "outputs" / "phase5"
    p5_out.mkdir(parents=True, exist_ok=True)

    test_db = p5_out / "e2e_test.db"
    test_uploads = p5_out / "e2e_uploads"
    test_feedback = p5_out / "e2e_feedback"
    for p in (test_uploads, test_feedback):
        if p.exists():
            shutil.rmtree(p)
    if test_db.exists():
        test_db.unlink()

    init_db(test_db)

    yolo = YoloEngine("model_a", device="cpu")
    pc = AnomalyEngine(device="cpu")

    test_files = [
        SAMPLES_DIR / "01_known_crack.jpg",
        SAMPLES_DIR / "06_unknown_vertical_dislocation_1.jpg",
        SAMPLES_DIR / "09_normal_good_1.jpg",
    ]

    record_ids: dict[str, int] = {}
    payloads: dict[str, dict] = {}
    for fp in test_files:
        with Image.open(fp) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        yr = yolo.predict(fp)
        ar = pc.predict(fp)
        fr = fuse_results(yr, ar, anomaly_threshold=DEFAULT_PATCHCORE_THRESHOLD)
        rid = save_inspection(
            fr,
            filename=fp.name,
            image_rgb=rgb,
            db_path=test_db,
            uploads_dir=test_uploads,
        )
        record_ids[fp.name] = rid
        payloads[fp.name] = fr.to_payload(filename=fp.name)

    # 1. Verify dashboard stats before review
    stats_before = get_dashboard_stats(db_path=test_db)
    assert stats_before["total"] == 3, stats_before
    assert stats_before["ng_count"] == 1, stats_before
    assert stats_before["suspect_count"] == 1, stats_before
    assert stats_before["ok_count"] == 1, stats_before
    assert stats_before["pending_review"] == 1, stats_before

    # 2. Verify no-key graceful fallback
    ds_nokey = DeepSeekClient(api_key="")
    res_nokey = ds_nokey.generate_report(payloads["01_known_crack.jpg"])
    assert res_nokey.success and res_nokey.is_fallback and res_nokey.report is not None
    assert any("EL-01" in c for c in res_nokey.report["cited_clauses"]), res_nokey.report

    # 3. Verify mocked valid DeepSeek JSON + DB persistence
    valid_json = json.dumps(
        {
            "summary": "检出2处隐裂，定级B级。",
            "defect_description": "隐裂位于局部区域，需关注焊带应力。",
            "severity_grade": "B",
            "possible_causes": ["串焊热应力冲击"],
            "recommendations": ["核查焊接温度曲线"],
            "cited_clauses": ["[EL-01] 隐裂（crack）"],
            "conclusion": "隔离复核后处置。",
        },
        ensure_ascii=False,
    )
    ds_mock = DeepSeekClient(api_key="sk-mock-only")
    with patch.object(ds_mock, "_call_api", return_value=valid_json):
        res_valid = ds_mock.generate_report(payloads["01_known_crack.jpg"])
    assert res_valid.success and not res_valid.is_fallback and res_valid.report is not None
    update_llm_report(record_ids["01_known_crack.jpg"], res_valid.report, "deepseek", db_path=test_db)
    fetched = get_inspection(record_ids["01_known_crack.jpg"], db_path=test_db)
    assert fetched is not None and fetched["llm_report"]["severity_grade"] == "B"

    # 4. Verify automatic 1x retry on malformed JSON
    calls = {"n": 0}

    def flaky_call(*args, **kwargs) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "NOT VALID JSON {broken"
        return valid_json

    with patch.object(ds_mock, "_call_api", side_effect=flaky_call):
        res_retry = ds_mock.generate_report(payloads["01_known_crack.jpg"])
    assert calls["n"] == 2 and res_retry.success and not res_retry.is_fallback

    # 5. Verify raw-text preservation when JSON fails twice
    with patch.object(ds_mock, "_call_api", return_value="PLAIN TEXT NON-JSON RESPONSE"):
        res_raw = ds_mock.generate_report(payloads["01_known_crack.jpg"])
    assert not res_raw.success and res_raw.report is None and "PLAIN TEXT" in res_raw.raw_text

    # 6. Optional live API check if key is configured in env
    llm_env = get_llm_status()
    live_test_status = "skipped_no_api_key"
    if llm_env["deepseek_configured"]:
        res_live = generate_ai_report(payloads["01_known_crack.jpg"], provider="deepseek")
        live_test_status = "ok" if (res_live.success and not res_live.is_fallback) else f"fallback:{res_live.message}"
    elif llm_env["gemini_configured"]:
        res_live = generate_ai_report(payloads["01_known_crack.jpg"], provider="gemini")
        live_test_status = "ok" if (res_live.success and not res_live.is_fallback) else f"fallback:{res_live.message}"

    # 7. Verify review queue -> submit_human_review -> data/feedback/ + stats update
    queue = list_review_queue(db_path=test_db)
    assert len(queue) == 1 and queue[0]["filename"] == "06_unknown_vertical_dislocation_1.jpg"
    fb_res = submit_human_review(
        record_id=queue[0]["id"],
        is_defect=True,
        confirmed_class="vertical_dislocation",
        review_note="E2E 测试人工确认竖向位错回流",
        db_path=test_db,
        feedback_dir=test_feedback,
    )
    assert (ROOT / fb_res["feedback_image"]).exists()
    assert (ROOT / fb_res["feedback_path"]).exists()
    assert (test_feedback / "feedback_index.jsonl").exists()

    fb_sum = get_feedback_summary(feedback_dir=test_feedback)
    stats_after = get_dashboard_stats(db_path=test_db)
    assert fb_sum["total"] == 1
    assert stats_after["pending_review"] == 0 and stats_after["reviewed_count"] == 1

    summary = {
        "status": "PASSED",
        "stats_before_review": stats_before,
        "stats_after_review": stats_after,
        "feedback_summary": fb_sum,
        "ai_nokey_fallback_cited_clauses": res_nokey.report["cited_clauses"],
        "ai_retry_calls": calls["n"],
        "ai_double_fail_raw_preserved": True,
        "live_api_check": live_test_status,
    }
    (p5_out / "e2e_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Clean up temporary E2E artifacts
    shutil.rmtree(test_uploads, ignore_errors=True)
    shutil.rmtree(test_feedback, ignore_errors=True)
    if test_db.exists():
        test_db.unlink()

    print("P5 E2E verification PASSED:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
