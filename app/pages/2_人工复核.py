"""Streamlit Page 2: 55:45 Human Review Workbench & Feedback Loop (Zero Sidebar)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import streamlit as st

from app.ui_components import (
    render_fig_caption,
    render_kpi_ribbon,
    render_panel_head,
    render_top_nav_bar,
    render_vernier_gauge,
    resolve_project_path,
)
from core.anomaly_engine import AnomalyEngine
from core.config import CLASS_NAMES_ZH, DEFAULT_DEVICE, PATCHCORE_MODEL_PATH
from core.db import (
    get_feedback_summary,
    init_db,
    list_review_queue,
    submit_human_review,
)

st.set_page_config(
    page_title="人工复核 · PV-EL 智能质检",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASS_CHOICES = list(CLASS_NAMES_ZH.keys()) + ["custom_new_defect"]


@st.cache_resource(show_spinner="正在加载 PatchCore 热力图引擎...")
def _get_review_anomaly_engine() -> AnomalyEngine | None:
    if not PATCHCORE_MODEL_PATH.exists():
        return None
    return AnomalyEngine(model_path=PATCHCORE_MODEL_PATH, device=DEFAULT_DEVICE)


def main() -> None:
    init_db()
    render_top_nav_bar(active_page="review")

    fb_summary = get_feedback_summary()
    queue_pending = list_review_queue(include_reviewed=False, include_ng=False)
    pending_n = len(queue_pending)

    flash_msg = st.session_state.pop("review_success_msg", None)
    if flash_msg:
        st.success(flash_msg)

    with st.container(key="pv_page_folio"):
        render_kpi_ribbon(
            [
                {
                    "label": "待人工复核队列（疑似未知缺陷）",
                    "value": f"{pending_n} 条",
                    "sub": "PatchCore 兜底拦截待确认" if pending_n > 0 else "当前队列已清空",
                    "tone": "warn" if pending_n > 0 else "ok",
                },
                {
                    "label": "已回流闭环样本总数",
                    "value": f"{fb_summary['total']} 条",
                    "sub": "含原图与结构化标注 JSON",
                    "tone": "ink",
                },
                {
                    "label": "回流训练数据目录",
                    "value": "data/feedback/",
                    "sub": "支持长尾新缺陷增量微调",
                    "tone": "ink",
                },
            ]
        )

        with st.container(key="pv_rev_filter", border=True):
            render_panel_head(
                kicker="QUEUE FILTER",
                title="人工复核队列筛选与回流统计",
                right_tag=f"PENDING {pending_n}",
            )
            c_f1, c_f2, c_f3 = st.columns([1.0, 1.4, 1.4], vertical_alignment="center")
            include_reviewed = c_f1.checkbox("显示已完成复核的记录", value=False)
            include_ng = c_f2.checkbox("同时显示已知缺陷（NG_KNOWN）纠偏", value=False)
            if fb_summary["by_class"]:
                with c_f3.expander("查看 data/feedback/ 各类别统计", expanded=False):
                    st.dataframe(pd.DataFrame(fb_summary["by_class"]), width="stretch", hide_index=True)

        queue = list_review_queue(include_reviewed=include_reviewed, include_ng=include_ng)
        if not queue:
            with st.container(key="pv_rev_empty", border=True):
                st.success("当前复核队列已清空！在“质检工作台”检测未知缺陷样本后会自动进入此处。")
            return

        rec_options = [r["id"] for r in queue]
        if len(queue) > 1:
            selected_rid = st.selectbox(
                "选择待复核记录（共 {} 条）".format(len(queue)),
                options=rec_options,
                format_func=lambda rid: next(
                    f"#{x['id']} | {x['filename']} | {x['status_label']} | {x['review_status']} | Score={x['anomaly_score']:.4f}"
                    for x in queue
                    if x["id"] == rid
                ),
            )
            rec = next(r for r in queue if r["id"] == selected_rid)
        else:
            rec = queue[0]

        rid = rec["id"]
        if "rev_anim_parity" not in st.session_state:
            st.session_state["rev_anim_parity"] = "a"
        if st.session_state.get("rev_last_rid") != rid:
            st.session_state["rev_last_rid"] = rid
            st.session_state["rev_anim_parity"] = (
                "b" if st.session_state.get("rev_anim_parity") == "a" else "a"
            )
        rev_parity = st.session_state.get("rev_anim_parity", "a")

        is_pending = rec["review_status"] == "PENDING"
        status_tag = "PENDING · 待确认" if is_pending else f"REVIEWED · {rec['review_status']}"

        with st.container(key="pv_rev_folio"):
            col_img, col_form = st.columns([1.22, 1.0], gap="large")

            with col_img:
                with st.container(key="pv_rev_left", border=True):
                    render_panel_head(
                        kicker="DUAL OPTICAL VIEW",
                        title=f"#{rid} {rec['filename']}",
                        right_tag=status_tag,
                    )
                    img_path = resolve_project_path(rec.get("image_rel_path"))
                    with st.container(key="pv_review_viewport"):
                        if img_path is not None:
                            v1, v2 = st.columns(2, gap="medium")
                            with v1:
                                with st.container(key=f"pv_rev_fig1_{rev_parity}"):
                                    st.markdown(
                                        '<div class="pv-fig-head">'
                                        '<span class="pv-fig-title">FIG.01 — ORIGINAL EL</span>'
                                        f'<span class="pv-fig-meta">{rec["created_at"]}</span>'
                                        "</div>",
                                        unsafe_allow_html=True,
                                    )
                                    st.image(str(img_path), width="stretch")
                                    render_fig_caption("原始近红外 EL 图像")
                            with v2:
                                engine = _get_review_anomaly_engine()
                                if engine is not None:
                                    a_res = engine.predict(img_path)
                                    with st.container(key=f"pv_rev_fig2_{rev_parity}"):
                                        st.markdown(
                                            '<div class="pv-fig-head">'
                                            '<span class="pv-fig-title">FIG.02 — PATCHCORE HEATMAP</span>'
                                            f'<span class="pv-fig-meta">PEAK {a_res.peak_region}</span>'
                                            "</div>",
                                            unsafe_allow_html=True,
                                        )
                                        st.image(a_res.heatmap_rgb, width="stretch")
                                        render_fig_caption(
                                            f"异常分数 {a_res.score:.4f} ({a_res.peak_xy[0]}, {a_res.peak_xy[1]})"
                                        )
                                else:
                                    st.info("PatchCore 权重未就绪，暂无法生成热力图。")
                        else:
                            st.info("暂无本地预览图（仍可提交人工标注信息）。")

                    render_vernier_gauge(
                        score=float(rec["anomaly_score"]),
                        threshold=float(rec["anomaly_threshold"]),
                        label=f"PATCHCORE SCORE · PEAK: {rec.get('peak_region') or '-'}",
                        tone="warn" if is_pending else "ok",
                        anim_parity=rev_parity,
                    )

            with col_form:
                with st.container(key="pv_rev_right", border=True):
                    render_panel_head(
                        kicker="HUMAN REVIEW WORKBENCH",
                        title="人工复核与数据闭环确认",
                        right_tag=rec["status_label"],
                    )
                    st.markdown(
                        f"**检测时间**：`{rec['created_at']}` &nbsp;|&nbsp; **引擎模型**：`{rec['model_label']}`"
                    )
                    if rec["detections"]:
                        det_str = "、".join(
                            f"{d['cls_name_zh']}({d['confidence']:.2f})" for d in rec["detections"]
                        )
                        st.markdown(f"**YOLO 检出**：{det_str}")
                    else:
                        st.markdown("**YOLO 检出**：`0 框`（已由 PatchCore 无监督异常游标拦截）")

                    if rec.get("feedback_path"):
                        st.info(
                            f"已复核：`{rec.get('review_label')}` | 备注：{rec.get('review_note') or '-'} | "
                            f"回流文件：`{rec['feedback_path']}`"
                        )

                    with st.form(key=f"review_form_{rid}"):
                        decision = st.radio(
                            "人工复核结论",
                            options=["确认存在缺陷（回流训练集）", "确认为正常片（误报）"],
                            horizontal=True,
                            key=f"dec_{rid}",
                        )
                        cls_sel = st.selectbox(
                            "确认缺陷类别（若为正常片则自动记为 good）",
                            options=CLASS_CHOICES,
                            format_func=lambda c: (
                                "自定义新缺陷类别 (custom_new_defect)"
                                if c == "custom_new_defect"
                                else f"{CLASS_NAMES_ZH.get(c, c)} ({c})"
                            ),
                            key=f"cls_{rid}",
                        )
                        custom_cls = st.text_input(
                            "如选“自定义新缺陷类别”，请输入英文类别名（如 edge_chip）",
                            value="",
                            key=f"cust_{rid}",
                        )
                        note = st.text_input(
                            "复核备注（可选，例如位置或工位排查信息）",
                            value=rec.get("review_note") or "",
                            key=f"note_{rid}",
                        )
                        submitted = st.form_submit_button(
                            "提交复核并回流 data/feedback/",
                            type="primary",
                            width="stretch",
                        )

                    if submitted:
                        is_defect = decision.startswith("确认存在缺陷")
                        final_cls = (
                            (custom_cls.strip() or "custom_new_defect")
                            if cls_sel == "custom_new_defect"
                            else cls_sel
                        )
                        res_payload = submit_human_review(
                            record_id=rid,
                            is_defect=is_defect,
                            confirmed_class=final_cls,
                            review_note=note,
                        )
                        st.session_state["review_success_msg"] = (
                            f"记录 #{rid} 已完成复核（确认标签：`{res_payload['confirmed_class']}`），"
                            f"已回流写入 `{res_payload['feedback_path']}`。"
                        )
                        st.rerun()


if __name__ == "__main__":
    main()
