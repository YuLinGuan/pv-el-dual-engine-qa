"""Streamlit Page 1: Editorial Inspection Dashboard backed by SQLite (Zero Sidebar)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.ui_components import (
    render_ai_report_card,
    render_fig_caption,
    render_kpi_ribbon,
    render_panel_head,
    render_top_nav_bar,
    render_vernier_gauge,
    resolve_project_path,
)
from core.db import get_dashboard_stats, get_inspection, init_db, list_inspections
from core.fusion import STATUS_NG_KNOWN, STATUS_OK, STATUS_SUSPECT_UNKNOWN

st.set_page_config(
    page_title="数据看板 · PV-EL 智能质检",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

STATUS_ZH_MAP = {
    STATUS_OK: "OK（合格）",
    STATUS_NG_KNOWN: "NG（已知缺陷）",
    STATUS_SUSPECT_UNKNOWN: "疑似未知缺陷",
}


def _style_morandi_chart(chart: alt.Chart, is_dark: bool = False) -> alt.Chart:
    """Apply transparent backdrop and adaptive light/dark industrial palette to Altair chart."""
    label_color = "#CBD5E1" if is_dark else "#5A6577"
    title_color = "#EDF2F7" if is_dark else "#1E242B"
    grid_color = "rgba(255, 255, 255, 0.10)" if is_dark else "rgba(30, 36, 43, 0.08)"
    domain_color = "rgba(255, 255, 255, 0.24)" if is_dark else "rgba(30, 36, 43, 0.20)"
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=label_color,
            titleColor=title_color,
            gridColor=grid_color,
            domainColor=domain_color,
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(
            labelColor=label_color,
            titleColor=title_color,
            orient="bottom",
        )
    )


def main() -> None:
    init_db()
    cfg = render_top_nav_bar(active_page="dashboard")
    is_dark = bool(cfg.get("is_dark_theme", False))
    status_palette = ["#34D399", "#FB7185", "#FBBF24"] if is_dark else ["#1F7A5A", "#B91C1C", "#B45309"]
    cls_bar_color = "#60A5FA" if is_dark else "#2C4A6E"

    stats = get_dashboard_stats()
    with st.container(key="pv_page_folio"):
        if stats["total"] == 0:
            with st.container(key="pv_dash_empty", border=True):
                render_panel_head(kicker="DATA DASHBOARD", title="质检数据看板", right_tag="0 RECORDS")
                st.info("暂无检测记录。请先前往“质检工作台”进行单张阅片或执行“一键检测全部示例图”，检测结果将自动写入 SQLite。")
            return

        render_kpi_ribbon(
            [
                {
                    "label": "累计检测总数",
                    "value": f"{stats['total']} 片",
                    "sub": "SQLite 持久化记录",
                    "tone": "ink",
                },
                {
                    "label": "良率 (OK)",
                    "value": f"{stats['yield_rate']:.1f}%",
                    "sub": f"{stats['ok_count']} 片合格放行",
                    "tone": "ok",
                },
                {
                    "label": "不良率 (NG + 疑似)",
                    "value": f"{stats['defect_rate']:.1f}%",
                    "sub": f"{stats['ng_count']} 片已知缺陷",
                    "tone": "ng",
                },
                {
                    "label": "疑似未知缺陷",
                    "value": f"{stats['suspect_count']} 片",
                    "sub": "PatchCore 兜底拦截",
                    "tone": "warn",
                },
                {
                    "label": "待人工复核",
                    "value": f"{stats['pending_review']} 片",
                    "sub": f"已完成复核 {stats['reviewed_count']} 片",
                    "tone": "warn" if stats["pending_review"] > 0 else "ok",
                },
            ]
        )

        col_left, col_right = st.columns([1.5, 1.0], gap="medium")
        with col_left:
            with st.container(key="pv_dash_cls", border=True):
                render_panel_head(kicker="DEFECT SPECTRUM", title="已知缺陷类别分布（按检出框数）", right_tag="YOLO BOXES")
                if stats["class_distribution"]:
                    cls_df = pd.DataFrame(stats["class_distribution"])
                    cls_df["类别"] = cls_df["cls_name_zh"] + " (" + cls_df["cls_name"] + ")"
                    chart_cls = (
                        alt.Chart(cls_df)
                        .mark_bar(size=26, cornerRadiusEnd=4, color=cls_bar_color)
                        .encode(
                            x=alt.X("count:Q", title="检出框数"),
                            y=alt.Y("类别:N", sort="-x", title=""),
                            tooltip=["类别", "count"],
                        )
                        .properties(height=270)
                    )
                    st.altair_chart(_style_morandi_chart(chart_cls, is_dark=is_dark), width="stretch")
                else:
                    st.info("暂无 YOLO 检出缺陷框记录。")

        with col_right:
            with st.container(key="pv_dash_status", border=True):
                render_panel_head(kicker="VERDICT DISTRIBUTION", title="判定结果分布", right_tag="3-STATE FUSION")
                status_df = pd.DataFrame(
                    [
                        {"判定状态": "OK（合格）", "数量": stats["ok_count"]},
                        {"判定状态": "NG（已知缺陷）", "数量": stats["ng_count"]},
                        {"判定状态": "疑似未知缺陷", "数量": stats["suspect_count"]},
                    ]
                )
                chart_status = (
                    alt.Chart(status_df)
                    .mark_bar(size=38, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("判定状态:N", sort=None, axis=alt.Axis(labelAngle=0), title=""),
                        y=alt.Y("数量:Q", title="片数"),
                        color=alt.Color(
                            "判定状态:N",
                            scale=alt.Scale(
                                domain=["OK（合格）", "NG（已知缺陷）", "疑似未知缺陷"],
                                range=status_palette,
                            ),
                            legend=None,
                        ),
                        tooltip=["判定状态", "数量"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(_style_morandi_chart(chart_status, is_dark=is_dark), width="stretch")

        trend_df = pd.DataFrame(stats["daily_trend"])
        if not trend_df.empty:
            with st.container(key="pv_dash_trend", border=True):
                render_panel_head(kicker="DAILY TREND", title="检测趋势统计（按日期）", right_tag="TIME SERIES")
                melted = trend_df.melt(
                    id_vars=["date"],
                    value_vars=["OK", "NG_KNOWN", "SUSPECT_UNKNOWN"],
                    var_name="状态",
                    value_name="数量",
                )
                melted["状态"] = melted["状态"].map(STATUS_ZH_MAP)
                chart_trend = (
                    alt.Chart(melted)
                    .mark_bar(size=38, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("date:N", title="日期", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("数量:Q", title="检测数量"),
                        color=alt.Color(
                            "状态:N",
                            scale=alt.Scale(
                                domain=["OK（合格）", "NG（已知缺陷）", "疑似未知缺陷"],
                                range=status_palette,
                            ),
                        ),
                        tooltip=["date", "状态", "数量"],
                    )
                    .properties(height=210)
                )
                st.altair_chart(_style_morandi_chart(chart_trend, is_dark=is_dark), width="stretch")

        with st.container(key="pv_dash_folio"):
            c_list, c_detail = st.columns([1.35, 1.0], gap="large")
            records: list[dict] = []
            with c_list:
                with st.container(key="pv_dash_list", border=True):
                    render_panel_head(kicker="INSPECTION LOGS", title="历史检测记录检索", right_tag="MAX 200 ROWS")
                    f1, f2, f3 = st.columns([1.1, 1.1, 1.6])
                    status_filter = f1.selectbox(
                        "判定筛选",
                        options=["ALL", STATUS_OK, STATUS_NG_KNOWN, STATUS_SUSPECT_UNKNOWN],
                        format_func=lambda v: "全部状态" if v == "ALL" else STATUS_ZH_MAP[v],
                    )
                    model_filter = f2.selectbox(
                        "模型筛选",
                        options=["ALL", "model_a", "model_b"],
                        format_func=lambda v: {"ALL": "全部模型", "model_a": "模型 A", "model_b": "模型 B"}[v],
                    )
                    search_kw = f3.text_input("按文件名搜索", placeholder="crack / img021911 / good")

                    records = list_inspections(
                        limit=200,
                        status=status_filter,
                        model_key=model_filter,
                        search=search_kw,
                    )
                    if not records:
                        st.warning("当前筛选条件下没有匹配的记录。")
                    else:
                        table_rows = []
                        for r in records:
                            cls_txt = "、".join(dict.fromkeys(d.get("cls_name_zh", "") for d in r["detections"])) or "-"
                            table_rows.append(
                                {
                                    "ID": r["id"],
                                    "时间": r["created_at"],
                                    "文件名": r["filename"],
                                    "模型": r["model_key"],
                                    "判定": r["status_label"],
                                    "缺陷类别": cls_txt,
                                    "异常分": round(r["anomaly_score"], 4),
                                    "复核": r["review_status"],
                                    "AI报告": "已生成" if r.get("llm_report") else "未生成",
                                    "耗时(ms)": round(r["elapsed_ms"], 1),
                                }
                            )
                        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True, height=390)

            with c_detail:
                with st.container(key="pv_dash_detail", border=True):
                    render_panel_head(kicker="RECORD TRACE", title="单条记录详情回看", right_tag="REPLAY")
                    if not records:
                        st.info("暂无可供回看的筛选记录。")
                        return
                    sel_id = st.selectbox(
                        "选择记录 ID",
                        options=[r["id"] for r in records],
                        format_func=lambda rid: next(
                            f"#{x['id']} | {x['filename']} | {x['status_label']}"
                            for x in records
                            if x["id"] == rid
                        ),
                    )
                    if "dash_detail_parity" not in st.session_state:
                        st.session_state["dash_detail_parity"] = "a"
                    if st.session_state.get("dash_last_sel_id") != sel_id:
                        st.session_state["dash_last_sel_id"] = sel_id
                        st.session_state["dash_detail_parity"] = (
                            "b" if st.session_state.get("dash_detail_parity") == "a" else "a"
                        )
                    detail_parity = st.session_state.get("dash_detail_parity", "a")

                    detail = get_inspection(sel_id)
                    if detail is not None:
                        img_path = resolve_project_path(detail.get("image_rel_path"))
                        if img_path is not None:
                            with st.container(key="pv_detail_viewport"):
                                with st.container(key=f"pv_detail_fig_{detail_parity}"):
                                    st.markdown(
                                        '<div class="pv-fig-head">'
                                        f'<span class="pv-fig-title">REC #{detail["id"]} — STORED EL IMAGE</span>'
                                        f'<span class="pv-fig-meta">{detail["created_at"]}</span>'
                                        "</div>",
                                        unsafe_allow_html=True,
                                    )
                                    st.image(str(img_path), width="stretch")
                                    render_fig_caption(detail["filename"])
                        else:
                            st.info("该记录未保存本地预览图。")

                        st.markdown(
                            f"**判定**：`{detail['status_label']}` | **模型**：`{detail['model_label']}` | "
                            f"**复核**：`{detail['review_status']}`"
                            + (f"（人工确认：`{detail.get('review_label')}`）" if detail.get("review_label") else "")
                        )
                        render_vernier_gauge(
                            score=float(detail["anomaly_score"]),
                            threshold=float(detail["anomaly_threshold"]),
                            label=f"PATCHCORE SCORE · PEAK: {detail.get('peak_region') or '-'}",
                            anim_parity=detail_parity,
                        )
                        if detail["detections"]:
                            det_h = min(150, 38 + 35 * len(detail["detections"]))
                            st.dataframe(pd.DataFrame(detail["detections"]), width="stretch", hide_index=True, height=det_h)
                        if detail.get("llm_report"):
                            render_ai_report_card(
                                detail["llm_report"],
                                provider=detail.get("llm_provider") or "",
                                anim_parity=detail_parity,
                            )
                        else:
                            st.caption("该条记录尚未在质检工作台生成 AI 质检报告。")


if __name__ == "__main__":
    main()
