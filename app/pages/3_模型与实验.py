"""Streamlit Page 3: Swiss Poster E4 Showcase & E1-E6 Experiment Gallery (Zero Sidebar)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.ui_components import (
    render_kpi_ribbon,
    render_panel_head,
    render_top_nav_bar,
)
from core.config import OUTPUTS_DIR

EXP_DIR = OUTPUTS_DIR / "experiments"
YOLO_FULL_SUMMARY = OUTPUTS_DIR / "phase2" / "yolo_full_summary.json"

st.set_page_config(
    page_title="实验评估 · PV-EL 智能质检",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _show_img(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"未找到实验图表：`{path.relative_to(ROOT)}`")


def _render_e4_poster(e4: dict[str, Any] | None) -> None:
    """Render Swiss poster-grade E4 core experiment banner."""
    if not e4 or not e4.get("comparison"):
        return
    rows = e4["comparison"]
    pure_def = next(
        (r for r in rows if r.get("scope_key") == "full_pure_unknown" and r.get("threshold_name") == "default_0.6963"),
        None,
    )
    pure_hr = next(
        (r for r in rows if r.get("scope_key") == "full_pure_unknown" and r.get("threshold_name") == "high_recall_0.6331"),
        None,
    )
    if not pure_def:
        return

    yolo_miss = pure_def.get("yolo_miss_rate_pct", 0.0)
    dual_def_miss = pure_def.get("dual_miss_rate_pct", 0.0)
    rel_drop = pure_def.get("relative_reduction_pct", 0.0)
    n_imgs = pure_def.get("total_images", 0)
    dual_hr_miss = pure_hr.get("dual_miss_rate_pct", 0.0) if pure_hr else 0.0

    poster_html = (
        '<div class="pv-e4-poster">'
        '<div class="pv-e4-grid">'
        '<div>'
        '<div class="pv-e4-kicker">EXPERIMENT E4 · CORE BENCHMARK / UNCOVERED UNKNOWN DEFECTS</div>'
        f'<div class="pv-e4-title">全量纯未知缺陷（n={n_imgs}）漏检率：{yolo_miss:.2f}% → {dual_def_miss:.2f}%（高召回档 {dual_hr_miss:.2f}%）</div>'
        '<p class="pv-e4-desc">面对开源模型 A 未覆盖的 5 类新缺陷，PatchCore 无监督异常检测兜底拦截漏网样本（相对降幅 '
        f'{html.escape(f"{rel_drop:.2f}")}%）。所有数据直接读取自 outputs/experiments/ 离线 CPU 实测产物。</p>'
        "</div>"
        '<div class="pv-e4-nums">'
        '<div class="pv-e4-num-box">'
        '<div class="pv-e4-num-label">单 YOLO 漏检率</div>'
        f'<div class="pv-e4-num-val tone-ng">{yolo_miss:.2f}%</div>'
        "</div>"
        '<div class="pv-e4-num-box">'
        '<div class="pv-e4-num-label">双引擎（默认档）</div>'
        f'<div class="pv-e4-num-val tone-prussian">{dual_def_miss:.2f}%</div>'
        "</div>"
        '<div class="pv-e4-num-box">'
        '<div class="pv-e4-num-label">双引擎（高召回）</div>'
        f'<div class="pv-e4-num-val tone-ok">{dual_hr_miss:.2f}%</div>'
        "</div>"
        "</div></div></div>"
    )
    st.markdown(poster_html, unsafe_allow_html=True)


def main() -> None:
    render_top_nav_bar(active_page="experiments")

    e1 = _load_json(EXP_DIR / "e1_summary.json")
    e2 = _load_json(EXP_DIR / "e2_summary.json")
    e3 = _load_json(EXP_DIR / "e3_summary.json")
    e4 = _load_json(EXP_DIR / "e4_summary.json")
    e5 = _load_json(EXP_DIR / "e5_summary.json")
    e6 = _load_json(EXP_DIR / "e6_cases.json")
    yolo_full = _load_json(YOLO_FULL_SUMMARY)

    with st.container(key="pv_page_folio"):
        _render_e4_poster(e4)

        ribbon_items: list[dict[str, Any]] = []
        if e2 and e2.get("comparison_table") and len(e2["comparison_table"]) >= 2:
            ma = e2["comparison_table"][0]
            mb = e2["comparison_table"][1]
            ribbon_items.append(
                {
                    "label": "E1 模型 A (7类开源) mAP@0.5",
                    "value": f"{ma['overall_mAP50']:.4f}",
                    "sub": f"正常片 FPR {ma['normal_fpr']*100:.2f}%",
                    "tone": "ink",
                }
            )
            ribbon_items.append(
                {
                    "label": "E2 模型 B (12类微调) mAP@0.5",
                    "value": f"{mb['overall_mAP50']:.4f}",
                    "sub": f"正常片 FPR 降至 {mb['normal_fpr']*100:.2f}%",
                    "tone": "ok",
                }
            )
        if e3:
            ribbon_items.append(
                {
                    "label": "E3 PatchCore 测试集 AUROC",
                    "value": f"{e3['test_auroc']:.4f}",
                    "sub": f"16px 定位命中 {e3['localization']['hit_margin16_triggered']*100:.2f}%",
                    "tone": "ok",
                }
            )
        if e5 and e5.get("rows"):
            dual_row = next((r for r in e5["rows"] if "双引擎 B" in r.get("engine", "")), e5["rows"][-1])
            ribbon_items.append(
                {
                    "label": "E5 双引擎 CPU 单张耗时",
                    "value": f"{dual_row['mean_ms']:.1f} ms",
                    "sub": f"{dual_row['engine']} ({dual_row['fps']:.2f} FPS)",
                    "tone": "ink",
                }
            )
        if ribbon_items:
            render_kpi_ribbon(ribbon_items)

        tabs = st.tabs(
            [
                "E1 & E2 模型对比",
                "E3 PatchCore",
                "E4 未知缺陷",
                "E5 CPU 耗时",
                "E6 失败案例",
            ]
        )

        with tabs[0]:
            with st.container(key="pv_exp_folio_0"):
                c_left, c_right = st.columns([1.25, 1.0], gap="large")
                with c_left:
                    with st.container(key="pv_exp_col_t0_l"):
                        with st.container(key="pv_exp_t0_a", border=True):
                            render_panel_head(
                                kicker="E1 & E2 BENCHMARK",
                                title="开源模型 A（7 类）与自主微调 YOLOv8s（模型 B，12 类）对比",
                                right_tag="675 TEST + 300 GOOD",
                            )
                            st.info(
                                "**学术诚信声明**：模型 A 来自开源仓库 `azizasyd/yolov11-el-fault-detector` / "
                                "`avinashreddy09/solar-defect-models`（基于 PVEL-AD 训练，7 类），无法确认其原始训练集是否包含"
                                "本文划分出的 675 张测试集，因此模型 A 评估分数可能偏高。模型 B 由本团队在 RTX 4060 上基于官方 `yolov8s.pt` 自主微调 38 轮获得。"
                            )
                            if yolo_full:
                                m = yolo_full.get("metrics") or {}
                                st.write(
                                    f"- **模型 B 训练参数**：`epochs={yolo_full.get('completed_epochs')}/{yolo_full.get('requested_epochs')}`，"
                                    f"`batch={yolo_full.get('batch')}`，`imgsz={yolo_full.get('imgsz')}`，总耗时 `{yolo_full.get('total_time_sec')} s`，"
                                    f"峰值显存 `{yolo_full.get('peak_vram_mb')} MB`，验证集 `mAP@0.5 = {m.get('mAP50')}`。"
                                )
                            if e2 and e2.get("comparison_table"):
                                st.dataframe(pd.DataFrame(e2["comparison_table"]), width="stretch", hide_index=True)
                            elif e1:
                                st.write("模型 A 指标：", e1.get("overall"))

                        if e2 and e2.get("per_class_comparison"):
                            with st.container(key="pv_exp_t0_b", border=True):
                                render_panel_head(kicker="PER-CLASS AP", title="12 类别逐类 AP@0.5 对比", right_tag="12 CLASSES")
                                st.dataframe(pd.DataFrame(e2["per_class_comparison"]), width="stretch", hide_index=True)

                with c_right:
                    with st.container(key="pv_exp_col_t0_r"):
                        with st.container(key="pv_exp_t0_c", border=True):
                            _show_img(EXP_DIR / "e2_per_class_ap_comparison.png", "E2：12 类逐类 AP@0.5 柱状对比")
                        with st.container(key="pv_exp_t0_d", border=True):
                            _show_img(EXP_DIR / "e1_confusion_matrix.png", "E1：模型 A（7 类）归一化混淆矩阵")
                        with st.container(key="pv_exp_t0_e", border=True):
                            _show_img(EXP_DIR / "e2_model_b_confusion_matrix.png", "E2：模型 B（12 类）归一化混淆矩阵")

        with tabs[1]:
            with st.container(key="pv_exp_folio_1"):
                c_left, c_right = st.columns([1.2, 1.0], gap="large")
                with c_left:
                    with st.container(key="pv_exp_col_t1_l"):
                        with st.container(key="pv_exp_t1_a", border=True):
                            render_panel_head(
                                kicker="E3 ANOMALY DETECTION",
                                title="PatchCore 无监督异常检测测试集评估（975 张）",
                                right_tag="300 GOOD + 675 DEFECT",
                            )
                            if e3:
                                m_def = e3["metrics_at_default_threshold"]
                                m_alt = e3["metrics_at_alt_threshold"]
                                loc = e3["localization"]
                                render_kpi_ribbon(
                                    [
                                        {"label": "测试集 AUROC", "value": f"{e3['test_auroc']:.4f}", "tone": "ink"},
                                        {"label": "测试集 AP", "value": f"{e3['test_ap']:.4f}", "tone": "ink"},
                                        {"label": "默认阈值 FPR", "value": f"{m_def['fpr']*100:.2f}%", "sub": f"Precision {m_def['precision']*100:.1f}%", "tone": "ok"},
                                        {"label": "16px 定位命中率", "value": f"{loc['hit_margin16_triggered']*100:.2f}%", "sub": f"严格落框 {loc['hit_exact_triggered']*100:.2f}%", "tone": "ok"},
                                    ]
                                )
                                thr_df = pd.DataFrame(
                                    [
                                        {"阈值方案": "默认低误报 (youden_j)", **m_def},
                                        {"阈值方案": "高召回备选 (f1_optimal)", **m_alt},
                                    ]
                                )
                                st.dataframe(thr_df, width="stretch", hide_index=True)
                        if e3 and e3.get("per_class"):
                            with st.container(key="pv_exp_t1_b", border=True):
                                render_panel_head(kicker="LOCALIZATION", title="各类别异常召回率与热力图峰值定位命中率", right_tag="PER CLASS")
                                st.dataframe(pd.DataFrame(e3["per_class"]), width="stretch", hide_index=True)
                with c_right:
                    with st.container(key="pv_exp_col_t1_r"):
                        with st.container(key="pv_exp_t1_c", border=True):
                            _show_img(EXP_DIR / "e3_roc_curve.png", "E3：PatchCore 测试集 ROC 曲线")
                        with st.container(key="pv_exp_t1_d", border=True):
                            _show_img(EXP_DIR / "e3_score_dist.png", "E3：正常片 vs 缺陷片异常分数分布")
                        with st.container(key="pv_exp_t1_e", border=True):
                            _show_img(EXP_DIR / "e3_heatmap_samples.png", "E3：测试集热力图与 GT 框定位样例")

        with tabs[2]:
            with st.container(key="pv_exp_folio_2"):
                c_left, c_right = st.columns([1.25, 1.0], gap="large")
                with c_left:
                    with st.container(key="pv_exp_col_t2_l"):
                        with st.container(key="pv_exp_t2_a", border=True):
                            render_panel_head(
                                kicker="E4 CORE COMPARISON",
                                title="未覆盖 5 类未知缺陷上“单 YOLO vs 双引擎”漏检率对比",
                                right_tag="DUAL ENGINE VALUE",
                            )
                            if e4:
                                st.write("模型 A 未覆盖类别：" + "、".join(f"`{c}`" for c in e4.get("uncovered_classes", [])))
                                st.dataframe(pd.DataFrame(e4["comparison"]), width="stretch", hide_index=True)
                        if e4 and e4.get("per_class"):
                            with st.container(key="pv_exp_t2_b", border=True):
                                render_panel_head(kicker="UNKNOWN CLASSES", title="5 类未知缺陷逐类漏检率对比", right_tag="5 CLASSES")
                                st.dataframe(pd.DataFrame(e4["per_class"]), width="stretch", hide_index=True)
                with c_right:
                    with st.container(key="pv_exp_col_t2_r"):
                        with st.container(key="pv_exp_t2_c", border=True):
                            _show_img(EXP_DIR / "e4_miss_rate_comparison.png", "E4：单 YOLO vs 双引擎漏检率对比图")

        with tabs[3]:
            with st.container(key="pv_exp_folio_3"):
                c_left, c_right = st.columns([1.1, 1.0], gap="large")
                with c_left:
                    with st.container(key="pv_exp_col_t3_l"):
                        with st.container(key="pv_exp_t3_a", border=True):
                            render_panel_head(kicker="E5 LATENCY", title="空闲本地 CPU 推理速度基准（30 张随机测试图）", right_tag="OFFLINE CPU")
                            if e5 and e5.get("rows"):
                                st.dataframe(pd.DataFrame(e5["rows"]), width="stretch", hide_index=True)
                with c_right:
                    with st.container(key="pv_exp_col_t3_r"):
                        with st.container(key="pv_exp_t3_b", border=True):
                            _show_img(EXP_DIR / "e5_cpu_latency.png", "E5：各引擎与双引擎组合 CPU 耗时对比")

        with tabs[4]:
            with st.container(key="pv_exp_folio_4"):
                c_left, c_right = st.columns([1.15, 1.0], gap="large")
                with c_left:
                    with st.container(key="pv_exp_col_t4_l"):
                        with st.container(key="pv_exp_t4_a", border=True):
                            render_panel_head(kicker="E6 CASE STUDY", title="独立测试集典型误检 / 漏检失败案例总览", right_tag="4 CASES")
                            _show_img(EXP_DIR / "e6_failure_cases.png", "E6：4 个代表性失败/互补案例总览")
                with c_right:
                    with st.container(key="pv_exp_col_t4_r"):
                        with st.container(key="pv_exp_t4_b", border=True):
                            render_panel_head(kicker="ROOT CAUSE ANALYSIS", title="逐例根因拆解与互补机制", right_tag="EXPANDABLE")
                            if e6 and e6.get("cases"):
                                for case in e6["cases"]:
                                    with st.expander(f"{case['title']} — {case['filename']} (GT: {', '.join(case['gt_classes'])})"):
                                        st.write(f"- **PatchCore 分数**：`{case['patchcore_score']}`（峰值区域：{case['patchcore_peak_region']}）")
                                        st.write(f"- **根因分析**：{case['analysis']}")
                                        fig_path = ROOT / case["figure"]
                                        _show_img(fig_path, case["title"])


if __name__ == "__main__":
    main()
