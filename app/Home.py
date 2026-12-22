"""Streamlit Home page: 68:32 Sticky Optical EL Workstation (Zero Sidebar)."""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.ui_components import (
    render_ai_report_card,
    render_compact_defect_list,
    render_fig_caption,
    render_kpi_ribbon,
    render_panel_head,
    render_swiss_3col_strip,
    render_top_nav_bar,
    render_verdict_compact,
)
from core.anomaly_engine import AnomalyEngine
from core.config import (
    DEFAULT_DEVICE,
    PATCHCORE_MODEL_PATH,
    SAMPLES_DIR,
)
from core.db import init_db, save_inspection, update_llm_report
from core.fusion import (
    STATUS_NG_KNOWN,
    STATUS_OK,
    STATUS_SUSPECT_UNKNOWN,
    FusionResult,
    fuse_results,
)
from core.llm import generate_ai_report
from core.yolo_engine import YoloEngine

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SINGLE_CACHE_MAX = 16

SAMPLE_SHORT_LABELS: dict[str, str] = {
    "01_known_crack.jpg": "01 隐裂",
    "02_known_finger.jpg": "02 断栅",
    "03_known_black_core.jpg": "03 黑芯",
    "04_known_short_circuit.jpg": "04 短路",
    "05_known_thick_line.jpg": "05 粗线",
    "06_unknown_vertical_dislocation_1.jpg": "06 位错·未知",
    "07_unknown_vertical_dislocation_2.jpg": "07 位错②·未知",
    "08_unknown_fragment.jpg": "08 碎片·未知",
    "09_normal_good_1.jpg": "09 正常片①",
    "10_normal_good_2.jpg": "10 正常片②",
}

st.set_page_config(
    page_title="质检工作台 · PV-EL 智能质检",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="正在离线加载 YOLO 检测引擎 (CPU)...")
def get_yolo_engine(model_key: str) -> YoloEngine:
    return YoloEngine(model_key=model_key, device=DEFAULT_DEVICE)


@st.cache_resource(show_spinner="正在离线加载 PatchCore 异常检测引擎 (CPU)...")
def get_anomaly_engine() -> AnomalyEngine:
    return AnomalyEngine(model_path=PATCHCORE_MODEL_PATH, device=DEFAULT_DEVICE)


def list_sample_images() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(
        [p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )


def _sample_button_label(path: Path) -> str:
    return SAMPLE_SHORT_LABELS.get(path.name, path.stem[:14])


def _select_filmstrip_sample(sample_name: str) -> None:
    st.session_state["home_source_mode"] = "sample"
    st.session_state["selected_sample_name"] = sample_name


def _on_single_upload() -> None:
    if st.session_state.get("single_uploader") is not None:
        st.session_state["home_source_mode"] = "upload"


def _switch_to_samples() -> None:
    st.session_state["home_source_mode"] = "sample"


def _set_work_mode(mode: str) -> None:
    st.session_state["home_work_mode"] = mode


def safe_load_uploaded_image(uploaded_file: Any) -> tuple[Image.Image | None, str]:
    """Decode uploaded Streamlit file safely without throwing raw tracebacks."""
    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            st.error(f"文件 `{uploaded_file.name}` 为空，请上传有效的 EL 图像。")
            return None, ""
        digest = hashlib.md5(raw_bytes).hexdigest()[:12]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            return im.convert("RGB"), digest
    except (UnidentifiedImageError, OSError, ValueError):
        st.error(f"无法解析 `{uploaded_file.name}`：请上传有效的 JPG / PNG / BMP / TIFF 图像文件。")
        return None, ""


def _encode_rgb_jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def _load_cached_path_image(path_str: str, mtime_ns: int) -> tuple[Image.Image, str]:
    _ = mtime_ns
    raw = Path(path_str).read_bytes()
    digest = hashlib.md5(raw).hexdigest()[:12]
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        rgb = im.convert("RGB")
    return rgb, digest


def safe_load_path_image(img_path: Path) -> tuple[Image.Image | None, str]:
    """Decode local image path safely with cached RGB image and MD5 digest."""
    try:
        return _load_cached_path_image(str(img_path), img_path.stat().st_mtime_ns)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"读取图像 `{img_path.name}` 失败：{exc}")
        return None, ""


def run_dual_engine(
    pil_img: Image.Image,
    yolo_engine: YoloEngine,
    anomaly_engine: AnomalyEngine,
    yolo_conf: float,
    pc_threshold: float,
) -> FusionResult:
    """Execute YOLO + PatchCore on CPU and fuse into three-state verdict."""
    y_res = yolo_engine.predict(pil_img, conf=yolo_conf)
    a_res = anomaly_engine.predict(pil_img)
    return fuse_results(y_res, a_res, anomaly_threshold=pc_threshold)


def _render_dark_figures(
    fusion_res: FusionResult,
    filename: str,
    view_mode: str,
    anim_parity: str = "a",
    key_prefix: str = "pv_fig",
    yolo_img: bytes | np.ndarray | None = None,
    heatmap_img: bytes | np.ndarray | None = None,
) -> None:
    """Render crisp dark-charcoal optical viewport figures with single-line ellipsis captions."""
    yr = fusion_res.yolo_result
    ar = fusion_res.anomaly_result

    def _fig_yolo() -> None:
        with st.container(key=f"{key_prefix}_yolo_{anim_parity}"):
            st.markdown(
                '<div class="pv-fig-head">'
                '<span class="pv-fig-title">FIG.01 — YOLO DETECTION</span>'
                f'<span class="pv-fig-meta">{yr.elapsed_ms:.1f} ms · {fusion_res.yolo_count} BOXES</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.image(yolo_img if yolo_img is not None else yr.annotated_rgb, width="stretch")
            render_fig_caption(f"{filename} · {yr.model_label}")

    def _fig_pc() -> None:
        with st.container(key=f"{key_prefix}_pc_{anim_parity}"):
            st.markdown(
                '<div class="pv-fig-head">'
                '<span class="pv-fig-title">FIG.02 — PATCHCORE HEATMAP</span>'
                f'<span class="pv-fig-meta">{ar.elapsed_ms:.1f} ms · SCORE {ar.score:.4f}</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.image(heatmap_img if heatmap_img is not None else ar.heatmap_rgb, width="stretch")
            render_fig_caption(f"{filename} · 峰值区域 {ar.peak_region} ({ar.peak_xy[0]}, {ar.peak_xy[1]})")

    if view_mode == "并排":
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _fig_yolo()
        with c2:
            _fig_pc()
    elif view_mode == "YOLO":
        _fig_yolo()
    else:
        _fig_pc()


def _llm_hint_text(llm_provider: str, llm_ready: bool) -> str:
    if llm_provider == "rule_fallback":
        return "离线规则模式 · 手册 RAG 驱动"
    if llm_ready:
        return f"{llm_provider.capitalize()} 已就绪"
    return f"离线规则模式（{llm_provider.capitalize()} Key 未配置时自动降级）"


def _render_right_diagnostics(
    fusion_res: FusionResult,
    filename: str,
    rec_id: int,
    llm_provider: str,
    llm_ready: bool,
    pil_img: Image.Image,
    enable_tabs: bool = True,
    anim_parity: str = "a",
) -> None:
    """Render slim tabbed diagnostic sheet inside independent scrollable folio."""
    render_verdict_compact(fusion_res, anim_parity=anim_parity)

    verdict_tone = {
        STATUS_OK: "ok",
        STATUS_NG_KNOWN: "ng",
        STATUS_SUSPECT_UNKNOWN: "warn",
    }.get(fusion_res.status, "ink")

    render_swiss_3col_strip(
        [
            {
                "label": "检出框",
                "value": str(fusion_res.yolo_count),
                "tone": "ng" if fusion_res.yolo_count > 0 else "ink",
            },
            {
                "label": "热点",
                "value": fusion_res.anomaly_result.peak_region or "-",
                "tone": verdict_tone,
            },
            {
                "label": "耗时",
                "value": f"{fusion_res.total_elapsed_ms:.0f} ms",
                "tone": "ink",
            },
        ]
    )

    if not enable_tabs:
        render_compact_defect_list(fusion_res)
        return

    tab_defects, tab_json = st.tabs(["缺陷明细", "结构化数据"])

    with tab_defects:
        render_compact_defect_list(fusion_res)

    with tab_json:
        st.json(fusion_res.to_payload(filename=filename))

    st.markdown(
        '<div class="pv-ai-dock-head">'
        '<span class="pv-ai-dock-kicker">AI INSPECTOR · 智能质检结论</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    gen_clicked = st.button("生成 AI 质检报告", type="primary", width="stretch")
    st.markdown(
        f'<div class="pv-ai-hint">{_llm_hint_text(llm_provider, llm_ready)}</div>',
        unsafe_allow_html=True,
    )
    if gen_clicked:
        payload = fusion_res.to_payload(filename=filename)
        with st.spinner(f"正在生成质检报告（{llm_provider}）..."):
            ai_res = generate_ai_report(
                payload,
                provider=llm_provider,
                image_rgb=pil_img,
            )
        if ai_res.report is not None:
            update_llm_report(rec_id, ai_res.report, ai_res.provider)
        st.session_state["single_ai_report"] = ai_res
        st.session_state["ai_report_anim_seq"] = int(st.session_state.get("ai_report_anim_seq", 0)) + 1

    saved_ai = st.session_state.get("single_ai_report")
    if saved_ai is not None:
        ai_seq = int(st.session_state.get("ai_report_anim_seq", 0))
        ai_parity = "a" if ai_seq % 2 == 0 else "b"
        render_ai_report_card(
            report=saved_ai.report,
            provider=saved_ai.provider,
            is_fallback=saved_ai.is_fallback,
            status_message=saved_ai.message,
            raw_text=saved_ai.raw_text,
            show_status_banner=False,
            anim_parity=ai_parity,
        )


def main() -> None:
    init_db()
    cfg = render_top_nav_bar(active_page="home")

    model_key = cfg["model_key"]
    yolo_conf = cfg["yolo_conf"]
    pc_threshold = cfg["pc_threshold"]
    llm_provider = cfg["llm_provider"]
    llm_ready = bool(cfg.get("llm_ready", False))

    if not cfg["model_ok"]:
        st.warning(f"当前选择的检测模型不可用：{cfg['model_msg']}")
        st.stop()
    if not cfg["pc_ok"]:
        st.error(f"PatchCore 权重缺失：`{PATCHCORE_MODEL_PATH}`，请先完成 P2 训练导出。")
        st.stop()

    try:
        yolo_engine = get_yolo_engine(model_key)
        anomaly_engine = get_anomaly_engine()
    except Exception as exc:
        st.error(f"模型加载失败：{exc}")
        st.stop()

    if st.session_state.get("home_work_mode") not in {"单张阅片", "批量检测"}:
        st.session_state["home_work_mode"] = "单张阅片"
    work_mode = st.session_state["home_work_mode"]
    param_summary = (
        f"{'Model A' if model_key == 'model_a' else 'Model B'} · "
        f"Conf {yolo_conf:.2f} · Thr {pc_threshold:.3f}"
    )

    if work_mode == "单张阅片":
        samples = list_sample_images()
        sample_names = [p.name for p in samples]
        if "home_source_mode" not in st.session_state:
            st.session_state["home_source_mode"] = "sample"
        if sample_names and st.session_state.get("selected_sample_name") not in sample_names:
            st.session_state["selected_sample_name"] = sample_names[0]

        with st.container(key="pv_workstation_grid"):
            col_canvas, col_diag = st.columns([2.05, 1.0], gap="large")

            pil_img: Image.Image | None = None
            img_name = ""
            img_digest = ""

            with col_canvas:
                with st.container(key="pv_canvas_shell", border=True):
                    with st.container(key="pv_canvas_toolbar"):
                        tb_left, tb_right = st.columns([2.1, 1.7], vertical_alignment="center")
                        with tb_left:
                            with st.container(
                                horizontal=True,
                                horizontal_alignment="left",
                                vertical_alignment="center",
                                gap="small",
                            ):
                                st.button(
                                    "单张阅片",
                                    key="btn_mode_single",
                                    type="primary",
                                    on_click=_set_work_mode,
                                    args=("单张阅片",),
                                )
                                st.button(
                                    "批量检测",
                                    key="btn_mode_batch",
                                    type="secondary",
                                    on_click=_set_work_mode,
                                    args=("批量检测",),
                                )
                                view_mode = st.radio(
                                    "视窗",
                                    options=["并排", "YOLO", "热力图"],
                                    horizontal=True,
                                    label_visibility="collapsed",
                                    key="home_view_mode",
                                )
                        with tb_right:
                            with st.container(
                                horizontal=True,
                                horizontal_alignment="right",
                                vertical_alignment="center",
                                gap="small",
                            ):
                                st.markdown(
                                    f'<span class="pv-canvas-meta">{param_summary}</span>',
                                    unsafe_allow_html=True,
                                )
                                with st.popover("本地上传"):
                                    uploaded = st.file_uploader(
                                        "上传光伏电池片 EL 图像（JPG / PNG / BMP / TIFF）",
                                        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                                        key="single_uploader",
                                        on_change=_on_single_upload,
                                    )
                                    if st.session_state.get("home_source_mode") == "upload":
                                        st.button(
                                            "切回内置示例胶片",
                                            width="stretch",
                                            on_click=_switch_to_samples,
                                        )

                    if st.session_state.get("home_source_mode") == "upload" and uploaded is not None:
                        pil_img, img_digest = safe_load_uploaded_image(uploaded)
                        img_name = uploaded.name
                    elif sample_names:
                        sel_name = st.session_state["selected_sample_name"]
                        pil_img, img_digest = safe_load_path_image(SAMPLES_DIR / sel_name)
                        img_name = sel_name

                    if pil_img is not None:
                        if "sample_anim_parity" not in st.session_state:
                            st.session_state["sample_anim_parity"] = "a"
                        sig = f"{img_name}:{img_digest}:{model_key}:{yolo_conf:.2f}:{pc_threshold:.4f}"
                        result_cache: dict[str, tuple[Any, ...]] = st.session_state.setdefault(
                            "single_result_cache", {}
                        )
                        if st.session_state.get("single_sig") != sig:
                            if sig in result_cache:
                                entry = result_cache.pop(sig)
                                if len(entry) == 4:
                                    fusion_res, rec_id, yolo_jpg, heatmap_jpg = entry
                                else:
                                    fusion_res, rec_id = entry[0], entry[1]
                                    yolo_jpg = _encode_rgb_jpeg(fusion_res.yolo_result.annotated_rgb)
                                    heatmap_jpg = _encode_rgb_jpeg(fusion_res.anomaly_result.heatmap_rgb)
                                result_cache[sig] = (fusion_res, rec_id, yolo_jpg, heatmap_jpg)
                            else:
                                with st.spinner(f"正在对 `{img_name}` 执行双引擎离线推理并写入数据库..."):
                                    fusion_res = run_dual_engine(
                                        pil_img, yolo_engine, anomaly_engine, yolo_conf, pc_threshold
                                    )
                                    rec_id = save_inspection(
                                        fusion_res,
                                        filename=img_name,
                                        image_rgb=np.asarray(pil_img, dtype=np.uint8),
                                    )
                                    yolo_jpg = _encode_rgb_jpeg(fusion_res.yolo_result.annotated_rgb)
                                    heatmap_jpg = _encode_rgb_jpeg(fusion_res.anomaly_result.heatmap_rgb)
                                result_cache[sig] = (fusion_res, rec_id, yolo_jpg, heatmap_jpg)
                                while len(result_cache) > SINGLE_CACHE_MAX:
                                    result_cache.pop(next(iter(result_cache)), None)
                            st.session_state["single_sig"] = sig
                            st.session_state["single_result"] = fusion_res
                            st.session_state["single_record_id"] = rec_id
                            st.session_state["single_yolo_jpg"] = yolo_jpg
                            st.session_state["single_heatmap_jpg"] = heatmap_jpg
                            st.session_state["single_ai_report"] = None
                            st.session_state["sample_anim_parity"] = (
                                "b" if st.session_state.get("sample_anim_parity") == "a" else "a"
                            )
                        else:
                            fusion_res = st.session_state["single_result"]
                            rec_id = st.session_state["single_record_id"]
                            yolo_jpg = st.session_state.get("single_yolo_jpg")
                            heatmap_jpg = st.session_state.get("single_heatmap_jpg")
                            if yolo_jpg is None or heatmap_jpg is None:
                                yolo_jpg = _encode_rgb_jpeg(fusion_res.yolo_result.annotated_rgb)
                                heatmap_jpg = _encode_rgb_jpeg(fusion_res.anomaly_result.heatmap_rgb)
                                st.session_state["single_yolo_jpg"] = yolo_jpg
                                st.session_state["single_heatmap_jpg"] = heatmap_jpg
                            if sig not in result_cache:
                                result_cache[sig] = (fusion_res, rec_id, yolo_jpg, heatmap_jpg)

                        sample_parity = st.session_state.get("sample_anim_parity", "a")
                        with st.container(key="pv_dark_viewport"):
                            _render_dark_figures(
                                fusion_res,
                                img_name,
                                view_mode,
                                anim_parity=sample_parity,
                                yolo_img=yolo_jpg,
                                heatmap_img=heatmap_jpg,
                            )
                    else:
                        st.info("请通过右上角“本地上传”传入 EL 图像，或点击下方胶片样本立即阅片。")

                    if samples:
                        active_sample = (
                            st.session_state.get("selected_sample_name")
                            if st.session_state.get("home_source_mode") == "sample"
                            else ""
                        )
                        st.markdown(
                            '<div class="pv-filmstrip-label">SAMPLE FILMSTRIP · 已知缺陷 / E4 未知缺陷 / 正常片</div>',
                            unsafe_allow_html=True,
                        )
                        with st.container(key="pv_filmstrip", horizontal=True, wrap=True, gap="small"):
                            for p in samples:
                                is_cur = p.name == active_sample
                                st.button(
                                    _sample_button_label(p),
                                    key=f"fs_{p.name}",
                                    type="primary" if is_cur else "secondary",
                                    on_click=_select_filmstrip_sample,
                                    args=(p.name,),
                                )

            with col_diag:
                with st.container(key="pv_diag_panel", border=True):
                    if pil_img is not None:
                        rec_id = st.session_state["single_record_id"]
                        render_panel_head(
                            kicker="DIAGNOSTIC SHEET",
                            title="诊断检验单",
                            right_tag=f"#{rec_id}",
                        )
                        _render_right_diagnostics(
                            fusion_res=st.session_state["single_result"],
                            filename=img_name,
                            rec_id=rec_id,
                            llm_provider=llm_provider,
                            llm_ready=llm_ready,
                            pil_img=pil_img,
                            enable_tabs=True,
                            anim_parity=st.session_state.get("sample_anim_parity", "a"),
                        )
                    else:
                        render_panel_head(kicker="DIAGNOSTIC SHEET", title="诊断检验单", right_tag="WAIT")
                        st.info("等待加载 EL 影像后生成诊断结论。")

    else:
        with st.container(key="pv_batch_upload", border=True):
            bh_left, bh_right = st.columns([2.0, 1.4], vertical_alignment="center")
            with bh_left:
                with st.container(
                    horizontal=True,
                    horizontal_alignment="left",
                    vertical_alignment="center",
                    gap="small",
                ):
                    st.button(
                        "单张阅片",
                        key="btn_mode_single_b",
                        type="secondary",
                        on_click=_set_work_mode,
                        args=("单张阅片",),
                    )
                    st.button(
                        "批量检测",
                        key="btn_mode_batch_b",
                        type="primary",
                        on_click=_set_work_mode,
                        args=("批量检测",),
                    )
                    st.markdown(
                        '<span class="pv-panel-title" style="margin-left:0.4rem;">批量 EL 质检与全样本一键演示</span>',
                        unsafe_allow_html=True,
                    )
            with bh_right:
                with st.container(
                    horizontal=True,
                    horizontal_alignment="right",
                    vertical_alignment="center",
                    gap="small",
                ):
                    st.markdown(f'<span class="pv-canvas-meta">{param_summary}</span>', unsafe_allow_html=True)
                    st.markdown('<span class="pv-panel-tag">SQLITE AUTO-SAVE</span>', unsafe_allow_html=True)

            col_u, col_b = st.columns([2.8, 1.2], vertical_alignment="bottom")
            with col_u:
                batch_files = st.file_uploader(
                    "批量上传 EL 图像（支持多选 JPG / PNG / BMP / TIFF）",
                    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                    accept_multiple_files=True,
                    key="batch_uploader",
                )
            with col_b:
                run_samples_btn = st.button(
                    "一键检测全部示例图",
                    type="primary",
                    width="stretch",
                )

        targets: list[tuple[str, Image.Image, str]] = []
        if run_samples_btn:
            for p in list_sample_images():
                im, dg = safe_load_path_image(p)
                if im is not None:
                    targets.append((p.name, im, dg))
        elif batch_files:
            for uf in batch_files:
                im, dg = safe_load_uploaded_image(uf)
                if im is not None:
                    targets.append((uf.name, im, dg))

        if targets:
            batch_sig = (
                "|".join(f"{n}:{dg}" for n, _, dg in targets)
                + f"@{model_key}:{yolo_conf:.2f}:{pc_threshold:.4f}"
            )
            if st.session_state.get("last_batch_sig") != batch_sig:
                batch_results: list[tuple[str, FusionResult, int]] = []
                progress = st.progress(0.0, text="准备开始批量检测...")
                for idx, (fname, im, _) in enumerate(targets, start=1):
                    progress.progress(idx / len(targets), text=f"正在检测并入库 ({idx}/{len(targets)})：{fname}")
                    res = run_dual_engine(im, yolo_engine, anomaly_engine, yolo_conf, pc_threshold)
                    rid = save_inspection(
                        res,
                        filename=fname,
                        image_rgb=np.asarray(im, dtype=np.uint8),
                    )
                    batch_results.append((fname, res, rid))
                progress.empty()
                st.session_state["last_batch_sig"] = batch_sig
                st.session_state["last_batch_results"] = batch_results
                st.success(f"已完成 {len(batch_results)} 张图像检测并全部存入 SQLite（data/inspections.db）。")

        saved_batch: list[tuple[str, FusionResult, int]] | None = st.session_state.get("last_batch_results")
        if saved_batch:
            n_total = len(saved_batch)
            n_ok = sum(1 for _, r, _ in saved_batch if r.status == STATUS_OK)
            n_ng = sum(1 for _, r, _ in saved_batch if r.status == STATUS_NG_KNOWN)
            n_unk = sum(1 for _, r, _ in saved_batch if r.status == STATUS_SUSPECT_UNKNOWN)
            avg_ms = sum(r.total_elapsed_ms for _, r, _ in saved_batch) / max(1, n_total)

            render_kpi_ribbon(
                [
                    {"label": "检测总数", "value": f"{n_total} 张", "sub": "已写入 SQLite", "tone": "ink"},
                    {"label": "合格放行 (OK)", "value": f"{n_ok} 张", "sub": f"占比 {n_ok / max(1, n_total) * 100:.1f}%", "tone": "ok"},
                    {"label": "已知缺陷 (NG)", "value": f"{n_ng} 张", "sub": "YOLO 定位检出", "tone": "ng"},
                    {"label": "疑似未知 · 平均耗时", "value": f"{n_unk} 张 / {avg_ms:.1f} ms", "sub": "PatchCore 兜底拦截", "tone": "warn" if n_unk > 0 else "ok"},
                ]
            )

            with st.container(key="pv_batch_table", border=True):
                render_panel_head(kicker="BATCH SUMMARY", title="批量检测汇总清单", right_tag=f"{n_total} RECORDS")
                summary_rows = []
                for fname, r, rid in saved_batch:
                    classes_zh = "、".join(
                        dict.fromkeys(d.cls_name_zh for d in r.yolo_result.detections)
                    ) or "-"
                    summary_rows.append(
                        {
                            "记录ID": rid,
                            "文件名": fname,
                            "融合判定": r.status_label,
                            "YOLO 框数": r.yolo_count,
                            "检出缺陷": classes_zh,
                            "PatchCore 分数": round(r.anomaly_score, 4),
                            "热点区域": r.anomaly_result.peak_region,
                            "总耗时(ms)": round(r.total_elapsed_ms, 1),
                        }
                    )
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            filter_opt = st.selectbox(
                "按判定状态筛选单张详情",
                options=["全部", STATUS_SUSPECT_UNKNOWN, STATUS_NG_KNOWN, STATUS_OK],
                format_func=lambda v: {
                    "全部": "全部结果",
                    STATUS_SUSPECT_UNKNOWN: "仅看：疑似未知缺陷",
                    STATUS_NG_KNOWN: "仅看：NG（已知缺陷）",
                    STATUS_OK: "仅看：OK（合格）",
                }[v],
            )
            for idx_b, (fname, r, rid) in enumerate(saved_batch):
                if filter_opt != "全部" and r.status != filter_opt:
                    continue
                with st.expander(f"#{rid} {fname} — {r.status_label}（Score={r.anomaly_score:.4f}）"):
                    bc1, bc2 = st.columns([1.8, 1.0], gap="large")
                    with bc1:
                        with st.container(key=f"pv_dark_b_{idx_b % 10}"):
                            _render_dark_figures(r, fname, "并排", anim_parity="a", key_prefix=f"pv_fig_b{idx_b}")
                    with bc2:
                        _render_right_diagnostics(
                            fusion_res=r,
                            filename=fname,
                            rec_id=rid,
                            llm_provider=llm_provider,
                            llm_ready=llm_ready,
                            pil_img=Image.fromarray(r.yolo_result.annotated_rgb),
                            enable_tabs=False,
                        )
        else:
            st.info("请批量上传多张 EL 图像，或点击右侧“一键检测全部示例图”快速执行批量质检。")


if __name__ == "__main__":
    main()
