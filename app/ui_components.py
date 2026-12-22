"""Shared Streamlit UI components: Zero-sidebar Top Bar + Swiss Precision Optical UI."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import streamlit as st

from core.config import (
    ALT_PATCHCORE_THRESHOLD,
    DEFAULT_DEVICE,
    DEFAULT_PATCHCORE_THRESHOLD,
    DEFAULT_YOLO_CONF,
    MODEL_SPECS,
    PATCHCORE_MODEL_PATH,
    PROJECT_ROOT,
    check_model_available,
    load_patchcore_metadata,
)
from core.fusion import STATUS_NG_KNOWN, STATUS_OK, STATUS_SUSPECT_UNKNOWN, FusionResult
from core.llm import get_llm_status

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STYLES_PATH = Path(__file__).resolve().parent / "styles.css"
STATIC_STYLES_PATH = STATIC_DIR / "styles.css"

BG_THEMES: dict[str, tuple[str, str | None, str]] = {
    "blue_hour_sea": ("暗色 · 蓝调海平 · 静谧暮色", "bg_blue_hour_sea.jpg", "dark"),
    "obsidian_arch": ("暗色 · 黑曜微光 · 午夜建筑", "bg_obsidian_arch.jpg", "dark"),
    "gallery_mist": ("亮色 · 美术馆混凝土光影", "bg_gallery_mist.jpg", "light"),
    "ink_water": ("亮色 · 水墨雾岚 · 东方留白", "bg_ink_water.jpg", "light"),
    "silk_prism": ("亮色 · 丝绸棱镜 · 极光白", "bg_silk_prism.jpg", "light"),
}
DEFAULT_BG_THEME = "blue_hour_sea"

_DARK_GLASS_CSS = """
:root {
    --pv-ink-1: #F8FAFC;
    --pv-ink-2: #D8E2EE;
    --pv-ink-3: #A8B8CC;
    --pv-prussian: #60A5FA;
    --pv-ok: #34D399;
    --pv-warn: #FBBF24;
    --pv-ng: #FB7185;
    --pv-glass: rgba(18, 22, 30, 0.86);
    --pv-glass-strong: rgba(18, 22, 30, 0.92);
    --pv-card-inner: rgba(24, 30, 42, 0.86);
    --pv-border: rgba(255, 255, 255, 0.14);
    --pv-hairline: rgba(255, 255, 255, 0.14);
    --pv-hairline-strong: rgba(255, 255, 255, 0.24);
    --pv-shadow: 0 14px 36px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.10);
    --pv-btn-primary-bg: #2D4A73;
    --pv-btn-primary-fg: #F8FAFC;
    --pv-btn-primary-hover: #3B5F92;
    --pv-btn-sec-bg: rgba(30, 38, 52, 0.86);
    --pv-btn-sec-border: rgba(255, 255, 255, 0.18);
    --pv-input-bg: #161F2E;
    --pv-input-border: rgba(255, 255, 255, 0.22);
    --pv-thr-tag-bg: rgba(18, 22, 30, 0.96);
    --pv-hover-tint: rgba(255, 255, 255, 0.08);
    --pv-scroll-thumb: rgba(248, 250, 252, 0.24);
    --pv-scroll-thumb-hover: rgba(248, 250, 252, 0.42);
    --pv-spine-line: rgba(255, 255, 255, 0.16);
    --pv-sheen: rgba(255, 255, 255, 0.16);
}
/* BaseWeb & React Aria Select, Input, Textarea */
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #161F2E !important;
    border-color: rgba(255, 255, 255, 0.22) !important;
    color: #F8FAFC !important;
}
[data-baseweb="select"] > div div {
    background-color: transparent !important;
    color: #F8FAFC !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-testid="stSelectbox"] input[role="combobox"] {
    background-color: transparent !important;
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
}
[data-testid="stSelectbox"] button[aria-haspopup="listbox"] {
    background-color: transparent !important;
    color: #D8E2EE !important;
}
[data-baseweb="select"] svg,
[data-testid="stSelectbox"] svg {
    fill: #D8E2EE !important;
    color: #D8E2EE !important;
}
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="textarea"],
[data-baseweb="textarea"] > div {
    background-color: #161F2E !important;
    border-color: rgba(255, 255, 255, 0.22) !important;
    color: #F8FAFC !important;
}
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background-color: transparent !important;
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
}
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
    color: #A8B8CC !important;
    opacity: 1 !important;
}
/* Popovers, Dropdown Menus, Listboxes */
[data-testid="stPopoverBody"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
    background-color: #161F2E !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    color: #F8FAFC !important;
    border-radius: 8px !important;
}
[role="listbox"] [role="option"],
[role="option"],
[data-baseweb="menu"] li {
    background-color: #161F2E !important;
    color: #F8FAFC !important;
}
[role="option"] *,
[data-baseweb="menu"] li * {
    color: #F8FAFC !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][aria-selected="true"]:hover,
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] li[aria-selected="true"] {
    background-color: #243247 !important;
    color: #FFFFFF !important;
}
[data-testid="stPopoverBody"] p,
[data-testid="stPopoverBody"] span,
[data-testid="stPopoverBody"] label,
[data-testid="stPopoverBody"] li,
[data-testid="stPopoverBody"] [data-testid="stWidgetLabel"] p {
    color: #F8FAFC !important;
}
[data-testid="stPopoverBody"] small,
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"],
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p {
    color: #D8E2EE !important;
}
/* File Uploader */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background-color: #161F2E !important;
    border: 1px dashed rgba(255, 255, 255, 0.28) !important;
    color: #F8FAFC !important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #D8E2EE !important;
}
[data-testid="stFileUploader"] svg {
    fill: #D8E2EE !important;
    color: #D8E2EE !important;
}
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button {
    background-color: #223046 !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
}
[data-testid="stFileUploader"] button *,
[data-testid="stFileUploaderDropzone"] button * {
    color: #F8FAFC !important;
}
/* Sliders */
[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSlider"] [data-testid="stSliderTickBarMax"],
[data-testid="stSlider"] [data-testid="stTickBar"],
[data-testid="stSlider"] [data-testid="stTickBar"] *,
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {
    color: #D8E2EE !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stThumbValue"] {
    color: #F8FAFC !important;
}
/* Radio & Checkbox */
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p {
    color: #F8FAFC !important;
}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child,
[data-testid="stRadioOption"]:not([data-selected="true"]) > div:first-of-type > div:first-of-type {
    border-color: rgba(216, 226, 238, 0.55) !important;
}
[data-testid="stCheckbox"] span[aria-hidden="true"],
[data-testid="stCheckbox"] label > div:first-of-type {
    border-color: rgba(216, 226, 238, 0.48) !important;
}
/* Tabs */
.stTabs [data-baseweb="tab"],
[data-testid="stTabs"] [data-testid="stTab"],
[data-testid="stTabs"] [role="tab"],
.stTabs [data-baseweb="tab"] *,
[data-testid="stTabs"] [data-testid="stTab"] *,
[data-testid="stTabs"] [role="tab"] * {
    color: #D8E2EE !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #F8FAFC !important;
    border-bottom: 2px solid #60A5FA !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] *,
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] *,
[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {
    color: #F8FAFC !important;
}
/* Alerts, Expanders, Tables, Code, JSON */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] {
    background-color: #161F2E !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
    color: #F8FAFC !important;
}
[data-testid="stAlert"] *,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stJson"] * {
    color: #F8FAFC !important;
}
[data-testid="stExpander"] {
    background-color: rgba(22, 31, 46, 0.90) !important;
    border-color: rgba(255, 255, 255, 0.16) !important;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #161F2E !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
    color: #F8FAFC !important;
}
.stMarkdown code,
[data-testid="stMarkdownContainer"] code {
    background-color: rgba(30, 41, 59, 0.92) !important;
    color: #93C5FD !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 4px !important;
}
"""

_LIGHT_GLASS_CSS = """
:root {
    --pv-ink-1: #1E242B;
    --pv-ink-2: #5A6577;
    --pv-ink-3: #7C8798;
    --pv-prussian: #1E3A5F;
    --pv-ok: #1F7A5A;
    --pv-warn: #B45309;
    --pv-ng: #B91C1C;
    --pv-glass: rgba(255, 255, 255, 0.88);
    --pv-glass-strong: rgba(255, 255, 255, 0.94);
    --pv-card-inner: rgba(255, 255, 255, 0.90);
    --pv-border: rgba(255, 255, 255, 0.72);
    --pv-hairline: rgba(30, 36, 43, 0.10);
    --pv-hairline-strong: rgba(30, 36, 43, 0.18);
    --pv-shadow: 0 10px 32px rgba(15, 23, 42, 0.08), 0 1px 3px rgba(15, 23, 42, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.85);
    --pv-btn-primary-bg: #1E242B;
    --pv-btn-primary-fg: #FFFFFF;
    --pv-btn-primary-hover: #1E3A5F;
    --pv-btn-sec-bg: rgba(255, 255, 255, 0.90);
    --pv-btn-sec-border: rgba(30, 36, 43, 0.18);
    --pv-input-bg: #FFFFFF;
    --pv-input-border: rgba(30, 36, 43, 0.22);
    --pv-thr-tag-bg: rgba(255, 255, 255, 0.96);
    --pv-hover-tint: rgba(30, 36, 43, 0.05);
    --pv-scroll-thumb: rgba(30, 36, 43, 0.22);
    --pv-scroll-thumb-hover: rgba(30, 36, 43, 0.38);
    --pv-spine-line: rgba(30, 36, 43, 0.14);
    --pv-sheen: rgba(255, 255, 255, 0.45);
}
/* BaseWeb & React Aria Select, Input, Textarea (override dark base config) */
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #FFFFFF !important;
    border: 1px solid rgba(30, 36, 43, 0.22) !important;
    color: #1E242B !important;
}
[data-baseweb="select"] > div div {
    background-color: transparent !important;
    color: #1E242B !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-testid="stSelectbox"] input[role="combobox"] {
    background-color: transparent !important;
    color: #1E242B !important;
    -webkit-text-fill-color: #1E242B !important;
}
[data-testid="stSelectbox"] button[aria-haspopup="listbox"] {
    background-color: transparent !important;
    color: #5A6577 !important;
}
[data-baseweb="select"] svg,
[data-testid="stSelectbox"] svg {
    fill: #5A6577 !important;
    color: #5A6577 !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {
    background-color: #FFFFFF !important;
    color: #1E242B !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * {
    color: #1E242B !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
    background-color: #EEF2F7 !important;
    color: #1E242B !important;
}
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="textarea"],
[data-baseweb="textarea"] > div {
    background-color: #FFFFFF !important;
    border-color: rgba(30, 36, 43, 0.22) !important;
    color: #1E242B !important;
}
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background-color: transparent !important;
    color: #1E242B !important;
    -webkit-text-fill-color: #1E242B !important;
}
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
    color: #7C8798 !important;
    opacity: 1 !important;
}
/* Popovers, Dropdown Menus, Listboxes */
[data-testid="stPopoverBody"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
    background-color: rgba(255, 255, 255, 0.98) !important;
    border: 1px solid rgba(30, 36, 43, 0.16) !important;
    color: #1E242B !important;
    border-radius: 8px !important;
}
[role="listbox"] [role="option"],
[role="option"],
[data-baseweb="menu"] li {
    background-color: #FFFFFF !important;
    color: #1E242B !important;
}
[role="option"] *,
[data-baseweb="menu"] li * {
    color: #1E242B !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][aria-selected="true"]:hover,
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] li[aria-selected="true"] {
    background-color: #EEF2F7 !important;
    color: #1E242B !important;
}
[data-testid="stPopoverBody"] p,
[data-testid="stPopoverBody"] span,
[data-testid="stPopoverBody"] label,
[data-testid="stPopoverBody"] li,
[data-testid="stPopoverBody"] [data-testid="stWidgetLabel"] p {
    color: #1E242B !important;
}
[data-testid="stPopoverBody"] button[data-testid="stBaseButton-primary"],
[data-testid="stPopoverBody"] button[kind="primary"],
[data-testid="stPopoverBody"] button[data-testid="stBaseButton-primary"] *,
[data-testid="stPopoverBody"] button[kind="primary"] * {
    color: #FFFFFF !important;
}
[data-testid="stPopoverBody"] small,
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"],
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p {
    color: #5A6577 !important;
}
/* File Uploader */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background-color: #F7F8FA !important;
    border: 1px dashed rgba(30, 36, 43, 0.28) !important;
    color: #1E242B !important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #5A6577 !important;
}
[data-testid="stFileUploader"] svg {
    fill: #5A6577 !important;
    color: #5A6577 !important;
}
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button {
    background-color: #FFFFFF !important;
    color: #1E242B !important;
    border: 1px solid rgba(30, 36, 43, 0.22) !important;
}
[data-testid="stFileUploader"] button *,
[data-testid="stFileUploaderDropzone"] button * {
    color: #1E242B !important;
}
/* Sliders */
[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSlider"] [data-testid="stSliderTickBarMax"],
[data-testid="stSlider"] [data-testid="stTickBar"],
[data-testid="stSlider"] [data-testid="stTickBar"] *,
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {
    color: #5A6577 !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stThumbValue"] {
    color: #1E242B !important;
}
/* Radio & Checkbox (reset dark base circle fill) */
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p {
    color: #1E242B !important;
}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child,
[data-testid="stRadioOption"]:not([data-selected="true"]) > div:first-of-type > div:first-of-type {
    background-color: #FFFFFF !important;
    border: 1.5px solid rgba(30, 36, 43, 0.44) !important;
}
[data-testid="stRadioOption"]:not([data-selected="true"]) > div:first-of-type > div:first-of-type > div {
    background-color: transparent !important;
}
[data-testid="stRadioOption"][data-selected="true"] > div:first-of-type > div:first-of-type {
    background-color: #1E3A5F !important;
    border: 1.5px solid #1E3A5F !important;
}
[data-testid="stRadioOption"][data-selected="true"] > div:first-of-type > div:first-of-type > div {
    background-color: #FFFFFF !important;
}
[data-testid="stCheckbox"] label:not([data-selected="true"]) > div:first-of-type,
[data-testid="stCheckbox"] label > span:first-of-type {
    background-color: #FFFFFF !important;
    border-color: rgba(30, 36, 43, 0.40) !important;
}
/* Ensure light-mode selectbox text inside popover keeps dark ink */
[data-testid="stPopoverBody"] [data-testid="stSelectbox"] input[role="combobox"] {
    color: #1E242B !important;
    -webkit-text-fill-color: #1E242B !important;
}
[data-testid="stPopoverBody"] [data-testid="stSelectbox"] svg {
    fill: #5A6577 !important;
    color: #5A6577 !important;
}
[data-testid="stPopoverBody"] button[aria-haspopup="listbox"] {
    background-color: transparent !important;
    border: none !important;
}
/* Subtle frosted container for top-level page tabs over bright wallpaper */
.st-key-pv_page_folio > [data-testid="stTabs"] [role="tablist"],
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"] [role="tablist"] {
    background: rgba(255, 255, 255, 0.90) !important;
    border: 1px solid rgba(30, 36, 43, 0.14) !important;
    border-radius: 10px !important;
    padding: 0.12rem 0.78rem !important;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05) !important;
}
/* Tabs */
.stTabs [data-baseweb="tab"],
[data-testid="stTabs"] [data-testid="stTab"],
[data-testid="stTabs"] [role="tab"],
.stTabs [data-baseweb="tab"] *,
[data-testid="stTabs"] [data-testid="stTab"] *,
[data-testid="stTabs"] [role="tab"] * {
    color: #5A6577 !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #1E242B !important;
    border-bottom: 2px solid #1E242B !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] *,
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] *,
[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {
    color: #1E242B !important;
}
/* Alerts, Expanders, Tables, Code, JSON */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] {
    background-color: rgba(255, 255, 255, 0.95) !important;
    border-color: rgba(30, 36, 43, 0.16) !important;
    color: #1E242B !important;
}
[data-testid="stAlert"] *,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: #1E242B !important;
}
[data-testid="stExpander"] {
    background-color: rgba(255, 255, 255, 0.90) !important;
    border-color: rgba(30, 36, 43, 0.16) !important;
}
[data-testid="stJson"] {
    background-color: rgba(255, 255, 255, 0.94) !important;
    color: #1E242B !important;
    border: 1px solid rgba(30, 36, 43, 0.12) !important;
    border-radius: 6px !important;
    padding: 0.40rem 0.55rem !important;
}
[data-testid="stJson"] * {
    color: #1E242B !important;
}
[data-testid="stDataFrame"] {
    background-color: #161F2E !important;
    border: 1px solid rgba(30, 36, 43, 0.20) !important;
}
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    color: #1E242B !important;
    border: 1px solid rgba(30, 36, 43, 0.16) !important;
}
[data-testid="stTable"] * {
    color: #1E242B !important;
}
.stMarkdown code,
[data-testid="stMarkdownContainer"] code {
    background-color: rgba(30, 36, 43, 0.08) !important;
    color: #1E3A5F !important;
    border: 1px solid rgba(30, 36, 43, 0.12) !important;
    border-radius: 4px !important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #5A6577 !important;
}
"""

# Minimalist 1.5px stroke monochrome SVGs (zero system emoji)
SVG_LOGO = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.5" stroke-linecap="square" stroke-linejoin="miter">'
    '<rect x="3" y="3" width="18" height="18" rx="1.5"></rect>'
    '<line x1="9" y1="3" x2="9" y2="21"></line>'
    '<line x1="15" y1="3" x2="15" y2="21"></line>'
    '<line x1="3" y1="9" x2="21" y2="9"></line>'
    '<line x1="3" y1="15" x2="21" y2="15"></line>'
    "</svg>"
)

SVG_CHECK = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="20 6 9 17 4 12"></polyline>'
    "</svg>"
)

SVG_ALERT = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>'
    '<line x1="12" y1="9" x2="12" y2="13"></line>'
    '<line x1="12" y1="17" x2="12.01" y2="17"></line>'
    "</svg>"
)

SVG_CROSS = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9"></circle>'
    '<line x1="15" y1="9" x2="9" y2="15"></line>'
    '<line x1="9" y1="9" x2="15" y2="15"></line>'
    "</svg>"
)


def resolve_project_path(rel_or_abs: str | None) -> Path | None:
    """Resolve a stored relative path safely against PROJECT_ROOT."""
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_css_text(path_str: str, mtime_ns: int) -> str:
    _ = mtime_ns
    return Path(path_str).read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def _load_bg_base64(path_str: str, mtime_ns: int) -> str:
    _ = mtime_ns
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _init_canonical_state() -> None:
    llm_status = get_llm_status()
    defaults: dict[str, Any] = {
        "ui_bg_theme": DEFAULT_BG_THEME,
        "cfg_model_key": "model_a",
        "cfg_yolo_conf": float(DEFAULT_YOLO_CONF),
        "cfg_pc_preset": "default",
        "cfg_pc_threshold": float(DEFAULT_PATCHCORE_THRESHOLD),
        "cfg_llm_provider": llm_status.get("default_provider", "deepseek"),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if st.session_state.get("ui_bg_theme") not in BG_THEMES:
        st.session_state["ui_bg_theme"] = DEFAULT_BG_THEME


def _sync_key(widget_key: str, state_key: str) -> None:
    if widget_key in st.session_state:
        st.session_state[state_key] = st.session_state[widget_key]


def _on_preset_change() -> None:
    preset = st.session_state.get("_w_cfg_pc_preset", "default")
    st.session_state["cfg_pc_preset"] = preset
    if preset == "default":
        st.session_state["cfg_pc_threshold"] = float(DEFAULT_PATCHCORE_THRESHOLD)
        st.session_state["_w_cfg_pc_threshold"] = round(float(DEFAULT_PATCHCORE_THRESHOLD), 4)
    elif preset == "high_recall":
        st.session_state["cfg_pc_threshold"] = float(ALT_PATCHCORE_THRESHOLD)
        st.session_state["_w_cfg_pc_threshold"] = round(float(ALT_PATCHCORE_THRESHOLD), 4)


def _resolve_bg_image_url(filename: str) -> str | None:
    try:
        static_enabled = bool(st.get_option("server.enableStaticServing"))
    except Exception:
        static_enabled = False
    if static_enabled and (STATIC_DIR / filename).exists():
        try:
            base_path = str(st.get_option("server.baseUrlPath") or "").strip("/")
        except Exception:
            base_path = ""
        return f"/{base_path}/app/static/{filename}" if base_path else f"/app/static/{filename}"

    img_path = ASSETS_DIR / filename
    if not img_path.exists():
        img_path = STATIC_DIR / filename
    if img_path.exists():
        b64 = _load_bg_base64(str(img_path), img_path.stat().st_mtime_ns)
        return f"data:image/jpeg;base64,{b64}"
    return None


def _resolve_static_styles_url() -> str | None:
    try:
        static_enabled = bool(st.get_option("server.enableStaticServing"))
    except Exception:
        static_enabled = False
    if static_enabled and STATIC_STYLES_PATH.exists():
        try:
            base_path = str(st.get_option("server.baseUrlPath") or "").strip("/")
        except Exception:
            base_path = ""
        version = STATIC_STYLES_PATH.stat().st_mtime_ns
        prefix = f"/{base_path}" if base_path else ""
        return f"{prefix}/app/static/styles.css?v={version}"
    return None


def _inject_theme_assets() -> tuple[str, bool]:
    theme_key = st.session_state.get("ui_bg_theme", DEFAULT_BG_THEME)
    if theme_key not in BG_THEMES:
        theme_key = DEFAULT_BG_THEME

    _, filename, mode = BG_THEMES[theme_key]
    is_dark = mode == "dark"
    st.session_state["ui_is_dark"] = is_dark

    styles_url = _resolve_static_styles_url()
    if styles_url is not None:
        st.markdown(f'<link rel="stylesheet" href="{styles_url}">', unsafe_allow_html=True)
    elif STYLES_PATH.exists():
        css_text = _load_css_text(str(STYLES_PATH), STYLES_PATH.stat().st_mtime_ns)
        st.html(f'<style id="pv-base-styles">\n{css_text}\n</style>')

    fallback_grad = (
        "linear-gradient(165deg, #0E141E 0%, #161F2E 100%)"
        if is_dark
        else "linear-gradient(165deg, #F4F3EF 0%, #ECEAE4 100%)"
    )
    bg_extra_css = (
        '[data-testid="stAppViewContainer"]::before {'
        'content: "";'
        "position: fixed;"
        "inset: 0;"
        "z-index: 0;"
        "pointer-events: none;"
        "transform: translateZ(0);"
        "will-change: transform;"
        f"background: {fallback_grad};"
        "}"
    )

    if filename is not None:
        bg_url = _resolve_bg_image_url(filename)
        if bg_url is not None:
            veil = (
                "linear-gradient(180deg, rgba(10, 14, 22, 0.16) 0%, rgba(10, 14, 22, 0.26) 100%)"
                if is_dark
                else "linear-gradient(180deg, rgba(244, 243, 239, 0.14) 0%, rgba(244, 243, 239, 0.22) 100%)"
            )
            bg_extra_css = (
                '[data-testid="stAppViewContainer"]::before {'
                'content: "";'
                "position: fixed;"
                "inset: 0;"
                "z-index: 0;"
                "pointer-events: none;"
                "transform: translateZ(0);"
                "will-change: transform;"
                f"background-image: {veil}, "
                f'url("{bg_url}");'
                "background-size: cover;"
                "background-position: center center;"
                "background-repeat: no-repeat;"
                "}"
            )

    theme_override = _DARK_GLASS_CSS if is_dark else _LIGHT_GLASS_CSS
    st.html(f'<style id="pv-theme-override">\n{bg_extra_css}\n{theme_override}\n</style>')
    return theme_key, is_dark


def render_top_nav_bar(active_page: str = "home") -> dict[str, Any]:
    """Render unified zero-sidebar top bar with navigation links and configuration popovers."""
    _init_canonical_state()
    _, is_dark_theme = _inject_theme_assets()

    pc_meta = load_patchcore_metadata()
    llm_status = get_llm_status()
    pc_ok = PATCHCORE_MODEL_PATH.exists()

    nav_items = [
        ("home", "Home.py", "质检工作台"),
        ("dashboard", "pages/1_数据看板.py", "数据看板"),
        ("review", "pages/2_人工复核.py", "人工复核"),
        ("experiments", "pages/3_模型与实验.py", "实验评估"),
    ]

    with st.container(key="pv_topbar"):
        c_brand, c_nav, c_ctrl = st.columns([1.22, 2.45, 1.73], vertical_alignment="center")

        with c_brand:
            st.markdown(
                f'<div class="pv-brand">{SVG_LOGO}'
                '<span class="pv-brand-code">PV-EL</span>'
                '<span class="pv-brand-sep">/</span>'
                '<span class="pv-brand-title">光伏 EL 智能质检</span>'
                "</div>",
                unsafe_allow_html=True,
            )

        with c_nav:
            with st.container(
                key="pv_nav_links",
                horizontal=True,
                horizontal_alignment="center",
                vertical_alignment="center",
                gap="small",
            ):
                for key, page_path, label in nav_items:
                    is_active = key == active_page
                    wrap_key = f"pv_nav_{key}_active" if is_active else f"pv_nav_{key}"
                    with st.container(key=wrap_key):
                        try:
                            st.page_link(page_path, label=label)
                        except Exception:
                            cls = "pv-nav-static is-active" if is_active else "pv-nav-static"
                            st.markdown(
                                f'<span class="{cls}" data-vol="{key}">{html.escape(label)}</span>',
                                unsafe_allow_html=True,
                            )

        with c_ctrl:
            with st.container(
                key="pv_topbar_right",
                horizontal=True,
                horizontal_alignment="right",
                vertical_alignment="center",
                gap="small",
            ):
                with st.popover("检测配置"):
                    st.session_state["_w_cfg_model_key"] = st.session_state["cfg_model_key"]
                    model_key = st.selectbox(
                        "引擎 1：YOLO 检测模型",
                        options=["model_a", "model_b"],
                        key="_w_cfg_model_key",
                        on_change=_sync_key,
                        args=("_w_cfg_model_key", "cfg_model_key"),
                        format_func=lambda k: MODEL_SPECS[k]["label"],
                    )
                    model_ok, _, model_msg = check_model_available(model_key)
                    if model_ok:
                        st.caption(f"状态：已就绪 | {model_msg}")
                    else:
                        st.warning(model_msg)
                    st.caption(f"来源：{MODEL_SPECS[model_key]['source']}")

                    st.session_state["_w_cfg_yolo_conf"] = float(st.session_state["cfg_yolo_conf"])
                    yolo_conf = st.slider(
                        "YOLO 置信度阈值",
                        min_value=0.05,
                        max_value=0.95,
                        step=0.05,
                        key="_w_cfg_yolo_conf",
                        on_change=_sync_key,
                        args=("_w_cfg_yolo_conf", "cfg_yolo_conf"),
                    )

                    st.divider()
                    st.session_state["_w_cfg_pc_preset"] = st.session_state["cfg_pc_preset"]
                    thr_preset = st.radio(
                        "PatchCore 异常阈值预设",
                        options=["default", "high_recall", "custom"],
                        key="_w_cfg_pc_preset",
                        on_change=_on_preset_change,
                        format_func=lambda v: {
                            "default": f"默认低误报 ({DEFAULT_PATCHCORE_THRESHOLD:.4f}, FPR 3%)",
                            "high_recall": f"高召回备选 ({ALT_PATCHCORE_THRESHOLD:.4f}, F1 0.688)",
                            "custom": "自定义阈值",
                        }[v],
                    )
                    st.session_state["_w_cfg_pc_threshold"] = round(float(st.session_state["cfg_pc_threshold"]), 4)
                    pc_threshold = st.slider(
                        "PatchCore 判定阈值",
                        min_value=0.30,
                        max_value=0.95,
                        step=0.005,
                        format="%.4f",
                        disabled=(thr_preset != "custom"),
                        key="_w_cfg_pc_threshold",
                        on_change=_sync_key,
                        args=("_w_cfg_pc_threshold", "cfg_pc_threshold"),
                    )

                    st.divider()
                    provider_options = ["deepseek", "gemini", "rule_fallback"]
                    if st.session_state["cfg_llm_provider"] not in provider_options:
                        st.session_state["cfg_llm_provider"] = "deepseek"
                    st.session_state["_w_cfg_llm_provider"] = st.session_state["cfg_llm_provider"]
                    llm_provider = st.selectbox(
                        "AI 质检员大模型引擎",
                        options=provider_options,
                        key="_w_cfg_llm_provider",
                        on_change=_sync_key,
                        args=("_w_cfg_llm_provider", "cfg_llm_provider"),
                        format_func=lambda p: {
                            "deepseek": "DeepSeek（默认主力，国内直连）",
                            "gemini": "Gemini（可选多模态）",
                            "rule_fallback": "本地规则兜底（纯离线）",
                        }[p],
                    )
                    if llm_provider == "deepseek" and not llm_status["deepseek_configured"]:
                        st.caption("未配置 DEEPSEEK_API_KEY：生成报告时自动切换本地规则兜底。")
                    elif llm_provider == "gemini" and not llm_status["gemini_configured"]:
                        st.caption("未配置 GEMINI_API_KEY：生成报告时自动切换本地规则兜底。")
                    elif llm_provider == "rule_fallback":
                        st.caption("当前使用《EL 缺陷手册》关键词 RAG + 本地规则生成。")
                    else:
                        st.caption(f"{llm_provider.upper()} API Key 已就绪。")

                    st.divider()
                    st.caption(
                        f"系统状态：设备 {DEFAULT_DEVICE.upper()}（离线） | "
                        f"PatchCore {'已就绪' if pc_ok else '缺失'}（AUROC {pc_meta.get('val_auroc', '-')}） | "
                        "数据库 data/inspections.db"
                    )

                with st.popover("背景氛围"):
                    st.session_state["_w_ui_bg_theme"] = st.session_state["ui_bg_theme"]
                    st.radio(
                        "选择界面氛围底图",
                        options=list(BG_THEMES.keys()),
                        key="_w_ui_bg_theme",
                        on_change=_sync_key,
                        args=("_w_ui_bg_theme", "ui_bg_theme"),
                        format_func=lambda k: BG_THEMES[k][0],
                    )
                    st.caption("暗色主题自动切换烟熏黑曜玻璃与浅色文字，所有背景均内置离线加载。")

                sq_cls = "pv-status-sq" if (model_ok and pc_ok) else "pv-status-sq is-warn"
                status_txt = "OFFLINE · CPU" if (model_ok and pc_ok) else "CHECK"
                st.markdown(
                    f'<span class="pv-status-stamp"><span class="{sq_cls}"></span>{status_txt}</span>',
                    unsafe_allow_html=True,
                )

    llm_ready = (llm_provider == "deepseek" and bool(llm_status.get("deepseek_configured"))) or (
        llm_provider == "gemini" and bool(llm_status.get("gemini_configured"))
    )
    return {
        "is_dark_theme": is_dark_theme,
        "llm_ready": llm_ready,
        "model_key": model_key,
        "model_ok": model_ok,
        "model_msg": model_msg,
        "yolo_conf": float(yolo_conf),
        "pc_threshold": float(pc_threshold),
        "llm_provider": llm_provider,
        "pc_ok": pc_ok,
        "pc_meta": pc_meta,
    }


def render_panel_head(kicker: str, title: str, right_tag: str = "") -> None:
    """Render clean Swiss editorial section header."""
    tag_html = f'<span class="pv-panel-tag">{html.escape(right_tag)}</span>' if right_tag else ""
    st.markdown(
        '<div class="pv-panel-head">'
        f'<div><div class="pv-panel-kicker">{html.escape(kicker)}</div>'
        f'<div class="pv-panel-title">{html.escape(title)}</div></div>'
        f"{tag_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_kpi_ribbon(items: list[dict[str, Any]]) -> None:
    """Render horizontal 1px hairline Swiss KPI ribbon."""
    if not items:
        return
    cells: list[str] = []
    for it in items:
        label = html.escape(str(it.get("label", "")))
        value = html.escape(str(it.get("value", "-")))
        sub = str(it.get("sub") or "").strip()
        tone = str(it.get("tone") or "ink")
        if tone not in {"ink", "ok", "warn", "ng"}:
            tone = "ink"
        sub_html = f'<div class="pv-ribbon-sub">{html.escape(sub)}</div>' if sub else ""
        cells.append(
            '<div class="pv-ribbon-cell">'
            f'<div class="pv-ribbon-label">{label}</div>'
            f'<div class="pv-ribbon-value tone-{tone}">{value}</div>'
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f'<div class="pv-kpi-ribbon">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_swiss_3col_strip(items: list[dict[str, Any]]) -> None:
    """Render compact single-row 3-column 1px hairline metric strip."""
    if not items:
        return
    cells: list[str] = []
    for it in items[:3]:
        label = html.escape(str(it.get("label", "")))
        value = html.escape(str(it.get("value", "-")))
        tone = str(it.get("tone") or "ink")
        if tone not in {"ink", "ok", "warn", "ng"}:
            tone = "ink"
        cells.append(
            '<div class="pv-strip3-cell">'
            f'<div class="pv-strip3-label">{label}</div>'
            f'<div class="pv-strip3-val tone-{tone}">{value}</div>'
            "</div>"
        )
    st.markdown(f'<div class="pv-strip-3col">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_swiss_2x2_grid(items: list[dict[str, Any]]) -> None:
    """Render compact 2x2 1px hairline metric grid."""
    if not items:
        return
    cells: list[str] = []
    for it in items[:4]:
        label = html.escape(str(it.get("label", "")))
        value = html.escape(str(it.get("value", "-")))
        sub = str(it.get("sub") or "").strip()
        tone = str(it.get("tone") or "ink")
        if tone not in {"ink", "ok", "warn", "ng"}:
            tone = "ink"
        sub_html = f'<div class="pv-cell-sub">{html.escape(sub)}</div>' if sub else ""
        cells.append(
            '<div class="pv-swiss-cell">'
            f'<div class="pv-cell-label">{label}</div>'
            f'<div class="pv-cell-value tone-{tone}">{value}</div>'
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f'<div class="pv-swiss-grid-2x2">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_fig_caption(text: str) -> None:
    """Render single-line ellipsis-truncated optical caption with full hover tooltip."""
    escaped = html.escape(str(text))
    st.markdown(f'<div class="pv-fig-caption" title="{escaped}">{escaped}</div>', unsafe_allow_html=True)


def _normalize_parity(anim_parity: str) -> str:
    return "b" if str(anim_parity).lower() == "b" else "a"


def _build_vernier_html(
    score: float,
    threshold: float,
    tone: str,
    label: str,
    anim_parity: str = "a",
) -> str:
    s_clamped = max(0.0, min(1.0, float(score)))
    t_clamped = max(0.03, min(0.97, float(threshold)))
    s_pct = s_clamped * 100.0
    t_pct = t_clamped * 100.0
    delta = float(score) - float(threshold)
    fill_tone = tone if tone in {"ok", "warn", "ng", "ink"} else "ink"
    parity = _normalize_parity(anim_parity)

    return (
        f'<div class="pv-vernier-wrap pv-anim-{parity}">'
        '<div class="pv-vernier-head">'
        f'<span class="pv-vernier-label">{html.escape(label)}</span>'
        f'<span class="pv-vernier-nums">SCORE {score:.4f} / THR {threshold:.4f} ({delta:+.4f})</span>'
        "</div>"
        f'<div class="pv-vernier-track" style="--pv-score-pct:{s_pct:.2f}%;">'
        f'<div class="pv-vernier-fill tone-{fill_tone}" style="width:{s_pct:.2f}%;"></div>'
        f'<div class="pv-vernier-cursor"></div>'
        f'<div class="pv-vernier-thr" style="left:{t_pct:.2f}%;">'
        f'<span class="pv-vernier-thr-tag">THR {threshold:.3f}</span>'
        "</div></div>"
        '<div class="pv-vernier-scale"><span>0.00 NORMAL</span><span>0.50</span><span>1.00 ANOMALY</span></div>'
        "</div>"
    )


def render_vernier_gauge(
    score: float,
    threshold: float,
    label: str = "PATCHCORE 游标刻度",
    tone: str | None = None,
    anim_parity: str = "a",
) -> None:
    """Render standalone 3px optical vernier ruler."""
    use_tone = tone or ("warn" if float(score) >= float(threshold) else "ok")
    st.markdown(_build_vernier_html(score, threshold, use_tone, label, anim_parity=anim_parity), unsafe_allow_html=True)


def render_verdict_compact(fusion_res: FusionResult, anim_parity: str = "a") -> None:
    """Render slimmed verdict stamp + concise <=18-char conclusion + 3px vernier ruler."""
    if fusion_res.status == STATUS_OK:
        tone = "ok"
        icon_svg = SVG_CHECK
        stamp_label = "合格 · 放行"
        short_conclusion = "双引擎未检出异常，判定合格放行"
    elif fusion_res.status == STATUS_NG_KNOWN:
        tone = "ng"
        icon_svg = SVG_CROSS
        stamp_label = "已知缺陷 · 拦截"
        short_conclusion = f"YOLO 检出 {fusion_res.yolo_count} 处已知缺陷，建议拦截"
    else:
        tone = "warn"
        icon_svg = SVG_ALERT
        stamp_label = "疑似未知缺陷 · 待复核"
        short_conclusion = "YOLO 未检出，PatchCore 异常超阈值"

    vernier = _build_vernier_html(
        score=fusion_res.anomaly_score,
        threshold=fusion_res.threshold_used,
        tone=tone,
        label="PATCHCORE 游标",
        anim_parity=anim_parity,
    )

    html_str = (
        f'<div class="pv-verdict pv-verdict-slim tone-{tone}">'
        '<div class="pv-verdict-top">'
        f'<span class="pv-stamp pv-stamp-lg tone-{tone}">{icon_svg}{html.escape(stamp_label)}</span>'
        "</div>"
        f'<p class="pv-verdict-short">{html.escape(short_conclusion)}</p>'
        f"{vernier}"
        "</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_verdict_header(
    fusion_res: FusionResult,
    record_id: int | None = None,
    anim_parity: str = "a",
) -> None:
    """Render compact diagnostic verdict block with 2px left accent + vernier ruler."""
    if fusion_res.status == STATUS_OK:
        tone = "ok"
        icon_svg = SVG_CHECK
    elif fusion_res.status == STATUS_NG_KNOWN:
        tone = "ng"
        icon_svg = SVG_CROSS
    else:
        tone = "warn"
        icon_svg = SVG_ALERT

    rec_meta = (
        f"REC #{record_id}" + (" / REVIEW QUEUE" if fusion_res.status == STATUS_SUSPECT_UNKNOWN else "")
        if record_id is not None
        else "DIAGNOSIS"
    )
    vernier = _build_vernier_html(
        score=fusion_res.anomaly_score,
        threshold=fusion_res.threshold_used,
        tone=tone,
        label="PATCHCORE 异常游标",
        anim_parity=anim_parity,
    )

    html_str = (
        f'<div class="pv-verdict tone-{tone}">'
        '<div class="pv-verdict-top">'
        f'<span class="pv-stamp tone-{tone}">{icon_svg}{html.escape(fusion_res.status_label)}</span>'
        f'<span class="pv-rec-meta">{html.escape(rec_meta)}</span>'
        "</div>"
        f'<p class="pv-verdict-reason">{html.escape(fusion_res.reason)}</p>'
        f"{vernier}"
        "</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_compact_defect_list(fusion_res: FusionResult) -> None:
    """Render crisp hairline defect list or 1 minimalist line when empty."""
    dets = fusion_res.yolo_result.detections
    if dets:
        rows_html: list[str] = []
        for idx, d in enumerate(dets, start=1):
            rows_html.append(
                '<div class="pv-defect-row">'
                f'<div><span class="pv-defect-name">{idx:02d}. {html.escape(d.cls_name_zh)}</span>'
                f'<span class="pv-defect-en">{html.escape(d.cls_name)}</span></div>'
                f'<div class="pv-defect-metrics">{d.confidence:.2f} · {d.area_ratio * 100:.1f}% · {html.escape(d.region)}</div>'
                "</div>"
            )
        st.markdown(f'<div class="pv-defect-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)
    else:
        empty_msg = (
            "未检出已知缺陷，已由 PatchCore 拦截"
            if fusion_res.status == STATUS_SUSPECT_UNKNOWN
            else "未检出已知缺陷，影像表现正常"
        )
        st.markdown(f'<div class="pv-defect-empty-line">{empty_msg}</div>', unsafe_allow_html=True)


def render_ai_report_card(
    report: dict[str, Any] | None,
    provider: str = "",
    is_fallback: bool = False,
    status_message: str = "",
    raw_text: str = "",
    show_status_banner: bool = True,
    anim_parity: str = "a",
) -> None:
    """Render restrained technical AI quality inspection report sheet (zero emoji)."""
    if status_message and show_status_banner:
        if is_fallback:
            st.info(status_message)
        elif report is None:
            st.warning(status_message)
        else:
            st.success(status_message)

    if report is None:
        if raw_text:
            st.markdown("**大模型原始返回（JSON 校验未通过）：**")
            st.code(raw_text, language="text")
        return

    grade = str(report.get("severity_grade", "B")).upper()
    grade_meta = {
        "A": ("grade-A", "GRADE A", "严重缺陷 · 立即拦截"),
        "B": ("grade-B", "GRADE B", "一般缺陷 · 隔离复核"),
        "C": ("grade-C", "GRADE C", "轻微异常 · 关注跟踪"),
        "OK": ("grade-OK", "GRADE OK", "合格放行"),
    }
    grade_cls, grade_code, grade_sub = grade_meta.get(grade, ("grade-B", f"GRADE {grade}", "质检定级"))
    source_label = (
        "RULE FALLBACK · 离线手册规则"
        if is_fallback or provider == "rule_fallback"
        else f"{(provider or 'AI').upper()} · 智能质检"
    )

    summary = html.escape(str(report.get("summary") or "EL 智能质检报告"))
    defect_desc = html.escape(str(report.get("defect_description") or "-"))
    conclusion = html.escape(str(report.get("conclusion") or "-"))

    causes = report.get("possible_causes") or []
    causes_li = "".join(f"<li>{html.escape(str(c))}</li>" for c in causes) or "<li>暂无补充成因</li>"

    recs = report.get("recommendations") or []
    recs_li = "".join(f"<li>{html.escape(str(r))}</li>" for r in recs) or "<li>请结合产线工位复核</li>"

    clauses = report.get("cited_clauses") or []
    clauses_html = ""
    if clauses:
        codes = "".join(f'<span class="pv-rag-code">{html.escape(str(c))}</span>' for c in clauses)
        clauses_html = f'<div class="pv-rag-strip"><span class="pv-rag-label">MANUAL REF</span>{codes}</div>'

    parity = _normalize_parity(anim_parity)
    sheet_html = (
        f'<div class="pv-ai-sheet sheet-{grade_cls} pv-anim-{parity}">'
        '<div class="pv-ai-top">'
        '<div>'
        '<div class="pv-ai-kicker">INSPECTION REPORT · 技术检验报告单</div>'
        f'<div class="pv-ai-title">{summary}</div>'
        f'<div class="pv-ai-engine">ENGINE: {html.escape(source_label)}</div>'
        "</div>"
        f'<div class="pv-grade-stamp {grade_cls} pv-anim-{parity}">'
        f'<div class="pv-grade-code">{html.escape(grade_code)}</div>'
        f'<div class="pv-grade-sub">{html.escape(grade_sub)}</div>'
        "</div></div>"
        f'<div class="pv-ai-block"><div class="pv-ai-block-title">缺陷与热点描述</div>{defect_desc}</div>'
        f'<div class="pv-ai-block"><div class="pv-ai-block-title">可能成因分析</div><ul>{causes_li}</ul></div>'
        f'<div class="pv-ai-block"><div class="pv-ai-block-title">产线处置建议</div><ul>{recs_li}</ul></div>'
        f'<div class="pv-ai-conclusion">质检结论：{conclusion}</div>'
        f"{clauses_html}"
        "</div>"
    )
    st.markdown(sheet_html, unsafe_allow_html=True)
