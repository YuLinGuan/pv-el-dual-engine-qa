"""Phase 6 clean release packager (source-only and with-weights zip archives)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "outputs" / "release"
PHASE6_OUT = ROOT / "outputs" / "phase6"

INCLUDE_DIRS = [
    "app",
    "core",
    "scripts",
    "notebooks",
    "samples",
    "docs/knowledge",
    "outputs/experiments",
]
INCLUDE_FILES = [
    "requirements.txt",
    ".env.example",
    "start.bat",
    "README.md",
    "weights/.gitkeep",
    ".streamlit/config.toml",
]
RUNTIME_WEIGHT_FILES = [
    "weights/model_a_el.onnx",
    "weights/model_b_yolov8s.pt",
    "weights/patchcore/model.pt",
    "weights/patchcore/metadata.json",
]
REQUIRED_UI_ASSETS = [
    "app/styles.css",
    "app/static/styles.css",
    "app/assets/bg_gallery_mist.jpg",
    "app/assets/bg_ink_water.jpg",
    "app/assets/bg_silk_prism.jpg",
    "app/assets/bg_obsidian_arch.jpg",
    "app/assets/bg_blue_hour_sea.jpg",
    "app/static/bg_gallery_mist.jpg",
    "app/static/bg_ink_water.jpg",
    "app/static/bg_silk_prism.jpg",
    "app/static/bg_obsidian_arch.jpg",
    "app/static/bg_blue_hour_sea.jpg",
    ".streamlit/config.toml",
]

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git", ".venv", ".venv_tuna_test"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd"}
FORBIDDEN_PREFIXES = ("data/", ".env", ".venv/", ".venv_tuna_test/", "outputs/runs/", "outputs/phase1/", "weights/opensource/", "weights/yolov8s.pt")


def clean_repo_caches() -> list[str]:
    """Remove __pycache__, .pytest_cache, and temporary empty_torch_home."""
    removed: list[str] = []
    for dname in ("__pycache__", ".pytest_cache"):
        for p in ROOT.rglob(dname):
            if ".venv" in p.parts:
                continue
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    empty_home = ROOT / "outputs" / "runs" / "empty_torch_home"
    if empty_home.exists():
        shutil.rmtree(empty_home, ignore_errors=True)
        removed.append("outputs/runs/empty_torch_home")
    return removed


def collect_source_files() -> list[Path]:
    """Gather all clean source files following AGENTS.md section 11."""
    assert (ROOT / "app/styles.css").read_bytes() == (ROOT / "app/static/styles.css").read_bytes(), (
        "app/static/styles.css is out of sync with app/styles.css"
    )
    files: list[Path] = []
    for rel in INCLUDE_FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing required release file: {rel}"
        files.append(p)

    for rel_dir in INCLUDE_DIRS:
        d = ROOT / rel_dir
        assert d.exists(), f"Missing required release dir: {rel_dir}"
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if any(part in EXCLUDED_DIR_NAMES for part in p.parts):
                continue
            if p.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            files.append(p)
    return files


def build_zip(zip_path: Path, files: list[Path]) -> dict[str, Any]:
    """Write zip archive and validate no forbidden paths are included."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = str(p.relative_to(ROOT)).replace("\\", "/")
            if arcname != ".env.example":
                assert not any(arcname.startswith(fp) for fp in FORBIDDEN_PREFIXES), f"Forbidden file: {arcname}"
            assert "__pycache__" not in arcname, f"Forbidden cache: {arcname}"
            zf.write(p, arcname=arcname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        name_set = set(names)
        for n in names:
            assert not any(n.startswith(fp) for fp in FORBIDDEN_PREFIXES) or n == ".env.example"
        for req_asset in REQUIRED_UI_ASSETS:
            assert req_asset in name_set, f"Missing required UI asset in {zip_path.name}: {req_asset}"

    return {
        "path": str(zip_path.relative_to(ROOT)).replace("\\", "/"),
        "file_count": len(names),
        "size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
    }


def main() -> None:
    cleaned = clean_repo_caches()
    src_files = collect_source_files()

    weight_files: list[Path] = []
    for rel in RUNTIME_WEIGHT_FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing runtime weight: {rel}"
        weight_files.append(p)

    source_zip = RELEASE_DIR / "pv_el_qa_source_only.zip"
    full_zip = RELEASE_DIR / "pv_el_qa_with_weights.zip"

    res_src = build_zip(source_zip, src_files)
    res_full = build_zip(full_zip, src_files + weight_files)

    PHASE6_OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "cleaned_caches_count": len(cleaned),
        "source_only_zip": res_src,
        "with_weights_zip": res_full,
        "runtime_weights": [
            {
                "path": rel,
                "size_mb": round((ROOT / rel).stat().st_size / (1024 * 1024), 2),
            }
            for rel in RUNTIME_WEIGHT_FILES
        ],
        "ui_assets": [
            {
                "path": rel,
                "size_kb": round((ROOT / rel).stat().st_size / 1024, 1),
            }
            for rel in REQUIRED_UI_ASSETS
        ],
        "samples_count": len([p for p in (ROOT / "samples").iterdir() if p.is_file() and p.suffix.lower() == ".jpg"]),
    }
    (PHASE6_OUT / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Packaged release archives successfully:")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
