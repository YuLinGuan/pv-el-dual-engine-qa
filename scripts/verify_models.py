"""Phase 1 verification script for open-source PV EL detection models.

Inspects Hugging Face repositories, downloads model cards and weights,
checks ONNXRuntime and Ultralytics compatibility, measures CPU latency,
and runs visual inference on PVEL-AD or sample images when available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

REPOS = [
    {
        "key": "azizasyd",
        "repo_id": "azizasyd/yolov11-el-fault-detector",
        "target_files": ["README.md", "content/best.onnx", "best.pt"],
    },
    {
        "key": "avinashreddy09",
        "repo_id": "avinashreddy09/solar-defect-models",
        "target_files": ["README.md", "micro_crack_el_detector.onnx"],
    },
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def configure_proxy_from_windows() -> str | None:
    """Populate HTTPS_PROXY/HTTP_PROXY from Windows Internet Settings if unset."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"):
        return os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enable, _ = winreg.QueryValueEx(key, "ProxyEnable")
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
        if enable and server:
            proxy_url = server if "://" in str(server) else f"http://{server}"
            os.environ.setdefault("HTTP_PROXY", proxy_url)
            os.environ.setdefault("HTTPS_PROXY", proxy_url)
            return proxy_url
    except Exception:
        pass
    return None


def inspect_onnx(onnx_path: Path, warmup: int, runs: int) -> dict[str, Any]:
    """Inspect ONNX model metadata, I/O signatures, and raw ORT CPU latency."""
    import onnxruntime as ort

    info: dict[str, Any] = {
        "ort_load_ok": False,
        "ort_error": None,
        "inputs": [],
        "outputs": [],
        "custom_metadata": {},
        "raw_ort_latency_ms": None,
        "raw_ort_output_shapes": [],
    }
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        info["ort_load_ok"] = True
        info["inputs"] = [
            {"name": i.name, "shape": list(i.shape), "type": i.type}
            for i in sess.get_inputs()
        ]
        info["outputs"] = [
            {"name": o.name, "shape": list(o.shape), "type": o.type}
            for o in sess.get_outputs()
        ]
        meta = sess.get_modelmeta()
        info["custom_metadata"] = dict(meta.custom_metadata_map)

        inp = sess.get_inputs()[0]
        shape = [
            s if isinstance(s, int) and s > 0 else (1 if idx == 0 else (3 if idx == 1 else 640))
            for idx, s in enumerate(inp.shape)
        ]
        dtype = np.float16 if "float16" in inp.type else np.float32
        dummy = np.random.rand(*shape).astype(dtype)

        for _ in range(warmup):
            outs = sess.run(None, {inp.name: dummy})

        latencies = []
        for _ in range(runs):
            t0 = time.perf_counter()
            outs = sess.run(None, {inp.name: dummy})
            latencies.append((time.perf_counter() - t0) * 1000.0)

        info["raw_ort_output_shapes"] = [list(o.shape) for o in outs]
        info["raw_ort_latency_ms"] = {
            "mean": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
            "input_shape_used": shape,
        }
    except Exception as exc:
        info["ort_error"] = f"{type(exc).__name__}: {exc}"
    return info


def inspect_ultralytics(
    model_path: Path,
    vis_dir: Path,
    real_images: list[Path],
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    """Test loading and CPU inference via ultralytics.YOLO."""
    from ultralytics import YOLO

    info: dict[str, Any] = {
        "ultralytics_load_ok": False,
        "ultralytics_error": None,
        "task": None,
        "names": None,
        "imgsz_arg_default": 640,
        "cpu_latency_ms": None,
        "synthetic_smoke_only": len(real_images) == 0,
        "real_images_tested": 0,
        "detections_summary": {},
        "vis_files": [],
    }
    try:
        model = YOLO(str(model_path), task="detect")
        info["ultralytics_load_ok"] = True
        info["task"] = getattr(model, "task", None)

        # Trigger lazy load on ONNX/PT with dummy image so names & predictor initialize
        dummy_img = np.full((640, 640, 3), 128, dtype=np.uint8)
        for _ in range(warmup):
            _ = model.predict(dummy_img, imgsz=640, device="cpu", verbose=False)

        if hasattr(model, "names") and model.names:
            info["names"] = {int(k): str(v) for k, v in model.names.items()}

        if real_images:
            vis_dir.mkdir(parents=True, exist_ok=True)
            latencies = []
            cls_counts: dict[str, int] = {}
            img_with_boxes = 0
            for idx, img_path in enumerate(real_images):
                t0 = time.perf_counter()
                res = model.predict(str(img_path), imgsz=640, device="cpu", conf=0.25, verbose=False)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                r0 = res[0]
                if r0.boxes is not None and len(r0.boxes) > 0:
                    img_with_boxes += 1
                    for cls_id in r0.boxes.cls.tolist():
                        cname = info["names"].get(int(cls_id), str(int(cls_id))) if info["names"] else str(int(cls_id))
                        cls_counts[cname] = cls_counts.get(cname, 0) + 1
                plotted = r0.plot()
                out_img = vis_dir / f"{idx:02d}_{img_path.stem}.jpg"
                cv2.imwrite(str(out_img), plotted)
                info["vis_files"].append(str(out_img.relative_to(ROOT)))

            info["real_images_tested"] = len(real_images)
            info["detections_summary"] = {
                "images_with_detections": img_with_boxes,
                "class_box_counts": cls_counts,
            }
            # Save a 4x5 overview grid for quick visual inspection
            grid_imgs = []
            for vp in info["vis_files"][:20]:
                im = cv2.imread(str(ROOT / vp))
                if im is not None:
                    grid_imgs.append(cv2.resize(im, (320, 320), interpolation=cv2.INTER_AREA))
            if grid_imgs:
                cols, rows = 5, 4
                canvas = np.full((rows * 320, cols * 320, 3), 24, dtype=np.uint8)
                for g_idx, g_im in enumerate(grid_imgs):
                    r, c = divmod(g_idx, cols)
                    canvas[r * 320 : (r + 1) * 320, c * 320 : (c + 1) * 320] = g_im
                grid_path = vis_dir / "grid_20.png"
                cv2.imwrite(str(grid_path), canvas)
                info["grid_file"] = str(grid_path.relative_to(ROOT))
        else:
            latencies = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model.predict(dummy_img, imgsz=640, device="cpu", verbose=False)
                latencies.append((time.perf_counter() - t0) * 1000.0)

        info["cpu_latency_ms"] = {
            "mean": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
            "n_runs": len(latencies),
        }
    except Exception as exc:
        info["ultralytics_error"] = f"{type(exc).__name__}: {exc}"
    return info


def find_real_images(images_dir: Path | None, max_images: int) -> list[Path]:
    """Locate up to max_images real EL images if an images directory is available."""
    candidates: list[Path] = []
    search_dirs: list[Path] = []
    if images_dir is not None and images_dir.exists():
        search_dirs.append(images_dir)
    else:
        for rel in ("data/pvel-ad", "samples"):
            p = ROOT / rel
            if p.exists():
                search_dirs.append(p)

    for d in search_dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                candidates.append(p)
                if len(candidates) >= max_images:
                    return candidates
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Hugging Face open-source PV EL models.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional directory of real EL images.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "phase1")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights" / "opensource")
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    proxy_used = configure_proxy_from_windows()
    print(f"Proxy configured: {proxy_used or 'none (direct)'}")

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    real_images = find_real_images(args.images_dir, args.max_images)
    print(f"Real EL images found for inference test: {len(real_images)}")

    report: dict[str, Any] = {
        "proxy_detected": proxy_used,
        "real_images_count": len(real_images),
        "real_images_sample": [str(p) for p in real_images[:5]],
        "repos": {},
    }

    for repo_cfg in REPOS:
        key = repo_cfg["key"]
        repo_id = repo_cfg["repo_id"]
        print(f"\n=== Inspecting {repo_id} ===")
        repo_out_dir = args.weights_dir / key
        repo_out_dir.mkdir(parents=True, exist_ok=True)

        repo_data: dict[str, Any] = {
            "repo_id": repo_id,
            "files_in_repo": [],
            "license": None,
            "tags": [],
            "card_data": None,
            "downloaded_files": [],
            "models": {},
        }

        try:
            info = api.model_info(repo_id, files_metadata=True)
            repo_data["tags"] = list(info.tags or [])
            if info.card_data:
                cd = info.card_data.to_dict() if hasattr(info.card_data, "to_dict") else dict(info.card_data)
                repo_data["card_data"] = cd
                repo_data["license"] = cd.get("license")
            if not repo_data["license"]:
                for t in repo_data["tags"]:
                    if t.startswith("license:"):
                        repo_data["license"] = t.split(":", 1)[1]
                        break

            siblings = info.siblings or []
            repo_data["files_in_repo"] = [
                {
                    "filename": s.rfilename,
                    "size_mb": round((s.size or 0) / (1024 * 1024), 2),
                }
                for s in siblings
            ]
            available_names = {s.rfilename for s in siblings}
        except Exception as exc:
            repo_data["api_error"] = f"{type(exc).__name__}: {exc}"
            report["repos"][key] = repo_data
            continue

        # Download README and target model files (plus any sample images if present)
        to_download = [f for f in repo_cfg["target_files"] if f in available_names]
        for fname in available_names:
            if Path(fname).suffix.lower() in IMAGE_EXTS and fname not in to_download:
                to_download.append(fname)

        for fname in to_download:
            local_target = repo_out_dir / fname
            if not local_target.exists():
                print(f"Downloading {repo_id}/{fname} ...")
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    local_dir=str(repo_out_dir),
                )
            else:
                print(f"Using cached {local_target}")
            repo_data["downloaded_files"].append(
                {
                    "filename": fname,
                    "size_mb": round(local_target.stat().st_size / (1024 * 1024), 2),
                }
            )

        # Verify each downloaded model file
        for fname in to_download:
            fpath = repo_out_dir / fname
            ext = fpath.suffix.lower()
            if ext not in {".onnx", ".pt"}:
                continue

            print(f"Verifying {fname} ...")
            model_res: dict[str, Any] = {
                "filename": fname,
                "size_mb": round(fpath.stat().st_size / (1024 * 1024), 2),
                "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
            }
            if ext == ".onnx":
                model_res["onnxruntime"] = inspect_onnx(fpath, args.warmup, args.runs)

            vis_subdir = args.output_dir / "model_verify" / f"{key}_{fpath.stem}"
            model_res["ultralytics"] = inspect_ultralytics(
                fpath, vis_subdir, real_images, args.warmup, args.runs
            )
            repo_data["models"][fname] = model_res

        report["repos"][key] = repo_data

    out_json = args.output_dir / "model_inspection.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved inspection report to: {out_json}")


if __name__ == "__main__":
    main()
