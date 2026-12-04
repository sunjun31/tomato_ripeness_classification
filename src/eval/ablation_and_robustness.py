"""Difficult-Scene Robustness Stress Test for YOLO11s Cherry Tomato Detector.

Evaluates YOLO11s across Clean + 4 greenhouse difficult scenarios:
  - Clean: Standard greenhouse lighting
  - Scene A: Dark / Low-Light (gamma darkening)
  - Scene B: Strong Glare / Overexposure (bright highlight bloom)
  - Scene C: Motion / Fog Blur (Gaussian blur + haze veil)
  - Scene D: Heavy Shadow / Uneven Illumination (diagonal shadow gradient)

Usage:
  python -m src.eval.ablation_and_robustness --weights weights/yolo11s_cherry_best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

from src.data.common import CLASS_NAMES, DEFAULT_YOLO_DIR, PROJECT_ROOT
from src.dl.predict_yolo import annotate_image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def corrupt_image(bgr: np.ndarray, scene: str) -> np.ndarray:
    """Apply deterministic greenhouse difficult-scene corruptions (A/B/C/D)."""
    img = bgr.astype(np.float32)
    h, w = img.shape[:2]

    if scene == "A_dark":
        norm = np.clip(img / 255.0, 0.0, 1.0)
        dark = np.power(norm, 2.2) * 210.0
        return np.clip(dark, 0, 255).astype(np.uint8)

    if scene == "B_glare":
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h * 0.35, w * 0.55
        dist = np.sqrt(((yy - cy) / (h * 0.55)) ** 2 + ((xx - cx) / (w * 0.55)) ** 2)
        bloom = np.clip(1.0 - dist, 0.0, 1.0)[:, :, None] * 95.0
        bright = img * 1.18 + 25.0 + bloom
        return np.clip(bright, 0, 255).astype(np.uint8)

    if scene == "C_fog_blur":
        k = max(5, (min(h, w) // 180) | 1)
        blurred = cv2.GaussianBlur(bgr, (k, k), 0).astype(np.float32)
        fogged = blurred * 0.72 + 235.0 * 0.28
        return np.clip(fogged, 0, 255).astype(np.uint8)

    if scene == "D_shadow":
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        grad = 0.42 + 0.65 * ((xx / max(w, 1) + yy / max(h, 1)) * 0.5)
        shadowed = img * np.clip(grad, 0.38, 1.05)[:, :, None]
        return np.clip(shadowed, 0, 255).astype(np.uint8)

    return bgr


def run_robustness_stress_test(weights_path: Path, yolo_dir: Path, out_dir: Path) -> dict:
    """Evaluate YOLO11s detector across Clean + 4 difficult scenes (A/B/C/D)."""
    model = YOLO(str(weights_path))
    val_imgs = sorted((yolo_dir / "images" / "val").glob("*.jpg"))
    val_lbl_dir = yolo_dir / "labels" / "val"

    scenes = [
        ("clean", "Clean (Standard)"),
        ("A_dark", "A: Dark / Low-Light"),
        ("B_glare", "B: Strong Glare"),
        ("C_fog_blur", "C: Fog / Blur"),
        ("D_shadow", "D: Heavy Shadow"),
    ]

    stress_root = out_dir / "_stress_tmp"
    if stress_root.exists():
        shutil.rmtree(stress_root)

    robustness_results = {}
    sample_fname = "IMG_1195.jpg" if (yolo_dir / "images" / "val" / "IMG_1195.jpg").exists() else val_imgs[0].name
    sample_panels = []

    for scene_key, scene_label in scenes:
        if scene_key == "clean":
            yaml_path = PROJECT_ROOT / "configs" / "cherry_tomato.yaml"
            img_for_sample = cv2.imread(str(yolo_dir / "images" / "val" / sample_fname))
        else:
            s_img_dir = stress_root / scene_key / "images" / "val"
            s_lbl_dir = stress_root / scene_key / "labels" / "val"
            s_img_dir.mkdir(parents=True, exist_ok=True)
            s_lbl_dir.mkdir(parents=True, exist_ok=True)

            for p in val_imgs:
                bgr = cv2.imread(str(p))
                h, w = bgr.shape[:2]
                sc = min(1024 / max(h, w), 1.0)
                if sc < 1.0:
                    bgr = cv2.resize(bgr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
                corrupted = corrupt_image(bgr, scene_key)
                cv2.imwrite(str(s_img_dir / p.name), corrupted, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                lbl_src = val_lbl_dir / f"{p.stem}.txt"
                if lbl_src.exists():
                    shutil.copy2(lbl_src, s_lbl_dir / lbl_src.name)

            yaml_path = stress_root / f"{scene_key}.yaml"
            yaml_cfg = {
                "path": str((stress_root / scene_key).resolve()),
                "train": "images/val",
                "val": "images/val",
                "names": {i: c for i, c in enumerate(CLASS_NAMES)},
            }
            yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")
            img_for_sample = cv2.imread(str(s_img_dir / sample_fname))

        val_res = model.val(data=str(yaml_path), imgsz=640, plots=False, verbose=False)
        robustness_results[scene_key] = {
            "label": scene_label,
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
        }
        print(
            f"  [Robustness] {scene_label}: mAP@0.5={val_res.box.map50*100:.2f}%, "
            f"mAP@0.5:0.95={val_res.box.map*100:.2f}%"
        )

        if scene_key != "clean":
            pred = model.predict(source=img_for_sample, conf=0.30, imgsz=640, verbose=False)[0]
            vis, _ = annotate_image(img_for_sample, pred, max_side=900)
            sample_panels.append((scene_label, vis, robustness_results[scene_key]["mAP50"] * 100.0))

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=150)
    fig.suptitle(
        f"Difficult-Scene Robustness Stress Test ({weights_path.stem} on {sample_fname})",
        fontsize=13,
        fontweight="bold",
    )
    for ax, (s_label, vis, map50_val) in zip(axes.flat, sample_panels):
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{s_label}  |  Val mAP@0.5 = {map50_val:.1f}%", fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "robustness_grid.png")
    plt.close(fig)

    shutil.rmtree(stress_root, ignore_errors=True)
    return robustness_results


def plot_robustness_chart(robustness: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=160)
    s_labels = [v["label"] for v in robustness.values()]
    map50s = [v["mAP50"] * 100.0 for v in robustness.values()]
    map95s = [v["mAP50_95"] * 100.0 for v in robustness.values()]
    x = np.arange(len(s_labels))
    w = 0.35
    r1 = ax.bar(x - w / 2, map50s, w, label="mAP@0.5 (%)", color="#f59e0b")
    r2 = ax.bar(x + w / 2, map95s, w, label="mAP@0.5:0.95 (%)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title("YOLO11s Difficult-Scene Robustness (73 Val Imgs)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(r1) + list(r2):
        bh = bar.get_height()
        ax.annotate(f"{bh:.1f}", (bar.get_x() + bar.get_width() / 2, bh + 1.0), ha="center", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11s difficult-scene robustness test.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "yolo11s_cherry_best.pt")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eval")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.weights.exists():
        raise FileNotFoundError(f"YOLO11s weights not found: {args.weights}")

    print(f"=== Running Difficult-Scene Robustness Stress Test ({args.weights.name}) ===")
    robustness = run_robustness_stress_test(args.weights, DEFAULT_YOLO_DIR, args.out_dir)
    plot_robustness_chart(robustness, args.out_dir / "robustness_chart.png")

    report = {
        "evaluated_yolo_weights": args.weights.name,
        "difficult_scene_robustness": robustness,
    }
    report_path = args.out_dir / "ablation_and_robustness.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRobustness report saved to: {report_path}")


if __name__ == "__main__":
    main()
