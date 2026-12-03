"""Systematic Ablation Study & Difficult-Scene Robustness Evaluation.

1. Traditional CV Feature Ablation (Single-Fruit Val, 1,470 fruits):
   - Full 68-dim (Lab CLAHE + Elliptical ROI + Glare Filter)
   - Without Lab CLAHE illumination normalization
   - Without Elliptical ROI (full bbox including background leaf clutter)
   - RGB/HSV-only (without Lab a*/b* features)

2. Difficult-Scene Robustness Stress Test (73 Val Images x 4 Corrupted Scenarios):
   Mirroring water_meter_recognition's A/B/C/D stress test:
   - Clean (Standard greenhouse lighting)
   - Scene A: Dark / Low-Light (gamma darkening + sensor noise)
   - Scene B: Strong Glare / Overexposure (bright highlight bloom + washed contrast)
   - Scene C: Motion / Fog Blur (Gaussian blur + haze veil)
   - Scene D: Heavy Shadow / Uneven Illumination (diagonal shadow gradient)

Outputs:
  - outputs/eval/ablation_and_robustness.json
  - outputs/eval/ablation_chart.png
  - outputs/eval/robustness_grid.png

Usage:
  python -m src.eval.ablation_and_robustness
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from src.data.common import (
    CLASS_NAMES,
    DEFAULT_SINGLE_FRUIT_DIR,
    DEFAULT_YOLO_DIR,
    NAME_TO_ID,
    PROJECT_ROOT,
)
from src.dl.predict_yolo import annotate_image
from src.traditional.color_features import extract_color_features

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def extract_ablation_feature(bgr: np.ndarray, mode: str) -> np.ndarray:
    """Variant feature extractors for traditional CV ablation."""
    if mode == "full_68d":
        return extract_color_features(bgr, use_clahe=True)
    if mode == "no_clahe":
        return extract_color_features(bgr, use_clahe=False)

    resized = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    if mode == "no_elliptical_roi":
        # Compute simple global bbox stats (includes background leaves/stems at corners)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32)
        feats = []
        for ch in range(3):
            v = lab[:, :, ch].ravel()
            feats.extend([float(v.mean()), float(v.std()), *np.percentile(v, [10, 25, 50, 75, 90]).tolist()])
        h_hist, _ = np.histogram(hsv[:, :, 0].ravel(), bins=18, range=(0, 180))
        s_hist, _ = np.histogram(hsv[:, :, 1].ravel(), bins=9, range=(0, 256))
        feats.extend((h_hist / max(h_hist.sum(), 1)).tolist())
        feats.extend((s_hist / max(s_hist.sum(), 1)).tolist())
        return np.asarray(feats, dtype=np.float32)

    if mode == "rgb_hsv_only":
        # Drop Lab space completely, keep only RGB & HSV stats
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32)
        feats = []
        for ch in range(3):
            v = resized[:, :, ch].astype(np.float32).ravel()
            feats.extend([float(v.mean()), float(v.std())])
        for ch in range(3):
            v = hsv[:, :, ch].ravel()
            feats.extend([float(v.mean()), float(v.std())])
        h_hist, _ = np.histogram(hsv[:, :, 0].ravel(), bins=18, range=(0, 180))
        feats.extend((h_hist / max(h_hist.sum(), 1)).tolist())
        return np.asarray(feats, dtype=np.float32)

    raise ValueError(f"Unknown ablation mode: {mode}")


def run_traditional_ablation(data_dir: Path) -> dict:
    meta_path = data_dir / "metadata.csv"
    with meta_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Preload images into memory once (6,865 small thumbnails, ~100MB RAM)
    train_imgs, y_train, val_imgs, y_val = [], [], [], []
    for row in rows:
        bgr = cv2.imread(str(data_dir / row["crop_rel_path"]))
        if bgr is None:
            continue
        lbl = NAME_TO_ID[row["class_name"]]
        if row["split"] == "train":
            train_imgs.append(bgr)
            y_train.append(lbl)
        else:
            val_imgs.append(bgr)
            y_val.append(lbl)

    y_train_arr = np.asarray(y_train, dtype=np.int64)
    y_val_arr = np.asarray(y_val, dtype=np.int64)

    modes = [
        ("full_68d", "Full (Lab CLAHE + Elliptical ROI + 68d)"),
        ("no_clahe", "w/o Lab CLAHE Normalization"),
        ("no_elliptical_roi", "w/o Elliptical ROI (Global BBox)"),
        ("rgb_hsv_only", "RGB/HSV Only (w/o Lab Space)"),
    ]
    ablation_results = {}
    for key, desc in modes:
        X_tr = np.asarray([extract_ablation_feature(img, key) for img in train_imgs], dtype=np.float32)
        X_va = np.asarray([extract_ablation_feature(img, key) for img in val_imgs], dtype=np.float32)
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=42)),
        ])
        clf.fit(X_tr, y_train_arr)
        pred = clf.predict(X_va)
        acc = float(accuracy_score(y_val_arr, pred))
        mf1 = float(f1_score(y_val_arr, pred, average="macro"))
        ablation_results[key] = {
            "label": desc,
            "feature_dim": int(X_tr.shape[1]),
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
        }
        print(f"  [Traditional Ablation] {desc}: Acc={acc*100:.2f}%, Macro-F1={mf1*100:.2f}%")
    return ablation_results


def corrupt_image(bgr: np.ndarray, scene: str) -> np.ndarray:
    """Apply deterministic greenhouse difficult-scene corruptions (A/B/C/D)."""
    img = bgr.astype(np.float32)
    h, w = img.shape[:2]

    if scene == "A_dark":
        # Low-light darkening (gamma=2.2) + mild gain drop
        norm = np.clip(img / 255.0, 0.0, 1.0)
        dark = np.power(norm, 2.2) * 210.0
        return np.clip(dark, 0, 255).astype(np.uint8)

    if scene == "B_glare":
        # Overexposure + radial greenhouse sunlight bloom
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h * 0.35, w * 0.55
        dist = np.sqrt(((yy - cy) / (h * 0.55)) ** 2 + ((xx - cx) / (w * 0.55)) ** 2)
        bloom = np.clip(1.0 - dist, 0.0, 1.0)[:, :, None] * 95.0
        bright = img * 1.18 + 25.0 + bloom
        return np.clip(bright, 0, 255).astype(np.uint8)

    if scene == "C_fog_blur":
        # Greenhouse lens fogging + slight focus blur
        k = max(5, (min(h, w) // 180) | 1)
        blurred = cv2.GaussianBlur(bgr, (k, k), 0).astype(np.float32)
        fogged = blurred * 0.72 + 235.0 * 0.28
        return np.clip(fogged, 0, 255).astype(np.uint8)

    if scene == "D_shadow":
        # Strong diagonal uneven shadow gradient across the canopy
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        grad = 0.42 + 0.65 * ((xx / max(w, 1) + yy / max(h, 1)) * 0.5)
        shadowed = img * np.clip(grad, 0.38, 1.05)[:, :, None]
        return np.clip(shadowed, 0, 255).astype(np.uint8)

    return bgr


def run_robustness_stress_test(weights_path: Path, yolo_dir: Path, out_dir: Path) -> dict:
    """Evaluate YOLO detector across Clean + 4 difficult scenes (A/B/C/D)."""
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
                # Downscale to max 1024px for fast stress-test evaluation (YOLO resizes to 640 anyway)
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

        # Render sample visual panel for 4 corrupted scenes
        if scene_key != "clean":
            pred = model.predict(source=img_for_sample, conf=0.30, imgsz=640, verbose=False)[0]
            vis, _ = annotate_image(img_for_sample, pred, max_side=900)
            sample_panels.append((scene_label, vis, robustness_results[scene_key]["mAP50"] * 100.0))

    # Plot 2x2 difficult-scene visual grid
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

    # Clean up temporary stress-test image copies
    shutil.rmtree(stress_root, ignore_errors=True)
    return robustness_results


def plot_ablation_and_robustness(trad_ablation: dict, robustness: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Left: Traditional CV feature ablation
    ax = axes[0]
    labels = [v["label"] for v in trad_ablation.values()]
    accs = [v["accuracy"] * 100.0 for v in trad_ablation.values()]
    f1s = [v["macro_f1"] * 100.0 for v in trad_ablation.values()]
    y = np.arange(len(labels))
    h = 0.35
    b1 = ax.barh(y + h / 2, accs, h, label="Accuracy (%)", color="#3b82f6")
    b2 = ax.barh(y - h / 2, f1s, h, label="Macro-F1 (%)", color="#10b981")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(70, 100)
    ax.set_title("Traditional CV Feature Ablation (Single-Fruit Val)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax.annotate(f"{w:.1f}%", (w + 0.3, bar.get_y() + bar.get_height() / 2), va="center", fontsize=8.5)

    # Right: YOLO Difficult-Scene Robustness
    ax = axes[1]
    s_labels = [v["label"] for v in robustness.values()]
    map50s = [v["mAP50"] * 100.0 for v in robustness.values()]
    map95s = [v["mAP50_95"] * 100.0 for v in robustness.values()]
    x = np.arange(len(s_labels))
    w = 0.35
    r1 = ax.bar(x - w / 2, map50s, w, label="mAP@0.5 (%)", color="#f59e0b")
    r2 = ax.bar(x + w / 2, map95s, w, label="mAP@0.5:0.95 (%)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, rotation=15, ha="right", fontsize=8.8)
    ax.set_ylim(0, 100)
    ax.set_title("YOLO11 Difficult-Scene Robustness (73 Val Imgs)", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(r1) + list(r2):
        bh = bar.get_height()
        ax.annotate(f"{bh:.1f}", (bar.get_x() + bar.get_width() / 2, bh + 1.0), ha="center", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation study and difficult-scene robustness test.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "yolo11s_cherry_best.pt")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eval")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = args.weights if args.weights.exists() else (PROJECT_ROOT / "weights" / "yolo11n_cherry_best.pt")

    print("=== [1/2] Running Traditional CV Feature Ablation ===")
    trad_ablation = run_traditional_ablation(DEFAULT_SINGLE_FRUIT_DIR)

    print(f"\n=== [2/2] Running Difficult-Scene Robustness Stress Test ({weights.name}) ===")
    robustness = run_robustness_stress_test(weights, DEFAULT_YOLO_DIR, args.out_dir)

    plot_ablation_and_robustness(trad_ablation, robustness, args.out_dir / "ablation_chart.png")

    report = {
        "evaluated_yolo_weights": weights.name,
        "traditional_feature_ablation": trad_ablation,
        "difficult_scene_robustness": robustness,
    }
    report_path = args.out_dir / "ablation_and_robustness.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAblation & robustness report saved to: {report_path}")


if __name__ == "__main__":
    main()
