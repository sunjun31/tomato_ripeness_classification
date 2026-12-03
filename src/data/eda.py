"""Exploratory Data Analysis (EDA) for Laboro Tomato cherry subset.

Generates:
  - outputs/eda/eda_summary.json
  - outputs/eda/class_and_size_distribution.png
  - outputs/eda/sample_annotations.png

Usage:
  python -m src.data.eda
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.common import (
    CLASS_COLORS_BGR,
    CLASS_COLORS_HEX,
    CLASS_NAMES,
    DEFAULT_EDA_DIR,
    DEFAULT_RAW_DIR,
    load_coco_json,
)

# Configure font for clean rendering on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def analyze_split(raw_dir: Path, split: str) -> dict:
    json_path = raw_dir / "annotations" / f"{split}.json"
    img_dir = raw_dir / split
    images_by_id, anns_by_image_id, cat_id_to_name = load_coco_json(json_path)

    class_counts = Counter()
    instances_per_image: list[int] = []
    rel_areas_by_class: dict[str, list[float]] = {c: [] for c in CLASS_NAMES}
    resolutions = Counter()
    missing_images = 0
    polygon_anns = 0

    for img_id, img_info in images_by_id.items():
        w = int(img_info["width"])
        h = int(img_info["height"])
        resolutions[f"{w}x{h}"] += 1
        if not (img_dir / img_info["file_name"]).exists():
            missing_images += 1

        anns = anns_by_image_id[img_id]
        instances_per_image.append(len(anns))
        img_area = max(w * h, 1)

        for ann in anns:
            cname = cat_id_to_name.get(int(ann["category_id"]), "unknown")
            class_counts[cname] += 1
            bw, bh = ann["bbox"][2], ann["bbox"][3]
            if cname in rel_areas_by_class:
                rel_areas_by_class[cname].append((bw * bh) / img_area * 100.0)
            seg = ann.get("segmentation")
            if isinstance(seg, list) and len(seg) > 0:
                polygon_anns += 1

    total_anns = sum(class_counts.values())
    return {
        "split": split,
        "num_images": len(images_by_id),
        "missing_images": missing_images,
        "num_annotations": total_anns,
        "polygon_annotations": polygon_anns,
        "resolutions": dict(resolutions),
        "class_counts": {c: int(class_counts.get(c, 0)) for c in CLASS_NAMES},
        "class_ratios_pct": {
            c: round(class_counts.get(c, 0) * 100.0 / max(total_anns, 1), 2)
            for c in CLASS_NAMES
        },
        "instances_per_image": {
            "min": int(min(instances_per_image)) if instances_per_image else 0,
            "median": float(np.median(instances_per_image)) if instances_per_image else 0.0,
            "mean": round(float(np.mean(instances_per_image)), 2) if instances_per_image else 0.0,
            "max": int(max(instances_per_image)) if instances_per_image else 0,
        },
        "_raw_instances_per_image": instances_per_image,
        "_raw_rel_areas_by_class": rel_areas_by_class,
    }


def plot_distributions(train_stats: dict, test_stats: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)
    fig.suptitle("Laboro Tomato (Little / Cherry) Dataset EDA", fontsize=15, fontweight="bold")

    # 1. Class count comparison (Train vs Test)
    ax = axes[0, 0]
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    train_vals = [train_stats["class_counts"][c] for c in CLASS_NAMES]
    test_vals = [test_stats["class_counts"][c] for c in CLASS_NAMES]
    b1 = ax.bar(x - width / 2, train_vals, width, label="Train (289 imgs)", color="#3b82f6")
    b2 = ax.bar(x + width / 2, test_vals, width, label="Test (73 imgs)", color="#f59e0b")
    ax.set_title("Instance Count by Ripeness Class")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Number of Tomatoes")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9)

    # 2. Overall class proportion pie chart
    ax = axes[0, 1]
    totals = [train_stats["class_counts"][c] + test_stats["class_counts"][c] for c in CLASS_NAMES]
    colors = [CLASS_COLORS_HEX[c] for c in CLASS_NAMES]
    ax.pie(
        totals,
        labels=[f"{c}\n({v})" for c, v in zip(CLASS_NAMES, totals)],
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        textprops={"fontsize": 9.5},
    )
    ax.set_title(f"Overall Class Balance (Total = {sum(totals)})")

    # 3. Instances per image histogram
    ax = axes[1, 0]
    all_counts = train_stats["_raw_instances_per_image"] + test_stats["_raw_instances_per_image"]
    ax.hist(all_counts, bins=25, color="#10b981", edgecolor="white", alpha=0.85)
    mean_v = float(np.mean(all_counts))
    med_v = float(np.median(all_counts))
    ax.axvline(mean_v, color="#ef4444", linestyle="--", linewidth=1.6, label=f"Mean = {mean_v:.1f}")
    ax.axvline(med_v, color="#1d4ed8", linestyle=":", linewidth=1.6, label=f"Median = {med_v:.1f}")
    ax.set_title("Cherry Tomatoes per Image")
    ax.set_xlabel("Instances in Single Image")
    ax.set_ylabel("Number of Images")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Relative bbox area distribution (%) by class
    ax = axes[1, 1]
    area_data = [
        train_stats["_raw_rel_areas_by_class"][c] + test_stats["_raw_rel_areas_by_class"][c]
        for c in CLASS_NAMES
    ]
    bp = ax.boxplot(area_data, tick_labels=CLASS_NAMES, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], CLASS_NAMES):
        patch.set_facecolor(CLASS_COLORS_HEX[c])
        patch.set_alpha(0.7)
    ax.set_title("Relative BBox Area (% of Image, Outliers Hidden)")
    ax.set_ylabel("BBox Area / Image Area (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def draw_annotated_image(img_path: Path, anns: list[dict], cat_id_to_name: dict[int, str], max_side: int = 900) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    overlay = img.copy()
    for ann in anns:
        cname = cat_id_to_name.get(int(ann["category_id"]), "unknown")
        color = CLASS_COLORS_BGR.get(cname, (200, 200, 200))

        # Draw polygon mask if available
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if len(poly) >= 6:
                    pts = np.array(poly, dtype=np.float32).reshape(-1, 2) * scale
                    cv2.fillPoly(overlay, [pts.astype(np.int32)], color)

        # Draw bounding box
        x, y, bw, bh = [v * scale for v in ann["bbox"]]
        p1 = (int(round(x)), int(round(y)))
        p2 = (int(round(x + bw)), int(round(y + bh)))
        cv2.rectangle(img, p1, p2, color, 2)

    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def plot_sample_annotations(raw_dir: Path, out_path: Path, num_samples: int = 6, seed: int = 42) -> None:
    rng = random.Random(seed)
    images_by_id, anns_by_image_id, cat_id_to_name = load_coco_json(raw_dir / "annotations" / "train.json")

    # Prefer images that contain all 3 ripeness classes for a richer visual preview
    rich_ids = []
    for img_id, anns in anns_by_image_id.items():
        present = {cat_id_to_name.get(int(a["category_id"])) for a in anns}
        if len(present) == 3 and 5 <= len(anns) <= 35:
            rich_ids.append(img_id)

    pool = rich_ids if len(rich_ids) >= num_samples else list(images_by_id.keys())
    chosen = rng.sample(pool, min(num_samples, len(pool)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 11), dpi=150)
    fig.suptitle(
        "Laboro Tomato (Little) Sample Annotations  |  Green: l_green  |  Orange: l_half_ripened  |  Red: l_fully_ripened",
        fontsize=12.5,
        fontweight="bold",
    )

    for ax, img_id in zip(axes.flat, chosen):
        info = images_by_id[img_id]
        anns = anns_by_image_id[img_id]
        vis = draw_annotated_image(raw_dir / "train" / info["file_name"], anns, cat_id_to_name)
        cnt = Counter(cat_id_to_name.get(int(a["category_id"])) for a in anns)
        ax.imshow(vis)
        ax.set_title(
            f"{info['file_name']} (G:{cnt['l_green']} H:{cnt['l_half_ripened']} R:{cnt['l_fully_ripened']})",
            fontsize=10,
        )
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on Laboro Tomato cherry subset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EDA_DIR)
    args = parser.parse_args()

    train_stats = analyze_split(args.raw_dir, "train")
    test_stats = analyze_split(args.raw_dir, "test")

    plot_distributions(train_stats, test_stats, args.out_dir / "class_and_size_distribution.png")
    plot_sample_annotations(args.raw_dir, args.out_dir / "sample_annotations.png")

    summary = {
        "dataset": "Laboro Tomato (laboro_little)",
        "train": {k: v for k, v in train_stats.items() if not k.startswith("_")},
        "test": {k: v for k, v in test_stats.items() if not k.startswith("_")},
    }
    summary_path = args.out_dir / "eda_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"EDA summary saved to: {summary_path}")
    print(f"Train: {train_stats['num_images']} imgs, {train_stats['num_annotations']} anns -> {train_stats['class_counts']}")
    print(f"Test : {test_stats['num_images']} imgs, {test_stats['num_annotations']} anns -> {test_stats['class_counts']}")


if __name__ == "__main__":
    main()
