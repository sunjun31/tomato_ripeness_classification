"""Crop individual cherry tomato instances for single-fruit classification baselines.

Outputs:
  - data/processed/single_fruit/train/{l_green,l_half_ripened,l_fully_ripened}/*.jpg
  - data/processed/single_fruit/val/{l_green,l_half_ripened,l_fully_ripened}/*.jpg
  - data/processed/single_fruit/metadata.csv
  - outputs/eda/single_fruit_samples.png

Usage:
  python -m src.data.crop_single_fruits
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.common import (
    CLASS_NAMES,
    DEFAULT_EDA_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_SINGLE_FRUIT_DIR,
    load_coco_json,
)


def crop_split(
    raw_dir: Path,
    out_dir: Path,
    raw_split: str,
    target_split: str,
    pad_ratio: float,
    min_side: int,
    max_crop_side: int,
) -> list[dict]:
    json_path = raw_dir / "annotations" / f"{raw_split}.json"
    img_dir = raw_dir / raw_split
    images_by_id, anns_by_image_id, cat_id_to_name = load_coco_json(json_path)

    for cname in CLASS_NAMES:
        (out_dir / target_split / cname).mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for img_id, img_info in images_by_id.items():
        anns = anns_by_image_id[img_id]
        if not anns:
            continue

        img_path = img_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        stem = Path(img_info["file_name"]).stem

        for ann in anns:
            cname = cat_id_to_name.get(int(ann["category_id"]))
            if cname not in CLASS_NAMES:
                continue

            x, y, bw, bh = ann["bbox"]
            if bw < min_side or bh < min_side:
                continue

            pad_x = bw * pad_ratio
            pad_y = bh * pad_ratio
            x1 = max(0, int(round(x - pad_x)))
            y1 = max(0, int(round(y - pad_y)))
            x2 = min(w, int(round(x + bw + pad_x)))
            y2 = min(h, int(round(y + bh + pad_y)))
            if x2 - x1 < min_side or y2 - y1 < min_side:
                continue

            crop = img[y1:y2, x1:x2]
            ch, cw = crop.shape[:2]
            if max(ch, cw) > max_crop_side:
                scale = max_crop_side / max(ch, cw)
                crop = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_AREA)

            ann_id = int(ann["id"])
            crop_name = f"{stem}_ann{ann_id}.jpg"
            rel_path = Path(target_split) / cname / crop_name
            cv2.imwrite(str(out_dir / rel_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            records.append({
                "split": target_split,
                "class_name": cname,
                "crop_rel_path": rel_path.as_posix(),
                "source_image": img_info["file_name"],
                "ann_id": ann_id,
                "bbox_w": round(bw, 1),
                "bbox_h": round(bh, 1),
                "crop_w": int(crop.shape[1]),
                "crop_h": int(crop.shape[0]),
            })

    return records


def save_sample_grid(out_dir: Path, eda_path: Path, cols: int = 8, seed: int = 42) -> None:
    rng = random.Random(seed)
    fig, axes = plt.subplots(len(CLASS_NAMES), cols, figsize=(cols * 1.8, len(CLASS_NAMES) * 2.1), dpi=150)
    fig.suptitle("Cropped Single Cherry Tomato Samples (by Ripeness Class)", fontsize=13, fontweight="bold")

    for r, cname in enumerate(CLASS_NAMES):
        files = sorted((out_dir / "train" / cname).glob("*.jpg"))
        chosen = rng.sample(files, min(cols, len(files)))
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(chosen):
                bgr = cv2.imread(str(chosen[c]))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ax.imshow(rgb)
            if c == 0:
                ax.set_title(cname, fontsize=10, fontweight="bold", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(eda_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop single cherry tomato fruits from Laboro Tomato.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SINGLE_FRUIT_DIR)
    parser.add_argument("--eda-dir", type=Path, default=DEFAULT_EDA_DIR)
    parser.add_argument("--pad-ratio", type=float, default=0.06, help="Padding ratio around bbox.")
    parser.add_argument("--min-side", type=int, default=32, help="Skip tiny occluded fruits smaller than this (px).")
    parser.add_argument("--max-crop-side", type=int, default=256, help="Resize large crops to cap storage.")
    args = parser.parse_args()

    train_records = crop_split(
        args.raw_dir, args.out_dir, "train", "train", args.pad_ratio, args.min_side, args.max_crop_side
    )
    val_records = crop_split(
        args.raw_dir, args.out_dir, "test", "val", args.pad_ratio, args.min_side, args.max_crop_side
    )
    all_records = train_records + val_records

    meta_path = args.out_dir / "metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    save_sample_grid(args.out_dir, args.eda_dir / "single_fruit_samples.png")

    tr_cnt = Counter(r["class_name"] for r in train_records)
    va_cnt = Counter(r["class_name"] for r in val_records)
    print(f"Single-fruit crops saved to: {args.out_dir}")
    print(f"  train ({len(train_records)}): {dict(tr_cnt)}")
    print(f"  val   ({len(val_records)}): {dict(va_cnt)}")
    print(f"Metadata CSV: {meta_path}")


if __name__ == "__main__":
    main()
