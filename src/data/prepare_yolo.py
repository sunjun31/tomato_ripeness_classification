"""Convert Laboro Tomato COCO annotations to Ultralytics YOLO format.

Supports both bounding-box detection (`--task det`) and instance segmentation (`--task seg`).
Class mapping (matches configs/cherry_tomato.yaml):
  0 -> l_green
  1 -> l_half_ripened
  2 -> l_fully_ripened

Usage:
  python -m src.data.prepare_yolo --task det
  python -m src.data.prepare_yolo --task seg --out-dir data/processed/yolo_cherry_seg
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from src.data.common import (
    DEFAULT_RAW_DIR,
    DEFAULT_YOLO_DIR,
    NAME_TO_ID,
    load_coco_json,
)


def link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> None:
    if dst.exists():
        return
    if not force_copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def polygon_area(poly: list[float]) -> float:
    xs = poly[0::2]
    ys = poly[1::2]
    if len(xs) < 3:
        return 0.0
    area = 0.0
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) * 0.5


def convert_split(
    raw_dir: Path,
    out_dir: Path,
    raw_split: str,
    yolo_split: str,
    task: str,
    force_copy: bool,
) -> tuple[int, int]:
    json_path = raw_dir / "annotations" / f"{raw_split}.json"
    src_img_dir = raw_dir / raw_split
    dst_img_dir = out_dir / "images" / yolo_split
    dst_lbl_dir = out_dir / "labels" / yolo_split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images_by_id, anns_by_image_id, cat_id_to_name = load_coco_json(json_path)

    img_count = 0
    ann_count = 0

    for img_id, img_info in images_by_id.items():
        file_name = img_info["file_name"]
        src_img = src_img_dir / file_name
        if not src_img.exists():
            continue

        w = float(img_info["width"])
        h = float(img_info["height"])
        link_or_copy(src_img, dst_img_dir / file_name, force_copy=force_copy)
        img_count += 1

        lines: list[str] = []
        for ann in anns_by_image_id[img_id]:
            cname = cat_id_to_name.get(int(ann["category_id"]))
            if cname not in NAME_TO_ID:
                continue
            cls_id = NAME_TO_ID[cname]

            if task == "det":
                x, y, bw, bh = ann["bbox"]
                if bw <= 1 or bh <= 1:
                    continue
                cx = clamp01((x + bw / 2.0) / w)
                cy = clamp01((y + bh / 2.0) / h)
                nw = clamp01(bw / w)
                nh = clamp01(bh / h)
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                ann_count += 1
            else:
                seg = ann.get("segmentation")
                if not isinstance(seg, list) or not seg:
                    continue
                valid_polys = [p for p in seg if isinstance(p, list) and len(p) >= 6]
                if not valid_polys:
                    continue
                # Pick the largest contour when an occluded fruit is split into pieces
                best_poly = max(valid_polys, key=polygon_area)
                coords = []
                for i in range(0, len(best_poly), 2):
                    px = clamp01(best_poly[i] / w)
                    py = clamp01(best_poly[i + 1] / h)
                    coords.append(f"{px:.6f} {py:.6f}")
                lines.append(f"{cls_id} " + " ".join(coords))
                ann_count += 1

        lbl_path = dst_lbl_dir / f"{Path(file_name).stem}.txt"
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return img_count, ann_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Laboro Tomato COCO JSON to YOLO format.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_YOLO_DIR)
    parser.add_argument("--task", choices=["det", "seg"], default="det")
    parser.add_argument("--copy", action="store_true", help="Copy images instead of hardlinking.")
    args = parser.parse_args()

    tr_imgs, tr_anns = convert_split(args.raw_dir, args.out_dir, "train", "train", args.task, args.copy)
    va_imgs, va_anns = convert_split(args.raw_dir, args.out_dir, "test", "val", args.task, args.copy)

    print(f"YOLO ({args.task}) dataset ready at: {args.out_dir}")
    print(f"  train: {tr_imgs} images, {tr_anns} labels")
    print(f"  val  : {va_imgs} images, {va_anns} labels")


if __name__ == "__main__":
    main()
