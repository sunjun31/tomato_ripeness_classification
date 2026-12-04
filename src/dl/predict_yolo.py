"""Run inference with trained YOLO11 cherry-tomato detector and render visual summaries.

Produces:
  - Annotated images with ripeness bounding boxes + per-image count/ratio HUD
  - A 2x3 gallery (`outputs/dl/val_predictions_grid.png`)
  - Structured JSON summary (`outputs/dl/val_predictions_summary.json`)

Usage:
  python -m src.dl.predict_yolo --weights weights/yolo11s_cherry_best.pt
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
from ultralytics import YOLO

from src.data.common import CLASS_COLORS_BGR, CLASS_NAMES, DEFAULT_YOLO_DIR, PROJECT_ROOT


def annotate_image(bgr, result, max_side: int = 1200):
    img = bgr.copy()
    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    counts = Counter()
    detections = []

    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            cname = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
            counts[cname] += 1
            color = CLASS_COLORS_BGR.get(cname, (200, 200, 200))

            x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            short_tag = {"l_green": "G", "l_half_ripened": "H", "l_fully_ripened": "R"}.get(cname, cname)
            label = f"{short_tag} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(img, label, (x1 + 2, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            detections.append({
                "class_name": cname,
                "confidence": round(float(conf), 4),
                "bbox_xyxy": [round(float(v), 1) for v in box],
            })

    total = sum(counts.values())
    g, hf, r = counts["l_green"], counts["l_half_ripened"], counts["l_fully_ripened"]
    ripe_pct = (r * 100.0 / total) if total > 0 else 0.0
    hud = f"Total: {total} | Green: {g} | Half: {hf} | Ripe: {r} ({ripe_pct:.0f}%)"
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(img, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    return img, {"total": total, "counts": {c: counts[c] for c in CLASS_NAMES}, "ripe_ratio_pct": round(ripe_pct, 1), "detections": detections}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11 cherry tomato inference.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "yolo11s_cherry_best.pt")
    parser.add_argument("--source", type=Path, default=DEFAULT_YOLO_DIR / "images" / "val")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "dl")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--grid-count", type=int, default=6)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    img_paths = [args.source] if args.source.is_file() else sorted(args.source.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No images found at {args.source}")

    vis_dir = args.out_dir / "val_annotated"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    annotated_for_grid = []

    results = model.predict(source=[str(p) for p in img_paths], conf=args.conf, imgsz=args.imgsz, verbose=False)
    for img_path, res in zip(img_paths, results):
        bgr = cv2.imread(str(img_path))
        vis, info = annotate_image(bgr, res)
        cv2.imwrite(str(vis_dir / img_path.name), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        all_summaries[img_path.name] = info
        annotated_for_grid.append((img_path.name, vis, info))

    # Pick 6 diverse images (prefer images containing all 3 detected classes)
    rich = [item for item in annotated_for_grid if all(item[2]["counts"][c] > 0 for c in CLASS_NAMES)]
    rng = random.Random(42)
    pool = rich if len(rich) >= args.grid_count else annotated_for_grid
    chosen = rng.sample(pool, min(args.grid_count, len(pool)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 11), dpi=150)
    fig.suptitle(
        "YOLO11 Cherry Tomato Ripeness Predictions  |  G: l_green  |  H: l_half_ripened  |  R: l_fully_ripened",
        fontsize=12.5,
        fontweight="bold",
    )
    for ax, (fname, vis, info) in zip(axes.flat, chosen):
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{fname} (Total={info['total']})", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = args.out_dir / "val_predictions_grid.png"
    fig.savefig(grid_path)
    plt.close(fig)

    summary_path = args.out_dir / "val_predictions_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Annotated {len(img_paths)} images -> {vis_dir}")
    print(f"Prediction grid saved to: {grid_path}")
    print(f"Summary JSON saved to: {summary_path}")


if __name__ == "__main__":
    main()
