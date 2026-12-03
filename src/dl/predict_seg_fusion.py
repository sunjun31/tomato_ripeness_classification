"""Mask-Guided Quantitative Ripeness Fusion (YOLO11n-seg + Lab/HSV Red-Area Scoring).

Combines deep-learning instance segmentation (pixel-accurate fruit masks without
leaf/stem background) with interpretable traditional color physics:
  - Computes exact fruit-surface Red-Area (%) and mean Lab a* inside each mask
  - Computes a continuous Ripeness Index (0-100%)
  - Flags borderline / cross-check samples when visual red-ratio disagrees with
    the discrete YOLO class (e.g., turning-stage fruits near 30% or 90% boundary)

Usage:
  python -m src.dl.predict_seg_fusion --weights weights/yolo11n_seg_cherry_best.pt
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
from ultralytics import YOLO

from src.data.common import CLASS_COLORS_BGR, CLASS_NAMES, PROJECT_ROOT


def compute_mask_ripeness_metrics(bgr: np.ndarray, mask_bool: np.ndarray) -> dict:
    """Compute interpretable fruit-surface ripeness metrics strictly inside the fruit mask."""
    if not np.any(mask_bool):
        return {"red_ratio_pct": 0.0, "orange_ratio_pct": 0.0, "lab_a_mean": 128.0, "ripeness_score": 0.0, "color_grade": "l_green"}

    # Crop tight bounding box around mask for speed
    ys, xs = np.where(mask_bool)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop = bgr[y1:y2, x1:x2]
    m = mask_bool[y1:y2, x1:x2]

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Filter extreme specular glare inside mask
    non_glare = m & ~((hsv[:, :, 2] > 240) & (hsv[:, :, 1] < 35))
    valid = non_glare if np.count_nonzero(non_glare) >= 15 else m

    h_v = hsv[:, :, 0][valid]
    s_v = hsv[:, :, 1][valid]
    a_v = lab[:, :, 1][valid]
    n = float(len(a_v))

    red_px = (((h_v <= 10) | (h_v >= 165)) & (s_v >= 45)) | (a_v >= 145)
    orange_px = ((h_v > 10) & (h_v <= 26) & (s_v >= 45)) & (~red_px)

    red_pct = float(np.count_nonzero(red_px)) * 100.0 / n
    orange_pct = float(np.count_nonzero(orange_px)) * 100.0 / n
    a_mean = float(a_v.mean())

    # Continuous ripeness score (0-100): blends Lab a* progression [110..162] with red+0.5*orange ratio
    a_norm = float(np.clip((a_mean - 110.0) / (162.0 - 110.0), 0.0, 1.0)) * 100.0
    area_score = float(np.clip(red_pct + 0.55 * orange_pct, 0.0, 100.0))
    ripeness_score = 0.55 * a_norm + 0.45 * area_score

    if ripeness_score >= 72.0:
        color_grade = "l_fully_ripened"
    elif ripeness_score >= 34.0:
        color_grade = "l_half_ripened"
    else:
        color_grade = "l_green"

    return {
        "red_ratio_pct": round(red_pct, 1),
        "orange_ratio_pct": round(orange_pct, 1),
        "lab_a_mean": round(a_mean, 1),
        "ripeness_score": round(ripeness_score, 1),
        "color_grade": color_grade,
    }


def run_seg_fusion_on_image(bgr: np.ndarray, result, max_side: int = 1200) -> tuple[np.ndarray, dict]:
    h0, w0 = bgr.shape[:2]
    scale = min(max_side / max(h0, w0), 1.0)
    vis = cv2.resize(bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    vh, vw = vis.shape[:2]
    overlay = vis.copy()

    counts = Counter()
    borderline_count = 0
    fruits = []

    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        polys = result.masks.xy if (result.masks is not None) else [None] * len(xyxy)

        for idx, (box, conf, cls_id, poly) in enumerate(zip(xyxy, confs, clss, polys), start=1):
            cname = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
            counts[cname] += 1
            color = CLASS_COLORS_BGR.get(cname, (200, 200, 200))

            # Build scaled boolean mask on `vis` for fast accurate Lab/HSV measurement
            mask_vis = np.zeros((vh, vw), dtype=np.uint8)
            if poly is not None and len(poly) >= 3:
                pts = np.round(poly * scale).astype(np.int32)
                cv2.fillPoly(mask_vis, [pts], 1)
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(vis, [pts], True, color, 2, cv2.LINE_AA)
            else:
                x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
                cv2.rectangle(mask_vis, (x1, y1), (x2, y2), 1, -1)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            metrics = compute_mask_ripeness_metrics(vis, mask_vis > 0)
            disagree = (metrics["color_grade"] != cname)
            if disagree:
                borderline_count += 1

            x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
            short_tag = {"l_green": "G", "l_half_ripened": "H", "l_fully_ripened": "R"}.get(cname, cname)
            warn = "!" if disagree else ""
            label = f"{short_tag}{warn} {metrics['ripeness_score']:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

            fruits.append({
                "id": idx,
                "yolo_class": cname,
                "yolo_conf": round(float(conf), 4),
                **metrics,
                "borderline_flag": disagree,
                "bbox_xyxy": [round(float(v), 1) for v in box],
            })

    blended = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
    total = sum(counts.values())
    g, hf, r = counts["l_green"], counts["l_half_ripened"], counts["l_fully_ripened"]
    ripe_pct = (r * 100.0 / total) if total > 0 else 0.0
    avg_score = round(float(np.mean([f["ripeness_score"] for f in fruits])), 1) if fruits else 0.0
    hud = f"Seg+Color | Total:{total} (G:{g} H:{hf} R:{r}) | Ripe:{ripe_pct:.0f}% | AvgScore:{avg_score:.0f}% | Review:{borderline_count}"
    cv2.rectangle(blended, (0, 0), (vw, 36), (20, 20, 20), -1)
    cv2.putText(blended, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    summary = {
        "total": total,
        "counts": {c: counts[c] for c in CLASS_NAMES},
        "ripe_ratio_pct": round(ripe_pct, 1),
        "avg_ripeness_score": avg_score,
        "borderline_count": borderline_count,
        "fruits": fruits,
    }
    return blended, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11n-seg + Mask Color-Ratio Fusion.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "yolo11n_seg_cherry_best.pt")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_cherry_seg" / "images" / "val")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "dl")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--grid-count", type=int, default=6)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    img_paths = [args.source] if args.source.is_file() else sorted(args.source.glob("*.jpg"))
    vis_dir = args.out_dir / "val_seg_fusion"
    vis_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(source=[str(p) for p in img_paths], conf=args.conf, imgsz=args.imgsz, verbose=False)
    all_summaries = {}
    items = []
    total_fruits = 0
    agree_fruits = 0

    for img_path, res in zip(img_paths, results):
        bgr = cv2.imread(str(img_path))
        vis, info = run_seg_fusion_on_image(bgr, res)
        cv2.imwrite(str(vis_dir / img_path.name), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        all_summaries[img_path.name] = info
        items.append((img_path.name, vis, info))
        total_fruits += info["total"]
        agree_fruits += info["total"] - info["borderline_count"]

    rich = [it for it in items if all(it[2]["counts"][c] > 0 for c in CLASS_NAMES)]
    rng = random.Random(42)
    pool = rich if len(rich) >= args.grid_count else items
    chosen = rng.sample(pool, min(args.grid_count, len(pool)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 11), dpi=150)
    fig.suptitle(
        "YOLO11n-seg + Mask-Guided Color Ripeness Fusion  |  Label: Class + Continuous Ripeness Score (0-100%)",
        fontsize=12,
        fontweight="bold",
    )
    for ax, (fname, vis, info) in zip(axes.flat, chosen):
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{fname} (AvgScore={info['avg_ripeness_score']}%)", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = args.out_dir / "seg_fusion_grid.png"
    fig.savefig(grid_path)
    plt.close(fig)

    agreement_pct = round(agree_fruits * 100.0 / max(total_fruits, 1), 2)
    report = {
        "total_detected_fruits": total_fruits,
        "yolo_color_agreement_pct": agreement_pct,
        "borderline_review_fruits": total_fruits - agree_fruits,
        "per_image": all_summaries,
    }
    report_path = args.out_dir / "seg_fusion_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Seg+Color Fusion complete: {total_fruits} fruits, YOLO-Color agreement = {agreement_pct}%")
    print(f"Grid saved to: {grid_path}")


if __name__ == "__main__":
    main()
