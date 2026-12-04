"""Train Ultralytics YOLO11 on the Laboro Tomato cherry-tomato dataset.

Domain-specific choices for ripeness detection:
  - Keep Hue augmentation (`hsv_h`) very small (0.005) so half-ripened / ripe / green
    color boundaries are not corrupted during training.
  - Keep moderate Saturation/Value jitter (`hsv_s=0.35`, `hsv_v=0.35`) to improve
    robustness against greenhouse lighting, shadow, and glare.

Usage:
  python -m src.dl.train_yolo --model weights/yolo11s.pt --epochs 60 --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from src.data.common import CLASS_NAMES, PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 cherry tomato ripeness detector.")
    parser.add_argument("--model", type=str, default="weights/yolo11s.pt", help="Pretrained YOLO checkpoint.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "configs" / "cherry_tomato.yaml")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", type=str, default="yolo11s_cherry")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_project = PROJECT_ROOT / "outputs" / "dl"
    out_project.mkdir(parents=True, exist_ok=True)
    weights_dir = PROJECT_ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training {args.model} on {args.data} | device={args.device} | epochs={args.epochs} | imgsz={args.imgsz}")
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(out_project),
        name=args.name,
        exist_ok=True,
        # Color-safe augmentation for ripeness classification
        hsv_h=0.005,
        hsv_s=0.35,
        hsv_v=0.35,
        fliplr=0.5,
        scale=0.5,
        mosaic=1.0,
        close_mosaic=10,
        seed=42,
        plots=True,
        verbose=True,
    )

    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    exported_best = weights_dir / f"{args.name}_best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, exported_best)

    # Run validation with the best weights to record clean per-class AP metrics
    best_model = YOLO(str(exported_best if exported_best.exists() else best_pt))
    val_metrics = best_model.val(data=str(args.data), imgsz=args.imgsz, device=args.device, plots=True)

    per_class = {}
    has_seg = hasattr(val_metrics, "seg") and val_metrics.seg is not None
    for idx, cname in enumerate(CLASS_NAMES):
        ap50 = float(val_metrics.box.ap50[idx]) if idx < len(val_metrics.box.ap50) else 0.0
        ap = float(val_metrics.box.ap[idx]) if idx < len(val_metrics.box.ap) else 0.0
        entry = {
            "box_ap50": round(ap50, 4),
            "box_ap50_95": round(ap, 4),
        }
        if has_seg:
            seg_ap50 = float(val_metrics.seg.ap50[idx]) if idx < len(val_metrics.seg.ap50) else 0.0
            seg_ap = float(val_metrics.seg.ap[idx]) if idx < len(val_metrics.seg.ap) else 0.0
            entry["mask_ap50"] = round(seg_ap50, 4)
            entry["mask_ap50_95"] = round(seg_ap, 4)
        per_class[cname] = entry

    metrics_dict = {
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "per_class": per_class,
    }
    if has_seg:
        metrics_dict["mask_precision"] = round(float(val_metrics.seg.mp), 4)
        metrics_dict["mask_recall"] = round(float(val_metrics.seg.mr), 4)
        metrics_dict["mask_mAP50"] = round(float(val_metrics.seg.map50), 4)
        metrics_dict["mask_mAP50_95"] = round(float(val_metrics.seg.map), 4)

    summary = {
        "model": args.model,
        "run_name": args.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "best_weights": str(exported_best),
        "metrics": metrics_dict,
        "speed_ms": {k: round(float(v), 2) for k, v in val_metrics.speed.items()},
    }
    summary_path = out_project / f"{args.name}_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Validation Summary ===")
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
    print(f"Best weights copied to: {exported_best}")
    print(f"Metrics saved to: {summary_path}")


if __name__ == "__main__":
    main()
