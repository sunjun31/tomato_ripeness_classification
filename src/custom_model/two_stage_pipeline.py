"""Two-stage cherry tomato ripeness pipeline:
  Stage 1: YOLO11s detector localizes every cherry tomato bounding box.
  Stage 2: Custom pure-PyTorch FanQie-Net refines ripeness class, predicts
           continuous 0-100% maturity score, and flags borderline fruits.

Usage:
  python -m src.custom_model.two_stage_pipeline --source data/processed/yolo_cherry/images/val/IMG_1137.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.custom_model.dataset import bgr_to_rgb_lab_tensor
from src.custom_model.model import FanQieNet
from src.custom_model.predict import load_custom_model
from src.data.common import CLASS_COLORS_BGR, CLASS_NAMES, PROJECT_ROOT


@torch.no_grad()
def run_two_stage_on_image(
    bgr: np.ndarray,
    yolo_result,
    custom_model: FanQieNet,
    custom_cfg: dict,
    device: torch.device,
    pad_ratio: float = 0.06,
    max_side: int = 1200,
) -> tuple[np.ndarray, dict]:
    """Run Stage-2 CherryRipenessNet refinement on Stage-1 YOLO detections."""
    h, w = bgr.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    vis = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()

    boxes = yolo_result.boxes
    if boxes is None or len(boxes) == 0:
        return vis, {
            "total": 0,
            "counts": {c: 0 for c in CLASS_NAMES},
            "avg_ripeness_score": 0.0,
            "agreement_rate_pct": 100.0,
            "borderline_count": 0,
            "fruits": [],
        }

    xyxy_list = boxes.xyxy.cpu().numpy()
    yolo_cls_list = boxes.cls.cpu().numpy().astype(int)
    yolo_conf_list = boxes.conf.cpu().numpy()

    img_size = int(custom_cfg.get("img_size", 96))
    use_clahe = bool(custom_cfg.get("use_clahe", True))
    class_names = custom_cfg.get("class_names", CLASS_NAMES)

    # Batch-crop all detected fruits for a single fast GPU/CPU forward pass
    crop_tensors = []
    valid_indices = []
    for idx, box in enumerate(xyxy_list):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue
        px, py = bw * pad_ratio, bh * pad_ratio
        cx1 = max(0, int(round(x1 - px)))
        cy1 = max(0, int(round(y1 - py)))
        cx2 = min(w, int(round(x2 + px)))
        cy2 = min(h, int(round(y2 + py)))
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            continue
        crop = bgr[cy1:cy2, cx1:cx2]
        crop_tensors.append(bgr_to_rgb_lab_tensor(crop, img_size=img_size, use_clahe=use_clahe))
        valid_indices.append(idx)

    if not crop_tensors:
        return vis, {
            "total": 0,
            "counts": {c: 0 for c in CLASS_NAMES},
            "avg_ripeness_score": 0.0,
            "agreement_rate_pct": 100.0,
            "borderline_count": 0,
            "fruits": [],
        }

    batch = torch.stack(crop_tensors, dim=0).to(device)
    logits, scores = custom_model(batch)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    pred_ids = probs.argmax(axis=1)
    scores_pct = (scores.cpu().numpy() * 100.0).tolist()

    counts = {c: 0 for c in CLASS_NAMES}
    fruits: list[dict] = []
    agree_cnt = 0
    borderline_cnt = 0

    for fruit_num, (orig_idx, pred_id, score_pct, prob_vec) in enumerate(
        zip(valid_indices, pred_ids, scores_pct, probs), start=1
    ):
        yolo_id = int(yolo_cls_list[orig_idx])
        yolo_name = CLASS_NAMES[yolo_id] if yolo_id < len(CLASS_NAMES) else str(yolo_id)
        yolo_conf = float(yolo_conf_list[orig_idx])

        custom_name = class_names[int(pred_id)]
        custom_conf = float(prob_vec[int(pred_id)])
        agreed = (custom_name == yolo_name)
        if agreed:
            agree_cnt += 1

        borderline = (not agreed) or (custom_conf < 0.70)
        if borderline:
            borderline_cnt += 1

        counts[custom_name] = counts.get(custom_name, 0) + 1

        x1, y1, x2, y2 = xyxy_list[orig_idx]
        sx1, sy1, sx2, sy2 = int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)
        color = CLASS_COLORS_BGR.get(custom_name, (255, 255, 255))

        cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), color, 2)
        tag = f"#{fruit_num} {score_pct:.0f}%" + ("!" if borderline else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(sy1 - 4, th + 4)
        cv2.rectangle(vis, (sx1, ty - th - 4), (sx1 + tw + 4, ty + 2), color, -1)
        cv2.putText(vis, tag, (sx1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        fruits.append({
            "id": fruit_num,
            "yolo_class": yolo_name,
            "yolo_conf": round(yolo_conf, 3),
            "custom_class": custom_name,
            "custom_conf": round(custom_conf, 3),
            "ripeness_score": round(score_pct, 1),
            "agreed": agreed,
            "borderline_flag": "需复核 (!)" if borderline else "一致",
            "bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)],
        })

    total = len(fruits)
    avg_score = round(float(np.mean([f["ripeness_score"] for f in fruits])), 1) if total > 0 else 0.0
    agree_rate = round(agree_cnt * 100.0 / total, 1) if total > 0 else 100.0

    # Summary HUD bar at top-left
    hud = (
        f"Two-Stage (YOLO + FanQie-Net) | Total:{total}  "
        f"Green:{counts['l_green']}  Half:{counts['l_half_ripened']}  Ripe:{counts['l_fully_ripened']}  "
        f"AvgScore:{avg_score:.1f}%"
    )
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 760), 38), (20, 20, 20), -1)
    cv2.putText(vis, hud, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    return vis, {
        "total": total,
        "counts": counts,
        "avg_ripeness_score": avg_score,
        "agreement_rate_pct": agree_rate,
        "borderline_count": borderline_cnt,
        "fruits": fruits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Two-Stage (YOLO11s + FanQie-Net) inference.")
    parser.add_argument("--source", type=Path, required=True, help="Input image file or directory.")
    parser.add_argument("--yolo-weights", type=Path, default=PROJECT_ROOT / "weights" / "yolo11s_cherry_best.pt")
    parser.add_argument("--fanqie-weights", type=Path, default=PROJECT_ROOT / "weights" / "fanqie_net_best.pt")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "demo")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    img_paths = (
        [args.source]
        if args.source.is_file()
        else sorted([p for p in args.source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found at {args.source}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(args.yolo_weights))
    custom_model, custom_cfg, device = load_custom_model(args.fanqie_weights)

    summary = {}
    for img_path in img_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        res = yolo.predict(source=bgr, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        vis, info = run_two_stage_on_image(bgr, res, custom_model, custom_cfg, device)
        out_img = args.out_dir / f"{img_path.stem}_two_stage.jpg"
        cv2.imwrite(str(out_img), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        summary[img_path.name] = info
        print(
            f"[{img_path.name}] total={info['total']} | counts={info['counts']} | "
            f"avg_score={info['avg_ripeness_score']}% | agreement={info['agreement_rate_pct']}% -> {out_img}"
        )

    out_json = args.out_dir / "two_stage_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Structured JSON saved to: {out_json}")


if __name__ == "__main__":
    main()
