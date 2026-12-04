"""Standalone inference script for FanQie-Net (zero third-party DL framework dependencies).

Usage:
  python -m src.custom_model.predict --image data/processed/single_fruit/val/l_half_ripened/<file>.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

from src.custom_model.dataset import bgr_to_rgb_lab_tensor
from src.custom_model.model import FanQieNet
from src.data.common import CLASS_DISPLAY_ZH, PROJECT_ROOT


def load_custom_model(
    weights_path: Path,
    device: str | torch.device | None = None,
) -> tuple[FanQieNet, dict, torch.device]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(weights_path, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    model = FanQieNet(
        num_classes=cfg["num_classes"],
        dropout=cfg.get("dropout", 0.25),
        width_mult=cfg.get("width_mult", 1.0),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, dev


@torch.no_grad()
def predict_single_bgr(
    model: FanQieNet,
    cfg: dict,
    device: torch.device,
    bgr,
) -> dict:
    x = bgr_to_rgb_lab_tensor(
        bgr,
        img_size=cfg.get("img_size", 96),
        use_clahe=cfg.get("use_clahe", True),
    ).unsqueeze(0).to(device)

    logits, score = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    pred_id = int(torch.argmax(logits, dim=1).item())
    class_names = cfg["class_names"]
    pred_name = class_names[pred_id]

    return {
        "class_id": pred_id,
        "class_name": pred_name,
        "display_zh": CLASS_DISPLAY_ZH.get(pred_name, pred_name),
        "confidence": round(probs[pred_id], 4),
        "ripeness_score_pct": round(float(score.item()) * 100.0, 1),
        "probabilities": {c: round(p, 4) for c, p in zip(class_names, probs)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict single cherry tomato ripeness with FanQie-Net.")
    parser.add_argument("--image", type=Path, required=True, help="Path to a single-fruit image.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "fanqie_net_best.pt",
    )
    args = parser.parse_args()

    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    model, cfg, device = load_custom_model(args.weights)
    result = predict_single_bgr(model, cfg, device, bgr)
    print(f"Image: {args.image}")
    print(f"Prediction: {result['display_zh']} (conf={result['confidence']*100:.2f}%)")
    print(f"Continuous Ripeness Score: {result['ripeness_score_pct']:.1f}%")
    print(f"Class Probabilities: {result['probabilities']}")


if __name__ == "__main__":
    main()
