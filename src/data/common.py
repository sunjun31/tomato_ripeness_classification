"""Shared constants and helpers for Laboro Tomato cherry-tomato processing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "laboro_tomato" / "laboro_little"
DEFAULT_YOLO_DIR = PROJECT_ROOT / "data" / "processed" / "yolo_cherry"
DEFAULT_SINGLE_FRUIT_DIR = PROJECT_ROOT / "data" / "processed" / "single_fruit"
DEFAULT_EDA_DIR = PROJECT_ROOT / "outputs" / "eda"

# Canonical class ordering (matches configs/cherry_tomato.yaml):
# 0: unripe (green), 1: turning (half_ripened), 2: ripe (fully_ripened)
CLASS_NAMES = ["l_green", "l_half_ripened", "l_fully_ripened"]
NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

CLASS_DISPLAY_ZH = {
    "l_green": "未熟 / 青果 (l_green)",
    "l_half_ripened": "半熟 / 转色 (l_half_ripened)",
    "l_fully_ripened": "全熟 / 红果 (l_fully_ripened)",
}

# BGR colors for OpenCV visualization
CLASS_COLORS_BGR = {
    "l_green": (60, 180, 75),        # Green
    "l_half_ripened": (30, 165, 255), # Orange
    "l_fully_ripened": (45, 50, 230), # Red
}

# Hex colors for Matplotlib
CLASS_COLORS_HEX = {
    "l_green": "#3cb44b",
    "l_half_ripened": "#ffa51e",
    "l_fully_ripened": "#e6322d",
}


def load_coco_json(json_path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, str]]:
    """Load COCO annotation JSON and return (images_by_id, anns_by_image_id, cat_id_to_name)."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in data["categories"]}
    images_by_id = {int(img["id"]): img for img in data["images"]}
    anns_by_image_id: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in images_by_id}

    for ann in data["annotations"]:
        img_id = int(ann["image_id"])
        if img_id in anns_by_image_id:
            anns_by_image_id[img_id].append(ann)

    return images_by_id, anns_by_image_id, cat_id_to_name
