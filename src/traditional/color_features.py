"""Traditional OpenCV color feature extraction for cherry tomato ripeness.

Focuses on illumination-normalized Lab (a* red-green, b* yellow-blue) and HSV
color distributions inside a central elliptical ROI to suppress background leaf/stem
clutter around the bounding-box corners.
"""

from __future__ import annotations

import cv2
import numpy as np


def _normalize_illumination_bgr(bgr: np.ndarray) -> np.ndarray:
    """Apply gentle CLAHE on Lab L-channel to normalize greenhouse lighting."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_norm = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _elliptical_masks(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Create central fruit ROI mask (0.42 radii) and inner core mask (0.26 radii)."""
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = max(h * 0.42, 1.0), max(w * 0.42, 1.0)
    dist2 = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    roi_mask = dist2 <= 1.0

    ry_in, rx_in = max(h * 0.26, 1.0), max(w * 0.26, 1.0)
    core_mask = (((yy - cy) / ry_in) ** 2 + ((xx - cx) / rx_in) ** 2) <= 1.0
    if not np.any(roi_mask):
        roi_mask = np.ones((h, w), dtype=bool)
    if not np.any(core_mask):
        core_mask = roi_mask
    return roi_mask, core_mask


def extract_color_features(bgr: np.ndarray, size: int = 96, use_clahe: bool = True) -> np.ndarray:
    """Extract an interpretable 68-dim color & ripeness-ratio feature vector."""
    resized = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    proc = _normalize_illumination_bgr(resized) if use_clahe else resized

    roi_mask, core_mask = _elliptical_masks(size, size)
    ring_mask = roi_mask & (~core_mask)
    if not np.any(ring_mask):
        ring_mask = roi_mask

    lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV).astype(np.float32)
    b_rgb, g_rgb, r_rgb = cv2.split(proc.astype(np.float32))

    # Exclude extreme specular highlight pixels (very high V, very low S) when computing hue/Lab stats
    non_glare = roi_mask & ~((hsv[:, :, 2] > 240) & (hsv[:, :, 1] < 35))
    valid = non_glare if np.count_nonzero(non_glare) >= 20 else roi_mask

    feats: list[float] = []

    # 1. Lab channel statistics inside valid fruit ROI (L, a*, b* x 7 stats = 21 dims)
    for ch in range(3):
        vals = lab[:, :, ch][valid]
        p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
        feats.extend([float(vals.mean()), float(vals.std()), float(p10), float(p25), float(p50), float(p75), float(p90)])

    # 2. Core vs outer-ring Lab a* & b* contrast (4 dims)
    feats.append(float(lab[:, :, 1][core_mask].mean()))
    feats.append(float(lab[:, :, 1][ring_mask].mean()))
    feats.append(float(lab[:, :, 1][core_mask].mean() - lab[:, :, 1][ring_mask].mean()))
    feats.append(float(lab[:, :, 2][core_mask].mean() - lab[:, :, 2][ring_mask].mean()))

    # 3. Color-index ratios in RGB & Lab (7 dims)
    r_v, g_v, b_v = r_rgb[valid], g_rgb[valid], b_rgb[valid]
    eps = 1e-5
    rg_ratio = (r_v - g_v) / (r_v + g_v + eps)
    exr = (1.4 * r_v - g_v) / (r_v + g_v + b_v + eps)  # Excess Red index
    exg = (2.0 * g_v - r_v - b_v) / (r_v + g_v + b_v + eps)  # Excess Green index
    a_v = lab[:, :, 1][valid] - 128.0
    b_v_lab = lab[:, :, 2][valid] - 128.0
    ab_ratio = a_v / (np.abs(b_v_lab) + 5.0)
    feats.extend([
        float(rg_ratio.mean()),
        float(rg_ratio.std()),
        float(np.percentile(rg_ratio, 80)),
        float(exr.mean()),
        float(exg.mean()),
        float(ab_ratio.mean()),
        float(np.percentile(ab_ratio, 75)),
    ])

    # 4. Explicit ripeness pixel-area ratios (5 dims)
    h_v = hsv[:, :, 0][valid]
    s_v = hsv[:, :, 1][valid]
    v_v = hsv[:, :, 2][valid]
    n_valid = float(len(h_v))

    # OpenCV Hue range is [0, 180): Red is [0..10] or [165..180], Orange/Yellow is [10..28], Green is [28..90]
    red_px = (((h_v <= 10) | (h_v >= 165)) & (s_v >= 45)) | (lab[:, :, 1][valid] >= 145)
    orange_px = ((h_v > 10) & (h_v <= 26) & (s_v >= 45)) & (~red_px)
    green_px = ((h_v > 26) & (h_v <= 95) & (s_v >= 35)) | (lab[:, :, 1][valid] <= 122)
    glare_px = (hsv[:, :, 2][roi_mask] > 240) & (hsv[:, :, 1][roi_mask] < 35)

    feats.extend([
        float(np.count_nonzero(red_px)) / n_valid,
        float(np.count_nonzero(orange_px)) / n_valid,
        float(np.count_nonzero(green_px)) / n_valid,
        float(np.count_nonzero(red_px) + np.count_nonzero(orange_px)) / n_valid,
        float(np.count_nonzero(glare_px)) / float(np.count_nonzero(roi_mask)),
    ])

    # 5. HSV statistics (4 dims)
    feats.extend([float(s_v.mean()), float(s_v.std()), float(v_v.mean()), float(v_v.std())])

    # 6. Normalized Hue histogram (18 bins) + Saturation histogram (9 bins) = 27 dims
    h_hist, _ = np.histogram(h_v, bins=18, range=(0, 180))
    s_hist, _ = np.histogram(s_v, bins=9, range=(0, 256))
    feats.extend((h_hist / max(h_hist.sum(), 1)).astype(float).tolist())
    feats.extend((s_hist / max(s_hist.sum(), 1)).astype(float).tolist())

    return np.asarray(feats, dtype=np.float32)


def get_feature_names() -> list[str]:
    names: list[str] = []
    for ch_name in ["L", "Lab_a", "Lab_b"]:
        for stat in ["mean", "std", "p10", "p25", "p50", "p75", "p90"]:
            names.append(f"{ch_name}_{stat}")
    names.extend(["a_core", "a_ring", "a_core_minus_ring", "b_core_minus_ring"])
    names.extend(["rg_mean", "rg_std", "rg_p80", "ExR_mean", "ExG_mean", "ab_ratio_mean", "ab_ratio_p75"])
    names.extend(["ratio_red", "ratio_orange", "ratio_green", "ratio_red_orange", "ratio_glare"])
    names.extend(["S_mean", "S_std", "V_mean", "V_std"])
    names.extend([f"H_bin{i}" for i in range(18)])
    names.extend([f"S_bin{i}" for i in range(9)])
    return names
