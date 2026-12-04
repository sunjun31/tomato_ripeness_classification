"""Dataset and color-safe greenhouse augmentations for CherryRipenessNet.

Converts each single-fruit BGR image into a 6-channel dual-color-space tensor:
  - channels 0..2: RGB in [0, 1]
  - channels 3..5: CIE-Lab in [0, 1] (with optional CLAHE on L* channel)

Crucially, training augmentations avoid strong hue shifts so that the physical
color boundaries between green, half-ripened, and fully-ripened tomatoes remain
faithful, while simulating greenhouse lighting/blur variations.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.common import CLASS_NAMES, NAME_TO_ID

# Ordinal maturity targets corresponding to class IDs 0, 1, 2
CLASS_RIPENESS_TARGETS = {
    0: 0.10,  # l_green (0% - 30% red)
    1: 0.55,  # l_half_ripened (30% - 89% red)
    2: 0.95,  # l_fully_ripened (>= 90% red)
}


def bgr_to_rgb_lab_tensor(
    bgr: np.ndarray,
    img_size: int = 96,
    use_clahe: bool = True,
) -> torch.Tensor:
    """Convert a BGR uint8 image into a normalized 6-channel (RGB + Lab) float32 tensor."""
    if bgr.shape[0] != img_size or bgr.shape[1] != img_size:
        bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    rgb_f = rgb.astype(np.float32) / 255.0
    lab_f = lab.astype(np.float32) / 255.0

    stacked = np.concatenate([rgb_f, lab_f], axis=2)  # (H, W, 6)
    return torch.from_numpy(np.ascontiguousarray(stacked.transpose(2, 0, 1)))


def apply_color_safe_augment(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply geometric and greenhouse illumination augmentations without shifting hue."""
    img = bgr

    # 1. Random flips
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)

    # 2. Random 90-degree rotations
    k = rng.randint(0, 3)
    if k > 0:
        img = np.rot90(img, k).copy()

    # 3. Mild random crop (keeps central fruit body intact)
    if rng.random() < 0.6:
        h, w = img.shape[:2]
        scale = rng.uniform(0.84, 1.0)
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        y0 = rng.randint(0, h - nh)
        x0 = rng.randint(0, w - nw)
        img = img[y0 : y0 + nh, x0 : x0 + nw]

    # 4. Greenhouse illumination jitter (gamma + brightness/contrast, NO hue shift)
    if rng.random() < 0.7:
        gamma = rng.uniform(0.70, 1.45)  # simulates dark-light & bright greenhouse
        inv_gamma = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        img = cv2.LUT(img, lut)

    if rng.random() < 0.5:
        alpha = rng.uniform(0.85, 1.18)  # contrast
        beta = rng.uniform(-16.0, 16.0)  # brightness
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # 5. Occasional mild blur (simulates lens fog / out-of-focus greenhouse shots)
    if rng.random() < 0.15:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=rng.uniform(0.4, 1.0))

    return img


class SingleFruitRipenessDataset(Dataset):
    """PyTorch Dataset for cropped single cherry tomatoes (data/processed/single_fruit)."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        img_size: int = 96,
        use_clahe: bool = True,
        augment: bool = False,
        cache_in_memory: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.use_clahe = use_clahe
        self.augment = augment
        self.cache_in_memory = cache_in_memory
        self.rng = random.Random(seed)

        meta_path = self.data_dir / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Metadata CSV not found at {meta_path}. Run `python -m src.data.crop_single_fruits` first."
            )

        self.samples: list[tuple[Path, int]] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                cname = row["class_name"]
                if cname not in NAME_TO_ID:
                    continue
                self.samples.append((self.data_dir / row["crop_rel_path"], NAME_TO_ID[cname]))

        self.labels = [label for _, label in self.samples]
        self._cache: list[np.ndarray] | None = None
        if self.cache_in_memory:
            self._cache = []
            # Cache at slightly larger size than img_size so random crops remain sharp
            cache_side = max(img_size, 112)
            for img_path, _ in self.samples:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    raise RuntimeError(f"Failed to read image: {img_path}")
                if max(bgr.shape[:2]) > cache_side:
                    bgr = cv2.resize(bgr, (cache_side, cache_side), interpolation=cv2.INTER_AREA)
                self._cache.append(bgr)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            bgr = self._cache[idx].copy()
        else:
            img_path, _ = self.samples[idx]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {img_path}")

        if self.augment:
            bgr = apply_color_safe_augment(bgr, self.rng)

        tensor = bgr_to_rgb_lab_tensor(bgr, img_size=self.img_size, use_clahe=self.use_clahe)
        label = self.labels[idx]
        target_score = CLASS_RIPENESS_TARGETS[label]
        return (
            tensor,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(target_score, dtype=torch.float32),
        )

    def compute_class_weights(self, power: float = 0.5) -> torch.Tensor:
        """Compute inverse-frequency^power weights normalized to mean 1.0."""
        counts = np.bincount(self.labels, minlength=len(CLASS_NAMES)).astype(np.float32)
        weights = (counts.sum() / np.maximum(counts, 1.0)) ** power
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)
