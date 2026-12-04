"""FanQie-Net (FanQieNet): A lightweight pure-PyTorch dual-color-space network
built from scratch for cherry tomato ripeness classification & scoring.

Key domain-specific design choices:
1. Dual-Stem RGB + CIE-Lab Input:
   - RGB stem captures texture, calyx/stem edges, and specular highlights.
   - CIE-Lab stem isolates luminance (L*) from red-green (a*) and yellow-blue (b*),
     making ripeness transitions significantly more invariant to greenhouse lighting.
2. Depthwise-Separable Residual Blocks + Squeeze-and-Excitation (SE):
   - Keeps total parameters compact (~0.5M) so it trains cleanly from scratch
     on ~5.4k single-fruit crops without overfitting, and runs at <1ms/fruit.
3. Spatial Attention Gate:
   - Suppresses background leaves/stems around the bounding-box edges and focuses
     on the central fruit surface.
4. Dual Pooling (GAP + GMP) + Multi-Task Head:
   - GAP captures overall fruit color; GMP captures localized turning/red patches
     critical for distinguishing half-ripened fruits.
   - Outputs both 3-class ripeness logits and a continuous [0, 1] ripeness score.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation(nn.Module):
    """Channel attention block to dynamically weight color & texture channels."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class SpatialAttention(nn.Module):
    """Spatial attention gate to focus on fruit surface and suppress border foliage."""

    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.bn(self.conv(torch.cat([avg_out, max_out], dim=1))))
        return x * attn


class DSResBlock(nn.Module):
    """Depthwise-Separable Residual Block with Squeeze-and-Excitation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 2,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_residual = stride == 1 and in_ch == out_ch

        layers: list[nn.Module] = [
            # Pointwise expansion
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            # Depthwise spatial conv
            nn.Conv2d(
                mid_ch,
                mid_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=mid_ch,
                bias=False,
            ),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        ]
        if use_se:
            layers.append(SqueezeExcitation(mid_ch, reduction=4))

        # Pointwise projection
        layers.extend([
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

        if not self.use_residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.block(x) + self.shortcut(x), inplace=True)


class FanQieNet(nn.Module):
    """FanQie-Net: Custom dual-color-space (RGB + Lab) network for cherry tomato ripeness.

    Input tensor shape: (B, 6, H, W)
      - channels 0..2: RGB normalized to [0, 1]
      - channels 3..5: CIE-Lab normalized to [0, 1]

    Outputs:
      - logits: (B, num_classes) classification logits
      - ripeness_score: (B,) continuous maturity score in [0, 1]
    """

    def __init__(
        self,
        num_classes: int = 3,
        dropout: float = 0.25,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        def c(ch: int) -> int:
            return max(16, int(round(ch * width_mult / 8)) * 8)

        stem_half = c(24)
        stem_out = stem_half * 2

        # Separate stems for RGB (texture/appearance) and CIE-Lab (chromatic ripeness)
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, stem_half, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_half),
            nn.SiLU(inplace=True),
        )
        self.lab_stem = nn.Sequential(
            nn.Conv2d(3, stem_half, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_half),
            nn.SiLU(inplace=True),
        )
        self.stem_fuse = nn.Sequential(
            SqueezeExcitation(stem_out, reduction=4),
            SpatialAttention(kernel_size=5),
        )

        # Lightweight feature extractor stages (96 -> 48 -> 24 -> 12 -> 6)
        c1, c2, c3 = c(80), c(128), c(192)
        self.stage1 = nn.Sequential(
            DSResBlock(stem_out, c1, stride=2, expand_ratio=2),
            DSResBlock(c1, c1, stride=1, expand_ratio=2),
        )
        self.stage2 = nn.Sequential(
            DSResBlock(c1, c2, stride=2, expand_ratio=2),
            DSResBlock(c2, c2, stride=1, expand_ratio=2),
            SpatialAttention(kernel_size=3),
        )
        self.stage3 = nn.Sequential(
            DSResBlock(c2, c3, stride=2, expand_ratio=2),
            DSResBlock(c3, c3, stride=1, expand_ratio=2),
        )

        # Dual pooling: Global Average + Global Max
        feat_dim = c3 * 2
        self.shared_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        # Head 1: 3-class ripeness classification
        self.cls_head = nn.Linear(128, num_classes)

        # Head 2: Continuous ripeness score [0, 1]
        self.score_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = x[:, :3, :, :]
        lab = x[:, 3:6, :, :]

        f_rgb = self.rgb_stem(rgb)
        f_lab = self.lab_stem(lab)
        feat = self.stem_fuse(torch.cat([f_rgb, f_lab], dim=1))

        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)

        gap = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, 1).flatten(1)
        emb = self.shared_proj(torch.cat([gap, gmp], dim=1))

        logits = self.cls_head(emb)
        ripeness_score = torch.sigmoid(self.score_head(emb)).squeeze(-1)
        return logits, ripeness_score

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Backward-compatible aliases
ChromaRipeNet = FanQieNet
CherryRipenessNet = FanQieNet
