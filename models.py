"""Clean PyTorch definitions for the two v1 models.

Only the two finished models are defined here — no experimental variants.

- ``DF48SR``: 2x super-resolution, the df48-mix model. Dense 3x3 CNN,
  C=48 x 12 blocks, fusion taps [0, 6, 12], 6-channel fixed-feature input
  (RGB + Sobel amplitude + Laplacian + HF, all computed on luminance Y).
  264,876 params, 8.637 GFLOP @ 128x128 LR, RF 33 px (LR).
  ``forward(LR [B,3,H,W]) -> SR [B,3,2H,2W]`` (float, unclamped):
  ``out = bicubic_up_2x(LR) + PixelShuffle(2)(CNN(LR))``.
- ``GF32Denoise``: JPEG denoiser (1x) in YCbCr space, C=32 x 8 grouped
  blocks (g=4), fusion taps [0, 4, 8], fixed Sobel/Laplacian/HF features
  computed on the Y channel. 24,739 params, 0.791 GFLOP @ 128x128, RF 25 px.
  ``forward(RGB [B,3,H,W]) -> RGB [B,3,H,W]`` (clamped to [0, 1]).

The module/parameter names are kept identical to the training code so the
published ``.pt`` checkpoints load with ``strict=True``.

Training code (for reference only, not shipped here):
``sr10k-v2/model.py`` (variant ``df48``) and ``gf32-denoise/model.py``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """ShuffleNet-style channel shuffle (0 params)."""
    n, c, h, w = x.shape
    return (x.view(n, groups, c // groups, h, w)
             .transpose(1, 2).contiguous().view(n, c, h, w))


class RegularBlock(nn.Module):
    """3x3 conv + PReLU, residual ``x + 0.1 * ...``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(x, self.act(self.conv(x)), alpha=0.1)


class GroupedBlock(nn.Module):
    """Grouped 3x3 conv + PReLU, residual ``x + 0.1 * ...``, then shuffle."""

    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                              groups=groups)
        self.act = nn.PReLU(channels)
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.add(x, self.act(self.conv(x)), alpha=0.1)
        return _channel_shuffle(out, self.groups)


# ---------------------------------------------------------------------------
# df48-mix: 2x super-resolution
# ---------------------------------------------------------------------------

class DF48SR(nn.Module):
    """2x SR. ``forward(LR [B,3,H,W]) -> SR [B,3,2H,2W]`` (float, unclamped)."""

    # Fixed-filter kernels (no learned params). Sobel/Laplacian are /4-normalised.
    _Y_W = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    _SOBEL_X = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
    _SOBEL_Y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 4.0
    _LAP = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
    _GAUSS_1D = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    _GAUSS = torch.outer(_GAUSS_1D, _GAUSS_1D)

    CHANNELS = 48
    N_BLOCKS = 12
    FUSION_TAPS = (0, 6, 12)

    def __init__(self) -> None:
        super().__init__()
        c = self.CHANNELS
        self.head = nn.Sequential(
            nn.Conv2d(6, c, kernel_size=3, padding=1),
            nn.PReLU(c),
        )
        self.body = nn.ModuleList(RegularBlock(c) for _ in range(self.N_BLOCKS))
        self.fusion = nn.Sequential(
            nn.Conv2d(len(self.FUSION_TAPS) * c, c, kernel_size=1),
            nn.PReLU(c),
        )
        self.tail = nn.Conv2d(c, 12, kernel_size=3, padding=1)
        self.register_buffer("y_w", self._Y_W.clone())
        self.register_buffer("sobel_x", self._SOBEL_X.view(1, 1, 3, 3).clone())
        self.register_buffer("sobel_y", self._SOBEL_Y.view(1, 1, 3, 3).clone())
        self.register_buffer("lap_k", self._LAP.view(1, 1, 3, 3).clone())
        self.register_buffer("gauss_k", self._GAUSS.view(1, 1, 5, 5).clone())
        # Tail near-zero init: an unlearned model is ~bicubic.
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        if self.tail.bias is not None:
            nn.init.zeros_(self.tail.bias)

    def _fixed_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Sobel amplitude / Laplacian / HF from luminance Y (0 params)."""
        y = (x * self.y_w).sum(dim=1, keepdim=True)
        gx = F.conv2d(y, self.sobel_x, padding=1)
        gy = F.conv2d(y, self.sobel_y, padding=1)
        sobel = torch.sqrt(gx * gx + gy * gy + 1e-6)
        lap = F.conv2d(y, self.lap_k, padding=1)
        hf = y - F.conv2d(y, self.gauss_k, padding=2)
        return [sobel, lap, hf]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2, mode="bicubic",
                             align_corners=False)
        inp = torch.cat([x, *self._fixed_features(x)], dim=1)
        tap_set = set(self.FUSION_TAPS)
        tapped: dict[int, torch.Tensor] = {}
        x_cur = self.head(inp)
        if 0 in tap_set:
            tapped[0] = x_cur
        for i, block in enumerate(self.body, start=1):
            x_cur = block(x_cur)
            if i in tap_set:
                tapped[i] = x_cur
        fused = self.fusion(
            torch.cat([tapped[t] for t in self.FUSION_TAPS], dim=1))
        return base + F.pixel_shuffle(self.tail(fused), 2)


def load_df48_sr(checkpoint_path: str) -> DF48SR:
    """Load ``weights/df48-mix.pt`` (``{'model': state_dict, ...}``)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = DF48SR()
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# GF32-denoise: JPEG denoiser (1x, YCbCr space)
# ---------------------------------------------------------------------------

class GF32DenoiseCNN(nn.Module):
    """Residual CNN in YCbCr space. ``forward(YCbCr) -> residual (YCbCr)``."""

    _SOBEL_X = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
    _SOBEL_Y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 4.0
    _LAP = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
    _GAUSS_1D = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    _GAUSS = torch.outer(_GAUSS_1D, _GAUSS_1D)

    CHANNELS = 32
    N_BLOCKS = 8
    GROUPS = 4
    FUSION_TAPS = (0, 4, 8)

    def __init__(self) -> None:
        super().__init__()
        c = self.CHANNELS
        self.head = nn.Sequential(
            nn.Conv2d(6, c, kernel_size=3, padding=1),
            nn.PReLU(c),
        )
        self.body = nn.ModuleList(
            GroupedBlock(c, self.GROUPS) for _ in range(self.N_BLOCKS)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(len(self.FUSION_TAPS) * c, c, kernel_size=1),
            nn.PReLU(c),
        )
        self.tail = nn.Conv2d(c, 3, kernel_size=3, padding=1)
        self.register_buffer("sobel_x", self._SOBEL_X.view(1, 1, 3, 3).clone())
        self.register_buffer("sobel_y", self._SOBEL_Y.view(1, 1, 3, 3).clone())
        self.register_buffer("lap_k", self._LAP.view(1, 1, 3, 3).clone())
        self.register_buffer("gauss_k", self._GAUSS.view(1, 1, 5, 5).clone())
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tail.bias)

    def _fixed_features(self, x_ycbcr: torch.Tensor) -> list[torch.Tensor]:
        """Sobel amplitude / Laplacian / HF from the Y channel (x[:, 0:1])."""
        y = x_ycbcr[:, 0:1]
        gx = F.conv2d(y, self.sobel_x, padding=1)
        gy = F.conv2d(y, self.sobel_y, padding=1)
        sobel = torch.sqrt(gx * gx + gy * gy + 1e-6)
        lap = F.conv2d(y, self.lap_k, padding=1)
        hf = y - F.conv2d(y, self.gauss_k, padding=2)
        return [sobel, lap, hf]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, *self._fixed_features(x)], dim=1)
        stages = [self.head(inp)]
        for block in self.body:
            stages.append(block(stages[-1]))
        fused = self.fusion(torch.cat([stages[t] for t in self.FUSION_TAPS], dim=1))
        return self.tail(fused)


class GF32Denoise(nn.Module):
    """RGB -> YCbCr -> CNN -> + residual -> YCbCr -> RGB -> clamp(0, 1)."""

    def __init__(self, clamp: bool = True) -> None:
        super().__init__()
        self.cnn = GF32DenoiseCNN()
        self.clamp = clamp

    @staticmethod
    def _rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = (b - y) * 0.564 + 0.5
        cr = (r - y) * 0.713 + 0.5
        return torch.cat((y, cb, cr), dim=1)

    @staticmethod
    def _ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
        y, cb, cr = x[:, 0:1], x[:, 1:2] - 0.5, x[:, 2:3] - 0.5
        r = y + 1.403 * cr
        b = y + 1.773 * cb
        g = (y - 0.299 * r - 0.114 * b) / 0.587
        return torch.cat((r, g, b), dim=1)

    def forward_ycbcr(self, x_ycbcr: torch.Tensor) -> torch.Tensor:
        """Unclamped corrected YCbCr (the training loss lives here)."""
        return x_ycbcr + self.cnn(x_ycbcr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        corrected = self._ycbcr_to_rgb(
            self.forward_ycbcr(self._rgb_to_ycbcr(x)))
        return torch.clamp(corrected, 0.0, 1.0) if self.clamp else corrected


def load_gf32_denoise(checkpoint_path: str, clamp: bool = True) -> GF32Denoise:
    """Load ``weights/gf32-denoise.pt`` (``{'model': state_dict, ...}``)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = GF32Denoise(clamp=clamp)
    model.load_state_dict(state)
    model.eval()
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    sr = DF48SR()
    den = GF32Denoise()
    print(f"DF48SR: params={count_params(sr):,} (expect 264,876)")
    print(f"GF32Denoise: params={count_params(den):,} (expect 24,739)")
    assert count_params(sr) == 264_876
    assert count_params(den) == 24_739
    torch.manual_seed(0)
    with torch.no_grad():
        x = torch.rand(1, 3, 64, 64)
        print("DF48SR (1,3,64,64) ->", tuple(sr(x).shape), "(expect (1,3,128,128))")
        print("GF32Denoise (1,3,64,64) ->", tuple(den(x).shape),
              "(expect (1,3,64,64))")
    print("self-checks passed.")
