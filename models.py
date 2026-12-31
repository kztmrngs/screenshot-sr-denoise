"""Clean PyTorch definitions for the released models.

Only finished models are defined here — no experimental variants.

- ``DF48SR``: 2x super-resolution, the df48-mix model. Dense 3x3 CNN,
  C=48 x 12 blocks, fusion taps [0, 6, 12], 6-channel fixed-feature input
  (RGB + Sobel amplitude + Laplacian + HF, all computed on luminance Y).
  264,876 params, 8.637 GFLOP @ 128x128 LR, RF 33 px (LR).
  ``forward(LR [B,3,H,W]) -> SR [B,3,2H,2W]`` (float, unclamped):
  ``out = bicubic_up_2x(LR) + PixelShuffle(2)(CNN(LR))``.
- ``Abc48H48``: 2x super-resolution, weight-shared looped blocks,
  121,030 params, RF 21 px (LR). Two weight sets (bicubic specialist /
  downscale-kernel-robust). ``forward(LR [B,3,H,W]) -> SR [B,3,2H,2W]``
  (float, unclamped).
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


# ---------------------------------------------------------------------------
# abc48-h48: 2x super-resolution, weight-shared looped blocks (121,030 params)
#
# 4 shared blocks executed in the segment order [A] [B C] [B C] [B C] [D]
# (8 executions). Each block: 3x3 spatial conv -> GroupedRMSNorm (4 groups,
# no mean subtraction) -> 1x1 gate/up pair, gate path uses a learned
# shifted-SiLU activation g(z) = sum_i w_i * SiLU(z + d_i) with
# per-execution-step, per-channel (w, d), multiplied by the up path
# (SwiGLU-style), then a 1x1 down projection with a residual connection.
# Between segments the state follows a heavy-ball update
# x_next = x + beta * (x - x_prev) + dt * (h - x) with learned per-segment
# dt in (0, 0.3) and beta in (0, 0.9). Tail: 3x3 conv (48->12) +
# PixelShuffle(2), added to a bicubic upsampling of the input.
#
# Two weight sets share this architecture: abc48-h48-bicubic (trained on
# bicubic-downscaled inputs only) and abc48-h48-kernel (fine-tuned with
# mixed downscale kernels for robustness to how the LR input was produced).
# forward(LR [B,3,H,W] in [0,1]) -> SR [B,3,2H,2W], unclamped.
# ---------------------------------------------------------------------------

ABC48_CHANNELS = 48
ABC48_HIDDEN = 48
ABC48_CORE_LAYERS = 4
ABC48_SEGMENTS = [[0], [1, 2], [1, 2], [1, 2], [3]]
ABC48_NORM_GROUPS = 4

def _shift_common_coeffs(w: torch.Tensor, d: torch.Tensor):
    """Coefficients for the exact common-denominator form of
    g(z) = sum_i w_i * SiLU(z + d_i).

    With s = sigmoid(z) and a_i = exp(d_i):
        g(z) = s * (z * P(s) + Q(s)) / R(s)
    where P, Q are cubic and R is quartic in s.  This needs one
    sigmoid and one division instead of four SiLUs.
    w, d: (..., 4) -> P, Q: (..., 4), R: (..., 5), constant term first.
    """
    a = torch.exp(d)
    b = a - 1.0
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    e1 = b0 + b1 + b2 + b3
    e2 = b0 * b1 + b0 * b2 + b0 * b3 + b1 * b2 + b1 * b3 + b2 * b3
    e3 = b0 * b1 * b2 + b0 * b1 * b3 + b0 * b2 * b3 + b1 * b2 * b3
    e4 = b0 * b1 * b2 * b3
    r = torch.stack([torch.ones_like(e1), e1, e2, e3, e4], dim=-1)
    b_sq = b * b

    def _pq(A: torch.Tensor) -> torch.Tensor:
        p0 = A.sum(-1)
        ab = (A * b).sum(-1)
        ab2 = (A * b_sq).sum(-1)
        ab3 = (A * b_sq * b).sum(-1)
        return torch.stack([
            p0,
            e1 * p0 - ab,
            e2 * p0 - e1 * ab + ab2,
            e3 * p0 - e2 * ab + e1 * ab2 - ab3,
        ], dim=-1)

    wa = w * a
    return _pq(wa), _pq(wa * d), r


def _shifted_silu_common(z: torch.Tensor, w: torch.Tensor,
                         d: torch.Tensor) -> torch.Tensor:
    """sum_i w_i * SiLU(z + d_i), exact common-denominator evaluation.

    z: (B, H, h, w), w/d: (H, 4) for one execution step.
    """
    p, q, r = _shift_common_coeffs(w, d)
    s = torch.sigmoid(z)
    p0, p1, p2, p3 = [p[:, i].view(1, -1, 1, 1) for i in range(4)]
    q0, q1, q2, q3 = [q[:, i].view(1, -1, 1, 1) for i in range(4)]
    r1, r2, r3, r4 = [r[:, i].view(1, -1, 1, 1) for i in range(1, 5)]
    pv = ((p3 * s + p2) * s + p1) * s + p0
    qv = ((q3 * s + q2) * s + q1) * s + q0
    rv = (((r4 * s + r3) * s + r2) * s + r1) * s + 1.0
    return s * (z * pv + qv) / rv


class GroupedRMSNorm(nn.Module):
    """Per-pixel RMS normalization over channel groups.

    The mean is not subtracted, so DC / brightness information is kept.
    """

    def __init__(self, channels: int, groups: int = 4,
                 eps: float = 1e-5) -> None:
        super().__init__()
        assert channels % groups == 0
        self.channels = channels
        self.groups = groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        g = self.groups
        xg = x.view(b, g, c // g, h, w)
        rms = torch.sqrt((xg * xg).mean(dim=2, keepdim=True) + self.eps)
        out = (xg / rms).view(b, c, h, w)
        return out * self.weight.view(1, c, 1, 1)


class LoopedBlock(nn.Module):
    """One core block: spatial 3x3 + norm + 1x1 shifted-SiLU SwiGLU.

    The nonlinearity lives only in the gate path.  ``down`` is
    zero-initialized, so at initialization the block is the identity.
    """

    def __init__(self, channels: int, hidden: int,
                 norm_groups: int = ABC48_NORM_GROUPS) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, kernel_size=3,
                                 padding=1)
        self.gate = nn.Conv2d(channels, hidden, kernel_size=1)
        self.up = nn.Conv2d(channels, hidden, kernel_size=1)
        self.down = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.down.weight)
        self.norm = GroupedRMSNorm(channels, groups=norm_groups)

    def forward(self, x: torch.Tensor, step_params) -> torch.Tensor:
        s = self.norm(self.spatial(x))
        # gate+up fused into one 1x1 conv (C -> 2H); parameters stay
        # registered separately, so checkpoints are unaffected.
        gu = F.conv2d(s,
                      torch.cat([self.gate.weight, self.up.weight]),
                      torch.cat([self.gate.bias, self.up.bias]))
        z, u = gu.chunk(2, dim=1)
        w_step, d_step = step_params
        g = _shifted_silu_common(z, w_step, d_step)
        return x + self.down(g * u)


class Abc48H48(nn.Module):
    """x2 SR: forward(LR [B,3,H,W] in [0,1]) -> [B,3,2H,2W], unclamped."""

    def __init__(self) -> None:
        super().__init__()
        self.channels = ABC48_CHANNELS
        self.hidden = ABC48_HIDDEN
        self.core_layers = ABC48_CORE_LAYERS
        self.segments = ABC48_SEGMENTS
        self.loops = len(ABC48_SEGMENTS)
        self.steps = sum(len(seg) for seg in ABC48_SEGMENTS)
        self.head = nn.Sequential(
            nn.Conv2d(3, ABC48_CHANNELS, kernel_size=3, padding=1),
            nn.PReLU(ABC48_CHANNELS),
        )
        self.body = nn.ModuleList(
            LoopedBlock(ABC48_CHANNELS, ABC48_HIDDEN) for _ in range(ABC48_CORE_LAYERS)
        )
        # Shifted-SiLU parameters, per execution step and channel.
        # Init w = [-1, 9, 9, -1]/16, d = [-0.75, -0.25, 0.25, 0.75]
        # is close to a plain SiLU.
        w_init = torch.tensor([-1.0, 9.0, 9.0, -1.0]) / 16.0
        self.shift_w = nn.Parameter(
            w_init.view(1, 1, 4)
            .expand(self.steps, self.hidden, 4).contiguous())
        offsets = torch.tensor([-0.75, -0.25, 0.25, 0.75])
        self.shift_d = nn.Parameter(
            offsets.view(1, 1, 4)
            .expand(self.steps, self.hidden, 4).contiguous())
        # Heavy-ball coefficients per segment:
        #   dt = 0.3 * sigmoid(dt_logit), beta = 0.9 * sigmoid(beta_logit)
        self.dt_logit = nn.Parameter(
            torch.full((self.loops,), -0.6931471805599453))
        self.beta_logit = nn.Parameter(
            torch.full((self.loops,), -2.0794415416798357))
        self.tail = nn.Conv2d(ABC48_CHANNELS, 12, kernel_size=3, padding=1)
        # Near-zero tail: initial output is approximately bicubic.
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2, mode="bicubic",
                             align_corners=False)
        dt = 0.3 * torch.sigmoid(self.dt_logit)
        beta = 0.9 * torch.sigmoid(self.beta_logit)
        x_cur = self.head(x)
        x_prev = x_cur
        step = 0
        for t, seg in enumerate(self.segments):
            h = x_cur
            for j in seg:
                h = self.body[j](
                    h, (self.shift_w[step], self.shift_d[step]))
                step += 1
            force = h - x_cur
            x_next = x_cur + beta[t] * (x_cur - x_prev) + dt[t] * force
            x_prev, x_cur = x_cur, x_next
        resid = F.pixel_shuffle(self.tail(x_cur), 2)
        return base + resid


def load_abc48_h48(checkpoint_path: str) -> Abc48H48:
    """Load ``weights/abc48-h48-bicubic.pt`` or ``weights/abc48-h48-kernel.pt``
    (plain state_dict, weights only)."""
    model = Abc48H48()
    state = torch.load(checkpoint_path, map_location="cpu",
                       weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    sr = DF48SR()
    abc = Abc48H48()
    den = GF32Denoise()
    print(f"DF48SR: params={count_params(sr):,} (expect 264,876)")
    print(f"Abc48H48: params={count_params(abc):,} (expect 121,030)")
    print(f"GF32Denoise: params={count_params(den):,} (expect 24,739)")
    assert count_params(sr) == 264_876
    assert count_params(abc) == 121_030
    assert count_params(den) == 24_739
    torch.manual_seed(0)
    with torch.no_grad():
        x = torch.rand(1, 3, 64, 64)
        print("DF48SR (1,3,64,64) ->", tuple(sr(x).shape), "(expect (1,3,128,128))")
        print("Abc48H48 (1,3,64,64) ->", tuple(abc(x).shape), "(expect (1,3,128,128))")
        print("GF32Denoise (1,3,64,64) ->", tuple(den(x).shape),
              "(expect (1,3,64,64))")
    print("self-checks passed.")
