"""Minimal inference CLI for screenshot-sr-denoise (ONNX Runtime only).

No PyTorch needed at inference time — the ``.onnx`` weights are enough.

Super-resolution (2x)::

    python infer.py --task sr --model weights/df48-mix.onnx \\
        --input screenshot.png --output screenshot_2x.png

    # abc48-h48 (121K params): pick the weights by how the LR input was
    # downscaled -- bicubic specialist if you know it was bicubic,
    # kernel-robust variant if you don't (see README.md)
    python infer.py --task sr --model weights/abc48-h48-bicubic.onnx \\
        --input screenshot.png --output screenshot_2x.png
    python infer.py --task sr --model weights/abc48-h48-kernel.onnx \\
        --input screenshot.png --output screenshot_2x.png

JPEG denoise (same size out)::

    python infer.py --task denoise --model weights/gf32-denoise.onnx \\
        --input photo.jpg --output photo_denoised.png --quality 75

Notes
-----
* ``--quality`` is informational: it records the JPEG quality the input was
  saved at. The denoise model itself just takes the JPEG-decoded image
  as-is. The model was trained on JPEG qualities 45-95 only, so values
  outside that range print a warning (inference still runs).
* SR input is used as-is; it is NOT re-compressed as JPEG, and no
  pre-denoising is applied. For abc48-h48 the downscale kernel matters:
  the bicubic specialist drops sharply on bilinear/box-downscaled input,
  while the kernel variant trades ~0.5 dB on bicubic inputs for much
  flatter behavior across kernels (numbers in README.md). If the input
  is a JPEG screenshot, run the denoise task first and feed its output to the SR task.
* ``--tile`` runs tiled inference for large images (tile size is in input
  pixels, e.g. ``--tile 256``). Tiles overlap by ``--overlap`` input pixels
  (default 16) and are feather-blended in output space, following the
  tiling in the browser demo (``sr-web/app.js``). ``--tile 0`` (default)
  runs the whole image in one pass.
* Outputs are clamped to [0, 1] and saved as PNG.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCALE = {"sr": 2, "denoise": 1}


def load_image(path: Path) -> np.ndarray:
    """Load an image as float32 RGB HWC in [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def save_image(arr: np.ndarray, path: Path) -> None:
    """Save a float32 RGB HWC array in [0, 1] as a PNG."""
    img = Image.fromarray(
        (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    img.save(path)


def tile_starts(n: int, tile: int, overlap: int) -> list[int]:
    """Tile start positions; the last tile is anchored at ``n - tile``.

    Same rule as the browser demo: step ``tile - overlap``, plus a final
    tile flush with the far edge (deduped).
    """
    step = tile - overlap
    starts = []
    v = 0
    while v + tile < n:
        starts.append(v)
        v += step
    starts.append(max(0, n - tile))
    return sorted(set(starts))


def run_session(session, input_name: str, tile: np.ndarray) -> np.ndarray:
    """Run one NCHW float32 tile; returns the output as HWC float32."""
    x = np.ascontiguousarray(tile.transpose(2, 0, 1))[None]
    out = session.run(None, {input_name: x})[0]
    return np.ascontiguousarray(out[0].transpose(1, 2, 0))


def run_whole(session, input_name: str, img: np.ndarray) -> np.ndarray:
    return np.clip(run_session(session, input_name, img), 0.0, 1.0)


def run_tiled(session, input_name: str, img: np.ndarray,
              task: str, tile: int, overlap: int) -> np.ndarray:
    """Tiled inference with feather blending in output space.

    Edge tiles are padded by edge replication to the full tile size (the
    model's bicubic base clamps at borders, so zeros would pull the edge
    towards black); only the valid region of each output tile is blended.
    """
    h, w, _ = img.shape
    scale = SCALE[task]
    oh, ow = h * scale, w * scale
    acc = np.zeros((oh, ow, 3), dtype=np.float64)
    wsum = np.zeros((oh, ow), dtype=np.float64)
    hov = overlap * scale  # feather width, in output pixels
    xs = tile_starts(w, tile, overlap)
    ys = tile_starts(h, tile, overlap)
    for y0 in ys:
        for x0 in xs:
            y1 = min(h, y0 + tile)
            x1 = min(w, x0 + tile)
            th, tw = y1 - y0, x1 - x0
            # Edge-replicate pad to the full tile size.
            tile_in = np.empty((tile, tile, 3), dtype=np.float32)
            tile_in[:th, :tw] = img[y0:y1, x0:x1]
            if th < tile:
                tile_in[th:, :tw] = tile_in[th - 1:th, :tw]
            if tw < tile:
                tile_in[:, tw:] = tile_in[:, tw - 1:tw]
            out_tile = run_session(session, input_name, tile_in)
            # Keep only the valid (unpadded) region.
            oh_t, ow_t = th * scale, tw * scale
            out_tile = out_tile[:oh_t, :ow_t]
            # Feather weights: 0 at a seam edge, 1 in the tile interior.
            wy = np.ones(oh_t, dtype=np.float64)
            wx = np.ones(ow_t, dtype=np.float64)
            if y0 > 0:
                wy[:hov] = np.arange(hov, dtype=np.float64) / hov
            if y1 < h:
                wy[-hov:] = np.minimum(
                    wy[-hov:], (hov - 1 - np.arange(hov, dtype=np.float64)) / hov)
            if x0 > 0:
                wx[:hov] = np.arange(hov, dtype=np.float64) / hov
            if x1 < w:
                wx[-hov:] = np.minimum(
                    wx[-hov:], (hov - 1 - np.arange(hov, dtype=np.float64)) / hov)
            wgt = wy[:, None] * wx[None, :]
            oy0, ox0 = y0 * scale, x0 * scale
            acc[oy0:oy0 + oh_t, ox0:ox0 + ow_t] += out_tile * wgt[..., None]
            wsum[oy0:oy0 + oh_t, ox0:ox0 + ow_t] += wgt
    return np.clip(acc / np.maximum(wsum, 1e-12)[..., None], 0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["sr", "denoise"], required=True,
                    help="sr: 2x super-resolution; denoise: JPEG denoise (1x)")
    ap.add_argument("--model", type=Path, required=True,
                    help="ONNX weight file, e.g. weights/df48-mix.onnx")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=0,
                    help="input tile size in px (0 = whole image, e.g. 256)")
    ap.add_argument("--overlap", type=int, default=16,
                    help="tile overlap in input px (default 16)")
    ap.add_argument("--quality", type=int, default=75,
                    help="denoise only: JPEG quality of the input "
                         "(informational; trained range is 45-95)")
    args = ap.parse_args(argv)

    if args.task == "denoise" and not 45 <= args.quality <= 95:
        print(f"warning: --quality {args.quality} is outside the trained "
              f"range 45-95; results may be worse.", file=sys.stderr)
    if args.tile < 0 or (args.tile and args.tile <= args.overlap):
        ap.error("--tile must be 0 or larger than --overlap")

    import onnxruntime as ort

    img = load_image(args.input)
    session = ort.InferenceSession(str(args.model),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    if args.tile:
        out = run_tiled(session, input_name, img, args.task,
                        args.tile, args.overlap)
    else:
        out = run_whole(session, input_name, img)
    save_image(out, args.output)
    print(f"{args.task}: {args.input} {img.shape[1]}x{img.shape[0]} "
          f"-> {args.output} {out.shape[1]}x{out.shape[0]} "
          f"(model: {args.model})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
