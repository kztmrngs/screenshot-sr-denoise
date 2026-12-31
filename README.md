# screenshot-sr-denoise

Fast, tiny CNNs for **screenshot super-resolution (2x)** and **JPEG denoising**,
trained from scratch on synthetic UI screenshots. Both models are small enough
to run in a browser via ONNX Runtime WebGPU/WASM, and fast enough to run on a
CPU with plain ONNX Runtime.

* **`df48-mix`** — 2x super-resolution, specialised for screenshots (UI text,
  thin lines, flat areas). 265K params.
* **`GF32-denoise`** — JPEG denoiser (same-size in/out). 25K params.
* **`abc48-h48`** — 2x super-resolution with weight-shared looped blocks.
  121K params, in two variants: a bicubic-input specialist and a
  downscale-kernel-robust variant.

There is no 4x model and no general-purpose photo upscaler here — see
[Limitations](#limitations).

## Models

| Model | Task | Params | FLOPs @ 128x128 | Receptive field | Training |
|---|---|---|---|---|---|
| df48-mix | 2x SR | 264,876 | 8.637 GFLOP (LR) | 33 px (LR) | 220,000 steps, best ckpt @ 219,000 |
| abc48-h48-bicubic / -kernel | 2x SR | 121,030 | 7.485 GFLOP (LR) | 21 px (LR) | 200,000 steps (+20,000 kernel FT) |
| GF32-denoise | JPEG denoise (1x) | 24,739 | 0.791 GFLOP | 25 px | 218,000 steps, best ckpt @ 160,250 |

### df48-mix — 2x super-resolution

Dense 3x3 CNN, C=48 x 12 blocks, fusion taps [0, 6, 12]. The input is
6 channels: RGB plus three fixed (0-param) features computed on luminance Y
— Sobel amplitude, Laplacian, and high-frequency (Y minus Gaussian 5x5).
Output is `bicubic_up_2x(LR) + PixelShuffle(2)(CNN(LR))`, so an untrained
model is approximately bicubic. Loss: RGB L1.

Validation PSNR (centre 512x512 crops, LR = bicubic 1/2 downscale):

| Set | n | df48-mix | Bicubic | Delta |
|---|---:|---:|---:|---:|
| Mixed val (UI + Minecraft) | 32 | **36.10 dB** @ 219,000 | — | — |
| UI val | 20 | **38.51 dB** | 32.00 | +6.51 |
| Minecraft val | 12 | **36.56 dB** | 34.70 | +1.86 |
| UFO (real photo, 440x440 region) | 1 | **29.45 dB** | 28.22 | +1.23 |
| clean.png (256x256, 128 -> 2x) | 1 | **23.60 dB** | 20.56 | +3.04 |

The mixed-val number is the training log's best validation PSNR
(36.0988 dB @ step 219,000; final step 220,000: 36.09 dB). The split numbers
were re-measured from the published checkpoint.

### abc48-h48 — 2x super-resolution (121K params)

Weight-shared looped architecture: 4 shared blocks executed 8 times in the
order `[A] [B C] [B C] [B C] [D]`, with a learned shifted-SiLU activation
(`g(z) = Σ wᵢ·SiLU(z + dᵢ)`) in a SwiGLU-style gate, GroupedRMSNorm, and a
heavy-ball state update between segments. Output is
`bicubic_up_2x(LR) + PixelShuffle(2)(CNN(LR))`, loss RGB L1. At 121,030
params it scores ahead of a 1,037,292-parameter model from the same project
(df96, mixed32 38.0664) on the internal sets below.

Two weight sets share the architecture and differ only in what kind of
low-resolution input they were trained on:

| Weights | Trained on LR produced by | Use when |
|---|---|---|
| `abc48-h48-bicubic` | bicubic downscale only | you control the downscale and it is bicubic |
| `abc48-h48-kernel` | bicubic / bilinear / Lanczos / box mix | you don't know how the LR image was produced |

This choice matters more than it might look: the bicubic specialist is
sharply sensitive to the downscale kernel. On one 1920×1080 UI test image
(downscaled to 960×540, then upscaled back; RGB PSNR):

| LR produced by | `abc48-h48-bicubic` | `abc48-h48-kernel` |
|---|---:|---:|
| bicubic | **36.4740** | 35.5136 |
| Lanczos | **35.8694** | 35.5261 |
| bilinear | 31.8149 | **33.2612** |
| box | 27.2761 | **27.4939** |
| nearest | 22.3635 | **22.8134** |

(Plain bicubic upscaling of the same inputs scores 25.65–26.24 dB.)

Validation PSNR (centre 512x512 crops, bicubic LR):

| Set | n | `abc48-h48-bicubic` | `abc48-h48-kernel` |
|---|---:|---:|---:|
| UI val | 20 | **38.9817** | 38.4017 |
| Minecraft val | 12 | **36.9994** | 36.6949 |
| Mixed val (UI + Minecraft) | 32 | **38.2384** | 37.7617 |

Per-kernel mixed32 (HR centre-512 crops downscaled ×0.5 with each kernel;
absolute values use a different protocol from the table above, compare
within the table):

| LR produced by | `abc48-h48-bicubic` | `abc48-h48-kernel` |
|---|---:|---:|
| bicubic | **40.0157** | 39.4662 |
| Lanczos | **38.7040** | 38.6945 |
| bilinear | 36.6542 | **38.1785** |
| box | 35.0600 | **35.9412** |

So the kernel variant trades about 0.5 dB on bicubic inputs for +1.5 dB on
bilinear and +0.9 dB on box inputs. Box and nearest downscaling destroy
subpixel phase information: the kernel variant degrades more gracefully
there, but neither model recovers what was lost. Very dense small text can
occasionally gain false strokes; check text-heavy outputs before trusting
them.

### GF32-denoise — JPEG denoiser

Grouped 3x3 CNN, C=32 x 8 blocks (g=4), fusion taps [0, 4, 8], with the same
fixed Sobel/Laplacian/HF features computed on the Y channel. The network
operates in YCbCr space: `RGB -> YCbCr -> CNN -> + residual -> RGB`,
clamped to [0, 1]. Loss: unweighted L1 in YCbCr. Trained on JPEG qualities
**Q=45-95 only**.

Validation PSNR (n=20, centre 512x512 crops, JPEG inputs made on the fly
with Pillow defaults):

| JPEG quality | GF32-denoise | JPEG input | Delta |
|---:|---:|---:|---:|
| Q=45 | **38.30 dB** (edge 29.32 / flat 43.47) | 34.96 | +3.34 |
| Q=75 | **40.88 dB** (edge 31.61 / flat 48.07) | 37.06 | +3.81 |
| Q=95 | **43.04 dB** (edge 33.29 / flat 52.05) | 39.23 | +3.80 |

"Edge"/"flat" split the error by local gradient magnitude on the clean
image, the same split used for the SR table. The training log's best
validation PSNR (Q=75) is 40.88 dB @ step 160,250.

## Quick start

```bash
pip install -r requirements.txt   # onnxruntime, pillow, numpy (Python 3.10+)
```

Super-resolution (2x):

```bash
python infer.py --task sr --model weights/df48-mix.onnx \
    --input screenshot.png --output screenshot_2x.png
```

abc48-h48 (pick the weights by how the LR input was downscaled):

```bash
python infer.py --task sr --model weights/abc48-h48-bicubic.onnx \
    --input screenshot.png --output screenshot_2x.png
python infer.py --task sr --model weights/abc48-h48-kernel.onnx \
    --input screenshot.png --output screenshot_2x.png
```

JPEG denoise (same size out; `--quality` is the JPEG quality the input was
saved at, informational only — the model just takes the image as-is):

```bash
python infer.py --task denoise --model weights/gf32-denoise.onnx \
    --input photo.jpg --output photo_denoised.png --quality 75
```

Large images — tiled inference (tile size in input pixels, overlap 16,
feather-blended the same way as the browser demo):

```bash
python infer.py --task sr --model weights/df48-mix.onnx \
    --input big.png --output big_2x.png --tile 256 --overlap 16
```

Notes:

* The SR input is used as-is. It is **not** re-compressed as JPEG, and no
  pre-denoising is applied. For a JPEG screenshot, run the denoise task
  first and feed its output to the SR task.
* The denoise ONNX files are exported with `clamp=False` (the output is
  unclamped); `infer.py` clamps to [0, 1] before saving. If you use the
  ONNX files directly, clamp the output yourself.
* The PyTorch definitions are in `models.py`
  (`load_df48_sr("weights/df48-mix.pt")`,
  `load_abc48_h48("weights/abc48-h48-bicubic.pt")`,
  `load_gf32_denoise("weights/gf32-denoise.pt")`); they are only needed for
  training/fine-tuning, not for inference.

## Weights

| File | What it is |
|---|---|
| `weights/df48-mix.onnx` (1,071,052 B) | df48-mix, ONNX opset 17, `lr` -> `sr` |
| `weights/df48-mix.pt` (1,076,424 B) | df48-mix, PyTorch checkpoint (model weights only) |
| `weights/abc48-h48-bicubic.onnx` (702,124 B) | abc48-h48 bicubic specialist, ONNX opset 17, `input` -> `output` |
| `weights/abc48-h48-bicubic.pt` (498,174 B) | abc48-h48 bicubic specialist, PyTorch weights only |
| `weights/abc48-h48-kernel.onnx` (702,124 B) | abc48-h48 kernel-robust variant, ONNX opset 17, `input` -> `output` |
| `weights/abc48-h48-kernel.pt` (498,063 B) | abc48-h48 kernel-robust variant, PyTorch weights only |
| `weights/gf32-denoise.onnx` (147,719 B) | GF32-denoise, ONNX opset 17, `input` -> `rgb` |
| `weights/gf32-denoise.webgpu.onnx` (151,336 B) | Same weights, PReLU expanded for WebGPU (no PReLU kernel) |
| `weights/gf32-denoise.pt` (111,879 B) | GF32-denoise, PyTorch checkpoint (model weights only) |

See [`weights/MANIFEST.md`](weights/MANIFEST.md) for source paths, SHA-256
hashes, and provenance. The `.pt` checkpoints contain model weights only
(no optimizer state). ONNX vs PyTorch max abs diff on a 128x128 input:
df48-mix 1.7e-06, GF32-denoise 4.8e-07 (against the unclamped model).

> The weight files are distributed via GitHub Releases (see the Releases
> page), not tracked in git, because they are binaries.

## Training data

**df48-mix (SR).** 50:50 mix, 492 training images: 246 synthetic UI
screenshots (procedurally generated HTML UI, rendered with Chromium) + 246
Minecraft screenshots (vanilla + shader, 1920x1080 mostly). Validation:
20 UI + 12 Minecraft images. LR is made by downsampling with a kernel
chosen at random per patch from BICUBIC / BILINEAR / LANCZOS / BOX; no
Gaussian blur (`--blur-max 0.0`) and no JPEG in SR training. WSD schedule
(warmup 500, stable to 140k, linear decay 140k -> 220k), batch 8, patch 48,
Adam lr 1e-3, seed 0.

**abc48-h48.** Generated screenshot-like images (UI-heavy, with game
captures; 75:25 mix), LR = HR downscaled ×0.5, real screenshots held out
for validation only. Bicubic specialist: 200k steps, batch 8, 64×64 LR
patches, RGB L1, WSD schedule with decay over the final third, bicubic
downscale only. Kernel variant: fine-tuned from the specialist for 20k
steps (patch 48, cosine LR from 2e-4) with the downscale kernel randomized
per sample (bicubic 0.50 / bilinear 0.25 / Lanczos 0.15 / box 0.10). No
JPEG/noise degradation: clean-input SR, not a denoiser.

**GF32-denoise.** Clean HR PNGs only (the same synthetic UI set); JPEG
inputs are generated on the fly with Pillow at a uniform random quality
Q=45-95 per sample (Pillow's default 4:2:0 subsampling). Cosine schedule,
Adam lr 1e-3, 218,000 steps, seed 0.

## Limitations

* **Real photos are not the strong point.** On the UFO real-photo test the
  SR model scores 29.45 dB vs bicubic's 28.22 dB — better than bicubic, but
  far below its 38.51 dB on UI screenshots. The model learned a strong
  ClearType-subpixel-fringe prior from synthetic UI data, and it applies
  that prior to natural textures too, sometimes sharpening tints into
  fringe-like errors. Do not expect waifu2x/cunet-level generality on
  photos; mixing natural texture into the training data is the known fix
  and is work in progress.
* **The denoiser is JPEG-only, Q=45-95.** It was never trained on other
  noise (Gaussian, sensor noise, q<45), and quality outside 45-95 is
  out of distribution. It also does not upscale — it is a 1x denoiser.
* **abc48-h48 is clean-input only, and kernel-sensitive.** JPEG-artifacted
  or noisy input is out of distribution. The bicubic specialist expects
  bicubic-downscaled input; for unknown pipelines use the kernel variant
  (see its table above). Trained mostly on screenshot/UI/game content;
  natural-photo performance is not the target and not measured here.
* **SR is 2x only.** There is no 4x model; chaining 2x twice has not been
  evaluated.
* Both models are plain dense/grouped CNNs with no attention and no
  generative component: they cannot invent detail that is not in the
  input, and they will not beat large diffusion/transformer upscalers on
  open-domain photos. Their advantage is size and speed.

## License

MIT. See `LICENSE`.

## Development note

These models were developed by kztmrngs in collaboration with Muse,
Meta's AI assistant. Architecture design, training code, evaluation,
and documentation were built together; training runs and final
decisions were by the author.
