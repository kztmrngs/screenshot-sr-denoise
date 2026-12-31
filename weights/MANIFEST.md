# Weights manifest

All files below are copies of the originals (byte-identical — SHA-256
verified after copying). The `.pt` checkpoints contain **model weights
only** (plus `step` / `val_psnr` / `variant` metadata); there is no
optimizer, scheduler, or RNG state in them.

## df48-mix (2x super-resolution)

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `df48-mix.onnx` | 1,071,052 | `98f2e2c835fe1ffff39433cdecb37b482441b23ceb00c1a9dd492a3c10113ecf` |
| `df48-mix.pt` | 1,076,424 | `97148988e7380216a315b929aef252cf67a2319fd5d8c81f844185cfff94a54c` |

* Source `.pt`: `sr10k-v2/runs/mix-df48-50-50-200k/checkpoint_best.pt`
  (step 219,000, mixed val PSNR 36.0988 dB — re-read from the training log,
  `train_log.jsonl`, max at step 219,000).
* Source `.onnx`: `sr10k-v2/sr10k_df48mix.onnx`, exported from that exact
  checkpoint with `sr10k-v2/export_onnx.py` (opset 17, 85 nodes,
  inputs `lr` / outputs `sr`).
* Verified: ONNX vs PyTorch (checkpoint, 128x128 random input) max abs
  diff **1.67e-06**; the cleaned `models.py` `DF48SR` loads the `.pt`
  with `strict=True` (264,876 params) and matches the ONNX to 6.6e-07 on a
  second random input.

## GF32-denoise (JPEG denoiser, Q=45-95)

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `gf32-denoise.onnx` | 147,719 | `bacacc35b0c023b90488252b8b4800a67a7c7586c042965942fc4160da6496b1` |
| `gf32-denoise.webgpu.onnx` | 151,336 | `42b5b8c6f1336d2cb990fcd6d80f2f944615b501a99bcde3201e2b02133e7305` |
| `gf32-denoise.pt` | 111,879 | `bd24abf9dda8ddc53337241b4f5eacfddd4c8d9cdb944a6b913e1e961f46d115` |

* Source `.pt`: `gf32-denoise/runs/full-a/checkpoint_best.pt`
  (step 160,250, train-log val PSNR 40.8764 dB at Q=75).
* Source `.onnx` / `.webgpu.onnx`:
  `gf32-denoise/runs/full-a/gf32_denoise.onnx` and
  `gf32-denoise/runs/full-a/gf32_denoise.webgpu.onnx` (opset 17;
  436 / 476 nodes; inputs `input` / outputs `rgb`). The `.webgpu` file is
  the same weights with PReLU expanded to `Relu(x) - slope * Relu(-x)`
  (no PReLU kernel in ONNX Runtime WebGPU).
* Verified: ONNX vs PyTorch (checkpoint, unclamped model, uniform [0, 1]
  128x128 input) max abs diff **4.77e-07** for both files; the cleaned
  `models.py` `GF32Denoise` loads the `.pt` with `strict=True`
  (24,739 params).

### Provenance warning — do not use the top-level denoise ONNX

`gf32-denoise/gf32_denoise.onnx` (SHA-256
`52bebc8ce3d157ed0a35fd78b37f3d677eda3bbb2a5a9a04a85bc4bd6da98afc`)
and `gf32-denoise/gf32_denoise.webgpu.onnx` (SHA-256
`69726cd80bd43bf65c98aa9173ec470f73de65685ffa7bf2c38d1fde59d1fb8f`)
have the same file sizes as the `runs/full-a/` exports but **different
bytes and different weights**: against `checkpoint_best.pt` they differ
by up to **0.39** (uniform [0, 1] input) / **0.044** (smooth gradient
input), while the `runs/full-a/` exports match to 4.8e-07. The top-level
files are a stale export from an earlier checkpoint and were **not**
used for this release. Only the `runs/full-a/` exports are published here.

## abc48-h48 (2x super-resolution, 121,030 params)

The `.pt` files contain model weights only (plain state_dict; no
optimizer, scheduler, or RNG state).

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `abc48-h48-bicubic.onnx` | 702,124 | `6cf8eb325bf5bf41e836f247537eacb4d094746f399dc191a46f4b4acd8c77dd` |
| `abc48-h48-bicubic.pt` | 498,174 | `6d4a8d9cac66ccd948d049e24a6722dde03db918e8e6b6c8c571f398b8253b6e` |
| `abc48-h48-kernel.onnx` | 702,124 | `93af516a94f51479e0cb38a39cc564ac6611c28e2c456caa534a712145f59af7` |
| `abc48-h48-kernel.pt` | 498,063 | `2ba303e1e07b2a1a70597ecf7335ccb8a5789b6875a133d2038b3cda762c7acf` |

* `abc48-h48-bicubic`: 200k-step final checkpoint, bicubic-downscale
  training only. Mixed32 (UI20 + MC12, centre-512) 38.2384 dB.
* `abc48-h48-kernel`: fine-tuned from the bicubic specialist for 20k
  steps with randomized downscale kernels (bicubic 0.50 / bilinear
  0.25 / Lanczos 0.15 / box 0.10), final checkpoint. Mixed32
  37.7617 dB on bicubic inputs; per-kernel numbers in README.md.
* ONNX exports: opset 17, dynamic H/W, input `input` -> output
  `output`, float32 RGB in [0, 1]. ONNX vs PyTorch max abs diff
  7.7e-07 (kernel variant, 37x53 input). `models.py` `Abc48H48`
  loads both `.pt` files with `strict=True` (121,030 params).

## Distribution

The weight files are binaries and are **not tracked in git**. They are
distributed via GitHub Releases on
`kztmrngs/screenshot-sr-denoise` (Muse's GitHub MCP `push_files` is
UTF-8 text-only and cannot push binary files, so the text files go
through the MCP and the weights go through Releases).
