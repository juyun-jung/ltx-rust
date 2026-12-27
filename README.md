[English](README.md) | [한국어](README.ko.md)

# ltx-rust

Pure-Rust MLX runtime for **LTX-2.5 Distilled** (video + synchronized stereo audio) on Apple Silicon.

Compiles into a single **~18 MB** native binary with **4 Cargo dependencies** (`mlx-rs`, `serde`, `serde_json`, `anyhow`)—no Python, PyTorch, or `uv` runtime required—and runs `1344×768` video generation including the Diffusion Video Decoder in **~10 GB peak unified memory**.

## Highlights

- **Low unified memory footprint (~10 GB peak at `1344×768`)** — runs BF16 LTX-2.5 Distilled comfortably on 18 GB Macs without swapping.
- **Custom Metal kernels for the Diffusion Video Decoder** (`src/diff_vae_kernels.rs`) — fused 3D Neighborhood Attention, fused QK-Norm + 3D Axial RoPE, fused AdaLN RMSNorm, SwiGLU, and coordinate-locked tile noise (`coord_noise_metal`) instead of falling back to slow eager attention on macOS.
- **`--video-decoder light` (default, `7×7×7` Stage-5 window)** — **2.0× faster** than full `11×11×11` `diffusion` decoding with low peak memory (`9.03 GB` at 49f) and near-identical quality (`PSNR 42.6–47.8 dB`, `SSIM 0.9946–0.9951`, `ΔE < 0.9`).
- **End-to-end streaming pipeline** — layer-by-layer streamed Gemma-4 12B text encoder (`< 4.5 GB`), OS page-cache prefetched BF16 DiT with configurable block residency (`--keep-blocks-s1`, `--keep-blocks-s2`), Stage-2 token-chunked MLP, and opt-in Stage-2 **Sol-Attn** block-sparse Metal kernels (`--sol-tau2`).
- **Built-in utilities** — T2V & I2V, synchronized Audio VAE + BigVGANv2 vocoder, LoRA fusion, TAEHV live GIF preview, lossless PNG frame dump (`--out-dir`), and `--save-latent` / `--decode-latent` for standalone decoder benchmarking.

## Project Status

- **Complete**: `--distilled` 2-stage pipeline (8-step Stage 1 + 3-step Stage 2), T2V / I2V, synchronized audio, LoRA, SoL Stage-2 sparse attention, video decoders (`light`, `diffusion`, `conv`), TAEHV preview, latent save/decode.
- **WIP / Incomplete**: 30-step base model options and the loop sampler are not finished yet.

## Requirements

- macOS on Apple Silicon (M1/M2/M3/M4+)
- Rust toolchain (Edition 2024)
- `ffmpeg` (for MP4 encoding and GIF previews)
- An LTX-2.5 MLX-format model pack (e.g., `dgrauet/ltx-2.5-mlx-q8` or BF16 pack containing `embedded_config.json`, `transformer-distilled.safetensors`, `vae_decoder_av.safetensors`, `vae_decoder_conv.safetensors`, `text_encoder.safetensors`, `connector.safetensors`, etc.)

## Build

```bash
cargo build --release --bin ltx-gen
```

Binary output: `target/release/ltx-gen` (~18 MB).

## Model Resolution (`--model` / `-m`)

Matches the `ltx-2-mlx` convention (weights are always resolved relative to `<model_dir>`, including `<model_dir>/vae_decoder_av.safetensors`):

1. `--model <path>` or `-m <path>` (expands leading `~/`)
2. `LTX_MODEL_DIR` environment variable
3. Default HF repo ID `dgrauet/ltx-2.5-mlx-q8` (looked up in `$HF_HUB_CACHE` / `~/.cache/huggingface/hub/`), falling back to `./ltx-2.5-mlx` if present locally

## Usage Examples

### Image-to-Video (Default Example: `1600×896 · 121f`, `light` decoder)
When `--image` (`-i`) is supplied, `ltx-gen` automatically applies `-n 121 --fps 24 --stage2-start-sigma 0.85 --image-strength 1.0 --no-refine-audio` (explicit flags override them; pass `--refine-audio` to re-enable Stage-2 audio refinement).

```bash
./target/release/ltx-gen \
  --model ~/models/ltx-2.5-mlx \
  --image input.png \
  --prompt "Slow cinematic dolly forward along a quiet rainy Tokyo intersection at twilight..." \
  --keep-blocks-s1 12 --keep-blocks-s2 5 \
  --stage1-steps 5 --sampler-s1 res_2s --sampler-s2 dpmpp_2m \
  -W 1600 -H 896 \
  -o out.mp4
```

### Text-to-Video (`1344×768 · 121f`)
```bash
./target/release/ltx-gen \
  --model ~/models/ltx-2.5-mlx \
  --prompt "Cinematic dusk street shot with crisp neon signs and shallow depth of field" \
  -W 1344 -H 768 -n 121 --fps 24 \
  --euler --stage2-start-sigma 0.35 --sol-tau2 1,1,1 \
  --keep-blocks-s1 10 --keep-blocks-s2 6 \
  -o out.mp4
```

### Image-to-Video with LoRA & lossless PNG frames
```bash
./target/release/ltx-gen \
  --model ~/models/ltx-2.5-mlx \
  --prompt-file prompt.txt \
  --image input.png \
  --keep-blocks-s1 12 --keep-blocks-s2 5 \
  --stage1-steps 5 --sampler-s1 res_2s --sampler-s2 dpmpp_2m \
  -W 1600 -H 896 \
  --lora path/to/lora.safetensors:0.8 \
  --video-decoder light \
  --preview-dir ./preview \
  --out-dir ./frames
```

### Standalone latent save & VAE re-decode
```bash
# Save latent during generation
./target/release/ltx-gen --model ~/models/ltx-2.5-mlx --prompt "..." \
  --save-latent latent.safetensors --no-audio -o out.mp4

# Re-decode with full 11x11x11 diffusion decoder or fast conv decoder
./target/release/ltx-gen --model ~/models/ltx-2.5-mlx \
  --decode-latent latent.safetensors --video-decoder diffusion --out-dir ./frames_diff
```

### Video Decoder Options (`--video-decoder`)
- `light` *(default)*: `vae_decoder_av.safetensors` with Stage-5 `7×7×7` NA3D window.
- `diffusion`: `vae_decoder_av.safetensors` with full trained `11×11×11` NA3D window.
- `conv`: `vae_decoder_conv.safetensors` deterministic 3D Conv VAE (peak VRAM is configurable via `LTX_VAE_TILE` and `LTX_VAE_CHUNK`).

### Tiny VAE (`TAEHV`) Live Preview
When `--preview-dir <dir>` is passed, `ltx-gen` decodes intermediate `x0` latents into animated GIF previews using the optional **`taeltx2_3_mlx.safetensors`** (~22 MB) weight from [`madebyollin/taehv`](https://github.com/madebyollin/taehv) (**MIT License**).

- **Not bundled in this repo** — download/place `taeltx2_3_mlx.safetensors` separately. If the file is missing, generation proceeds normally without previews.
- **Lookup order**:
  1. `LTX_PREVIEW_TAE` environment variable
  2. `./taeltx2_3_mlx.safetensors`
  3. `<ltx-rust>/taeltx2_3_mlx.safetensors`
  4. `~/models/ltx-2.5-mlx/taeltx2_3_mlx.safetensors`
  5. `~/ltx-2.5-mlx/taeltx2_3_mlx.safetensors`

### Tiling & Memory Tuning
All peak memory figures depend on block residency and VAE tiling settings. Lower tile/chunk sizes reduce peak VRAM at the cost of extra tiles and slightly longer decode time.

| Setting | Default | Range | Description |
|---|---|---:|---|
| `LTX_VAE_TILE` | `24` | `8–64` | `conv` VAE spatial tile size in latents (`24` = `768×768 px`, 2-latent / 64 px overlap) |
| `LTX_VAE_CHUNK` | `4` | `3–8` | `conv` VAE temporal chunk size in latents (2-latent crossfade overlap) |
| `LTX_DIFF_VAE_TILE_S4` | `200` | `32–224` | `light`/`diffusion` Stage-4 spatial tile (`1 cell = 8 px`; `200` fits `1600×896` in 1 tile) |
| `LTX_DIFF_VAE_TILE_T4` | `23` / `18` | `6–64` | `light`/`diffusion` Stage-4 temporal tile (`23` for `≤1344×768`, `18` for `1600×896`) |
| `--keep-blocks-s1` | `10` | `0–48` | Resident BF16 DiT blocks in Stage 1 (~0.73 GB/block BF16, ~0.42 GB Q8) |
| `--keep-blocks-s2` | `6` | `0–48` | Resident BF16 DiT blocks in Stage 2 |
| `--chunk-tokens` | `4096` | — | Stage-2 FeedForward token chunking threshold (reduces MLP peak VRAM) |

Example for tighter memory on `conv` or `light` decode:
```bash
LTX_VAE_TILE=16 LTX_VAE_CHUNK=3 ./target/release/ltx-gen --video-decoder conv ...
LTX_DIFF_VAE_TILE_S4=128 LTX_DIFF_VAE_TILE_T4=16 ./target/release/ltx-gen --video-decoder light ...
```

### Key CLI Flags
| Flag | Description |
|---|---|
| `-h`, `--help` | Print CLI options and tiling environment variables |
| `--model`, `-m` | Local model directory or cached HF repo ID |
| `--prompt`, `--prompt-file` | Text prompt or file path (if omitted, automatically reads `./prompt.txt` or `<ltx-rust>/prompt.txt`) |
| `--cond`, `--neg-cond` | Pre-encoded conditioning safetensors |
| `--rebuild-neg <txt>` | Encode a negative prompt `.txt` into `<model_dir>/neg_prompt.safetensors` (or `--neg-cond` path) with `source_text` metadata; reuses it directly on subsequent runs |
| `--image`, `-i`, `--image-strength` | I2V frame-0 anchor image and strength |
| `-W`, `-H`, `-n`, `--fps` | Resolution (multiple of 64 for 2-stage / 32 for 1-stage), frame count (`8k+1`), and FPS |
| `--seed`, `--same-seed-s2` | RNG seed and optional Stage-2 seed lock |
| `--euler`, `--sampler`, `--sampler-s1`, `--sampler-s2` | `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_sde`, `res_2s` |
| `--stage2-start-sigma`, `--one-stage` | Stage-2 refine start sigma or 1-stage mode |
| `--keep-blocks-s1`, `--keep-blocks-s2` | Resident BF16 DiT blocks (defaults: `10`, `6`) |
| `--chunk-tokens` | Stage-2 FeedForward token chunk size (default: `4096`) |
| `--sol-tau1`, `--sol-tau2`, `--sol-min-tokens` | Opt-in Sol-Attn block-sparse routing thresholds |
| `--lora <path>[:strength]` | Repeatable LoRA fusion (supports Dense & affine Q8/Q4) |
| `--video-decoder light\|diffusion\|conv` | Video VAE decoder mode (default: `light`) |
| `--no-audio`, `--no-refine-audio`, `--refine-audio`, `--audio-norm-db` | Audio decoding and peak normalization (I2V defaults to `--no-refine-audio`; pass `--refine-audio` to override) |
| `--preview-dir`, `--out-dir`, `-o` | Live TAEHV GIF preview, PNG frame dump, or MP4 output |
| `--save-latent`, `--decode-latent` | Save/load Stage-2 video latent safetensors |

## Measured Benchmarks (Apple M3 Pro, 18 GB Unified Memory)

*All measured timings and memory figures below were recorded on **Apple M3 Pro with 18 GB unified memory**.*

### Full End-to-End I2V Run (`1600×896 · 121f @ 24fps`, `light` decoder)
Command flags: `--keep-blocks-s1 12 --keep-blocks-s2 5 --stage1-steps 5 --sampler-s1 res_2s --sampler-s2 dpmpp_2m -W 1600 -H 896 -n 121 --fps 24 --stage2-start-sigma 0.85 --image-strength 1.0 --no-refine-audio`.  
Measured **exclusively on the `ltx-gen` process** (excludes IDE/other apps): **2,197 samples @ 0.5s**.

| Stage | Elapsed | MLX Active | MLX Peak (cumulative) | OS RSS Avg | OS RSS Peak |
|---|---:|---:|---:|---:|---:|
| Text Encoder (Gemma-4 12B 48L streamed) | `8.1s` | — | — | `1.20 GB` | `2.95 GB` |
| I2V Frame-0 Encode (`VideoEncoder`) | `1.3s` | — | — | `0.63 GB` | `0.90 GB` |
| Stage 1 DiT (`res_2s`, 5 steps, `keep=12`) | `340.7s` | `10.22 GB` | `12.57 GB` | `1.65 GB` | `6.77 GB` |
| Spatial 2× Upsampler | `~3.4s` | — | — | — | — |
| Stage 2 DiT (`dpmpp_2m`, 3 steps, `keep=5`, `σ=0.85`) | `606.1s` | `4.83 GB` | `13.22 GB` | `1.17 GB` | `1.56 GB` |
| Video VAE — `light` (`7×7×7`, 5 clips) | `161.6s` | `1.59–2.10 GB` | `13.22 GB` | `1.43 GB` | `2.42 GB` |
| Audio VAE + BigVGANv2 (48 kHz stereo) | `2.1s` | — | `13.22 GB` | `1.95 GB` | `2.39 GB` |
| **Total (`1600×896 · 121f`, 5.04s clip)** | **`1125.2s (18m 45s)`** | **`6.02 GB` (time-weighted avg)** | **`13.22 GB`** | **`1.36 GB`** | **`6.77 GB`** |

> On Apple Silicon, Metal GPU buffers are accounted in MLX `active`/`peak` (not `ps` RSS). Even at `1600×896 × 121f`, real unified memory peaks at **`13.22 GB`**, fitting within 18 GB Macs.

### Estimated Q8 (`ltx-2.5-mlx-q8`) Savings (`1600×896 · 121f`)
*Analytical estimate derived from the measured BF16 run above (not yet benchmarked on an actual Q8 pack). Assumes `transformer-distilled.safetensors` is quantized to Q8 `group_size=64` (~38.0 GB → ~20.2 GB, ~0.42 GB/block); `text_encoder`, Video VAE (`light`), and Audio VAE remain unchanged.*

| Metric | BF16 (Measured) | Q8 (Estimated) | Expected Change |
|---|---:|---:|---|
| Stage 1 Active / Peak (`keep=12`) | `10.22 GB` / `12.57 GB` | `~5.7–6.2 GB` / `~8.0–8.6 GB` | **~4.0–4.5 GB lower** |
| Stage 2 Active / Peak (`keep=5`) | `4.83 GB` / `13.22 GB` | `~2.9–3.2 GB` / `~11.0–11.5 GB` | **~1.7–2.2 GB lower** (activations stay BF16) |
| Stage 1 Time (`res_2s`, 5 steps) | `340.7s` | `~255–290s` | **~15–25% faster** |
| Stage 2 Time (`dpmpp_2m`, 3 steps) | `606.1s` | `~545–605s` | **~0–10% faster** (attention-bound) |
| Text / I2V / VAE `light` / Audio | `~173s` | `~173s` | Unchanged |
| **Total Time** | **`1125.2s (18m 45s)`** | **`~975–1070s (16m 15s–17m 50s)`** | **~5–13% faster overall** |

> The main benefit of Q8 is **memory headroom** rather than raw speed—saving ~4.5 GB in Stage 1 and ~2 GB at peak allows higher `--keep-blocks` values or running comfortably on 16 GB Macs.

### Per-Stage Peak Unified Memory (`1344×768`, Distilled 8+3 steps, `--keep-blocks-s1 10 --keep-blocks-s2 6`)
| Stage | Peak Memory | Notes |
|---|---:|---|
| Gemma-4 12B Text Encoder (48L streamed) | `< 4.5 GB` | Streamed 1 layer at a time |
| Stage 1 DiT (8 steps, half-res) | `9.79 GB` | Active `8.62 GB` |
| Stage 2 DiT (3 steps, full-res + SoL) | `10.01 GB` | Active `5.58 GB`, chunked MLP |
| Video VAE — `light` (`7×7×7`, default) | `9.03 GB` | 49f decode |
| Video VAE — `diffusion` (`11×11×11`) | `9.20 GB` | 49f decode |
| Video VAE — `conv` | Variable (tiling) | Controlled by `LTX_VAE_TILE` / `LTX_VAE_CHUNK` |

### Video Decoder Quality & Speed vs `diffusion (11×11×11)` (`1344×768`, lossless PNG)
*`conv` peak RAM depends on `LTX_VAE_TILE` / `LTX_VAE_CHUNK` (see [Tiling & Memory Tuning](#tiling--memory-tuning)); timings below used the default `LTX_VAE_TILE=24, LTX_VAE_CHUNK=4`.*

| Scene | Mode | Time (Speedup) | Peak RAM | PSNR (dB) | SSIM | Lab ΔE |
|---|---|---:|---:|---:|---:|---:|
| Photo portrait (49f) | `diffusion` (`11×11×11`) | 89.58s (1.00×) | 9.20 GB | Ref | 1.0000 | 0.00 |
| Photo portrait (49f) | **`light` (`7×7×7`)** | **44.10s (2.03×)** | **9.03 GB** | **47.80** | **0.9946** | **0.75** |
| Photo portrait (49f) | `conv` | 21.06s (4.25×) | Variable (tiling) | 38.26 | 0.9778 | 1.72 |
| Anime close-up (49f) | `diffusion` (`11×11×11`) | 89.42s (1.00×) | 9.20 GB | Ref | 1.0000 | 0.00 |
| Anime close-up (49f) | **`light` (`7×7×7`)** | **44.07s (2.03×)** | **9.03 GB** | **45.45** | **0.9949** | **0.76** |
| Anime close-up (49f) | `conv` | 21.08s (4.24×) | Variable (tiling) | 35.54 | 0.9740 | 1.97 |
| Street/neon signs (25f) | `diffusion` (`11×11×11`) | 40.54s (1.00×) | 5.17 GB | Ref | 1.0000 | 0.00 |
| Street/neon signs (25f) | **`light` (`7×7×7`)** | **20.58s (1.97×)** | **5.08 GB** | **42.60** | **0.9951** | **0.89** |
| Street/neon signs (25f) | `conv` | 7.83s (5.18×) | Variable (tiling) | 34.39 | 0.9813 | 2.00 |

## License & Acknowledgments

- Source code in this repository is licensed under the [Apache License 2.0](LICENSE).
- Third-party notices and adapted Metal kernel attributions (`dgrauet/ltx-2-mlx`, Apple MLX, `NVlabs/Sana`, `Lightricks/LTX-2`, `madebyollin/taehv`, `NVIDIA/BigVGAN`) are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Model weights are not included** and are governed by the **LTX-2 Community License Agreement**.
