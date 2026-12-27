# Third-Party Licenses & Notices

This repository (`ltx-rust`) is licensed under the [Apache License 2.0](LICENSE). It incorporates or references the following third-party open-source projects:

## 1. `dgrauet/ltx-2-mlx` (MIT License)
- **Repository**: https://github.com/dgrauet/ltx-2-mlx
- **Usage**:
  - `src/sol_kernels/{ops,tile,attn_body,sum_body}.metal` are adapted from `sparse_attention.py`.
  - Architecture parity reference for the Rust port of the LTX-2.5 transformer, text encoder, video/audio VAEs, and diffusion video decoder.
- **License**:
```text
MIT License

Copyright (c) 2025 dgrauet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Apple MLX (`steel_attention.h`, MIT License)
- **Repository**: https://github.com/ml-explore/mlx
- **Usage**: The flash-attention loop in `src/sol_kernels/tile.metal` and included headers (`mlx/backend/metal/kernels/steel/attn/attn.h`) follow Apple MLX's Steel attention implementation (Copyright Apple Inc., MIT License).

## 3. NVIDIA `NVlabs/Sana` — Sol-Attn (Apache-2.0)
- **Repository**: https://github.com/NVlabs/Sana (`sol-engine` branch)
- **Paper**: arXiv 2607.24027
- **Usage**: Block-sparse centroid-routed self-attention algorithm implemented in `src/sol.rs` and `src/sol_kernels/`.

## 4. `Lightricks/LTX-2` (Apache-2.0 Code / LTX-2 Community License Weights)
- **Repository**: https://github.com/Lightricks/LTX-2
- **Usage**: Model architecture and distilled schedule reference.
- **Note**: Model weights are **not** distributed in this repository and remain subject to the **LTX-2 Community License Agreement**.

## 5. `madebyollin/taehv` (MIT License)
- **Repository**: https://github.com/madebyollin/taehv
- **Usage**: Architecture reference for the optional TAEHV live GIF preview decoder (`src/preview.rs`).

## 6. `NVIDIA/BigVGAN` (MIT License)
- **Repository**: https://github.com/NVIDIA/BigVGAN
- **Usage**: Architecture reference for the BigVGANv2 vocoder (`src/audio_vae.rs`).

## 7. Rust Dependencies (`Cargo.toml`)
- `mlx-rs` (`0.34.0`) — MIT / Apache-2.0
- `serde` (`1`) — MIT / Apache-2.0
- `serde_json` (`1`) — MIT / Apache-2.0
- `anyhow` (`1`) — MIT / Apache-2.0
