[English](README.md) | [한국어](README.ko.md)

# ltx-rust

Apple Silicon에서 **LTX-2.5 Distilled** (비디오 + 동기 스테레오 오디오)를 실행하기 위한 순수 Rust MLX 런타임입니다.

Python·PyTorch·`uv` 없이 **4개의 Cargo 의존성**(`mlx-rs`, `serde`, `serde_json`, `anyhow`)만으로 약 **18 MB 단일 바이너리**로 빌드되며, `1344×768` 해상도에서 확산 비디오 디코더(Diffusion Video Decoder)까지 포함해 **약 10 GB 피크 통합 메모리**로 동작합니다.

## 주요 장점

- **낮은 메모리 사용량 (`1344×768` 기준 피크 ~10 GB)** — BF16 LTX-2.5 Distilled를 18 GB Mac에서도 스왑 없이 안정적으로 실행할 수 있습니다.
- **확산 비디오 디코더 전용 커스텀 Metal 커널** ([`src/diff_vae_kernels.rs`](src/diff_vae_kernels.rs)) — macOS에서 느린 eager fallback 대신 fused 3D Neighborhood Attention, fused QK-Norm + 3D Axial RoPE, AdaLN RMSNorm, SwiGLU, 좌표 고정 타일 노이즈(`coord_noise_metal`)를 직접 Metal로 실행합니다.
- **`--video-decoder light` (기본값, Stage-5 `7×7×7` 윈도우)** — 원본 `diffusion` (`11×11×11`) 대비 **2.0배 가속**, 낮은 피크 메모리(`9.03 GB` @ 49f), 그리고 육안으로 거의 구별되지 않는 화질(`PSNR 42.6~47.8 dB`, `SSIM 0.9946~0.9951`, `ΔE < 0.9`)을 제공합니다.
- **전 단계 스트리밍 파이프라인** — Gemma-4 12B 48L 1층 단위 스트리밍(`< 4.5 GB`), OS 페이지 캐시 prefetch 기반 BF16 DiT + 상주 블록 제어(`--keep-blocks-s1`, `--keep-blocks-s2`), Stage-2 토큰 청킹 MLP, Stage-2 **Sol-Attn** 블록 희소 Metal 커널(`--sol-tau2`)을 내장했습니다.
- **실용 유틸리티 통합** — T2V/I2V, 동기 오디오 VAE + BigVGANv2 보코더, LoRA 퓨전, TAEHV 실시간 GIF 프리뷰, 무손실 PNG 프레임 저장(`--out-dir`), 디코더 단독 비교용 `--save-latent` / `--decode-latent`를 지원합니다.

## 구현 상태

- **완성**: `--distilled` 2단계 파이프라인 (Stage 1 8스텝 + Stage 2 3스텝), T2V / I2V, 동기 오디오 생성, LoRA, SoL Stage-2 희소 어텐션, 비디오 디코더(`light`, `diffusion`, `conv`), TAEHV 프리뷰, latent 저장/재디코딩
- **미완성 (WIP)**: 30스텝 Base 모델 관련 옵션 및 Loop 샘플러는 아직 미완성입니다.

## 요구 사항

- Apple Silicon macOS (M1/M2/M3/M4+)
- Rust 툴체인 (Edition 2024)
- `ffmpeg` (MP4 인코딩 및 GIF 프리뷰용)
- LTX-2.5 MLX 형식 모델 팩 (`embedded_config.json`, `transformer-distilled.safetensors`, `vae_decoder_av.safetensors`, `vae_decoder_conv.safetensors`, `text_encoder.safetensors`, `connector.safetensors` 등 포함 — 예: `dgrauet/ltx-2.5-mlx-q8` 또는 BF16 팩)

## 빌드

```bash
cargo build --release --bin ltx-gen
```

빌드 결과물: `target/release/ltx-gen` (~18 MB).

## 모델 경로 탐색 (`--model` / `-m`)

`ltx-2-mlx`와 동일하게 모든 가중치(및 `<model_dir>/vae_decoder_av.safetensors`)는 `<model_dir>` 기준으로 탐색합니다:

1. `--model <경로>` 또는 `-m <경로>` (`~/` 확장 지원)
2. `LTX_MODEL_DIR` 환경변수
3. 기본 HF 리포 ID `dgrauet/ltx-2.5-mlx-q8` (`$HF_HUB_CACHE` / `~/.cache/huggingface/hub/` 캐시 탐색) → 미존재 시 `./ltx-2.5-mlx` fallback

## 사용 예시

### Image-to-Video (기본 예제: `1600×896 · 121f`, `light` 디코더)
`--image`(`-i`)를 지정하면 `-n 121 --fps 24 --stage2-start-sigma 0.85 --image-strength 1.0 --no-refine-audio`가 **자동으로 기본 적용**됩니다. (명시한 옵션이 우선하며, Stage-2 오디오 리파인을 다시 켜려면 `--refine-audio`를 추가하세요.)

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

### Image-to-Video + LoRA + 무손실 PNG 프레임 출력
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

### Latent 저장 및 디코더 단독 재디코딩
```bash
# 생성 시 latent 저장
./target/release/ltx-gen --model ~/models/ltx-2.5-mlx --prompt "..." \
  --save-latent latent.safetensors --no-audio -o out.mp4

# 동일 latent로 원본 11x11x11 diffusion 또는 conv 단독 디코딩
./target/release/ltx-gen --model ~/models/ltx-2.5-mlx \
  --decode-latent latent.safetensors --video-decoder diffusion --out-dir ./frames_diff
```

### 비디오 디코더 옵션 (`--video-decoder`)
- `light` *(기본값)*: `vae_decoder_av.safetensors`, Stage-5 `7×7×7` NA3D 윈도우
- `diffusion`: `vae_decoder_av.safetensors`, 원본 학습 `11×11×11` NA3D 윈도우
- `conv`: `vae_decoder_conv.safetensors`, 3D 합성곱 VAE (피크 VRAM은 `LTX_VAE_TILE`·`LTX_VAE_CHUNK` 타일링으로 가변 조정 가능)

### Tiny VAE (`TAEHV`) 실시간 프리뷰
`--preview-dir <dir>` 지정 시 [`madebyollin/taehv`](https://github.com/madebyollin/taehv)(**MIT 라이선스**)의 **`taeltx2_3_mlx.safetensors`**(~22 MB)를 사용해 디노이징 중간 `x0` latent를 실시간 GIF 프리뷰로 저장합니다.

- **저장소에 기본 포함되어 있지 않으며**, 필요 시 `taeltx2_3_mlx.safetensors`를 별도로 배치하세요. 파일이 없어도 영상 생성은 정상 진행됩니다.
- **탐색 순서**:
  1. `LTX_PREVIEW_TAE` 환경변수
  2. `./taeltx2_3_mlx.safetensors`
  3. `<ltx-rust>/taeltx2_3_mlx.safetensors`
  4. `~/models/ltx-2.5-mlx/taeltx2_3_mlx.safetensors`
  5. `~/ltx-2.5-mlx/taeltx2_3_mlx.safetensors`

### 타일링 및 메모리 튜닝
피크 메모리는 블록 상주 수와 VAE 타일링 설정에 따라 자유롭게 조절할 수 있습니다. 타일/청크 크기를 줄이면 피크 VRAM이 낮아지는 대신 타일 수가 늘어 디코딩 시간이 소폭 증가할 수 있습니다.

| 설정 | 기본값 | 범위 | 설명 |
|---|---|---:|---|
| `LTX_VAE_TILE` | `24` | `8–64` | `conv` VAE 공간 타일 크기 (latent 단위, `24` = `768×768 px`, 2-latent / 64 px 오버랩) |
| `LTX_VAE_CHUNK` | `4` | `3–8` | `conv` VAE 시간 청크 크기 (latent 단위, 2-latent 크로스페이드 오버랩) |
| `LTX_DIFF_VAE_TILE_S4` | `200` | `32–224` | `light`/`diffusion` Stage-4 공간 타일 (`1셀 = 8 px`, `200`이면 `1600×896` 단일 타일) |
| `LTX_DIFF_VAE_TILE_T4` | `23` / `18` | `6–64` | `light`/`diffusion` Stage-4 시간 타일 (`≤1344×768`은 `23`, `1600×896`은 `18`) |
| `--keep-blocks-s1` | `10` | `0–48` | Stage-1 BF16 DiT 상주 블록 수 (BF16 블록당 ~0.73 GB, Q8 ~0.42 GB) |
| `--keep-blocks-s2` | `6` | `0–48` | Stage-2 BF16 DiT 상주 블록 수 |
| `--chunk-tokens` | `4096` | — | Stage-2 FeedForward 토큰 청킹 기준 (MLP 피크 VRAM 절감) |

메모리를 더 줄여 실행하는 예시:
```bash
LTX_VAE_TILE=16 LTX_VAE_CHUNK=3 ./target/release/ltx-gen --video-decoder conv ...
LTX_DIFF_VAE_TILE_S4=128 LTX_DIFF_VAE_TILE_T4=16 ./target/release/ltx-gen --video-decoder light ...
```

### 주요 CLI 옵션
| 옵션 | 설명 |
|---|---|
| `-h`, `--help` | CLI 옵션 및 타일링 환경변수 도움말 출력 |
| `--model`, `-m` | 로컬 모델 폴더 또는 캐시된 HF 리포 ID |
| `--prompt`, `--prompt-file` | 프롬프트 문자열 또는 파일 경로 (생략 시 `./prompt.txt` → `<ltx-rust>/prompt.txt` 자동 로드) |
| `--cond`, `--neg-cond` | 사전 인코딩된 조건부 safetensors |
| `--rebuild-neg <txt>` | 네거티브 프롬프트 `.txt`를 `<model_dir>/neg_prompt.safetensors`(또는 `--neg-cond` 경로)로 사전 인코딩하여 저장 (`source_text` 메타데이터 포함, 이후 인코딩 없이 즉시 로드) |
| `--image`, `-i`, `--image-strength` | I2V 첫 프레임 이미지 및 강도 |
| `-W`, `-H`, `-n`, `--fps` | 해상도 (2단계 64 / 1단계 32 배수), 프레임 수 (`8k+1`), FPS |
| `--seed`, `--same-seed-s2` | 난수 시드 및 Stage-2 시드 고정 |
| `--euler`, `--sampler`, `--sampler-s1`, `--sampler-s2` | `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_sde`, `res_2s` |
| `--stage2-start-sigma`, `--one-stage` | Stage-2 시작 시그마 또는 1단계 생성 |
| `--keep-blocks-s1`, `--keep-blocks-s2` | BF16 DiT 상주 블록 수 (기본값: `10`, `6`) |
| `--chunk-tokens` | Stage-2 FeedForward 토큰 청크 크기 (기본값: `4096`) |
| `--sol-tau1`, `--sol-tau2`, `--sol-min-tokens` | Sol-Attn 블록 희소 어텐션 임계값 (옵트인) |
| `--lora <경로>[:강도]` | LoRA 퓨전 (여러 번 지정 가능, Dense 및 affine Q8/Q4 지원) |
| `--video-decoder light\|diffusion\|conv` | 비디오 VAE 디코더 선택 (기본값: `light`) |
| `--no-audio`, `--no-refine-audio`, `--refine-audio`, `--audio-norm-db` | 오디오 생성/리파인 및 피크 노멀라이즈 (I2V는 `--no-refine-audio` 기본, `--refine-audio`로 재활성화) |
| `--preview-dir`, `--out-dir`, `-o` | 실시간 TAEHV GIF 프리뷰, PNG 시퀀스, MP4 출력 |
| `--save-latent`, `--decode-latent` | Stage-2 비디오 latent 저장/로드 |

## 실측 벤치마크 (Apple M3 Pro, 18 GB 통합 메모리)

*아래의 모든 실측 소요 시간 및 메모리 수치는 **Apple M3 Pro (18 GB 통합 메모리)** 환경에서 측정했습니다.*

### 전체 I2V 실측 (`1600×896 · 121프레임 @ 24fps`, 기본 `light` 디코더)
실행 옵션: `--keep-blocks-s1 12 --keep-blocks-s2 5 --stage1-steps 5 --sampler-s1 res_2s --sampler-s2 dpmpp_2m -W 1600 -H 896 -n 121 --fps 24 --stage2-start-sigma 0.85 --image-strength 1.0 --no-refine-audio`.  
**`ltx-gen` 프로세스 단독 측정**(타 앱·IDE 제외): `0.5s` 간격 `2,197` 샘플.

| 단계 | 소요 시간 | MLX Active | MLX Peak (누적) | OS RSS 평균 | OS RSS 피크 |
|---|---:|---:|---:|---:|---:|
| 텍스트 인코더 (Gemma-4 12B 48L 스트리밍) | `8.1s` | — | — | `1.20 GB` | `2.95 GB` |
| I2V 프레임 0 인코딩 (`VideoEncoder`) | `1.3s` | — | — | `0.63 GB` | `0.90 GB` |
| Stage 1 DiT (`res_2s`, 5스텝, `keep=12`) | `340.7s` | `10.22 GB` | `12.57 GB` | `1.65 GB` | `6.77 GB` |
| 공간 2× 업샘플러 | `~3.4s` | — | — | — | — |
| Stage 2 DiT (`dpmpp_2m`, 3스텝, `keep=5`, `σ=0.85`) | `606.1s` | `4.83 GB` | `13.22 GB` | `1.17 GB` | `1.56 GB` |
| Video VAE — `light` (`7×7×7`, 5클립) | `161.6s` | `1.59–2.10 GB` | `13.22 GB` | `1.43 GB` | `2.42 GB` |
| Audio VAE + BigVGANv2 (48 kHz 스테레오) | `2.1s` | — | `13.22 GB` | `1.95 GB` | `2.39 GB` |
| **전체 합계 (`1600×896 · 121f`, 5.04초 영상)** | **`1125.2s (18분 45초)`** | **`6.02 GB` (시간 가중 평균)** | **`13.22 GB`** | **`1.36 GB`** | **`6.77 GB`** |

> Apple Silicon에서 Metal GPU 버퍼는 `ps` RSS가 아니라 MLX `active`/`peak`에 집계됩니다. `1600×896 · 121프레임`에서도 실제 통합 메모리 피크는 **`13.22 GB`**로 18 GB Mac에서 안정적으로 동작합니다.

### Q8 모델 (`ltx-2.5-mlx-q8`) 사용 시 예상 절감치 (`1600×896 · 121f`)
*위 BF16 실측치를 바탕으로 산출한 이론적 추정치입니다(실제 Q8 팩 실측 전). `transformer-distilled.safetensors`가 Q8 `group_size=64`(~38.0 GB → ~20.2 GB, 블록당 ~0.42 GB)로 양자화되고, `text_encoder`·Video VAE(`light`)·Audio VAE는 동일한 조건을 가정합니다.*

| 항목 | BF16 (실측) | Q8 (예상) | 예상 변화 |
|---|---:|---:|---|
| Stage 1 Active / Peak (`keep=12`) | `10.22 GB` / `12.57 GB` | `~5.7–6.2 GB` / `~8.0–8.6 GB` | **~4.0–4.5 GB 감소** |
| Stage 2 Active / Peak (`keep=5`) | `4.83 GB` / `13.22 GB` | `~2.9–3.2 GB` / `~11.0–11.5 GB` | **~1.7–2.2 GB 감소** (활성값은 BF16 유지) |
| Stage 1 소요 시간 (`res_2s`, 5스텝) | `340.7s` | `~255–290s` | **~15–25% 단축** |
| Stage 2 소요 시간 (`dpmpp_2m`, 3스텝) | `606.1s` | `~545–605s` | **~0–10% 단축** (어텐션 연산 지배) |
| 텍스트 / I2V / VAE `light` / 오디오 | `~173s` | `~173s` | 동일 |
| **전체 소요 시간** | **`1125.2s (18분 45초)`** | **`~975–1070s (16분 15초~17분 50초)`** | **전체 ~5–13% 단축** |

> Q8의 가장 큰 이점은 **속도보다 메모리 여유 확보**입니다. Stage 1에서 ~4.5 GB, 피크에서 ~2 GB를 아낄 수 있어 `--keep-blocks`를 더 높이거나 16 GB Mac에서 여유롭게 돌리기 유리합니다.

### 단계별 피크 통합 메모리 (`1344×768`, Distilled 8+3스텝, `--keep-blocks-s1 10 --keep-blocks-s2 6`)
| 단계 | 피크 메모리 | 비고 |
|---|---:|---|
| Gemma-4 12B 텍스트 인코더 (48L 스트리밍) | `< 4.5 GB` | 1층씩 순차 스트리밍 |
| Stage 1 DiT (8스텝, 절반 해상도) | `9.79 GB` | Active `8.62 GB` |
| Stage 2 DiT (3스텝, 원본 해상도 + SoL) | `10.01 GB` | Active `5.58 GB`, MLP 청킹 |
| Video VAE — `light` (`7×7×7`, 기본값) | `9.03 GB` | 49프레임 디코딩 |
| Video VAE — `diffusion` (`11×11×11`) | `9.20 GB` | 49프레임 디코딩 |
| Video VAE — `conv` | 가변 (타일링) | `LTX_VAE_TILE` / `LTX_VAE_CHUNK` 설정에 따라 가변 |

### 비디오 디코더 속도·화질 비교 (`diffusion 11×11×11` 대비, `1344×768` 무손실 PNG)
*`conv`의 피크 메모리는 `LTX_VAE_TILE`·`LTX_VAE_CHUNK` 타일링 설정에 따라 달라집니다([타일링 및 메모리 튜닝](#타일링-및-메모리-튜닝) 참고). 아래 소요 시간은 기본값(`LTX_VAE_TILE=24, LTX_VAE_CHUNK=4`) 기준입니다.*

| 장면 | 모드 | 소요 시간 (배수) | 피크 RAM | PSNR (dB) | SSIM | Lab ΔE |
|---|---|---:|---:|---:|---:|---:|
| 실사 인물 (49f) | `diffusion` (`11×11×11`) | 89.58s (1.00×) | 9.20 GB | Ref | 1.0000 | 0.00 |
| 실사 인물 (49f) | **`light` (`7×7×7`)** | **44.10s (2.03×)** | **9.03 GB** | **47.80** | **0.9946** | **0.75** |
| 실사 인물 (49f) | `conv` | 21.06s (4.25×) | 가변 (타일링) | 38.26 | 0.9778 | 1.72 |
| 애니메이션 (49f) | `diffusion` (`11×11×11`) | 89.42s (1.00×) | 9.20 GB | Ref | 1.0000 | 0.00 |
| 애니메이션 (49f) | **`light` (`7×7×7`)** | **44.07s (2.03×)** | **9.03 GB** | **45.45** | **0.9949** | **0.76** |
| 애니메이션 (49f) | `conv` | 21.08s (4.24×) | 가변 (타일링) | 35.54 | 0.9740 | 1.97 |
| 도로/네온 표지판 (25f) | `diffusion` (`11×11×11`) | 40.54s (1.00×) | 5.17 GB | Ref | 1.0000 | 0.00 |
| 도로/네온 표지판 (25f) | **`light` (`7×7×7`)** | **20.58s (1.97×)** | **5.08 GB** | **42.60** | **0.9951** | **0.89** |
| 도로/네온 표지판 (25f) | `conv` | 7.83s (5.18×) | 가변 (타일링) | 34.39 | 0.9813 | 2.00 |

## 라이선스 및 출처 고지

- 본 저장소의 소스코드는 [Apache License 2.0](LICENSE)으로 배포됩니다.
- 포함된 Metal 커널 및 참조 프로젝트(`dgrauet/ltx-2-mlx`, Apple MLX, `NVlabs/Sana`, `Lightricks/LTX-2`, `madebyollin/taehv`, `NVIDIA/BigVGAN`)의 저작권·라이선스 고지는 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)에 정리되어 있습니다.
- **모델 가중치는 포함되어 있지 않으며**, Lightricks의 **LTX-2 Community License Agreement**를 따릅니다.
