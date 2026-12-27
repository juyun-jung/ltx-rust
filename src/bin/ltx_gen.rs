//! `ltx-gen`: Pure-Rust LTX-2.5 Distilled 2-Stage Video+Audio Generator (mlx-rs).
use anyhow::Result;
use ltx_rust::audio_vae::{AudioDecoder, BigVGANVocoder};
use ltx_rust::config::{EmbeddedConfig, Gemma4TextConfig, UpsamplerConfig};
use ltx_rust::diffusion_vae::DiffusionVideoDecoder;
use ltx_rust::dit::LtxDit;
use ltx_rust::lora::LoraBank;
use ltx_rust::media::{
    load_image_b1hwc, write_mp4_from_u8_chunks, write_png_dir_from_u8_chunks, write_wav_stereo_i16,
};
use ltx_rust::nnx::{e, gb, mem};
use ltx_rust::rope::{compute_audio_positions, compute_audio_token_count, compute_video_positions};
use ltx_rust::samplers::{run_denoise_loop, DenoiseConfig, I2VCond, SamplerKind};
use ltx_rust::schedule::{
    rescale_stage2_sigmas, shorten_schedule, LTX_2_5_DISTILLED_SIGMAS, LTX_2_5_STAGE_2_DISTILLED_SIGMAS,
};
use ltx_rust::text_encoder::{encode_prompt_gemma4, load_cond_file};
use ltx_rust::upsampler::LatentUpsampler;
use ltx_rust::video_vae::{load_encoder_norm_stats, VideoDecoder, VideoEncoder};
use mlx_rs::{Array, Dtype};
use std::path::PathBuf;

struct CliArgs {
    model_dir: PathBuf,
    prompt: String,
    prompt_file: Option<PathBuf>,
    cond_file: Option<PathBuf>,
    neg_cond_file: Option<PathBuf>,
    rebuild_neg: Option<PathBuf>,
    image: Option<PathBuf>,
    image_strength: f32,
    preview_dir: Option<PathBuf>,
    no_audio: bool,
    no_refine_audio: bool,
    output: PathBuf,
    out_dir: Option<PathBuf>,
    width: i32,
    height: i32,
    num_frames: i32,
    fps: f32,
    seed: u64,
    same_seed_s2: bool,
    stage1_steps: Option<usize>,
    stage2_steps: Option<usize>,
    stage2_start_sigma: Option<f32>,
    video_cfg: f32,
    audio_cfg: f32,
    video_rescale: f32,
    audio_rescale: f32,
    audio_norm_db: Option<f32>,
    one_stage: bool,
    sampler_s1: SamplerKind,
    sampler_s2: SamplerKind,
    keep_blocks_s1: usize,
    keep_blocks_s2: usize,
    chunk_tokens: Option<i32>,
    sol_tau1: Option<String>,
    sol_tau2: Option<String>,
    sol_min_tokens: i32,
    video_decoder: String,
    save_latent: Option<PathBuf>,
    decode_latent: Option<PathBuf>,
    loras: Vec<(PathBuf, f32)>,
    inspect_only: bool,
    help: bool,
}

fn print_help() {
    println!(
        "\
ltx-gen — Pure-Rust MLX runtime for LTX-2.5 Distilled (video + audio)

USAGE:
  ltx-gen [OPTIONS]

MODEL & PROMPT:
  --model, -m <path|repo>        Local model dir or cached HF repo ID (env: LTX_MODEL_DIR)
  --prompt <text>                Prompt string
  --prompt-file <path>           Prompt text file (default: ./prompt.txt or <ltx-rust>/prompt.txt)
  --cond <file>                  Pre-encoded positive conditioning safetensors
  --neg-cond <file>              Pre-encoded negative conditioning safetensors
  --rebuild-neg <txt>            Encode negative prompt .txt into neg_prompt.safetensors
  --lora <path>[:strength]       Repeatable LoRA fusion (also accepts <path> <strength>)
  --inspect                      Load configs and print model summary only

GENERATION:
  --image, -i <path>             I2V frame-0 anchor image (defaults: -n 121 --fps 24
                                 --stage2-start-sigma 0.85 --image-strength 1.0 --no-refine-audio)
  --image-strength <f32>         I2V frame-0 conditioning strength (default: 1.0)
  -W, --width <px>               Output width (multiple of 64 for 2-stage, 32 for 1-stage; default: 768)
  -H, --height <px>              Output height (multiple of 64 for 2-stage, 32 for 1-stage; default: 512)
  -n, --num-frames <int>         Frame count, must satisfy 8k+1 (default: 97 T2V / 121 I2V)
  --fps <f32>                    Frames per second (default: 24.0)
  --seed <u64>                   RNG seed (default: 42)
  --same-seed-s2, --same-seed    Reuse Stage-1 seed in Stage 2
  --one-stage                    Run 1-stage generation at full resolution
  --stage1-steps <n>             Shorten Stage-1 distilled schedule
  --stage2-steps <n>             Shorten Stage-2 distilled schedule
  --stage2-start-sigma <f32>     Stage-2 refine start sigma (default: 0.85 for I2V)
  --sampler <name>               euler | euler_a | dpmpp_2m | dpmpp_2m_sde | res_2s
  --sampler-s1, --sampler-s2     Per-stage sampler override (--euler forces euler)
  --distilled-cfg                Enable CFG defaults (video=3.0, audio=7.0)
  --distilled-video-cfg <f32>    Stage-1 video CFG scale (--cfg-scale alias)
  --distilled-audio-cfg <f32>    Stage-1 audio CFG scale
  --video-rescale <f32>          Video CFG rescale (default: 0.45)
  --audio-rescale <f32>          Audio CFG rescale (default: 0.70)

MEMORY & PERFORMANCE:
  --keep-blocks-s1 <n>           Resident BF16 DiT blocks in Stage 1 (default: 10)
  --keep-blocks-s2 <n>           Resident BF16 DiT blocks in Stage 2 (default: 6)
  --chunk-tokens <n>             Stage-2 FeedForward token chunk size (default: 4096)
  --sol-tau1 <a,b,c>             Opt-in Stage-1 Sol-Attn thresholds
  --sol-tau2 <a,b,c>             Opt-in Stage-2 Sol-Attn thresholds
  --sol-min-tokens <n>           Minimum tokens before Sol-Attn activates

DECODING & OUTPUT:
  --video-decoder <mode>         light (default, 7x7x7) | diffusion (11x11x11) | conv
  --no-audio                     Skip audio decoding
  --no-refine-audio              Freeze Stage-1 audio during Stage 2 (default for I2V)
  --refine-audio                 Re-enable Stage-2 audio refinement for I2V
  --audio-norm, --audio-norm-db  Peak normalize audio WAV (default: -1.0 dBFS with --audio-norm)
  --preview-dir <dir>            Write live TAEHV GIF previews (needs taeltx2_3_mlx.safetensors)
  --out-dir <dir>                Write lossless PNG frames (+ audio.wav) instead of MP4
  -o, --output <file>            Output MP4 path (default: ltx_out.mp4)
  --save-latent <file>           Save Stage-2 video latent safetensors
  --decode-latent <file>         Decode-only mode from saved latent safetensors
  -h, --help                     Show this help and exit

ENV VARS (TILING & PATHS):
  LTX_MODEL_DIR                  Default model directory if --model is omitted
  LTX_PREVIEW_TAE                Explicit path to taeltx2_3_mlx.safetensors (MIT, optional)
  LTX_VAE_TILE                   Conv VAE spatial latent tile size (default: 24, range: 8..64)
  LTX_VAE_CHUNK                  Conv VAE temporal latent chunk size (default: 4, range: 3..8)
  LTX_DIFF_VAE_TILE_S4           Light/Diffusion VAE Stage-4 spatial tile (default: 200, range: 32..224)
  LTX_DIFF_VAE_TILE_T4           Light/Diffusion VAE Stage-4 temporal tile (default: 23/18, range: 6..64)"
    );
}

const DEFAULT_MODEL_ID: &str = "dgrauet/ltx-2.5-mlx-q8";

fn expand_tilde(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    } else if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(s)
}

fn find_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    let mut parts = repo_id.split('/');
    let org = parts.next()?;
    let repo = parts.next()?;
    if org.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }
    let cache_root = std::env::var("HF_HUB_CACHE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })?;
    let snaps_dir = cache_root
        .join(format!("models--{org}--{repo}"))
        .join("snapshots");
    let entries = std::fs::read_dir(snaps_dir).ok()?;
    for ent in entries.flatten() {
        let p = ent.path();
        if p.join("embedded_config.json").is_file() {
            return Some(p);
        }
    }
    None
}

fn resolve_model_dir(arg: Option<String>) -> PathBuf {
    let is_default = arg.is_none()
        && std::env::var("LTX_MODEL_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_none();
    let raw = arg
        .or_else(|| {
            std::env::var("LTX_MODEL_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    let expanded = expand_tilde(raw.trim());
    if expanded.exists() {
        return expanded;
    }
    if raw.contains('/') {
        if let Some(snap) = find_hf_snapshot(raw.trim()) {
            return snap;
        }
    }
    if is_default {
        let local_fallback = PathBuf::from("./ltx-2.5-mlx");
        if local_fallback.exists() {
            return local_fallback;
        }
    }
    expanded
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let help = has("--help") || has("-h");
    if !help {
        const VALUE_FLAGS: &[&str] = &[
            "--model",
            "-m",
            "--prompt",
            "--prompt-file",
            "--cond",
            "--neg-cond",
            "--rebuild-neg",
            "--image",
            "-i",
            "--image-strength",
            "--preview-dir",
            "-o",
            "--output",
            "--out-dir",
            "-W",
            "--width",
            "-H",
            "--height",
            "-n",
            "--num-frames",
            "--fps",
            "--seed",
            "--stage1-steps",
            "--stage2-steps",
            "--stage2-start-sigma",
            "--distilled-video-cfg",
            "--cfg-scale",
            "--distilled-audio-cfg",
            "--video-rescale",
            "--audio-rescale",
            "--audio-norm-db",
            "--sampler-s1",
            "--stage1-sampler",
            "--sampler-s2",
            "--stage2-sampler",
            "--sampler",
            "--keep-blocks-s1",
            "--keep-blocks-s2",
            "--chunk-tokens",
            "--sol-tau1",
            "--sol-tau2",
            "--sol-min-tokens",
            "--video-decoder",
            "--save-latent",
            "--decode-latent",
        ];
        const BOOL_FLAGS: &[&str] = &[
            "--no-audio",
            "--no-refine-audio",
            "--refine-audio",
            "--same-seed-s2",
            "--same-seed",
            "--distilled-cfg",
            "--audio-norm",
            "--one-stage",
            "--euler",
            "--inspect",
            "--help",
            "-h",
        ];
        let mut wi = 1usize;
        while wi < args.len() {
            let a = args[wi].as_str();
            if a == "--lora" {
                wi += 2;
                if wi < args.len() && !args[wi].starts_with('-') && args[wi].parse::<f32>().is_ok() {
                    wi += 1;
                }
            } else if VALUE_FLAGS.contains(&a) {
                wi += 2;
            } else if BOOL_FLAGS.contains(&a) {
                wi += 1;
            } else if a.starts_with('-') {
                let is_num = a.parse::<f32>().is_ok()
                    || matches!(a, "-inf" | "-nan" | "-Infinity" | "-NaN");
                if !is_num {
                    eprintln!("[ltx-rust] warning: unknown flag `{a}` (ignored; see --help)");
                }
                wi += 1;
            } else {
                wi += 1;
            }
        }
    }
    // Parse repeatable `--lora <path> [strength]` or `--lora <path>:<strength>`
    let mut loras: Vec<(PathBuf, f32)> = Vec::new();
    let mut ai = 1usize;
    while ai < args.len() {
        if args[ai] == "--lora" && ai + 1 < args.len() {
            let raw = &args[ai + 1];
            let (p_str, mut strength) = if let Some((l, r)) = raw.rsplit_once(':') {
                if let Ok(v) = r.parse::<f32>() {
                    (l, v)
                } else {
                    (raw.as_str(), 1.0f32)
                }
            } else {
                (raw.as_str(), 1.0f32)
            };
            ai += 2;
            if ai < args.len() && !args[ai].starts_with('-') {
                if let Ok(v) = args[ai].parse::<f32>() {
                    strength = v;
                    ai += 1;
                }
            }
            loras.push((expand_tilde(p_str), strength));
        } else {
            ai += 1;
        }
    }
    let image = get("--image").or_else(|| get("-i")).map(|s| expand_tilde(&s));
    let is_i2v = image.is_some();
    CliArgs {
        model_dir: resolve_model_dir(get("--model").or_else(|| get("-m"))),
        prompt: get("--prompt").unwrap_or_default(),
        prompt_file: get("--prompt-file").map(|s| expand_tilde(&s)),
        cond_file: get("--cond").map(|s| expand_tilde(&s)),
        neg_cond_file: get("--neg-cond").map(|s| expand_tilde(&s)),
        rebuild_neg: get("--rebuild-neg").map(|s| expand_tilde(&s)),
        image,
        image_strength: get("--image-strength").and_then(|s| s.parse().ok()).unwrap_or(1.0),
        preview_dir: get("--preview-dir").map(|s| expand_tilde(&s)),
        no_audio: has("--no-audio"),
        no_refine_audio: if has("--refine-audio") {
            false
        } else {
            has("--no-refine-audio") || is_i2v
        },
        output: expand_tilde(&get("-o").or_else(|| get("--output")).unwrap_or_else(|| "ltx_out.mp4".into())),
        out_dir: get("--out-dir").map(|s| expand_tilde(&s)),
        width: get("-W").or_else(|| get("--width")).and_then(|s| s.parse().ok()).unwrap_or(768),
        height: get("-H").or_else(|| get("--height")).and_then(|s| s.parse().ok()).unwrap_or(512),
        num_frames: get("-n")
            .or_else(|| get("--num-frames"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(if is_i2v { 121 } else { 97 }),
        fps: get("--fps").and_then(|s| s.parse().ok()).unwrap_or(24.0),
        seed: get("--seed").and_then(|s| s.parse().ok()).unwrap_or(42),
        same_seed_s2: has("--same-seed-s2") || has("--same-seed"),
        stage1_steps: get("--stage1-steps").and_then(|s| s.parse().ok()),
        stage2_steps: get("--stage2-steps").and_then(|s| s.parse().ok()),
        stage2_start_sigma: get("--stage2-start-sigma")
            .and_then(|s| s.parse().ok())
            .or(if is_i2v { Some(0.85) } else { None }),
        video_cfg: get("--distilled-video-cfg")
            .or_else(|| get("--cfg-scale"))
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| if has("--distilled-cfg") { 3.0 } else { 1.0 }),
        audio_cfg: get("--distilled-audio-cfg")
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| if has("--distilled-cfg") { 7.0 } else { 1.0 }),
        video_rescale: get("--video-rescale").and_then(|s| s.parse().ok()).unwrap_or(0.45),
        audio_rescale: get("--audio-rescale").and_then(|s| s.parse().ok()).unwrap_or(0.70),
        audio_norm_db: get("--audio-norm-db")
            .and_then(|s| s.parse().ok())
            .or_else(|| if has("--audio-norm") { Some(-1.0) } else { None }),
        one_stage: has("--one-stage"),
        sampler_s1: get("--sampler-s1")
            .or_else(|| get("--stage1-sampler"))
            .or_else(|| get("--sampler"))
            .map(|s| SamplerKind::parse(&s))
            .unwrap_or_else(|| if has("--euler") { SamplerKind::Euler } else { SamplerKind::EulerA }),
        sampler_s2: get("--sampler-s2")
            .or_else(|| get("--stage2-sampler"))
            .or_else(|| get("--sampler"))
            .map(|s| SamplerKind::parse(&s))
            .unwrap_or_else(|| if has("--euler") { SamplerKind::Euler } else { SamplerKind::EulerA }),
        keep_blocks_s1: get("--keep-blocks-s1").and_then(|s| s.parse().ok()).unwrap_or(10),
        keep_blocks_s2: get("--keep-blocks-s2").and_then(|s| s.parse().ok()).unwrap_or(6),
        chunk_tokens: get("--chunk-tokens").and_then(|s| s.parse().ok()).or(Some(4096)),
        sol_tau1: get("--sol-tau1"),
        sol_tau2: get("--sol-tau2"),
        sol_min_tokens: get("--sol-min-tokens")
            .and_then(|s| s.parse().ok())
            .unwrap_or(ltx_rust::sol::DEFAULT_MIN_TOKENS),
        video_decoder: get("--video-decoder").unwrap_or_else(|| "light".into()),
        save_latent: get("--save-latent").map(|s| expand_tilde(&s)),
        decode_latent: get("--decode-latent").map(|s| expand_tilde(&s)),
        loras,
        inspect_only: has("--inspect"),
        help,
    }
}

fn find_default_prompt_file() -> Option<PathBuf> {
    let cwd_p = PathBuf::from("./prompt.txt");
    if cwd_p.is_file() {
        return Some(cwd_p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            let p = root.join("prompt.txt");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn main() -> Result<()> {
    let cli = parse_args();
    if cli.help {
        print_help();
        return Ok(());
    }
    let ec = EmbeddedConfig::load(&cli.model_dir)?;
    let uc = UpsamplerConfig::load(&cli.model_dir)?;
    let gc = Gemma4TextConfig::load(&cli.model_dir)?;

    println!(
        "[ltx-rust] model={} v{} | {}x{}x{} @ {}fps | DiT {}L (video={} audio={})",
        cli.model_dir.display(),
        ec.model_version,
        cli.width,
        cli.height,
        cli.num_frames,
        cli.fps,
        ec.transformer.num_layers,
        ec.transformer.video_dim(),
        ec.transformer.audio_dim(),
    );
    if let Some(neg_txt_path) = &cli.rebuild_neg {
        let neg_text = std::fs::read_to_string(neg_txt_path)
            .map_err(|err| anyhow::anyhow!("read --rebuild-neg {}: {err}", neg_txt_path.display()))?
            .trim()
            .to_string();
        if neg_text.is_empty() {
            anyhow::bail!("--rebuild-neg file is empty: {}", neg_txt_path.display());
        }
        let out_path = cli
            .neg_cond_file
            .clone()
            .unwrap_or_else(|| cli.model_dir.join("neg_prompt.safetensors"));
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        println!(
            "[neg] rebuilding negative prompt embedding from {} ({} chars)...",
            neg_txt_path.display(),
            neg_text.chars().count()
        );
        let (nv, na) = encode_prompt_gemma4(&cli.model_dir, &neg_text, &gc, &ec.transformer, 1024)?;
        mlx_rs::transforms::eval([&nv, &na]).map_err(e)?;
        let mut nmap = std::collections::HashMap::new();
        nmap.insert("video_embeds".to_string(), nv);
        nmap.insert("audio_embeds".to_string(), na);
        let mut meta = std::collections::HashMap::new();
        meta.insert("source_text".to_string(), neg_text);
        meta.insert("source_file".to_string(), neg_txt_path.display().to_string());
        Array::save_safetensors(nmap, Some(&meta), &out_path)
            .map_err(|err| anyhow::anyhow!("save negative embedding {}: {err:?}", out_path.display()))?;
        println!("[neg] saved negative prompt embedding -> {}", out_path.display());
        if cli.inspect_only
            || (cli.decode_latent.is_none() && cli.prompt.is_empty() && cli.prompt_file.is_none() && cli.cond_file.is_none())
        {
            return Ok(());
        }
    }

    let prompt_text = if !cli.prompt.is_empty() {
        cli.prompt.clone()
    } else if let Some(pf) = &cli.prompt_file {
        std::fs::read_to_string(pf)?.trim().to_string()
    } else if !cli.inspect_only && cli.decode_latent.is_none() && cli.cond_file.is_none() {
        if let Some(pf) = find_default_prompt_file() {
            let txt = std::fs::read_to_string(&pf)?.trim().to_string();
            if !txt.is_empty() {
                println!("[ltx-rust] loaded prompt from {}", pf.display());
            }
            txt
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    if cli.inspect_only || (cli.decode_latent.is_none() && prompt_text.is_empty() && cli.cond_file.is_none()) {
        println!("[ltx-rust] pass --prompt \"...\", --prompt-file path.txt, --cond file.safetensors, or --decode-latent file.safetensors.");
        return Ok(());
    }

    let (final_v_bdhwc, final_a_tokens): (Array, Option<Array>) = if let Some(lp) = &cli.decode_latent {
        println!("[ltx-rust] decode-only mode: loading latent from {}", lp.display());
        let map = Array::load_safetensors(lp)
            .map_err(|err| anyhow::anyhow!("load latent {}: {err:?}", lp.display()))?;
        let z = map
            .get("latent")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("latent file {} missing key `latent`", lp.display()))?;
        z.eval().map_err(e)?;
        println!("[ltx-rust] loaded latent shape={:?} dtype={:?}", z.shape(), z.dtype());
        (z, None)
    } else {
    let align = if cli.one_stage { 32 } else { 64 };
    if cli.width <= 0 || cli.height <= 0 || cli.width % align != 0 || cli.height % align != 0 {
        anyhow::bail!(
            "invalid resolution {}x{}: width and height must be positive multiples of {} ({})",
            cli.width,
            cli.height,
            align,
            if cli.one_stage { "1-stage" } else { "2-stage" }
        );
    }
    if cli.num_frames < 1 || (cli.num_frames - 1) % 8 != 0 {
        anyhow::bail!(
            "invalid frame count -n {}: must be positive and satisfy 8k+1 (e.g. 9, 17, 25, 49, 97, 121)",
            cli.num_frames
        );
    }
    // Stage 0: Text encoding (Cond file or Pure-Rust Streamed Gemma-4!)
    let (pos_v, pos_a) = if let Some(cf) = &cli.cond_file {
        println!("[ltx-rust] loading pre-encoded cond: {}", cf.display());
        load_cond_file(cf)?
    } else {
        encode_prompt_gemma4(&cli.model_dir, &prompt_text, &gc, &ec.transformer, 1024)?
    };
    let (neg_v, neg_a) = if cli.video_cfg > 1.0 || cli.audio_cfg > 1.0 {
        let nf = cli
            .neg_cond_file
            .clone()
            .unwrap_or_else(|| cli.model_dir.join("neg_prompt.safetensors"));
        if nf.is_file() {
            println!(
                "[cfg] Stage 1 2-pass CFG enabled: video={:.2} (rescale={:.2}), audio={:.2} (rescale={:.2}), neg={}",
                cli.video_cfg,
                cli.video_rescale,
                cli.audio_cfg,
                cli.audio_rescale,
                nf.display()
            );
            let (nv, na) = load_cond_file(&nf)?;
            (Some(nv), Some(na))
        } else {
            eprintln!(
                "[cfg] warning: CFG > 1 requested (video={:.2}, audio={:.2}) but {} not found; running unguided (pass --rebuild-neg <txt> or --neg-cond <file>)",
                cli.video_cfg,
                cli.audio_cfg,
                nf.display()
            );
            (None, None)
        }
    } else {
        (None, None)
    };

    // Compute latent grid
    let (half_w, half_h) = if cli.one_stage {
        (cli.width, cli.height)
    } else {
        (cli.width / 2, cli.height / 2)
    };
    let f_lat = (cli.num_frames - 1) / 8 + 1;
    let h_half = half_h / 32;
    let w_half = half_w / 32;
    let h_full = cli.height / 32;
    let w_full = cli.width / 32;
    let n_vid_1 = f_lat * h_half * w_half;
    let n_aud = compute_audio_token_count(cli.num_frames, cli.fps);

    // Optional I2V frame-0 encoding BEFORE DiT loads (immediate Drop to keep RAM low!)
    let mut cached_norm_stats: Option<(Array, Array)> = None;
    let (i2v_s1, i2v_s2) = if let Some(img_path) = &cli.image {
        let t_i2v = std::time::Instant::now();
        println!(
            "[ltx-rust] I2V encoding {} (strength={:.2})...",
            img_path.display(),
            cli.image_strength
        );
        let vae_enc = VideoEncoder::load(&cli.model_dir.join("vae_encoder_conv.safetensors"))?;
        let img1 = load_image_b1hwc(img_path, half_w, half_h)?;
        let z1 = vae_enc
            .encode_normalized(&img1)?
            .reshape(&[1, h_half * w_half, 128])
            .map_err(e)?;
        let s1 = I2VCond {
            clean_frame0: z1,
            n_frame0_tokens: h_half * w_half,
            strength: cli.image_strength,
        };
        let s2 = if !cli.one_stage {
            let img2 = load_image_b1hwc(img_path, cli.width, cli.height)?;
            let z2 = vae_enc
                .encode_normalized(&img2)?
                .reshape(&[1, h_full * w_full, 128])
                .map_err(e)?;
            Some(I2VCond {
                clean_frame0: z2,
                n_frame0_tokens: h_full * w_full,
                strength: cli.image_strength,
            })
        } else {
            None
        };
        cached_norm_stats = Some((vae_enc.mean.clone(), vae_enc.std.clone()));
        drop(vae_enc);
        let _ = mlx_rs::memory::clear_cache();
        println!("[ltx-rust] I2V frame-0 encoded in {:.1}s", t_i2v.elapsed().as_secs_f64());
        (Some(s1), s2)
    } else {
        (None, None)
    };

    let v_pos_1 = compute_video_positions(f_lat, h_half, w_half, cli.fps)?;
    let a_pos = compute_audio_positions(n_aud)?;

    let (s1_v_seed, s1_a_seed, s1_loop_seed) = if cli.same_seed_s2 {
        (cli.seed, cli.seed, cli.seed)
    } else {
        (cli.seed, cli.seed + 1, cli.seed + 10_000)
    };
    let kv1 = mlx_rs::random::key(s1_v_seed).map_err(e)?;
    let ka1 = mlx_rs::random::key(s1_a_seed).map_err(e)?;
    let vx1 = mlx_rs::random::normal::<f32>(&[1, n_vid_1, 128], None, None, Some(&kv1)).map_err(e)?;
    let ax1 = mlx_rs::random::normal::<f32>(&[1, n_aud, 128], None, None, Some(&ka1)).map_err(e)?;

    // Stage 1: Distilled DiT (streamed BF16 with OS prefetch, tuned residency & optional LoRA fusion)
    let _ = mlx_rs::memory::set_cache_limit(1024 << 20);
    let lora_bank = LoraBank::load_all(&cli.loras)?;
    let mut dit = LtxDit::load(
        &cli.model_dir.join("transformer-distilled.safetensors"),
        ec.transformer.clone(),
        cli.keep_blocks_s1,
        Dtype::Bfloat16,
        lora_bank,
    )?;
    let sol_taus_1 = match &cli.sol_tau1 {
        Some(spec) => {
            let v = ltx_rust::sol::parse_sol_taus(spec)?;
            if !v.is_empty() {
                println!("[sol] stage1 enabled: taus={v:?}, min_tokens={} (block 0 dense)", cli.sol_min_tokens);
                Some(v)
            } else {
                None
            }
        }
        None => None,
    };
    let sol_taus_2 = match &cli.sol_tau2 {
        Some(spec) => {
            let v = ltx_rust::sol::parse_sol_taus(spec)?;
            if !v.is_empty() {
                println!("[sol] stage2 enabled: taus={v:?}, min_tokens={} (block 0 dense)", cli.sol_min_tokens);
                Some(v)
            } else {
                None
            }
        }
        None => None,
    };

    let sigmas_1 = shorten_schedule(LTX_2_5_DISTILLED_SIGMAS, cli.stage1_steps, false);
    let (vx1_out, ax1_out) = run_denoise_loop(
        &mut dit,
        vx1,
        ax1,
        &v_pos_1,
        &a_pos,
        &pos_v,
        &pos_a,
        neg_v.as_ref(),
        neg_a.as_ref(),
        i2v_s1.as_ref(),
        &DenoiseConfig {
            sigmas: sigmas_1,
            sampler: cli.sampler_s1,
            seed: s1_loop_seed,
            same_seed: cli.same_seed_s2,
            video_cfg: cli.video_cfg,
            audio_cfg: cli.audio_cfg,
            video_rescale: cli.video_rescale,
            audio_rescale: cli.audio_rescale,
            chunk_tokens: None,
            preview_dir: cli.preview_dir.clone(),
            latent_dims: (f_lat, h_half, w_half),
            fps: cli.fps,
            sol_taus: sol_taus_1,
            sol_min_tokens: cli.sol_min_tokens,
            freeze_audio: false,
        },
        "stage1",
    )?;

    let (final_v_bdhwc, final_a_tokens) = if cli.one_stage {
        drop(dit);
        let _ = mlx_rs::memory::clear_cache();
        (vx1_out.reshape(&[1, f_lat, h_half, w_half, 128]).map_err(e)?, ax1_out)
    } else {
        // Upsample 2x spatially (lazy load upsampler + 1KB norm stats -> immediate Drop!)
        let (mean, std) = match cached_norm_stats {
            Some(stats) => stats,
            None => load_encoder_norm_stats(&cli.model_dir.join("vae_encoder_conv.safetensors"))?,
        };
        let v_half = vx1_out.reshape(&[1, f_lat, h_half, w_half, 128]).map_err(e)?;
        let v_denorm = v_half
            .multiply(&std.as_dtype(v_half.dtype()).map_err(e)?)
            .map_err(e)?
            .add(&mean.as_dtype(v_half.dtype()).map_err(e)?)
            .map_err(e)?;
        let up = LatentUpsampler::load(&cli.model_dir.join("spatial_upscaler_x2_v1_0.safetensors"), &uc)?;
        let v_up_denorm = up.forward_bdhwc(&v_denorm)?;
        drop(up);
        let v_up = v_up_denorm
            .subtract(&mean.as_dtype(v_up_denorm.dtype()).map_err(e)?)
            .map_err(e)?
            .divide(&std.as_dtype(v_up_denorm.dtype()).map_err(e)?)
            .map_err(e)?;
        v_up.eval().map_err(e)?;
        let _ = mlx_rs::memory::clear_cache();

        // Stage 2: Full-res refine with token-chunked MLP & tighter residency
        let n_vid_2 = f_lat * h_full * w_full;
        let v_pos_2 = compute_video_positions(f_lat, h_full, w_full, cli.fps)?;
        let mut sigmas_2 = shorten_schedule(LTX_2_5_STAGE_2_DISTILLED_SIGMAS, cli.stage2_steps, true);
        sigmas_2 = rescale_stage2_sigmas(&sigmas_2, cli.stage2_start_sigma);
        let s0 = sigmas_2[0];
        let (s2_v_seed, s2_a_seed, s2_loop_seed) = if cli.same_seed_s2 {
            (cli.seed, cli.seed, cli.seed)
        } else {
            (cli.seed + 2, cli.seed + 3, cli.seed + 20_000)
        };
        let kv2 = mlx_rs::random::key(s2_v_seed).map_err(e)?;
        let ka2 = mlx_rs::random::key(s2_a_seed).map_err(e)?;
        let nv2 = mlx_rs::random::normal::<f32>(&[1, n_vid_2, 128], None, None, Some(&kv2)).map_err(e)?;
        let na2 = mlx_rs::random::normal::<f32>(&[1, n_aud, 128], None, None, Some(&ka2)).map_err(e)?;
        let vx2 = v_up
            .reshape(&[1, n_vid_2, 128])
            .map_err(e)?
            .as_dtype(Dtype::Float32)
            .map_err(e)?
            .multiply(Array::from_f32(1.0 - s0))
            .map_err(e)?
            .add(nv2.multiply(Array::from_f32(s0)).map_err(e)?)
            .map_err(e)?;
        let ax2 = if cli.no_refine_audio {
            println!("[audio] Stage 2 frozen (--no-refine-audio): preserving Stage 1 audio");
            ax1_out.as_dtype(Dtype::Float32).map_err(e)?
        } else {
            ax1_out
                .as_dtype(Dtype::Float32)
                .map_err(e)?
                .multiply(Array::from_f32(1.0 - s0))
                .map_err(e)?
                .add(na2.multiply(Array::from_f32(s0)).map_err(e)?)
                .map_err(e)?
        };

        dit.set_keep_blocks(cli.keep_blocks_s2);
        let (vx2_out, ax2_out) = run_denoise_loop(
            &mut dit,
            vx2,
            ax2,
            &v_pos_2,
            &a_pos,
            &pos_v,
            &pos_a,
            neg_v.as_ref(),
            neg_a.as_ref(),
            i2v_s2.as_ref(),
            &DenoiseConfig {
                sigmas: sigmas_2,
                sampler: cli.sampler_s2,
                seed: s2_loop_seed,
                same_seed: cli.same_seed_s2,
                video_cfg: 1.0,
                audio_cfg: 1.0,
                video_rescale: 0.0,
                audio_rescale: 0.0,
                chunk_tokens: if n_vid_2 > 8192 { cli.chunk_tokens } else { None },
                preview_dir: cli.preview_dir.clone(),
                latent_dims: (f_lat, h_full, w_full),
                fps: cli.fps,
                sol_taus: sol_taus_2,
                sol_min_tokens: cli.sol_min_tokens,
                freeze_audio: cli.no_refine_audio,
            },
            "stage2",
        )?;
        drop(dit);
        let _ = mlx_rs::memory::clear_cache();
        (vx2_out.reshape(&[1, f_lat, h_full, w_full, 128]).map_err(e)?, ax2_out)
    };

    // Stage 3: Free all DiT/text/preview buffers & set MLX cache limit = 0 before Video VAE decode
    drop(pos_v);
    drop(pos_a);
    drop(neg_v);
    drop(neg_a);
    drop(i2v_s1);
    drop(i2v_s2);
    drop(v_pos_1);
    drop(a_pos);
    ltx_rust::preview::clear_tae_cache();
    (final_v_bdhwc, Some(final_a_tokens))
    };

    if let Some(sp) = &cli.save_latent {
        if let Some(parent) = sp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        final_v_bdhwc.eval().map_err(e)?;
        let mut smap = std::collections::HashMap::new();
        smap.insert("latent".to_string(), final_v_bdhwc.clone());
        Array::save_safetensors(smap, None, sp)
            .map_err(|err| anyhow::anyhow!("save latent {}: {err:?}", sp.display()))?;
        println!(
            "[ltx-rust] saved video latent -> {} (shape={:?} dtype={:?})",
            sp.display(),
            final_v_bdhwc.shape(),
            final_v_bdhwc.dtype()
        );
    }

    let _ = mlx_rs::memory::set_cache_limit(0);
    let _ = mlx_rs::memory::clear_cache();

    let t_vae = std::time::Instant::now();
    let dec_mode = cli.video_decoder.to_ascii_lowercase();
    let u8_chunks = if dec_mode == "diffusion" {
        let diff_path = cli.model_dir.join("vae_decoder_av.safetensors");
        println!("[vae] loading Diffusion Video Decoder (11x11x11, {})", diff_path.display());
        let dvae = DiffusionVideoDecoder::load(&diff_path)?;
        let chunks = dvae.decode_streaming_u8(&final_v_bdhwc, cli.seed)?;
        let _ = mlx_rs::memory::clear_cache();
        chunks
    } else if dec_mode == "light" {
        let diff_path = cli.model_dir.join("vae_decoder_av.safetensors");
        println!("[vae] loading Light Diffusion Video Decoder (7x7x7, {})", diff_path.display());
        let dvae = DiffusionVideoDecoder::load_with_stage5_kernel(&diff_path, (7, 7, 7))?;
        let chunks = dvae.decode_streaming_u8(&final_v_bdhwc, cli.seed)?;
        let _ = mlx_rs::memory::clear_cache();
        chunks
    } else {
        let vae_chunk: i32 = std::env::var("LTX_VAE_CHUNK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4)
            .clamp(3, 8);
        let vae = VideoDecoder::load(&cli.model_dir.join("vae_decoder_conv.safetensors"))?;
        let chunks = vae.decode_streaming_u8(&final_v_bdhwc, vae_chunk)?;
        drop(vae);
        let _ = mlx_rs::memory::clear_cache();
        chunks
    };
    let (v_act, v_peak, _) = mem();
    println!(
        "[vae] TOTAL decode ({dec_mode}) in {:.2}s (active {:.2} GB, peak {:.2} GB)",
        t_vae.elapsed().as_secs_f64(),
        gb(v_act),
        gb(v_peak),
    );

    // Stage 4: Optional Audio VAE + BigVGANv2 Vocoder -> WAV
    let audio_vae_path = cli.model_dir.join("audio_vae.safetensors");
    let vocoder_path = cli.model_dir.join("vocoder.safetensors");
    let wav_out_path = if let Some(od) = &cli.out_dir {
        std::fs::create_dir_all(od)?;
        od.join("audio.wav")
    } else {
        cli.output.with_extension("tmp.wav")
    };
    let wrote_wav = if let Some(ref final_a_tokens) = final_a_tokens {
        if !cli.no_audio && audio_vae_path.is_file() && vocoder_path.is_file() {
            let t_aud = std::time::Instant::now();
            let adec = AudioDecoder::load(&audio_vae_path)?;
            let mel = adec.decode_mel(final_a_tokens)?;
            drop(adec);
            let _ = mlx_rs::memory::clear_cache();

            let voc = BigVGANVocoder::load(&vocoder_path)?;
            let (wav, sample_rate) = voc.forward(&mel)?;
            drop(voc);
            let _ = mlx_rs::memory::clear_cache();

            write_wav_stereo_i16(&wav, sample_rate, &wav_out_path, cli.audio_norm_db)?;
            let norm_lbl = match cli.audio_norm_db {
                Some(db) => format!(" (peak norm {db:.1} dBFS)"),
                None => String::new(),
            };
            println!(
                "[audio] decoded {} stereo samples @ {}kHz{norm_lbl} in {:.1}s",
                wav.shape()[0],
                sample_rate / 1000,
                t_aud.elapsed().as_secs_f64()
            );
            true
        } else {
            false
        }
    } else {
        false
    };

    let out_h = u8_chunks[0].shape()[1];
    let out_w = u8_chunks[0].shape()[2];
    if let Some(od) = &cli.out_dir {
        let t_png = std::time::Instant::now();
        let n_png = write_png_dir_from_u8_chunks(&u8_chunks, out_w, out_h, od)?;
        let (act, peak, _) = mem();
        println!(
            "[ltx-rust] DONE -> {} ({n_png} PNGs {}x{}{}, {:.1}s, active {:.2} GB, peak {:.2} GB)",
            od.display(),
            out_w,
            out_h,
            if wrote_wav { " + audio.wav" } else { "" },
            t_png.elapsed().as_secs_f64(),
            gb(act),
            gb(peak),
        );
    } else {
        let wav_ref = if wrote_wav { Some(wav_out_path.as_path()) } else { None };
        write_mp4_from_u8_chunks(&u8_chunks, out_w, out_h, cli.fps, &cli.output, wav_ref)?;
        if wrote_wav {
            let _ = std::fs::remove_file(&wav_out_path);
        }
        let (act, peak, _) = mem();
        println!(
            "[ltx-rust] DONE -> {} ({}x{}, active {:.2} GB, peak {:.2} GB)",
            cli.output.display(),
            out_w,
            out_h,
            gb(act),
            gb(peak),
        );
    }
    Ok(())
}
