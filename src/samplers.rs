//! Distilled Flow-Matching Samplers: `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_sde`, `res_2s` + optional 2-pass CFG.
use crate::dit::LtxDit;
use crate::nnx::{e, sc};
use anyhow::Result;
use mlx_rs::{Array, Dtype};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerKind {
    Euler,
    EulerA,
    Dpmpp2m,
    Dpmpp2mSde,
    Res2s,
}

impl SamplerKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_lowercase().replace('-', "_").as_str() {
            "euler" => Self::Euler,
            "euler_a" | "eulera" | "ancestral" => Self::EulerA,
            "dpmpp_2m" | "dpm++2m" | "dpmpp2m" => Self::Dpmpp2m,
            "dpmpp_2m_sde" | "dpm++2msde" | "dpmpp2msde" => Self::Dpmpp2mSde,
            "res_2s" | "res2s" => Self::Res2s,
            other => {
                eprintln!("[sampler] unknown sampler '{other}', falling back to euler_a");
                Self::EulerA
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::EulerA => "euler_a",
            Self::Dpmpp2m => "dpmpp_2m",
            Self::Dpmpp2mSde => "dpmpp_2m_sde",
            Self::Res2s => "res_2s",
        }
    }
}

pub struct DenoiseConfig {
    pub sigmas: Vec<f32>,
    pub sampler: SamplerKind,
    pub seed: u64,
    pub same_seed: bool,
    pub video_cfg: f32,
    pub audio_cfg: f32,
    pub video_rescale: f32,
    pub audio_rescale: f32,
    pub chunk_tokens: Option<i32>,
    pub preview_dir: Option<std::path::PathBuf>,
    pub latent_dims: (i32, i32, i32),
    pub fps: f32,
    pub sol_taus: Option<Vec<f32>>,
    pub sol_min_tokens: i32,
    pub freeze_audio: bool,
}

/// Optional I2V frame-0 conditioning pinned during denoising.
pub struct I2VCond {
    pub clean_frame0: Array, // (1, H*W, 128)
    pub n_frame0_tokens: i32,
    pub strength: f32,
}

/// Per-step CFG Rescale: matches `x_cfg` standard deviation back toward `x_pos`
/// to prevent audio clipping/distortion and video color oversaturation under CFG.
fn cfg_rescale(x_pos: &Array, x_cfg: &Array, rescale: f32) -> Result<Array> {
    if rescale <= 0.0 {
        return Ok(x_cfg.clone());
    }
    let eps = sc(1e-8, Dtype::Float32)?;
    let mp = x_pos.mean(false).map_err(e)?;
    let dp = x_pos.subtract(&mp).map_err(e)?;
    let std_p = dp.multiply(&dp).map_err(e)?.mean(false).map_err(e)?.add(&eps).map_err(e)?.sqrt().map_err(e)?;

    let mc = x_cfg.mean(false).map_err(e)?;
    let dc = x_cfg.subtract(&mc).map_err(e)?;
    let std_c = dc.multiply(&dc).map_err(e)?.mean(false).map_err(e)?.add(&eps).map_err(e)?.sqrt().map_err(e)?;

    let factor = std_p.divide(&std_c).map_err(e)?;
    let x_rescaled = x_cfg.multiply(&factor).map_err(e)?;
    let r = sc(rescale.clamp(0.0, 1.0), Dtype::Float32)?;
    let omr = sc(1.0 - rescale.clamp(0.0, 1.0), Dtype::Float32)?;
    x_rescaled
        .multiply(&r)
        .map_err(e)?
        .add(x_cfg.multiply(&omr).map_err(e)?)
        .map_err(e)
}

/// Per-token (per-time-frame) CFG Rescale along `axis = -1` for audio latents:
/// prevents active speech frames from overshooting into BigVGAN `tanh()` clipping
/// even when the rest of the clip is quiet/silent.
fn cfg_rescale_per_token(x_pos: &Array, x_cfg: &Array, rescale: f32) -> Result<Array> {
    if rescale <= 0.0 {
        return Ok(x_cfg.clone());
    }
    let eps = sc(1e-8, Dtype::Float32)?;
    let mp = x_pos.mean_axis(-1, true).map_err(e)?;
    let dp = x_pos.subtract(&mp).map_err(e)?;
    let std_p = dp
        .multiply(&dp)
        .map_err(e)?
        .mean_axis(-1, true)
        .map_err(e)?
        .add(&eps)
        .map_err(e)?
        .sqrt()
        .map_err(e)?;

    let mc = x_cfg.mean_axis(-1, true).map_err(e)?;
    let dc = x_cfg.subtract(&mc).map_err(e)?;
    let std_c = dc
        .multiply(&dc)
        .map_err(e)?
        .mean_axis(-1, true)
        .map_err(e)?
        .add(&eps)
        .map_err(e)?
        .sqrt()
        .map_err(e)?;

    let factor = std_p.divide(&std_c).map_err(e)?;
    let x_rescaled = x_cfg.multiply(&factor).map_err(e)?;
    let r = sc(rescale.clamp(0.0, 1.0), Dtype::Float32)?;
    let omr = sc(1.0 - rescale.clamp(0.0, 1.0), Dtype::Float32)?;
    x_rescaled
        .multiply(&r)
        .map_err(e)?
        .add(x_cfg.multiply(&omr).map_err(e)?)
        .map_err(e)
}

/// Convert velocity prediction `v` to denoised `x0 = x - sigma * v`.
fn to_denoised(x: &Array, v: &Array, sigma: f32) -> Result<Array> {
    let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
    let vf = v.as_dtype(Dtype::Float32).map_err(e)?;
    let s = sc(sigma, Dtype::Float32)?;
    xf.subtract(vf.multiply(&s).map_err(e)?).map_err(e)
}

/// Deterministic Euler step from `sigma` to `sigma_next` given `denoised` x0.
fn euler_step(x: &Array, denoised: &Array, sigma: f32, sigma_next: f32) -> Result<Array> {
    if sigma_next <= 0.0 {
        return Ok(denoised.clone());
    }
    let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
    let d = xf
        .subtract(denoised)
        .map_err(e)?
        .multiply(sc(1.0 / sigma.max(1e-7), Dtype::Float32)?)
        .map_err(e)?;
    let dt = sc(sigma_next - sigma, Dtype::Float32)?;
    xf.add(d.multiply(&dt).map_err(e)?).map_err(e)
}

/// Rectified-flow Ancestral (SDE) Euler step (eta=1.0, variance-preserving, 100% parity with LTX-2.5).
fn ancestral_euler_step(
    x: &Array,
    denoised: &Array,
    sigma: f32,
    sigma_next: f32,
    key: &Array,
) -> Result<Array> {
    if sigma_next <= 0.0 {
        return Ok(denoised.clone());
    }
    let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
    let df = denoised.as_dtype(Dtype::Float32).map_err(e)?;
    let s = sigma.max(1e-7) as f64;
    let sn = sigma_next as f64;
    let sigma_down = sn * (sn / s);
    let sd_ratio = (sigma_down / s) as f32;
    let next_det = xf
        .multiply(sc(sd_ratio, Dtype::Float32)?)
        .map_err(e)?
        .add(df.multiply(sc(1.0 - sd_ratio, Dtype::Float32)?).map_err(e)?)
        .map_err(e)?;
    let alpha_next = 1.0 - sn;
    let alpha_down = (1.0 - sigma_down).max(1e-7);
    let a_ratio = alpha_next / alpha_down;
    let renoise = (sn * sn - sigma_down * sigma_down * a_ratio * a_ratio).max(0.0).sqrt() as f32;
    let scaled = next_det.multiply(sc(a_ratio as f32, Dtype::Float32)?).map_err(e)?;
    if renoise <= 0.0 {
        return Ok(scaled);
    }
    let noise = mlx_rs::random::normal::<f32>(xf.shape(), None, None, Some(key)).map_err(e)?;
    scaled
        .add(noise.multiply(sc(renoise, Dtype::Float32)?).map_err(e)?)
        .map_err(e)
}

/// Flow-matching log-SNR: `lambda(s) = ln((1 - s) / s)`.
fn flow_lam(s: f32) -> f64 {
    let s64 = s as f64;
    if s64 >= 1.0 {
        f64::NEG_INFINITY
    } else if s64 <= 0.0 {
        f64::INFINITY
    } else {
        ((1.0 - s64) / s64).ln()
    }
}

/// Rectified-flow DPM-Solver++(2M) (deterministic 2nd-order multistep, 1 NFE/step).
fn dpmpp_2m_step(
    x: &Array,
    denoised: &Array,
    old_x0: &mut Option<Array>,
    h_last: &mut Option<f64>,
    sigma: f32,
    sigma_next: f32,
) -> Result<Array> {
    let df = denoised.as_dtype(Dtype::Float32).map_err(e)?;
    if sigma_next <= 0.0 {
        *old_x0 = None;
        *h_last = None;
        return Ok(df);
    }
    let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
    let h = flow_lam(sigma_next) - flow_lam(sigma);
    let r_x = sigma_next / sigma.max(1e-7);
    let d = if let (Some(prev), Some(hl)) = (old_x0.as_ref(), *h_last) {
        if hl.is_finite() && h.is_finite() && h > 0.0 {
            let r = hl / h;
            let c1 = (1.0 + 1.0 / (2.0 * r)) as f32;
            let c2 = (1.0 / (2.0 * r)) as f32;
            df.multiply(sc(c1, Dtype::Float32)?)
                .map_err(e)?
                .subtract(prev.multiply(sc(c2, Dtype::Float32)?).map_err(e)?)
                .map_err(e)?
        } else {
            df.clone()
        }
    } else {
        df.clone()
    };
    let out = xf
        .multiply(sc(r_x, Dtype::Float32)?)
        .map_err(e)?
        .add(d.multiply(sc(1.0 - r_x, Dtype::Float32)?).map_err(e)?)
        .map_err(e)?;
    *old_x0 = Some(df);
    *h_last = Some(h);
    Ok(out)
}

/// Rectified-flow DPM-Solver++(2M) SDE midpoint (2nd-order multistep + VP noise, 1 NFE/step).
fn dpmpp_2m_sde_step(
    x: &Array,
    denoised: &Array,
    old_x0: &mut Option<Array>,
    h_last: &mut Option<f64>,
    sigma: f32,
    sigma_next: f32,
    noise_key: &Array,
) -> Result<Array> {
    let df = denoised.as_dtype(Dtype::Float32).map_err(e)?;
    if sigma_next <= 0.0 {
        *old_x0 = None;
        *h_last = None;
        return Ok(df);
    }
    let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
    let h = flow_lam(sigma_next) - flow_lam(sigma);
    if !h.is_finite() || h <= 0.0 {
        *old_x0 = Some(df.clone());
        *h_last = Some(h);
        return ancestral_euler_step(x, &df, sigma, sigma_next, noise_key);
    }
    let eta = 1.0f64;
    let a_n = 1.0 - (sigma_next as f64);
    let he = h * eta;
    let coef_x = ((sigma_next as f64) / (sigma as f64).max(1e-7)) * (-he).exp();
    let coef_d = a_n * (-(-(h + he)).exp_m1());
    let mut out = xf
        .multiply(sc(coef_x as f32, Dtype::Float32)?)
        .map_err(e)?
        .add(df.multiply(sc(coef_d as f32, Dtype::Float32)?).map_err(e)?)
        .map_err(e)?;
    if let (Some(prev), Some(hl)) = (old_x0.as_ref(), *h_last) {
        if hl.is_finite() && hl > 0.0 {
            let r = hl / h;
            let corr = (0.5 * coef_d / r) as f32;
            out = out
                .add(
                    df.subtract(prev)
                        .map_err(e)?
                        .multiply(sc(corr, Dtype::Float32)?)
                        .map_err(e)?,
                )
                .map_err(e)?;
        }
    }
    let renoise = ((sigma_next as f64) * (-(-2.0 * he).exp_m1()).max(0.0).sqrt()) as f32;
    if renoise > 0.0 {
        let noise = mlx_rs::random::normal::<f32>(xf.shape(), None, None, Some(noise_key)).map_err(e)?;
        out = out
            .add(noise.multiply(sc(renoise, Dtype::Float32)?).map_err(e)?)
            .map_err(e)?;
    }
    *old_x0 = Some(df);
    *h_last = Some(h);
    Ok(out)
}

fn res2s_phi(j: usize, neg_h: f64) -> f64 {
    if neg_h.abs() < 1e-10 {
        let mut fact = 1.0f64;
        for k in 2..=j {
            fact *= k as f64;
        }
        return 1.0 / fact;
    }
    let mut rem = 0.0f64;
    let mut term = 1.0f64;
    for k in 0..j {
        if k > 0 {
            term *= neg_h / (k as f64);
        }
        rem += term;
    }
    (neg_h.exp() - rem) / neg_h.powi(j as i32)
}

fn res2s_coeffs(h: f64, c2: f64) -> (f64, f64, f64) {
    let a21 = c2 * res2s_phi(1, -h * c2);
    let b2 = res2s_phi(2, -h) / c2;
    let b1 = res2s_phi(1, -h) - b2;
    (a21, b1, b2)
}

fn res2s_sde_inject(sample: &Array, target: &Array, sigma: f32, sigma_next: f32, noise_key: &Array, eta: f64) -> Result<Array> {
    if sigma_next <= 0.0 || eta <= 0.0 {
        return target.as_dtype(Dtype::Float32).map_err(e);
    }
    let s64 = sigma as f64;
    let sn64 = sigma_next as f64;
    let sigma_up = (sn64 * eta).min(sn64 * 0.9999);
    if sigma_up <= 0.0 || (s64 - sn64).abs() < 1e-7 {
        return target.as_dtype(Dtype::Float32).map_err(e);
    }
    let sigma_signal = 1.0 - sn64;
    let sigma_residual = (sn64 * sn64 - sigma_up * sigma_up).max(0.0).sqrt();
    let alpha_ratio = sigma_signal + sigma_residual;
    let sigma_down = if alpha_ratio > 0.0 { sigma_residual / alpha_ratio } else { sn64 };

    let sf = sample.as_dtype(Dtype::Float32).map_err(e)?;
    let tf = target.as_dtype(Dtype::Float32).map_err(e)?;
    let eps_next = sf
        .subtract(&tf)
        .map_err(e)?
        .multiply(sc((1.0 / (s64 - sn64)) as f32, Dtype::Float32)?)
        .map_err(e)?;
    let denoised_next = sf
        .subtract(eps_next.multiply(sc(sigma, Dtype::Float32)?).map_err(e)?)
        .map_err(e)?;
    let noise = mlx_rs::random::normal::<f32>(sf.shape(), None, None, Some(noise_key)).map_err(e)?;
    denoised_next
        .add(eps_next.multiply(sc(sigma_down as f32, Dtype::Float32)?).map_err(e)?)
        .map_err(e)?
        .multiply(sc(alpha_ratio as f32, Dtype::Float32)?)
        .map_err(e)?
        .add(noise.multiply(sc(sigma_up as f32, Dtype::Float32)?).map_err(e)?)
        .map_err(e)
}

#[allow(clippy::too_many_arguments)]
pub fn run_denoise_loop(
    dit: &mut LtxDit,
    mut vx: Array,
    mut ax: Array,
    video_positions: &Array,
    audio_positions: &Array,
    pos_v_embeds: &Array,
    pos_a_embeds: &Array,
    neg_v_embeds: Option<&Array>,
    neg_a_embeds: Option<&Array>,
    i2v: Option<&I2VCond>,
    cfg: &DenoiseConfig,
    stage_label: &str,
) -> Result<(Array, Array)> {
    let n_steps = cfg.sigmas.len().saturating_sub(1);
    let do_cfg = (cfg.video_cfg > 1.0 || cfg.audio_cfg > 1.0) && neg_v_embeds.is_some();
    let n_vid = vx.shape()[1];

    // Pin frame 0 to I2V clean latent before step 0
    if let Some(ic) = i2v {
        if ic.strength > 0.0 && ic.n_frame0_tokens < n_vid {
            let tail = crate::nnx::sl(&vx, 1, ic.n_frame0_tokens, n_vid)?;
            let f0_clean = ic.clean_frame0.as_dtype(vx.dtype()).map_err(e)?;
            let f0_head = if ic.strength >= 0.999 {
                f0_clean
            } else {
                let f0_orig = crate::nnx::sl(&vx, 1, 0, ic.n_frame0_tokens)?;
                f0_clean
                    .multiply(sc(ic.strength, vx.dtype())?)
                    .map_err(e)?
                    .add(f0_orig.multiply(sc(1.0 - ic.strength, vx.dtype())?).map_err(e)?)
                    .map_err(e)?
            };
            vx = mlx_rs::ops::concatenate(&[f0_head, tail], 1).map_err(e)?;
        }
    }

    let mut v_old_x0: Option<Array> = None;
    let mut v_h_last: Option<f64> = None;
    let mut a_old_x0: Option<Array> = None;
    let mut a_h_last: Option<f64> = None;

    println!("[{stage_label}] sampler={} ({n_steps} steps)", cfg.sampler.name());

    let eval_denoised = |dit: &mut LtxDit,
                         cur_vx: &Array,
                         cur_ax: &Array,
                         s_val: f32,
                         sol_rt: Option<&crate::sol::SolRuntime>|
     -> Result<(Array, Array)> {
        let i2v_f0 = i2v.and_then(|ic| {
            if ic.strength > 0.0 && ic.n_frame0_tokens < n_vid {
                Some((ic.n_frame0_tokens, s_val * (1.0 - ic.strength)))
            } else {
                None
            }
        });
        let a_sig = if cfg.freeze_audio { 0.0 } else { s_val };
        let (v_vel_pos, a_vel_pos) = dit.forward(
            cur_vx,
            cur_ax,
            video_positions,
            audio_positions,
            pos_v_embeds,
            pos_a_embeds,
            s_val,
            a_sig,
            i2v_f0,
            cfg.chunk_tokens,
            sol_rt,
        )?;
        if do_cfg {
            let nv = neg_v_embeds.unwrap();
            let na = neg_a_embeds.unwrap_or(pos_a_embeds);
            let (v_vel_neg, a_vel_neg) = dit.forward(
                cur_vx,
                cur_ax,
                video_positions,
                audio_positions,
                nv,
                na,
                s_val,
                a_sig,
                i2v_f0,
                cfg.chunk_tokens,
                sol_rt,
            )?;
            let vd_pos = to_denoised(cur_vx, &v_vel_pos, s_val)?;
            let vd_neg = to_denoised(cur_vx, &v_vel_neg, s_val)?;
            let vd_raw = vd_neg
                .add(
                    vd_pos
                        .subtract(&vd_neg)
                        .map_err(e)?
                        .multiply(sc(cfg.video_cfg, Dtype::Float32)?)
                        .map_err(e)?,
                )
                .map_err(e)?;
            let vd = cfg_rescale(&vd_pos, &vd_raw, cfg.video_rescale)?;
            let ad_pos = to_denoised(cur_ax, &a_vel_pos, s_val)?;
            let ad_neg = to_denoised(cur_ax, &a_vel_neg, s_val)?;
            let ad_raw = ad_neg
                .add(
                    ad_pos
                        .subtract(&ad_neg)
                        .map_err(e)?
                        .multiply(sc(cfg.audio_cfg, Dtype::Float32)?)
                        .map_err(e)?,
                )
                .map_err(e)?;
            let ad = cfg_rescale_per_token(&ad_pos, &ad_raw, cfg.audio_rescale)?;
            Ok((vd, ad))
        } else {
            Ok((
                to_denoised(cur_vx, &v_vel_pos, s_val)?,
                to_denoised(cur_ax, &a_vel_pos, s_val)?,
            ))
        }
    };

    let repin_f0 = |x_in: Array| -> Result<Array> {
        if let Some(ic) = i2v {
            if ic.strength >= 0.999 && ic.n_frame0_tokens < n_vid {
                let tail = crate::nnx::sl(&x_in, 1, ic.n_frame0_tokens, n_vid)?;
                let f0 = ic.clean_frame0.as_dtype(x_in.dtype()).map_err(e)?;
                return mlx_rs::ops::concatenate(&[f0, tail], 1).map_err(e);
            }
        }
        Ok(x_in)
    };

    for i in 0..n_steps {
        let t0 = std::time::Instant::now();
        let sigma = cfg.sigmas[i];
        let sigma_next = cfg.sigmas[i + 1];

        let sol_rt = cfg.sol_taus.as_ref().and_then(|taus| {
            if taus.is_empty() {
                return None;
            }
            let tau = taus[i.min(taus.len() - 1)];
            Some(crate::sol::SolRuntime {
                tau,
                tokens_per_frame: cfg.latent_dims.1 * cfg.latent_dims.2,
                min_tokens: cfg.sol_min_tokens,
            })
        });

        let (mut v_den, a_den) = eval_denoised(dit, &vx, &ax, sigma, sol_rt.as_ref())?;

        match cfg.sampler {
            SamplerKind::Euler => {
                vx = euler_step(&vx, &v_den, sigma, sigma_next)?;
                if !cfg.freeze_audio {
                    ax = euler_step(&ax, &a_den, sigma, sigma_next)?;
                }
            }
            SamplerKind::EulerA => {
                let (kv_s, ka_s) = if cfg.same_seed {
                    (cfg.seed, cfg.seed)
                } else {
                    (cfg.seed + (i as u64) * 2, cfg.seed + (i as u64) * 2 + 1)
                };
                let kv = mlx_rs::random::key(kv_s).map_err(e)?;
                vx = ancestral_euler_step(&vx, &v_den, sigma, sigma_next, &kv)?;
                if !cfg.freeze_audio {
                    let ka = mlx_rs::random::key(ka_s).map_err(e)?;
                    ax = ancestral_euler_step(&ax, &a_den, sigma, sigma_next, &ka)?;
                }
            }
            SamplerKind::Dpmpp2m => {
                vx = dpmpp_2m_step(&vx, &v_den, &mut v_old_x0, &mut v_h_last, sigma, sigma_next)?;
                if !cfg.freeze_audio {
                    ax = dpmpp_2m_step(&ax, &a_den, &mut a_old_x0, &mut a_h_last, sigma, sigma_next)?;
                }
            }
            SamplerKind::Dpmpp2mSde => {
                let (kv_s, ka_s) = if cfg.same_seed {
                    (cfg.seed, cfg.seed)
                } else {
                    (cfg.seed + (i as u64) * 2, cfg.seed + (i as u64) * 2 + 1)
                };
                let kv = mlx_rs::random::key(kv_s).map_err(e)?;
                vx = dpmpp_2m_sde_step(&vx, &v_den, &mut v_old_x0, &mut v_h_last, sigma, sigma_next, &kv)?;
                if !cfg.freeze_audio {
                    let ka = mlx_rs::random::key(ka_s).map_err(e)?;
                    ax = dpmpp_2m_sde_step(&ax, &a_den, &mut a_old_x0, &mut a_h_last, sigma, sigma_next, &ka)?;
                }
            }
            SamplerKind::Res2s => {
                // Distilled-safe 2nd-order Res2s Exponential Integrator:
                // - Terminal step (sigma_next <= 0): return clean denoised x0 directly (prevents 1.67x motion overshoot!)
                // - Default eta=0.0 (deterministic ODE, override via LTX_RES2S_ETA) for crisp, smear-free motion
                if sigma_next <= 0.0 {
                    vx = repin_f0(v_den)?;
                    if !cfg.freeze_audio {
                        ax = a_den;
                    }
                    v_den = vx.clone();
                } else {
                    let eta: f64 = std::env::var("LTX_RES2S_ETA")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0);
                    let c2 = 0.5f64;
                    let h = ((sigma as f64).max(1e-7) / (sigma_next as f64).max(1e-7)).ln();
                    let (a21, b1, b2) = res2s_coeffs(h, c2);
                    let sub_sigma = ((sigma as f64) * (sigma_next as f64)).sqrt() as f32;

                    let v_den1 = repin_f0(v_den)?;
                    let mut v_anchor = vx.as_dtype(Dtype::Float32).map_err(e)?;
                    let mut a_anchor = ax.as_dtype(Dtype::Float32).map_err(e)?;
                    let mut v_eps1 = v_den1.subtract(&v_anchor).map_err(e)?;
                    let mut a_eps1 = a_den.subtract(&a_anchor).map_err(e)?;

                    let v_mid_det = v_anchor
                        .add(v_eps1.multiply(sc((h * a21) as f32, Dtype::Float32)?).map_err(e)?)
                        .map_err(e)?;
                    let a_mid_det = a_anchor
                        .add(a_eps1.multiply(sc((h * a21) as f32, Dtype::Float32)?).map_err(e)?)
                        .map_err(e)?;

                    let kv_sub = mlx_rs::random::key(if cfg.same_seed { cfg.seed } else { cfg.seed + (i as u64) * 4 }).map_err(e)?;
                    let v_mid = repin_f0(res2s_sde_inject(&v_anchor, &v_mid_det, sigma, sub_sigma, &kv_sub, eta)?)?;
                    let a_mid = if cfg.freeze_audio {
                        ax.clone()
                    } else {
                        let ka_sub = mlx_rs::random::key(if cfg.same_seed { cfg.seed } else { cfg.seed + (i as u64) * 4 + 1 }).map_err(e)?;
                        res2s_sde_inject(&a_anchor, &a_mid_det, sigma, sub_sigma, &ka_sub, eta)?
                    };
                    mlx_rs::transforms::eval([&v_mid, &a_mid]).map_err(e)?;

                    if eta > 0.0 && h < 0.5 && sigma > 0.03 {
                        let ha = h * a21;
                        let inv_d = (1.0 / (1.0 - ha).max(1e-6)) as f32;
                        let ha_f = ha as f32;
                        v_anchor = v_mid
                            .as_dtype(Dtype::Float32)
                            .map_err(e)?
                            .subtract(v_den1.multiply(sc(ha_f, Dtype::Float32)?).map_err(e)?)
                            .map_err(e)?
                            .multiply(sc(inv_d, Dtype::Float32)?)
                            .map_err(e)?;
                        v_eps1 = v_den1.subtract(&v_anchor).map_err(e)?;
                        if !cfg.freeze_audio {
                            a_anchor = a_mid
                                .as_dtype(Dtype::Float32)
                                .map_err(e)?
                                .subtract(a_den.multiply(sc(ha_f, Dtype::Float32)?).map_err(e)?)
                                .map_err(e)?
                                .multiply(sc(inv_d, Dtype::Float32)?)
                                .map_err(e)?;
                            a_eps1 = a_den.subtract(&a_anchor).map_err(e)?;
                        }
                    }

                    let (v_den2_raw, a_den2) = eval_denoised(dit, &v_mid, &a_mid, sub_sigma, sol_rt.as_ref())?;
                    let v_den2 = repin_f0(v_den2_raw)?;
                    let v_eps2 = v_den2.subtract(&v_anchor).map_err(e)?;
                    let a_eps2 = a_den2.subtract(&a_anchor).map_err(e)?;

                    let v_next_det = v_anchor
                        .add(
                            v_eps1
                                .multiply(sc((h * b1) as f32, Dtype::Float32)?)
                                .map_err(e)?
                                .add(v_eps2.multiply(sc((h * b2) as f32, Dtype::Float32)?).map_err(e)?)
                                .map_err(e)?,
                        )
                        .map_err(e)?;
                    let a_next_det = a_anchor
                        .add(
                            a_eps1
                                .multiply(sc((h * b1) as f32, Dtype::Float32)?)
                                .map_err(e)?
                                .add(a_eps2.multiply(sc((h * b2) as f32, Dtype::Float32)?).map_err(e)?)
                                .map_err(e)?,
                        )
                        .map_err(e)?;

                    let kv_fin = mlx_rs::random::key(if cfg.same_seed { cfg.seed } else { cfg.seed + (i as u64) * 4 + 2 }).map_err(e)?;
                    vx = repin_f0(res2s_sde_inject(&v_anchor, &v_next_det, sigma, sigma_next, &kv_fin, eta)?)?;
                    if !cfg.freeze_audio {
                        let ka_fin = mlx_rs::random::key(if cfg.same_seed { cfg.seed } else { cfg.seed + (i as u64) * 4 + 3 }).map_err(e)?;
                        ax = res2s_sde_inject(&a_anchor, &a_next_det, sigma, sigma_next, &ka_fin, eta)?;
                    }
                    v_den = v_den2;
                }
            }
        }

        vx = repin_f0(vx)?;

        mlx_rs::transforms::eval([&vx, &ax]).map_err(e)?;
        if let Some(pdir) = &cfg.preview_dir {
            let pfile = pdir.join(format!("{stage_label}_step_{:02}.gif", i + 1));
            let _ = crate::preview::save_latent_preview_webp(
                &v_den,
                cfg.latent_dims.0,
                cfg.latent_dims.1,
                cfg.latent_dims.2,
                cfg.fps,
                &pfile,
            );
        }
        let (act, peak, _) = crate::nnx::mem();
        println!(
            "[{stage_label}] step {}/{n_steps} (σ={sigma:.4}→{sigma_next:.4}): {:.1}s  (active {:.2} GB, peak {:.2} GB)",
            i + 1,
            t0.elapsed().as_secs_f64(),
            crate::nnx::gb(act),
            crate::nnx::gb(peak),
        );
    }
    Ok((vx, ax))
}
