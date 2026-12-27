//! LTX-2.5 RoPE (SPLIT log-spaced frequency grid) and Video/Audio position grids.
use crate::nnx::{e, sl};
use anyhow::Result;
use mlx_rs::{ops, Array, Dtype};

pub const VIDEO_TEMPORAL_SCALE: i32 = 8;
pub const VIDEO_SPATIAL_SCALE: i32 = 32;
pub const AUDIO_DOWNSAMPLE_FACTOR: f32 = 4.0;
pub const AUDIO_HOP_LENGTH: f32 = 160.0;
pub const AUDIO_SAMPLE_RATE: f32 = 16000.0;
pub const AUDIO_LATENTS_PER_SECOND: f32 = AUDIO_SAMPLE_RATE / AUDIO_HOP_LENGTH / AUDIO_DOWNSAMPLE_FACTOR; // 25.0

pub fn compute_audio_token_count(num_video_frames: i32, frame_rate: f32) -> i32 {
    let duration = num_video_frames as f32 / frame_rate;
    (duration * AUDIO_LATENTS_PER_SECOND).round() as i32
}

/// 3D video positions `(1, F*H*W, 3)` float32: `[time_sec, height_px, width_px]`.
pub fn compute_video_positions(f: i32, h: i32, w: i32, frame_rate: f32) -> Result<Array> {
    let n = (f * h * w) as usize;
    let mut out = Vec::with_capacity(n * 3);
    for fi in 0..f {
        let s = ((fi * VIDEO_TEMPORAL_SCALE + 1 - VIDEO_TEMPORAL_SCALE) as f32).max(0.0);
        let en = (((fi + 1) * VIDEO_TEMPORAL_SCALE + 1 - VIDEO_TEMPORAL_SCALE) as f32).max(0.0);
        let t_mid = (s + en) * 0.5 / frame_rate;
        for hi in 0..h {
            let h_mid = hi as f32 * VIDEO_SPATIAL_SCALE as f32 + VIDEO_SPATIAL_SCALE as f32 * 0.5;
            for wi in 0..w {
                let w_mid = wi as f32 * VIDEO_SPATIAL_SCALE as f32 + VIDEO_SPATIAL_SCALE as f32 * 0.5;
                out.push(t_mid);
                out.push(h_mid);
                out.push(w_mid);
            }
        }
    }
    Ok(Array::from_slice(&out, &[1, f * h * w, 3]))
}

/// 1D audio positions `(1, T, 1)` float32 in seconds.
pub fn compute_audio_positions(num_tokens: i32) -> Result<Array> {
    let mut out = Vec::with_capacity(num_tokens as usize);
    for i in 0..num_tokens {
        let s = (i as f32 * AUDIO_DOWNSAMPLE_FACTOR + 1.0 - AUDIO_DOWNSAMPLE_FACTOR).max(0.0)
            * AUDIO_HOP_LENGTH
            / AUDIO_SAMPLE_RATE;
        let en = ((i + 1) as f32 * AUDIO_DOWNSAMPLE_FACTOR + 1.0 - AUDIO_DOWNSAMPLE_FACTOR).max(0.0)
            * AUDIO_HOP_LENGTH
            / AUDIO_SAMPLE_RATE;
        out.push((s + en) * 0.5);
    }
    Ok(Array::from_slice(&out, &[1, num_tokens, 1]))
}

/// Log-spaced frequency grid computed in f64 on host (matches upstream `frequencies_precision: float64`),
/// returned as f32 `(num_freqs,)`.
pub fn generate_freq_grid(theta: f64, num_pos_dims: usize, inner_dim: usize) -> Array {
    let n_elem = 2 * num_pos_dims;
    let num_freqs = inner_dim / n_elem;
    let mut vals = Vec::with_capacity(num_freqs);
    for i in 0..num_freqs {
        let frac = if num_freqs > 1 {
            i as f64 / (num_freqs - 1) as f64
        } else {
            0.0
        };
        let v = theta.powf(frac) * (std::f64::consts::PI / 2.0);
        vals.push(v as f32);
    }
    Array::from_slice(&vals, &[num_freqs as i32])
}

/// Precomputed SPLIT RoPE `(cos, sin)` each of shape `(B, H, N, head_dim / 2)` in float32.
#[derive(Clone)]
pub struct RopeFreqs {
    pub cos: Array,
    pub sin: Array,
}

pub fn precompute_rope_split(
    positions: &Array,
    inner_dim: i32,
    num_heads: i32,
    theta: f64,
    max_pos: &[i32],
) -> Result<RopeFreqs> {
    let sh = positions.shape();
    let (b, n, num_pos_dims) = (sh[0], sh[1], sh[2] as usize);
    let freq_indices = generate_freq_grid(theta, num_pos_dims, inner_dim as usize); // (num_freqs,)

    let mut fracs = Vec::with_capacity(num_pos_dims);
    for i in 0..num_pos_dims {
        let p_i = sl(positions, 2, i as i32, i as i32 + 1)?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        let inv = Array::from_f32(1.0 / max_pos[i] as f32);
        fracs.push(p_i.multiply(&inv).map_err(e)?);
    }
    let frac_pos = if fracs.len() == 1 {
        fracs.pop().unwrap()
    } else {
        ops::concatenate(&fracs, 2).map_err(e)?
    }; // (B, N, num_pos_dims)

    // (B, N, num_pos_dims, 1) * (num_freqs,) -> (B, N, num_pos_dims, num_freqs)
    let two = Array::from_f32(2.0);
    let one = Array::from_f32(1.0);
    let centered = frac_pos
        .multiply(&two)
        .map_err(e)?
        .subtract(&one)
        .map_err(e)?
        .reshape(&[b, n, num_pos_dims as i32, 1])
        .map_err(e)?;
    let scaled = centered.multiply(&freq_indices).map_err(e)?;
    // Transpose last two dims and flatten -> (B, N, num_freqs * num_pos_dims)
    let mut freqs = scaled
        .transpose_axes(&[0, 1, 3, 2])
        .map_err(e)?
        .reshape(&[b, n, -1])
        .map_err(e)?;

    let expected = inner_dim / 2;
    let cur = freqs.shape()[2];
    if expected > cur {
        let pad = Array::zeros::<f32>(&[b, n, expected - cur]).map_err(e)?;
        freqs = ops::concatenate(&[pad, freqs], 2).map_err(e)?;
    }

    let head_dim_half = inner_dim / (2 * num_heads);
    let cos = ops::cos(&freqs)
        .map_err(e)?
        .reshape(&[b, n, num_heads, head_dim_half])
        .map_err(e)?
        .transpose_axes(&[0, 2, 1, 3])
        .map_err(e)?;
    let sin = ops::sin(&freqs)
        .map_err(e)?
        .reshape(&[b, n, num_heads, head_dim_half])
        .map_err(e)?
        .transpose_axes(&[0, 2, 1, 3])
        .map_err(e)?;
    Ok(RopeFreqs { cos, sin })
}

/// Apply SPLIT RoPE to `x: (B, H, N, D)`.
pub fn apply_rope_split(x: &Array, rope: &RopeFreqs) -> Result<Array> {
    let dt = x.dtype();
    let cos_f = rope.cos.as_dtype(dt).map_err(e)?;
    let sin_f = rope.sin.as_dtype(dt).map_err(e)?;
    let half = x.shape()[3] / 2;
    let x1 = sl(x, 3, 0, half)?;
    let x2 = sl(x, 3, half, half * 2)?;
    let o1 = x1
        .multiply(&cos_f)
        .map_err(e)?
        .subtract(x2.multiply(&sin_f).map_err(e)?)
        .map_err(e)?;
    let o2 = x1
        .multiply(&sin_f)
        .map_err(e)?
        .add(x2.multiply(&cos_f).map_err(e)?)
        .map_err(e)?;
    ops::concatenate(&[o1, o2], 3).map_err(e)
}
