//! Pure-Rust LTX-2.5 Diffusion Video Decoder (`NADiffusionDecoder`, `vae_decoder_av.safetensors`, 796 MB).
//!
//! Architecture (100% parity with `ltx_core_mlx/model/video_vae/diffusion_decoder/`):
//! - `pad_to_floor` to `min_latent_shape = (3, 7, 7)` + trailing ghost-pad (`2` latent frames)
//! - Stages 1-3: `NABlock` (3D Neighborhood Attention + Axial RoPE + SwiGLU) + `LinearPixelShuffleUpsample`
//! - Immediate release of Stages 1-3 weights (~650 MB freed before Stage 4-5!)
//! - Stage 4-5 (Spatio-Temporally Tiled + Temporal-Streaming Accumulator):
//!   - Trailing temporal tile runs Stage 4 WITH ghost frames and crops after `det_stages[3]`
//!   - Stage 5 1-step (`t=1.0`) `ChunkedDiffusionNABlock`s (`W_CHUNKS=4`, `halo=5`)
//!   - GPU-broadcast 3D boolean window masks in `na3d` + shared RoPE `cos`/`sin` for Q/K
//!   - Exact complementary trapezoidal overlap blending with temporal streaming (`~350-500 MB` CPU buf)
use crate::adaln::get_timestep_embedding;
#[cfg(feature = "metal")]
use crate::diff_vae_kernels;
use crate::nnx::{e, sc, silu, sl, Linear};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{fast, ops, Array, Dtype};
use std::path::Path;
use std::sync::OnceLock;

type Kernel = (i32, i32, i32);

#[cfg(feature = "metal")]
fn use_metal_kernels() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LTX_DIFF_VAE_METAL")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

#[cfg(not(feature = "metal"))]
fn use_metal_kernels() -> bool {
    false
}

struct RmsNormF32 {
    weight: Array,
    eps: f32,
}

impl RmsNormF32 {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{p}.weight"))?.as_dtype(Dtype::Float32).map_err(e)?,
            eps: 1e-6,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        #[cfg(feature = "metal")]
        if use_metal_kernels() && x.ndim() == 5 {
            return diff_vae_kernels::rms_norm_metal(x, &self.weight);
        }
        let dt = x.dtype();
        let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
        fast::rms_norm(&xf, Some(&self.weight), self.eps)
            .map_err(e)?
            .as_dtype(dt)
            .map_err(e)
    }

    fn forward_adaln(&self, x: &Array, scale1_f32: &Array, shift_f32: &Array) -> Result<Array> {
        #[cfg(feature = "metal")]
        if use_metal_kernels() && x.ndim() == 5 {
            return diff_vae_kernels::rms_norm_adaln_metal(x, &self.weight, scale1_f32, shift_f32);
        }
        let dt = x.dtype();
        let dim = self.weight.shape()[0];
        let s1 = scale1_f32.reshape(&[1, 1, 1, 1, dim]).map_err(e)?.as_dtype(dt).map_err(e)?;
        let sh = shift_f32.reshape(&[1, 1, 1, 1, dim]).map_err(e)?.as_dtype(dt).map_err(e)?;
        self.forward(x)?.multiply(&s1).map_err(e)?.add(&sh).map_err(e)
    }
}

struct SwiGLU {
    w_gate_up: Linear,
    w_down: Linear,
}

impl SwiGLU {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let w_gate = Linear::load(w, &format!("{p}.w_gate"))?;
        let w_up = Linear::load(w, &format!("{p}.w_up"))?;
        let w_gate_up = Linear::concat_rows(w_gate, w_up)?;
        Ok(Self {
            w_gate_up,
            w_down: Linear::load(w, &format!("{p}.w_down"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let gu = self.w_gate_up.forward(x)?;
        #[cfg(feature = "metal")]
        if use_metal_kernels() && gu.ndim() == 5 {
            let act = diff_vae_kernels::swiglu_act_metal(&gu)?;
            drop(gu);
            return self.w_down.forward(&act);
        }
        let hdim = gu.shape()[gu.ndim() - 1] / 2;
        let g = silu(&sl(&gu, -1, 0, hdim)?)?;
        let u = sl(&gu, -1, hdim, hdim * 2)?;
        self.w_down.forward(&g.multiply(&u).map_err(e)?)
    }
}

fn pixel_shuffle_3d(x: &Array, stride: Kernel) -> Result<Array> {
    let sh = x.shape();
    let (b, t, h, w, cp) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let (p1, p2, p3) = stride;
    let c = cp / (p1 * p2 * p3);
    x.reshape(&[b, t, h, w, c, p1, p2, p3])
        .map_err(e)?
        .transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])
        .map_err(e)?
        .reshape(&[b, t * p1, h * p2, w * p3, c])
        .map_err(e)
}

/// `(B, F, H, W, 3)` -> `(B, F, H/p, W/p, 3*p*p)` with channel order `(c, r_W, q_H)`.
fn patchify_pixels_bfhwc(x: &Array, p: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, f, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    x.reshape(&[b, f, h / p, p, w / p, p, c])
        .map_err(e)?
        .transpose_axes(&[0, 1, 2, 4, 6, 5, 3])
        .map_err(e)?
        .reshape(&[b, f, h / p, w / p, c * p * p])
        .map_err(e)
}

/// `(B, F, H/p, W/p, 3*p*p)` -> `(B, F, H, W, 3)` with channel order `(c, r_W, q_H)`.
fn unpatchify_pixels_bfhwc(tokens: &Array, p: i32, c: i32) -> Result<Array> {
    let sh = tokens.shape();
    let (b, f, hq, wr) = (sh[0], sh[1], sh[2], sh[3]);
    tokens
        .reshape(&[b, f, hq, wr, c, p, p])
        .map_err(e)?
        .transpose_axes(&[0, 1, 2, 6, 3, 5, 4])
        .map_err(e)?
        .reshape(&[b, f, hq * p, wr * p, c])
        .map_err(e)
}

struct LinearPixelShuffleUpsample {
    proj: Linear,
    stride: Kernel,
}

impl LinearPixelShuffleUpsample {
    fn load(w: &Weights, p: &str, stride: Kernel) -> Result<Self> {
        Ok(Self {
            proj: Linear::load(w, &format!("{p}.proj"))?,
            stride,
        })
    }

    fn forward(&self, x: &Array, drop_leading_frame: bool) -> Result<Array> {
        let sh = x.shape();
        let (t, h, w) = (sh[1], sh[2], sh[3]);
        // T-chunk large upsamples (e.g. Stage 4->5: 512->2048) to flatten peak RAM spikes
        if t > 4 && (t * h * w) > 32_768 {
            let chunk_t = 4i32;
            let mut parts = Vec::with_capacity(((t + chunk_t - 1) / chunk_t) as usize);
            let mut ts = 0;
            while ts < t {
                let te = (ts + chunk_t).min(t);
                let sub = sl(x, 1, ts, te)?;
                let mut y = pixel_shuffle_3d(&self.proj.forward(&sub)?, self.stride)?;
                if self.stride.0 == 2 && drop_leading_frame && ts == 0 {
                    let yt = y.shape()[1];
                    y = sl(&y, 1, 1, yt)?;
                }
                y.eval().map_err(e)?;
                parts.push(y);
                ts = te;
            }
            return ops::concatenate(&parts, 1).map_err(e);
        }
        let mut y = pixel_shuffle_3d(&self.proj.forward(x)?, self.stride)?;
        if self.stride.0 == 2 && drop_leading_frame {
            let yt = y.shape()[1];
            y = sl(&y, 1, 1, yt)?;
        }
        Ok(y)
    }
}

/// Axial 3D RoPE with interleaved pairs on `(B, T, H, W, heads, head_dim=64)` (split `(16, 24, 24)`).
fn inv_freqs_f32(dim: i32) -> Array {
    let half = (dim / 2) as usize;
    let mut vals = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (dim as f64);
        vals.push((1.0 / 10000.0f64.powf(exp)) as f32);
    }
    Array::from_slice(&vals, &[half as i32])
}

struct AxialRopeTables {
    ct: Array,
    st: Array,
    ch: Array,
    sh: Array,
    cw: Array,
    sw: Array,
}

impl AxialRopeTables {
    fn build(t_pos: &Array, h_pos: &Array, w_pos: &Array, inv: &(Array, Array, Array)) -> Result<Self> {
        let (d_t, d_h, d_w) = (16, 24, 24);
        let t_len = t_pos.shape()[0];
        let h_len = h_pos.shape()[0];
        let w_len = w_pos.shape()[0];
        let ang_t = t_pos
            .reshape(&[t_len, 1])
            .map_err(e)?
            .multiply(&inv.0.reshape(&[1, d_t / 2]).map_err(e)?)
            .map_err(e)?
            .reshape(&[1, t_len, 1, 1, 1, d_t / 2])
            .map_err(e)?;
        let ang_h = h_pos
            .reshape(&[h_len, 1])
            .map_err(e)?
            .multiply(&inv.1.reshape(&[1, d_h / 2]).map_err(e)?)
            .map_err(e)?
            .reshape(&[1, 1, h_len, 1, 1, d_h / 2])
            .map_err(e)?;
        let ang_w = w_pos
            .reshape(&[w_len, 1])
            .map_err(e)?
            .multiply(&inv.2.reshape(&[1, d_w / 2]).map_err(e)?)
            .map_err(e)?
            .reshape(&[1, 1, 1, w_len, 1, d_w / 2])
            .map_err(e)?;
        Ok(Self {
            ct: ops::cos(&ang_t).map_err(e)?,
            st: ops::sin(&ang_t).map_err(e)?,
            ch: ops::cos(&ang_h).map_err(e)?,
            sh: ops::sin(&ang_h).map_err(e)?,
            cw: ops::cos(&ang_w).map_err(e)?,
            sw: ops::sin(&ang_w).map_err(e)?,
        })
    }

    fn apply(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
        let (d_t, d_h, d_w) = (16, 24, 24);
        let pt = sl(&xf, 5, 0, d_t)?;
        let ph = sl(&xf, 5, d_t, d_t + d_h)?;
        let pw = sl(&xf, 5, d_t + d_h, d_t + d_h + d_w)?;
        let rt = rotate_interleaved_cs(&pt, &self.ct, &self.st)?;
        let rh = rotate_interleaved_cs(&ph, &self.ch, &self.sh)?;
        let rw = rotate_interleaved_cs(&pw, &self.cw, &self.sw)?;
        ops::concatenate(&[rt, rh, rw], 5)
            .map_err(e)?
            .as_dtype(dt)
            .map_err(e)
    }
}

fn rotate_interleaved_cs(x: &Array, c: &Array, s: &Array) -> Result<Array> {
    let sh = x.shape();
    let d = sh[5];
    let half = d / 2;
    let pairs = x
        .reshape(&[sh[0], sh[1], sh[2], sh[3], sh[4], half, 2])
        .map_err(e)?;
    let xe = sl(&pairs, 6, 0, 1)?
        .reshape(&[sh[0], sh[1], sh[2], sh[3], sh[4], half])
        .map_err(e)?;
    let xo = sl(&pairs, 6, 1, 2)?
        .reshape(&[sh[0], sh[1], sh[2], sh[3], sh[4], half])
        .map_err(e)?;
    let re = xe.multiply(c).map_err(e)?.subtract(xo.multiply(s).map_err(e)?).map_err(e)?;
    let ro = xe.multiply(s).map_err(e)?.add(xo.multiply(c).map_err(e)?).map_err(e)?;
    let st = ops::concatenate(
        &[
            re.reshape(&[sh[0], sh[1], sh[2], sh[3], sh[4], half, 1]).map_err(e)?,
            ro.reshape(&[sh[0], sh[1], sh[2], sh[3], sh[4], half, 1]).map_err(e)?,
        ],
        6,
    )
    .map_err(e)?;
    st.reshape(sh).map_err(e)
}

fn window_start(len: i32, k: i32, idx: i32) -> i32 {
    let ke = k.min(len);
    (idx - ke / 2).clamp(0, len - ke)
}

struct AxisPlan {
    q0s: Vec<i32>,
    s0s: Vec<i32>,
    bsize: i32,
    slab: i32,
    k_eff: i32,
}

fn build_axis_plan(len: i32, k: i32, block: i32) -> AxisPlan {
    let k_eff = k.min(len);
    let bsize = block.min(len - k_eff + 1).max(1);
    let slab = bsize + k_eff - 1;
    let mut q0s = Vec::new();
    let mut s0s = Vec::new();
    let mut q0 = 0;
    while q0 < len {
        q0s.push(q0);
        s0s.push(window_start(len, k, q0).min(len - slab));
        q0 += bsize;
    }
    AxisPlan {
        q0s,
        s0s,
        bsize,
        slab,
        k_eff,
    }
}

/// Exact 3D Neighborhood Attention (`na3d`) via block-batched `scaled_dot_product_attention`
/// with vectorized `take_axis` 3D boolean masks + 1-deep `async_eval` CPU/GPU pipelining.
/// `q, k, v`: `(1, T, H, W, heads, head_dim)`, `q` pre-scaled (`scale=1.0`).
fn na3d(q: &Array, k: &Array, v: &Array, kernel: Kernel) -> Result<Array> {
    let sh = q.shape();
    let (t, h, w, heads, hdim) = (sh[1], sh[2], sh[3], sh[4], sh[5]);
    let pt = build_axis_plan(t, kernel.0, 4);
    let ph = build_axis_plan(h, kernel.1, 8);
    let pw = build_axis_plan(w, kernel.2, 8);

    // Build per-axis 2D boolean masks once and stack along axis 0 for single-op batched `take_axis`
    let make_axis_masks = |len: i32, p: &AxisPlan| -> Vec<Array> {
        p.q0s
            .iter()
            .zip(p.s0s.iter())
            .map(|(&q0, &s0)| {
                let mut m = vec![false; (p.bsize * p.slab) as usize];
                for qi_l in 0..p.bsize {
                    let qi = (q0 + qi_l).min(len - 1);
                    let ws = window_start(len, p.k_eff, qi);
                    for si_l in 0..p.slab {
                        let si = s0 + si_l;
                        if si >= ws && si < ws + p.k_eff {
                            m[(qi_l * p.slab + si_l) as usize] = true;
                        }
                    }
                }
                Array::from_slice(&m, &[1, p.bsize, p.slab])
            })
            .collect()
    };
    let (nt, nh, nw) = (pt.q0s.len(), ph.q0s.len(), pw.q0s.len());
    let mt_all = ops::concatenate(&make_axis_masks(t, &pt), 0)
        .map_err(e)?
        .reshape(&[nt as i32, pt.bsize, 1, 1, pt.slab, 1, 1])
        .map_err(e)?;
    let mh_all = ops::concatenate(&make_axis_masks(h, &ph), 0)
        .map_err(e)?
        .reshape(&[nh as i32, 1, ph.bsize, 1, 1, ph.slab, 1])
        .map_err(e)?;
    let mw_all = ops::concatenate(&make_axis_masks(w, &pw), 0)
        .map_err(e)?
        .reshape(&[nw as i32, 1, 1, pw.bsize, 1, 1, pw.slab])
        .map_err(e)?;

    let lq = pt.bsize * ph.bsize * pw.bsize;
    let lk = pt.slab * ph.slab * pw.slab;
    // 32 blocks x 4 heads = 128 parallel SDPA heads (saturates GPU while keeping 1-deep async_eval peak flat!)
    let max_blocks: usize = std::env::var("LTX_DIFF_VAE_MAX_BLOCKS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32)
        .clamp(8, 128);

    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(nt * nh * nw);
    for ti in 0..nt {
        for hi in 0..nh {
            for wi in 0..nw {
                blocks.push((ti, hi, wi));
            }
        }
    }

    // Incremental row/plane assembly frees `og` Metal buffers as soon as each (ti, hi) row completes
    let mut w_row_buf: Vec<Array> = Vec::with_capacity(nw);
    let mut h_plane_buf: Vec<Array> = Vec::with_capacity(nh);
    let mut t_parts: Vec<Array> = Vec::with_capacity(nt);

    let mut drain_group = |og: Array, grp: &[(usize, usize, usize)]| -> Result<()> {
        og.eval().map_err(e)?;
        for (gi, &(ti, hi, wi)) in grp.iter().enumerate() {
            let valid_t = (t - pt.q0s[ti]).min(pt.bsize);
            let valid_h = (h - ph.q0s[hi]).min(ph.bsize);
            let valid_w = (w - pw.q0s[wi]).min(pw.bsize);
            let cell = sl(&og, 0, gi as i32, gi as i32 + 1)?
                .reshape(&[1, pt.bsize, ph.bsize, pw.bsize, heads, hdim])
                .map_err(e)?;
            let cell = sl(&sl(&sl(&cell, 1, 0, valid_t)?, 2, 0, valid_h)?, 3, 0, valid_w)?;
            w_row_buf.push(cell);
            if w_row_buf.len() == nw {
                let row = if nw == 1 {
                    w_row_buf.pop().unwrap()
                } else {
                    let r = ops::concatenate(&w_row_buf, 3).map_err(e)?;
                    w_row_buf.clear();
                    r
                };
                h_plane_buf.push(row);
                if h_plane_buf.len() == nh {
                    let plane = if nh == 1 {
                        h_plane_buf.pop().unwrap()
                    } else {
                        let p = ops::concatenate(&h_plane_buf, 2).map_err(e)?;
                        h_plane_buf.clear();
                        p
                    };
                    let _ = mlx_rs::transforms::async_eval([&plane]);
                    t_parts.push(plane);
                }
            }
        }
        Ok(())
    };

    // 1-deep CPU/GPU pipelining: submit group k with `async_eval`, then drain group k-1
    let mut pending: Option<(Array, &[(usize, usize, usize)])> = None;

    for group in blocks.chunks(max_blocks) {
        let g = group.len();
        let mut qg_list = Vec::with_capacity(g);
        let mut kg_list = Vec::with_capacity(g);
        let mut vg_list = Vec::with_capacity(g);
        let mut ti_ids = Vec::with_capacity(g);
        let mut hi_ids = Vec::with_capacity(g);
        let mut wi_ids = Vec::with_capacity(g);

        for &(ti, hi, wi) in group {
            ti_ids.push(ti as i32);
            hi_ids.push(hi as i32);
            wi_ids.push(wi as i32);
            let (qt0, qh0, qw0) = (pt.q0s[ti], ph.q0s[hi], pw.q0s[wi]);
            let (st0, sh0, sw0) = (pt.s0s[ti], ph.s0s[hi], pw.s0s[wi]);
            let slice_clamp = |src: &Array, ax: i32, start: i32, bsz: i32, len: i32| -> Result<Array> {
                let end = (start + bsz).min(len);
                let base = sl(src, ax, start, end)?;
                if end - start == bsz {
                    Ok(base)
                } else {
                    let rem = bsz - (end - start);
                    let last = sl(src, ax, len - 1, len)?;
                    let mut parts = Vec::with_capacity((rem + 1) as usize);
                    parts.push(base);
                    for _ in 0..rem {
                        parts.push(last.clone());
                    }
                    ops::concatenate(&parts, ax).map_err(e)
                }
            };
            let qb = slice_clamp(q, 1, qt0, pt.bsize, t)?;
            let qb = slice_clamp(&qb, 2, qh0, ph.bsize, h)?;
            let qb = slice_clamp(&qb, 3, qw0, pw.bsize, w)?;
            qg_list.push(qb.reshape(&[1, lq, heads, hdim]).map_err(e)?);

            let kb = sl(&sl(&sl(k, 1, st0, st0 + pt.slab)?, 2, sh0, sh0 + ph.slab)?, 3, sw0, sw0 + pw.slab)?;
            let vb = sl(&sl(&sl(v, 1, st0, st0 + pt.slab)?, 2, sh0, sh0 + ph.slab)?, 3, sw0, sw0 + pw.slab)?;
            kg_list.push(kb.reshape(&[1, lk, heads, hdim]).map_err(e)?);
            vg_list.push(vb.reshape(&[1, lk, heads, hdim]).map_err(e)?);
        }

        let qg = ops::concatenate(&qg_list, 0)
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        let kg = ops::concatenate(&kg_list, 0)
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        let vg = ops::concatenate(&vg_list, 0)
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;

        // Single vectorized batched 3D mask for the whole group (5 ops instead of 3*G!)
        let ti_arr = Array::from_slice(&ti_ids, &[g as i32]);
        let hi_arr = Array::from_slice(&hi_ids, &[g as i32]);
        let wi_arr = Array::from_slice(&wi_ids, &[g as i32]);
        let mt_g = mt_all.take_axis(&ti_arr, 0).map_err(e)?;
        let mh_g = mh_all.take_axis(&hi_arr, 0).map_err(e)?;
        let mw_g = mw_all.take_axis(&wi_arr, 0).map_err(e)?;
        let mask = ops::logical_and(&ops::logical_and(&mt_g, &mh_g).map_err(e)?, &mw_g)
            .map_err(e)?
            .reshape(&[g as i32, 1, lq, lk])
            .map_err(e)?;

        let og = fast::scaled_dot_product_attention(&qg, &kg, &vg, 1.0, Some((&mask).into()), None)
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        // Kick off GPU execution asynchronously BEFORE waiting on previous group!
        mlx_rs::transforms::async_eval([&og]).map_err(e)?;

        if let Some((prev_og, prev_grp)) = pending.take() {
            drain_group(prev_og, prev_grp)?;
        }
        pending = Some((og, group));
    }
    if let Some((prev_og, prev_grp)) = pending.take() {
        drain_group(prev_og, prev_grp)?;
    }

    let out = if t_parts.len() == 1 {
        t_parts.pop().unwrap()
    } else {
        ops::concatenate(&t_parts, 1).map_err(e)?
    };
    out.eval().map_err(e)?;
    Ok(out)
}

struct NeighborhoodAttention3D {
    qkv: Linear,
    q_norm: RmsNormF32,
    k_norm: RmsNormF32,
    proj: Linear,
    heads: i32,
    head_dim: i32,
    scale: f32,
    kernel: Kernel,
    inv: (Array, Array, Array),
    inv32: Array,
}

impl NeighborhoodAttention3D {
    fn load(w: &Weights, p: &str, dim: i32, head_dim: i32, kernel: Kernel) -> Result<Self> {
        let inv = (inv_freqs_f32(16), inv_freqs_f32(24), inv_freqs_f32(24));
        let inv32 = ops::concatenate(&[&inv.0, &inv.1, &inv.2], 0).map_err(e)?;
        Ok(Self {
            qkv: Linear::load(w, &format!("{p}.qkv"))?,
            q_norm: RmsNormF32::load(w, &format!("{p}.q_norm"))?,
            k_norm: RmsNormF32::load(w, &format!("{p}.k_norm"))?,
            proj: Linear::load(w, &format!("{p}.proj"))?,
            heads: dim / head_dim,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            kernel,
            inv,
            inv32,
        })
    }

    fn forward_with_wpos(&self, y: &Array, w_pos: Option<&Array>) -> Result<Array> {
        let sh = y.shape();
        let (b, t, h, w, dim) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let w_arr_owned;
        let w_arr = match w_pos {
            Some(wp) => wp,
            None => {
                let wp: Vec<f32> = (0..w).map(|i| i as f32).collect();
                w_arr_owned = Array::from_slice(&wp, &[w]);
                &w_arr_owned
            }
        };

        #[cfg(feature = "metal")]
        if use_metal_kernels() && self.head_dim == 64 && b == 1 {
            let qkv = self.qkv.forward(y)?;
            let (q, k, v) = diff_vae_kernels::qknorm_rope_metal(
                &qkv,
                &self.q_norm.weight,
                &self.k_norm.weight,
                w_arr,
                &self.inv32,
                self.heads,
            )?;
            drop(qkv);
            let o = diff_vae_kernels::na3d_metal(&q, &k, &v, self.kernel)?;
            drop((q, k, v));
            let o = o.reshape(&[b, t, h, w, dim]).map_err(e)?;
            return self.proj.forward(&o);
        }

        let hp: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let h_arr = Array::from_slice(&hp, &[h]);

        // T-chunk QKV + RMSNorm + FP32 Axial RoPE on large slabs to eliminate the ~5 GB FP32 RoPE spike!
        let (q, k, v) = if t > 4 && (t * h * w) > 65_536 {
            let chunk_t = 4i32;
            let n_ch = ((t + chunk_t - 1) / chunk_t) as usize;
            let mut qs = Vec::with_capacity(n_ch);
            let mut ks = Vec::with_capacity(n_ch);
            let mut vs = Vec::with_capacity(n_ch);
            let mut ts = 0;
            while ts < t {
                let te = (ts + chunk_t).min(t);
                let yc = sl(y, 1, ts, te)?;
                let qkv = self.qkv.forward(&yc)?;
                let qc = sl(&qkv, 4, 0, dim)?
                    .reshape(&[b, te - ts, h, w, self.heads, self.head_dim])
                    .map_err(e)?;
                let kc = sl(&qkv, 4, dim, dim * 2)?
                    .reshape(&[b, te - ts, h, w, self.heads, self.head_dim])
                    .map_err(e)?;
                let vc = sl(&qkv, 4, dim * 2, dim * 3)?
                    .reshape(&[b, te - ts, h, w, self.heads, self.head_dim])
                    .map_err(e)?;
                let qc = self.q_norm.forward(&qc)?.multiply(sc(self.scale, qc.dtype())?).map_err(e)?;
                let kc = self.k_norm.forward(&kc)?;
                let tp: Vec<f32> = (ts..te).map(|i| i as f32).collect();
                let t_arr = Array::from_slice(&tp, &[te - ts]);
                let rope = AxialRopeTables::build(&t_arr, &h_arr, w_arr, &self.inv)?;
                let qc = rope.apply(&qc)?;
                let kc = rope.apply(&kc)?;
                let vc = vc.as_dtype(qc.dtype()).map_err(e)?;
                mlx_rs::transforms::eval([&qc, &kc, &vc]).map_err(e)?;
                qs.push(qc);
                ks.push(kc);
                vs.push(vc);
                ts = te;
            }
            let q = ops::concatenate(&qs, 1).map_err(e)?;
            let k = ops::concatenate(&ks, 1).map_err(e)?;
            let v = ops::concatenate(&vs, 1).map_err(e)?;
            mlx_rs::transforms::eval([&q, &k, &v]).map_err(e)?;
            (q, k, v)
        } else {
            let qkv = self.qkv.forward(y)?;
            let q = sl(&qkv, 4, 0, dim)?
                .reshape(&[b, t, h, w, self.heads, self.head_dim])
                .map_err(e)?;
            let k = sl(&qkv, 4, dim, dim * 2)?
                .reshape(&[b, t, h, w, self.heads, self.head_dim])
                .map_err(e)?;
            let v = sl(&qkv, 4, dim * 2, dim * 3)?
                .reshape(&[b, t, h, w, self.heads, self.head_dim])
                .map_err(e)?;
            let q = self.q_norm.forward(&q)?.multiply(sc(self.scale, q.dtype())?).map_err(e)?;
            let k = self.k_norm.forward(&k)?;
            let tp: Vec<f32> = (0..t).map(|i| i as f32).collect();
            let t_arr = Array::from_slice(&tp, &[t]);
            let rope = AxialRopeTables::build(&t_arr, &h_arr, w_arr, &self.inv)?;
            let q = rope.apply(&q)?;
            let k = rope.apply(&k)?;
            let v = v.as_dtype(q.dtype()).map_err(e)?;
            mlx_rs::transforms::eval([&q, &k, &v]).map_err(e)?;
            (q, k, v)
        };

        let o = na3d(&q, &k, &v, self.kernel)?;
        drop((q, k, v));
        let o = o.reshape(&[b, t, h, w, dim]).map_err(e)?;
        self.proj.forward(&o)
    }
}

struct NABlock {
    norm1: RmsNormF32,
    attn: NeighborhoodAttention3D,
    norm2: RmsNormF32,
    mlp: SwiGLU,
}

impl NABlock {
    fn load(w: &Weights, p: &str, dim: i32, head_dim: i32, kernel: Kernel) -> Result<Self> {
        Ok(Self {
            norm1: RmsNormF32::load(w, &format!("{p}.norm1"))?,
            attn: NeighborhoodAttention3D::load(w, &format!("{p}.attn"), dim, head_dim, kernel)?,
            norm2: RmsNormF32::load(w, &format!("{p}.norm2"))?,
            mlp: SwiGLU::load(w, &format!("{p}.mlp"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = x
            .add(&self.attn.forward_with_wpos(&self.norm1.forward(x)?, None)?)
            .map_err(e)?;
        h.eval().map_err(e)?;
        let sh = h.shape();
        let (t, hh, ww) = (sh[1], sh[2], sh[3]);
        // T-chunk SwiGLU + RMSNorm on large volumes to eliminate 4x-hidden RAM spikes
        if t > 4 && (t * hh * ww) > 48_000 {
            let chunk_t = 4i32;
            let mut parts = Vec::with_capacity(((t + chunk_t - 1) / chunk_t) as usize);
            let mut ts = 0;
            while ts < t {
                let te = (ts + chunk_t).min(t);
                let sub = sl(&h, 1, ts, te)?;
                let out_c = sub.add(&self.mlp.forward(&self.norm2.forward(&sub)?)?).map_err(e)?;
                out_c.eval().map_err(e)?;
                parts.push(out_c);
                ts = te;
            }
            let out = ops::concatenate(&parts, 1).map_err(e)?;
            out.eval().map_err(e)?;
            return Ok(out);
        }
        let out = h.add(&self.mlp.forward(&self.norm2.forward(&h)?)?).map_err(e)?;
        out.eval().map_err(e)?;
        Ok(out)
    }
}

struct ChunkedDiffusionNABlock {
    context_proj: Linear,
    scale_shift_table: Array, // (7, dim)
    norm1: RmsNormF32,
    attn: NeighborhoodAttention3D,
    norm2: RmsNormF32,
    mlp: SwiGLU,
    halo: i32,
}

impl ChunkedDiffusionNABlock {
    fn load(w: &Weights, p: &str, dim: i32, head_dim: i32, kernel: Kernel) -> Result<Self> {
        Ok(Self {
            context_proj: Linear::load(w, &format!("{p}.context_proj"))?,
            scale_shift_table: w.get(&format!("{p}.scale_shift_table"))?,
            norm1: RmsNormF32::load(w, &format!("{p}.norm1"))?,
            attn: NeighborhoodAttention3D::load(w, &format!("{p}.attn"), dim, head_dim, kernel)?,
            norm2: RmsNormF32::load(w, &format!("{p}.norm2"))?,
            mlp: SwiGLU::load(w, &format!("{p}.mlp"))?,
            halo: kernel.2 / 2,
        })
    }

    fn forward(&self, x: Array, context: &Array, shared_mod: &[Array]) -> Result<Array> {
        let dim = self.scale_shift_table.shape()[1];
        let one_f32 = sc(1.0, Dtype::Float32)?;
        let get_mod_f32 = |idx: usize| -> Result<Array> {
            let row = sl(&self.scale_shift_table, 0, idx as i32, idx as i32 + 1)?
                .reshape(&[dim])
                .map_err(e)?
                .as_dtype(Dtype::Float32)
                .map_err(e)?;
            shared_mod[idx]
                .reshape(&[dim])
                .map_err(e)?
                .as_dtype(Dtype::Float32)
                .map_err(e)?
                .add(&row)
                .map_err(e)
        };
        let scale1_msa = one_f32.add(&get_mod_f32(0)?).map_err(e)?;
        let shift_msa = get_mod_f32(1)?;
        let scale1_mlp = one_f32.add(&get_mod_f32(3)?).map_err(e)?;
        let shift_mlp = get_mod_f32(4)?;

        // 1. T-chunked Context injection (drop old `x` BEFORE concatenating to save 1 full slab!)
        let t_len = x.shape()[1];
        let x = if t_len > 4 {
            let chunk_t = 4i32;
            let mut cparts = Vec::with_capacity(((t_len + chunk_t - 1) / chunk_t) as usize);
            let mut ts = 0;
            while ts < t_len {
                let te = (ts + chunk_t).min(t_len);
                let xc = sl(&x, 1, ts, te)?
                    .add(&self.context_proj.forward(&sl(context, 1, ts, te)?)?)
                    .map_err(e)?;
                xc.eval().map_err(e)?;
                cparts.push(xc);
                ts = te;
            }
            drop(x);
            let merged = ops::concatenate(&cparts, 1).map_err(e)?;
            drop(cparts);
            merged.eval().map_err(e)?;
            merged
        } else {
            let merged = x.add(&self.context_proj.forward(context)?).map_err(e)?;
            drop(x);
            merged.eval().map_err(e)?;
            merged
        };

        // 2. W-chunked (W_CHUNKS=4) Neighborhood Attention with halo=5 edge-replicated slabs
        // Add residual `core + core_o` per W-chunk and drop `x` BEFORE concatenating (5x -> 3x peak RAM!)
        let width = x.shape()[3];
        let w_chunks = 4i32;
        let chunk_w = (width + w_chunks - 1) / w_chunks;
        let extent = chunk_w + 2 * self.halo;
        let mut outs = Vec::with_capacity(w_chunks as usize);
        let mut prev_left: Option<Array> = None;

        for ci in 0..w_chunks {
            let cs = ci * chunk_w;
            let ce = (cs + chunk_w).min(width);
            let core_len = (ce - cs).max(0);
            let has_right = ci < w_chunks - 1;
            let mut parts: Vec<Array> = Vec::new();
            let core = sl(&x, 3, cs, ce)?;
            if let Some(lp) = prev_left.take() {
                let lw = lp.shape()[3];
                if lw < self.halo {
                    let sh = x.shape();
                    let zp = ops::zeros_dtype(&[sh[0], sh[1], sh[2], self.halo - lw, sh[4]], x.dtype())
                        .map_err(e)?;
                    parts.push(zp);
                }
                parts.push(lp);
            } else if core_len > 0 {
                let first_col = sl(&core, 3, 0, 1)?;
                for _ in 0..self.halo {
                    parts.push(first_col.clone());
                }
            } else {
                let sh = x.shape();
                parts.push(ops::zeros_dtype(&[sh[0], sh[1], sh[2], self.halo, sh[4]], x.dtype()).map_err(e)?);
            }
            if core_len > 0 {
                parts.push(core.clone());
            }
            let mut right_filled = 0i32;
            if has_right && ce < width {
                let re = (ce + self.halo).min(width);
                right_filled = re - ce;
                if right_filled > 0 {
                    parts.push(sl(&x, 3, ce, re)?);
                }
            }
            let missing = extent - (self.halo + core_len + right_filled);
            if missing > 0 {
                let fill = if core_len > 0 {
                    sl(&core, 3, core_len - 1, core_len)?
                } else {
                    let sh = x.shape();
                    ops::zeros_dtype(&[sh[0], sh[1], sh[2], 1, sh[4]], x.dtype()).map_err(e)?
                };
                for _ in 0..missing {
                    parts.push(fill.clone());
                }
            }
            let buf = ops::concatenate(&parts, 3).map_err(e)?;
            drop(parts);
            if has_right && core_len > 0 {
                let l_start = ce - self.halo.min(core_len);
                prev_left = Some(sl(&x, 3, l_start, ce)?);
            }
            if core_len == 0 {
                continue;
            }
            let wp_vals: Vec<f32> = (0..extent).map(|k| (k + cs - self.halo) as f32).collect();
            let wp = Array::from_slice(&wp_vals, &[extent]);
            let y = self.norm1.forward_adaln(&buf, &scale1_msa, &shift_msa)?;
            drop(buf);
            let o = self.attn.forward_with_wpos(&y, Some(&wp))?;
            drop(y);
            let core_sum = core.add(&sl(&o, 3, self.halo, self.halo + core_len)?).map_err(e)?;
            drop(o);
            drop(core);
            core_sum.eval().map_err(e)?;
            outs.push(core_sum);
        }
        drop(prev_left);
        drop(x);
        let x = ops::concatenate(&outs, 3).map_err(e)?;
        drop(outs);
        x.eval().map_err(e)?;

        // 3. T-chunked Modulated SwiGLU MLP residual (drop `x` BEFORE concatenating!)
        let chunk_t = 4i32;
        let out = if t_len > chunk_t {
            let mut mparts = Vec::with_capacity(((t_len + chunk_t - 1) / chunk_t) as usize);
            let mut ts = 0;
            while ts < t_len {
                let te = (ts + chunk_t).min(t_len);
                let sub = sl(&x, 1, ts, te)?;
                let y2 = self.norm2.forward_adaln(&sub, &scale1_mlp, &shift_mlp)?;
                let oc = sub.add(&self.mlp.forward(&y2)?).map_err(e)?;
                oc.eval().map_err(e)?;
                mparts.push(oc);
                ts = te;
            }
            drop(x);
            let merged = ops::concatenate(&mparts, 1).map_err(e)?;
            drop(mparts);
            merged.eval().map_err(e)?;
            merged
        } else {
            let y2 = self.norm2.forward_adaln(&x, &scale1_mlp, &shift_mlp)?;
            let merged = x.add(&self.mlp.forward(&y2)?).map_err(e)?;
            drop(x);
            merged.eval().map_err(e)?;
            merged
        };
        Ok(out)
    }
}

/// Exact interval with guaranteed complementary ramps (`prev.right_ov == cur.left_ov == prev.end - cur.start`).
#[derive(Clone, Copy, Debug)]
struct TileInterval {
    start: i32,
    end: i32,
    left_ov: i32,
    right_ov: i32,
}

fn split_by_size(length: i32, size: i32, overlap: i32, min_tile_size: i32) -> Vec<TileInterval> {
    if length <= size || length < min_tile_size {
        return vec![TileInterval {
            start: 0,
            end: length,
            left_ov: 0,
            right_ov: 0,
        }];
    }
    let stride = (size - overlap).max(1);
    let n = (length + size - 2 * overlap - 1) / stride;
    let mut ivs = Vec::with_capacity(n as usize);
    for i in 0..n {
        let start = i * stride;
        if i == 0 {
            ivs.push(TileInterval {
                start: 0,
                end: size,
                left_ov: 0,
                right_ov: overlap,
            });
        } else if i < n - 1 {
            ivs.push(TileInterval {
                start,
                end: start + size,
                left_ov: overlap,
                right_ov: overlap,
            });
        } else {
            ivs.push(TileInterval {
                start,
                end: length,
                left_ov: overlap,
                right_ov: 0,
            });
        }
    }
    // Grow too-short last interval backwards to min_tile_size and update BOTH prev.right_ov & last.left_ov
    if ivs.len() >= 2 {
        let last_len = ivs.last().unwrap().end - ivs.last().unwrap().start;
        if last_len < min_tile_size {
            let last_end = ivs.last().unwrap().end;
            let new_start = (last_end - min_tile_size).max(0);
            let prev_idx = ivs.len() - 2;
            let new_ov = (ivs[prev_idx].end - new_start).max(0);
            ivs[prev_idx].right_ov = new_ov;
            let last_idx = ivs.len() - 1;
            ivs[last_idx].start = new_start;
            ivs[last_idx].left_ov = new_ov;
        }
    }
    ivs
}

fn repeat_edge(x: &Array, ax: i32, idx: i32, count: i32) -> Result<Array> {
    let slice = sl(x, ax, idx, idx + 1)?;
    let parts: Vec<Array> = (0..count).map(|_| slice.clone()).collect();
    ops::concatenate(&parts, ax).map_err(e)
}

/// Pad `(1, F, H, W, 128)` up to `min_latent_shape = (3, 7, 7)` (T: repeat last; H/W: symmetric edge).
fn pad_to_floor(z: &Array) -> Result<(Array, i32, i32)> {
    let sh = z.shape();
    let (f, h, w) = (sh[1], sh[2], sh[3]);
    let mut out = z.clone();
    let t_pad = (3 - f).max(0);
    if t_pad > 0 {
        let tail = repeat_edge(&out, 1, f - 1, t_pad)?;
        out = ops::concatenate(&[out, tail], 1).map_err(e)?;
    }
    let h_need = (7 - h).max(0);
    let h_b = h_need / 2;
    let h_a = h_need - h_b;
    if h_need > 0 {
        let mut parts = Vec::with_capacity(3);
        if h_b > 0 {
            parts.push(repeat_edge(&out, 2, 0, h_b)?);
        }
        parts.push(out);
        if h_a > 0 {
            let cur_h = parts.last().unwrap().shape()[2];
            parts.push(repeat_edge(parts.last().unwrap(), 2, cur_h - 1, h_a)?);
        }
        out = ops::concatenate(&parts, 2).map_err(e)?;
    }
    let w_need = (7 - w).max(0);
    let w_b = w_need / 2;
    let w_a = w_need - w_b;
    if w_need > 0 {
        let mut parts = Vec::with_capacity(3);
        if w_b > 0 {
            parts.push(repeat_edge(&out, 3, 0, w_b)?);
        }
        parts.push(out);
        if w_a > 0 {
            let cur_w = parts.last().unwrap().shape()[3];
            parts.push(repeat_edge(parts.last().unwrap(), 3, cur_w - 1, w_a)?);
        }
        out = ops::concatenate(&parts, 3).map_err(e)?;
    }
    Ok((out, h_b, w_b))
}

pub struct DiffusionVideoDecoder {
    mean: Array,
    std: Array,
    // Stages 1-3 wrapped in Option so we drop ~650 MB of weights right before Stage 4-5!
    conv_in: Option<Linear>,
    det_stages_1_to_3: Option<[Vec<NABlock>; 3]>,
    upsamples_1_to_3: Option<[LinearPixelShuffleUpsample; 3]>,
    // Stage 4-5 weights (~145 MB)
    det_stage_4: Vec<NABlock>,
    upsample_4: LinearPixelShuffleUpsample,
    conv_in_x_t: Linear,
    t_mlp0: Linear,
    t_mlp2: Linear,
    shared_adaln_proj: Linear,
    diff_blocks: Vec<ChunkedDiffusionNABlock>,
    norm_out: RmsNormF32,
    conv_out: Linear,
}

fn normalize_stage5_kernel(k: Kernel) -> Kernel {
    let norm = |v: i32| -> i32 {
        let c = v.clamp(1, 11);
        if c % 2 == 0 {
            (c - 1).max(1)
        } else {
            c
        }
    };
    (norm(k.0), norm(k.1), norm(k.2))
}

/// Exact complementary Halo-Crop + Cosine (Smoothstep) 1D blending weight for a tile axis.
/// Discards the outermost `halo` pixels of an overlap (where NA3D edge-clamping distortion is highest),
/// and blends smoothly with `0.5 - 0.5 * cos(pi * t)` over the inner `ov - 2*halo` pixels.
/// Guarantees `w_A + w_B == 1.0` everywhere across every overlap!
#[inline]
fn halo_cosine_weight(idx: usize, len: usize, left_ov: usize, right_ov: usize, max_halo: usize) -> f32 {
    let mut w = 1.0f32;
    if left_ov > 0 && idx < left_ov {
        let halo = (left_ov / 4).min(max_halo);
        if idx < halo {
            return 0.0;
        }
        let blend = left_ov - 2 * halo;
        if idx < left_ov - halo && blend > 0 {
            let t = ((idx - halo) as f32 + 0.5) / (blend as f32);
            w *= 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
        }
    }
    if right_ov > 0 && idx >= len.saturating_sub(right_ov) {
        let d = len - 1 - idx; // distance from right edge: 0 .. right_ov-1
        let halo = (right_ov / 4).min(max_halo);
        if d < halo {
            return 0.0;
        }
        let blend = right_ov - 2 * halo;
        if d < right_ov - halo && blend > 0 {
            let t = ((d - halo) as f32 + 0.5) / (blend as f32);
            w *= 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
        }
    }
    w
}

impl DiffusionVideoDecoder {
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_stage5_kernel(path, (11, 11, 11))
    }

    pub fn load_with_stage5_kernel(path: &Path, stage5_kernel: Kernel) -> Result<Self> {
        let stage5_kernel = normalize_stage5_kernel(stage5_kernel);
        let w = Weights::load_file(path)?;
        let p = "vae_decoder_av";
        let channels = [2048, 1024, 512, 512];
        let depths = [4usize, 6, 4, 2];
        let kernels: [Kernel; 4] = [(3, 7, 7), (3, 7, 7), (3, 5, 5), (3, 5, 5)];
        let strides: [Kernel; 4] = [(1, 2, 2), (2, 1, 1), (2, 2, 2), (2, 2, 2)];

        let mut stages: Vec<Vec<NABlock>> = Vec::with_capacity(4);
        for s in 0..4 {
            let mut blks = Vec::with_capacity(depths[s]);
            for bi in 0..depths[s] {
                blks.push(NABlock::load(
                    &w,
                    &format!("{p}.det_stages.{s}.{bi}"),
                    channels[s],
                    64,
                    kernels[s],
                )?);
            }
            stages.push(blks);
        }
        let det_stage_4 = stages.pop().unwrap();
        let det_stages_1_to_3: [Vec<NABlock>; 3] = stages.try_into().ok().unwrap();
        let upsamples_1_to_3 = [
            LinearPixelShuffleUpsample::load(&w, &format!("{p}.upsamples.0"), strides[0])?,
            LinearPixelShuffleUpsample::load(&w, &format!("{p}.upsamples.1"), strides[1])?,
            LinearPixelShuffleUpsample::load(&w, &format!("{p}.upsamples.2"), strides[2])?,
        ];
        let upsample_4 = LinearPixelShuffleUpsample::load(&w, &format!("{p}.upsamples.3"), strides[3])?;

        let mut diff_blocks = Vec::with_capacity(8);
        for bi in 0..8 {
            diff_blocks.push(ChunkedDiffusionNABlock::load(
                &w,
                &format!("{p}.diff_blocks.{bi}"),
                256,
                64,
                stage5_kernel,
            )?);
        }
        Ok(Self {
            mean: w
                .get(&format!("{p}.per_channel_statistics.mean"))?
                .reshape(&[1, 1, 1, 1, -1])
                .map_err(e)?,
            std: w
                .get(&format!("{p}.per_channel_statistics.std"))?
                .reshape(&[1, 1, 1, 1, -1])
                .map_err(e)?,
            conv_in: Some(Linear::load(&w, &format!("{p}.conv_in"))?),
            det_stages_1_to_3: Some(det_stages_1_to_3),
            upsamples_1_to_3: Some(upsamples_1_to_3),
            det_stage_4,
            upsample_4,
            conv_in_x_t: Linear::load(&w, &format!("{p}.conv_in_x_t"))?,
            t_mlp0: Linear::load(&w, &format!("{p}.t_embedder.mlp.0"))?,
            t_mlp2: Linear::load(&w, &format!("{p}.t_embedder.mlp.2"))?,
            shared_adaln_proj: Linear::load(&w, &format!("{p}.shared_adaln.proj"))?,
            diff_blocks,
            norm_out: RmsNormF32::load(&w, &format!("{p}.norm_out"))?,
            conv_out: Linear::load(&w, &format!("{p}.conv_out"))?,
        })
    }

    /// Run Stage 1-3 on padded latent `(1, F_pad, H_pad, W_pad, 128)` -> Stage-4 feature
    /// `(1, T4_content + 8_ghost, H4, W4, 512)`, then immediately drop Stages 1-3 weights (~650 MB freed!).
    fn forward_stages_1_to_3_and_drop(&mut self, z_padded: &Array) -> Result<(Array, i32)> {
        let dt = self.mean.dtype();
        let z = z_padded
            .as_dtype(dt)
            .map_err(e)?
            .multiply(&self.std)
            .map_err(e)?
            .add(&self.mean)
            .map_err(e)?;
        // Ghost pad: (kt0 // 2) * 2 = 2 trailing latent frames
        let f_orig = z.shape()[1];
        let last = sl(&z, 1, f_orig - 1, f_orig)?;
        let z_pad = ops::concatenate(&[z, last.clone(), last], 1).map_err(e)?;

        let conv_in = self.conv_in.take().unwrap();
        let det_1_3 = self.det_stages_1_to_3.take().unwrap();
        let ups_1_3 = self.upsamples_1_to_3.take().unwrap();

        let mut x = conv_in.forward(&z_pad)?;
        drop(conv_in);
        drop(z_pad);
        for s in 0..3 {
            for blk in &det_1_3[s] {
                x = blk.forward(&x)?;
            }
            x = ups_1_3[s].forward(&x, true)?;
            x.eval().map_err(e)?;
            let _ = mlx_rs::memory::clear_cache();
        }
        drop(det_1_3);
        drop(ups_1_3);
        let _ = mlx_rs::memory::clear_cache();

        // Content stage-4 length (without the 8 trailing ghost frames, which are kept for trailing Stage-4 tile!)
        let t4_tot = x.shape()[1];
        let t4_content = (t4_tot - 8).max(6).min(t4_tot);
        Ok((x, t4_content))
    }

    /// Run Stage 4 + Stage 5 (1 diffusion step at `t=1.0`) on one Stage-4 tile, streaming
    /// 4-frame FP32 RGB chunks `[chunk_f, H5_px, W5_px, 3]` in `[0, 255]` directly to `on_chunk`
    /// so we never materialize a full-tile FP32 RGB tensor on GPU.
    fn decode_stage4_5_tile_streaming<F>(
        &self,
        feat4_tile: &Array,
        pad_trailing: bool,
        drop_leading_frame: bool,
        f0_px: i32,
        y0_px: i32,
        x0_px: i32,
        seed: u64,
        shared_mod: &[Array],
        mut on_chunk: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize, &Array),
    {
        let mut s4 = feat4_tile.clone();
        for blk in &self.det_stage_4 {
            s4 = blk.forward(&s4)?;
        }
        // Crop ghost frames AFTER Stage-4 blocks (100% parity with decoder.py:197-198!)
        if pad_trailing {
            let t4 = s4.shape()[1];
            let keep = (t4 - 8).max(6).min(t4);
            s4 = sl(&s4, 1, 0, keep)?;
        }
        let context = self.upsample_4.forward(&s4, drop_leading_frame)?;
        drop(s4);
        context.eval().map_err(e)?;
        let _ = mlx_rs::memory::clear_cache();

        let csh = context.shape();
        let (f5, h5_tok, w5_tok) = (csh[1], csh[2], csh[3]);
        let (h5_px, w5_px) = (h5_tok * 4, w5_tok * 4);
        // Global coordinate-locked N(0, 1) noise in 4-frame T-chunks:
        // Overlapping tiles receive 100% identical initial noise at every shared (gf, gy, gx, c)!
        let dt = context.dtype();
        let make_noise = |ts: i32, cf: i32| -> Result<Array> {
            #[cfg(feature = "metal")]
            if use_metal_kernels() {
                return diff_vae_kernels::coord_noise_metal(
                    cf,
                    h5_px,
                    w5_px,
                    f0_px + ts,
                    y0_px,
                    x0_px,
                    seed,
                    dt,
                );
            }
            let key = mlx_rs::random::key(seed.wrapping_add((f0_px + ts) as u64 * 1_000_003)).map_err(e)?;
            mlx_rs::random::normal::<f32>(&[1, cf, h5_px, w5_px, 3], None, None, Some(&key))
                .map_err(e)?
                .as_dtype(dt)
                .map_err(e)
        };
        let mut x = if f5 > 4 {
            let chunk_t = 4i32;
            let mut nparts = Vec::with_capacity(((f5 + chunk_t - 1) / chunk_t) as usize);
            let mut ts = 0;
            while ts < f5 {
                let te = (ts + chunk_t).min(f5);
                let nc = make_noise(ts, te - ts)?;
                let xc = self.conv_in_x_t.forward(&patchify_pixels_bfhwc(&nc, 4)?)?;
                drop(nc);
                xc.eval().map_err(e)?;
                nparts.push(xc);
                ts = te;
            }
            let merged = ops::concatenate(&nparts, 1).map_err(e)?;
            drop(nparts);
            merged.eval().map_err(e)?;
            merged
        } else {
            let noise = make_noise(0, f5)?;
            let x0 = self.conv_in_x_t.forward(&patchify_pixels_bfhwc(&noise, 4)?)?;
            drop(noise);
            x0.eval().map_err(e)?;
            x0
        };

        for blk in &self.diff_blocks {
            x = blk.forward(x, &context, shared_mod)?;
        }
        drop(context);
        let _ = mlx_rs::memory::clear_cache();

        // Stream 4-frame output norm + conv_out + unpatchify + f32 RGB directly to CPU accumulator
        let chunk_t = 4i32;
        let mut ts = 0;
        while ts < f5 {
            let te = (ts + chunk_t).min(f5);
            let xc = sl(&x, 1, ts, te)?;
            let oc = self.conv_out.forward(&self.norm_out.forward(&xc)?)?;
            let rc = unpatchify_pixels_bfhwc(&oc, 4, 3)?
                .reshape(&[te - ts, h5_px, w5_px, 3])
                .map_err(e)?
                .as_dtype(Dtype::Float32)
                .map_err(e)?;
            let rc = ops::clip(&rc, (-1.0f32, 1.0f32))
                .map_err(e)?
                .add(sc(1.0, Dtype::Float32)?)
                .map_err(e)?
                .multiply(sc(127.5, Dtype::Float32)?)
                .map_err(e)?
                .contiguous()
                .map_err(e)?;
            rc.eval().map_err(e)?;
            on_chunk(ts as usize, f5 as usize, &rc);
            drop(rc);
            ts = te;
        }
        drop(x);
        Ok(())
    }

    /// Spatio-temporally tiled streaming decode for 18 GB Mac.
    /// Consumes `self` so Stages 1-3 weights (~650 MB) are freed before Stage 4-5.
    /// Logs `[vae] clip c/C · tile t/T (s.ss)` for WebUI progress bar compatibility.
    pub fn decode_streaming_u8(mut self, z_bdhwc: &Array, seed: u64) -> Result<Vec<Array>> {
        let t0 = std::time::Instant::now();
        let sh = z_bdhwc.shape();
        let (f_lat, h_lat, w_lat) = (sh[1], sh[2], sh[3]);
        let target_f = ((f_lat - 1) * 8 + 1) as usize;
        let out_h = (h_lat * 32) as usize;
        let out_w = (w_lat * 32) as usize;

        // Pad to min_latent_shape = (3, 7, 7)
        let (z_padded, h_b, w_b) = pad_to_floor(z_bdhwc)?;
        let hb_px = (h_b * 32) as usize;
        let wb_px = (w_b * 32) as usize;

        // Precompute t=1.0 shared AdaLN modulation once
        let t1 = Array::from_slice(&[1000.0f32], &[1]);
        let t_sin = get_timestep_embedding(&t1, 256)?
            .as_dtype(self.mean.dtype())
            .map_err(e)?;
        let t_emb = self.t_mlp2.forward(&silu(&self.t_mlp0.forward(&t_sin)?)?)?;
        let mod_raw = self.shared_adaln_proj.forward(&silu(&t_emb)?)?;
        let mut shared_mod = Vec::with_capacity(7);
        for m in 0..7 {
            shared_mod.push(
                sl(&mod_raw, 1, m * 256, (m + 1) * 256)?
                    .reshape(&[1, 1, 1, 1, 256])
                    .map_err(e)?,
            );
        }

        // Stages 1-3 once on full padded volume, then drop ~650 MB of Stage 1-3 weights!
        let (feat4_all, t4_content) = self.forward_stages_1_to_3_and_drop(&z_padded)?;
        drop(z_padded);
        let (a13, p13, _) = crate::nnx::mem();
        println!(
            "[vae] stages 1-3 done in {:.1}s (active {:.2} GB, peak {:.2} GB)",
            t0.elapsed().as_secs_f64(),
            crate::nnx::gb(a13),
            crate::nnx::gb(p13),
        );
        let f4_sh = feat4_all.shape();
        let (t4_tot, h4_len, w4_len) = (f4_sh[1], f4_sh[2], f4_sh[3]);
        let full_h = (h4_len * 8) as usize;
        let full_w = (w4_len * 8) as usize;

        // Memory-tuned tile sizes on Stage-4 grid (1 s4 cell = 8 px spatially, 2 px frames temporally):
        // With fused Metal kernels + 3x-slab Stage 5 + streaming RGB output + global coord-locked noise:
        // - S4=200 covers both 1344x768 and 1600x896/896x1600 in 1 single spatial tile (zero spatial overlap!)
        // - Adaptive T4: 23 for <=1344x768 (23+19+19=61 -> 3 exact even clips for 121f, ~10 GB safe peak on 18 GB Mac),
        //   18 for 1600x896 (~10.5 GB safe peak). Override with LTX_DIFF_VAE_TILE_T4=33 for 2 clips on 24GB+ Macs.
        let s4_tile: i32 = std::env::var("LTX_DIFF_VAE_TILE_S4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(200)
            .clamp(32, 224);
        let s4_ov: i32 = 8.min(s4_tile / 4);
        let eff_h4 = h4_len.min(s4_tile);
        let eff_w4 = w4_len.min(s4_tile);
        let default_t4 = if eff_h4 * eff_w4 <= 96 * 168 { 23 } else { 18 };
        let t4_tile: i32 = std::env::var("LTX_DIFF_VAE_TILE_T4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_t4)
            .clamp(6, 64);
        let t4_ov: i32 = 4.min(t4_tile / 2);

        // min_tile_s4 = (6, 6, 6) from max(k4, ceil(k5 / up3))
        let t_tiles = split_by_size(t4_content, t4_tile, t4_ov, 6);
        let y_tiles = split_by_size(h4_len, s4_tile, s4_ov, 6);
        let x_tiles = split_by_size(w4_len, s4_tile, s4_ov, 6);

        let n_chunks = t_tiles.len();
        let total_tiles = n_chunks * y_tiles.len() * x_tiles.len();
        let mut tile_done = 0usize;

        // Compute pixel-frame start/stop for each temporal group (propagate_temporal, stride=2)
        let group_starts_px: Vec<usize> = t_tiles
            .iter()
            .map(|iv| if iv.start == 0 { 0usize } else { (iv.start * 2 - 1) as usize })
            .collect();
        let group_stops_px: Vec<usize> = t_tiles.iter().map(|iv| (iv.end * 2 - 1) as usize).collect();

        // Temporal-streaming accumulator: ONLY one temporal group + tiny overlap stub in CPU RAM!
        let mut stub_acc: Option<Vec<f32>> = None;
        let mut stub_wgt: Option<Vec<f32>> = None;
        let mut stub_len: usize = 0;
        let mut out_chunks: Vec<Array> = Vec::with_capacity(n_chunks);

        for (ci, tiv) in t_tiles.iter().enumerate() {
            let is_origin = tiv.start == 0;
            let pad_trailing = tiv.end == t4_content;
            let t_in_end = if pad_trailing { t4_tot } else { tiv.end };
            let sub_t = sl(&feat4_all, 1, tiv.start, t_in_end)?;

            let g_start_px = group_starts_px[ci];
            let g_stop_px = group_stops_px[ci];
            let g_len = g_stop_px - g_start_px;
            let t_left_px = (tiv.left_ov * 2) as usize;
            let t_right_px = (tiv.right_ov * 2) as usize;

            let mut acc = vec![0.0f32; g_len * full_h * full_w * 3];
            let mut wgt = vec![0.0f32; g_len * full_h * full_w];

            for yiv in &y_tiles {
                let y0 = (yiv.start * 8) as usize;
                let y_left_px = (yiv.left_ov * 8) as usize;
                let y_right_px = (yiv.right_ov * 8) as usize;
                let sub_y = sl(&sub_t, 2, yiv.start, yiv.end)?;

                for xiv in &x_tiles {
                    let x0 = (xiv.start * 8) as usize;
                    let x_left_px = (xiv.left_ov * 8) as usize;
                    let x_right_px = (xiv.right_ov * 8) as usize;
                    let tile_in = sl(&sub_y, 3, xiv.start, xiv.end)?;

                    self.decode_stage4_5_tile_streaming(
                        &tile_in,
                        pad_trailing,
                        is_origin,
                        g_start_px as i32,
                        y0 as i32,
                        x0 as i32,
                        seed + 30_000,
                        &shared_mod,
                        |f_off, tf_total, rc| {
                            let rsh = rc.shape();
                            let (cf, th, tw) = (rsh[0] as usize, rsh[1] as usize, rsh[2] as usize);
                            let use_f = tf_total.min(g_len);
                            let raw = rc.as_slice::<f32>();

                            for lf in 0..cf {
                                let df = f_off + lf;
                                if df >= use_f {
                                    break;
                                }
                                let wt = halo_cosine_weight(df, use_f, t_left_px, t_right_px, 2);
                                if wt <= 0.0 {
                                    continue;
                                }
                                for dy in 0..th {
                                    let gy = y0 + dy;
                                    if gy >= full_h {
                                        break;
                                    }
                                    let wy = halo_cosine_weight(dy, th, y_left_px, y_right_px, 16);
                                    if wy <= 0.0 {
                                        continue;
                                    }
                                    let wty = wt * wy;
                                    for dx in 0..tw {
                                        let gx = x0 + dx;
                                        if gx >= full_w {
                                            break;
                                        }
                                        let wx = halo_cosine_weight(dx, tw, x_left_px, x_right_px, 16);
                                        if wx <= 0.0 {
                                            continue;
                                        }
                                        let w = wty * wx;
                                        let dst_px = (df * full_h + gy) * full_w + gx;
                                        let src_px = ((lf * th + dy) * tw + dx) * 3;
                                        wgt[dst_px] += w;
                                        let dst_c = dst_px * 3;
                                        acc[dst_c] += raw[src_px] * w;
                                        acc[dst_c + 1] += raw[src_px + 1] * w;
                                        acc[dst_c + 2] += raw[src_px + 2] * w;
                                    }
                                }
                            }
                        },
                    )?;
                    let _ = mlx_rs::memory::clear_cache();
                    tile_done += 1;
                    let (act, peak, _) = crate::nnx::mem();
                    println!(
                        "[vae] clip {}/{n_chunks} · tile {tile_done}/{total_tiles} ({:.1}s, active {:.2} GB, peak {:.2} GB)",
                        ci + 1,
                        t0.elapsed().as_secs_f64(),
                        crate::nnx::gb(act),
                        crate::nnx::gb(peak),
                    );
                }
            }

            // Merge previous temporal group's overlap stub into the start of this group
            if let (Some(sa), Some(sw)) = (stub_acc.take(), stub_wgt.take()) {
                let n_px = stub_len.min(g_len) * full_h * full_w;
                for p in 0..n_px {
                    wgt[p] += sw[p];
                    let c = p * 3;
                    acc[c] += sa[c];
                    acc[c + 1] += sa[c + 1];
                    acc[c + 2] += sa[c + 2];
                }
            }

            // Determine exclusive frames ready to flush immediately to u8
            let exclusive = if ci + 1 < n_chunks {
                group_starts_px[ci + 1].saturating_sub(g_start_px).min(g_len)
            } else {
                g_len
            };
            let keep_f = exclusive.min(target_f.saturating_sub(g_start_px));
            if keep_f > 0 {
                let mut u8_chunk = vec![0u8; keep_f * out_h * out_w * 3];
                for f in 0..keep_f {
                    for y in 0..out_h {
                        let sy = hb_px + y;
                        for x in 0..out_w {
                            let sx = wb_px + x;
                            let src_px = (f * full_h + sy) * full_w + sx;
                            let inv = 1.0 / wgt[src_px].max(1e-6);
                            let sc_i = src_px * 3;
                            let dc_i = ((f * out_h + y) * out_w + x) * 3;
                            u8_chunk[dc_i] = (acc[sc_i] * inv).clamp(0.0, 255.0) as u8;
                            u8_chunk[dc_i + 1] = (acc[sc_i + 1] * inv).clamp(0.0, 255.0) as u8;
                            u8_chunk[dc_i + 2] = (acc[sc_i + 2] * inv).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                out_chunks.push(Array::from_slice(
                    &u8_chunk,
                    &[keep_f as i32, out_h as i32, out_w as i32, 3],
                ));
            }

            // Carry ONLY the overlap tail (<= 8 frames) to the next temporal group
            if ci + 1 < n_chunks && exclusive < g_len {
                let tail_f = g_len - exclusive;
                let px_off = exclusive * full_h * full_w;
                stub_wgt = Some(wgt[px_off..].to_vec());
                stub_acc = Some(acc[(px_off * 3)..].to_vec());
                stub_len = tail_f;
            } else {
                stub_len = 0;
            }
        }

        Ok(out_chunks)
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = ops::abs(&a.as_dtype(Dtype::Float32).unwrap().subtract(&b.as_dtype(Dtype::Float32).unwrap()).unwrap()).unwrap();
        let m = ops::max(&diff, None).unwrap();
        m.eval().unwrap();
        m.item_exact::<f32>()
    }

    #[test]
    fn parity_na3d_metal() {
        let key = mlx_rs::random::key(42).unwrap();
        for &(t, h, w, heads, kernel) in &[
            (5, 11, 13, 4, (3, 5, 5)),
            (4, 15, 17, 8, (3, 7, 7)),
            (6, 13, 15, 4, (11, 11, 11)),
        ] {
            let sh = [1, t, h, w, heads, 64];
            let q = mlx_rs::random::normal::<f32>(&sh, None, None, Some(&key))
                .unwrap()
                .multiply(sc(0.125, Dtype::Float32).unwrap())
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let k = mlx_rs::random::normal::<f32>(&sh, None, None, Some(&key))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let v = mlx_rs::random::normal::<f32>(&sh, None, None, Some(&key))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            mlx_rs::transforms::eval([&q, &k, &v]).unwrap();

            let o_ref = na3d(&q, &k, &v, kernel).unwrap();
            let o_met = diff_vae_kernels::na3d_metal(&q, &k, &v, kernel).unwrap();
            mlx_rs::transforms::eval([&o_ref, &o_met]).unwrap();

            let err = max_abs_diff(&o_ref, &o_met);
            eprintln!("[test] na3d ({t},{h},{w},h={heads}) k={kernel:?}: max_abs_diff = {err:.6}");
            assert!(err < 2e-2, "na3d parity failed: max_abs_diff={err}");
        }
    }

    #[test]
    fn parity_qknorm_rope_metal() {
        let key = mlx_rs::random::key(123).unwrap();
        let (t, h, w, heads) = (4, 9, 13, 4);
        let dim = heads * 64;
        let qkv = mlx_rs::random::normal::<f32>(&[1, t, h, w, 3 * dim], None, None, Some(&key))
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let qw = mlx_rs::random::normal::<f32>(&[64], None, None, Some(&key)).unwrap();
        let kw = mlx_rs::random::normal::<f32>(&[64], None, None, Some(&key)).unwrap();
        let wp_vals: Vec<f32> = (0..w).map(|i| (i - 5) as f32).collect();
        let w_pos = Array::from_slice(&wp_vals, &[w]);
        let inv = (inv_freqs_f32(16), inv_freqs_f32(24), inv_freqs_f32(24));
        let inv32 = ops::concatenate(&[&inv.0, &inv.1, &inv.2], 0).unwrap();

        // Reference
        let q_r = sl(&qkv, 4, 0, dim).unwrap().reshape(&[1, t, h, w, heads, 64]).unwrap();
        let k_r = sl(&qkv, 4, dim, 2 * dim).unwrap().reshape(&[1, t, h, w, heads, 64]).unwrap();
        let v_r = sl(&qkv, 4, 2 * dim, 3 * dim).unwrap().reshape(&[1, t, h, w, heads, 64]).unwrap();
        let q_r = fast::rms_norm(&q_r.as_dtype(Dtype::Float32).unwrap(), Some(&qw), 1e-6)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
            .multiply(sc(0.125, Dtype::Bfloat16).unwrap())
            .unwrap();
        let k_r = fast::rms_norm(&k_r.as_dtype(Dtype::Float32).unwrap(), Some(&kw), 1e-6)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let tp: Vec<f32> = (0..t).map(|i| i as f32).collect();
        let hp: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let rope = AxialRopeTables::build(
            &Array::from_slice(&tp, &[t]),
            &Array::from_slice(&hp, &[h]),
            &w_pos,
            &inv,
        )
        .unwrap();
        let q_r = rope.apply(&q_r).unwrap();
        let k_r = rope.apply(&k_r).unwrap();

        // Metal
        let (q_m, k_m, v_m) =
            diff_vae_kernels::qknorm_rope_metal(&qkv, &qw, &kw, &w_pos, &inv32, heads).unwrap();

        let eq = max_abs_diff(&q_r, &q_m);
        let ek = max_abs_diff(&k_r, &k_m);
        let ev = max_abs_diff(&v_r, &v_m);
        eprintln!("[test] qknorm_rope: eq={eq:.6} ek={ek:.6} ev={ev:.6}");
        assert!(eq < 2e-2 && ek < 5e-2 && ev == 0.0);
    }

    #[test]
    fn parity_rmsnorm_adaln_and_swiglu_metal() {
        let key = mlx_rs::random::key(999).unwrap();
        let (t, h, w, dim) = (3, 7, 11, 256);
        let x = mlx_rs::random::normal::<f32>(&[1, t, h, w, dim], None, None, Some(&key))
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let wt = mlx_rs::random::normal::<f32>(&[dim], None, None, Some(&key)).unwrap();
        let s1 = mlx_rs::random::normal::<f32>(&[dim], None, None, Some(&key)).unwrap();
        let sh = mlx_rs::random::normal::<f32>(&[dim], None, None, Some(&key)).unwrap();

        let rn_f32 = fast::rms_norm(&x.as_dtype(Dtype::Float32).unwrap(), Some(&wt), 1e-6).unwrap();
        let rn_ref = rn_f32.as_dtype(Dtype::Bfloat16).unwrap();
        let rn_met = diff_vae_kernels::rms_norm_metal(&x, &wt).unwrap();
        let ern = max_abs_diff(&rn_ref, &rn_met);

        let ad_ref = rn_f32
            .multiply(&s1.reshape(&[1, 1, 1, 1, dim]).unwrap())
            .unwrap()
            .add(&sh.reshape(&[1, 1, 1, 1, dim]).unwrap())
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let ad_met = diff_vae_kernels::rms_norm_adaln_metal(&x, &wt, &s1, &sh).unwrap();
        let ead = max_abs_diff(&ad_ref, &ad_met);

        let gu = mlx_rs::random::normal::<f32>(&[1, t, h, w, 2 * dim], None, None, Some(&key))
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let gu_f = gu.as_dtype(Dtype::Float32).unwrap();
        let sw_ref = silu(&sl(&gu_f, 4, 0, dim).unwrap())
            .unwrap()
            .multiply(&sl(&gu_f, 4, dim, 2 * dim).unwrap())
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let sw_met = diff_vae_kernels::swiglu_act_metal(&gu).unwrap();
        let esw = max_abs_diff(&sw_ref, &sw_met);

        eprintln!("[test] rms_norm={ern:.6} rms_adaln={ead:.6} swiglu={esw:.6}");
        assert!(ern < 1e-2 && ead < 2e-2 && esw < 1e-2);
    }

    #[test]
    fn parity_coord_noise_and_halo_cosine() {
        // 1. Verify halo_cosine_weight complementarity (wA + wB == 1.0) & outer halo == 0.0
        for &(len, ov, max_h) in &[(40usize, 8usize, 2usize), (200, 64, 16), (20, 4, 2)] {
            let halo = (ov / 4).min(max_h);
            for u in 0..ov {
                let w_b = halo_cosine_weight(u, len, ov, 0, max_h);
                let w_a = halo_cosine_weight(len - ov + u, len, 0, ov, max_h);
                assert!((w_a + w_b - 1.0).abs() < 1e-5, "sum != 1 at u={u}: {w_a} + {w_b}");
                if u < halo {
                    assert_eq!(w_b, 0.0);
                    assert_eq!(w_a, 1.0);
                }
            }
        }
        // 2. Verify coord_noise_metal N(0,1) stats & 100% bit-exact overlap identity
        let n1 = diff_vae_kernels::coord_noise_metal(8, 32, 32, 0, 0, 0, 42, Dtype::Float32).unwrap();
        let n2 = diff_vae_kernels::coord_noise_metal(8, 32, 32, 4, 16, 16, 42, Dtype::Float32).unwrap();
        mlx_rs::transforms::eval([&n1, &n2]).unwrap();
        let mean = ops::mean(&n1, None).unwrap();
        let var = ops::mean(&n1.multiply(&n1).unwrap(), None).unwrap();
        mlx_rs::transforms::eval([&mean, &var]).unwrap();
        let m = mean.item_exact::<f32>();
        let s = var.item_exact::<f32>().sqrt();
        // Overlap region: n1[:, 4..8, 16..32, 16..32, :] == n2[:, 0..4, 0..16, 0..16, :]
        let ov1 = sl(&sl(&sl(&n1, 1, 4, 8).unwrap(), 2, 16, 32).unwrap(), 3, 16, 32).unwrap();
        let ov2 = sl(&sl(&sl(&n2, 1, 0, 4).unwrap(), 2, 0, 16).unwrap(), 3, 0, 16).unwrap();
        let diff = max_abs_diff(&ov1, &ov2);
        eprintln!("[test] coord_noise mean={m:.4} std={s:.4} overlap_diff={diff:.6}");
        assert!(m.abs() < 0.05 && (s - 1.0).abs() < 0.05 && diff == 0.0);
    }

    #[test]
    #[ignore]
    fn bench_diffusion_vae_full() {
        let model_path = std::env::var("LTX_DIFF_VAE_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("LTX_MODEL_DIR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(|d| format!("{d}/vae_decoder_av.safetensors"))
            })
            .unwrap_or_else(|| "./ltx-2.5-mlx/vae_decoder_av.safetensors".to_string());
        let lt: i32 = std::env::var("BENCH_LT").ok().and_then(|s| s.parse().ok()).unwrap_or(4); // 4 -> 25 frames
        let lh: i32 = std::env::var("BENCH_LH").ok().and_then(|s| s.parse().ok()).unwrap_or(24); // 24 -> 768px
        let lw: i32 = std::env::var("BENCH_LW").ok().and_then(|s| s.parse().ok()).unwrap_or(42); // 42 -> 1344px
        let key = mlx_rs::random::key(7).unwrap();
        let z = mlx_rs::random::normal::<f32>(&[1, lt, lh, lw, 128], None, None, Some(&key))
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        z.eval().unwrap();
        let _ = mlx_rs::memory::reset_peak_memory();
        let t0 = std::time::Instant::now();
        let dec = DiffusionVideoDecoder::load(Path::new(&model_path)).unwrap();
        let chunks = dec.decode_streaming_u8(&z, 42).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let peak_gb = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
        let tot_frames: i32 = chunks.iter().map(|c| c.shape()[0]).sum();
        let out_sh = chunks[0].shape();
        eprintln!(
            "[bench] metal={} latent=({lt},{lh},{lw}) -> {}x{}x{} in {:.2}s (peak {:.2} GB)",
            use_metal_kernels(),
            out_sh[2],
            out_sh[1],
            tot_frames,
            dt,
            peak_gb
        );
        if let Ok(dump) = std::env::var("BENCH_DUMP_PATH") {
            let full = ops::concatenate(&chunks, 0).unwrap();
            full.eval().unwrap();
            let bytes = full.as_slice::<u8>();
            std::fs::write(&dump, bytes).unwrap();
        }
    }
}
