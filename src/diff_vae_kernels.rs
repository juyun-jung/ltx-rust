//! Custom Metal kernels for LTX-2.5 Diffusion Video Decoder (`diffusion_vae.rs`).
//!
//! 1. `na3d_metal`: Fused 3D Neighborhood Attention (exact online softmax over only the
//!    `kt * kh * kw` valid neighbors, eliminating 70-91% wasted masked SDPA FLOPs, K/V slab
//!    copies, 3D boolean masks, and 32-block CPU syncs).
//! 2. `qknorm_rope_metal`: Fused QKV split + FP32 Q/K RMSNorm + Q scale (1/8) + 3D Axial
//!    interleaved RoPE (16/24/24) in a single kernel (zero FP32 intermediate tensors).
//! 3. `rms_norm_metal` / `rms_norm_adaln_metal`: Fused FP32-accumulated RMSNorm (+ optional
//!    AdaLN `(1 + scale) * y + shift`) directly from/to `T` (bf16/fp16/f32).
//! 4. `swiglu_act_metal`: Fused `silu(a) * b` from concatenated `[..., 2*H]` to `[..., H]`.
use crate::nnx::e;
use anyhow::{anyhow, Result};
#[cfg(feature = "metal")]
use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::Array;
#[cfg(feature = "metal")]
use std::cell::RefCell;
#[cfg(feature = "metal")]
use std::rc::Rc;

#[cfg(feature = "metal")]
struct DiffVaeKernels {
    na3d: MetalKernel,
    qknorm_rope: MetalKernel,
    rms_norm: MetalKernel,
    rms_norm_adaln: MetalKernel,
    swiglu_act: MetalKernel,
    coord_noise: MetalKernel,
}

#[cfg(feature = "metal")]
thread_local! {
    static KERNELS: RefCell<Option<std::result::Result<Rc<DiffVaeKernels>, String>>> = const { RefCell::new(None) };
}

#[cfg(feature = "metal")]
const NA3D_BODY: &str = r#"
    const int T_len = params[0];
    const int H_len = params[1];
    const int W_len = params[2];
    const int heads = params[3];
    const int kt = params[4];
    const int kh = params[5];
    const int kw = params[6];

    const int lane    = int(thread_position_in_threadgroup.x); // 0..31
    const int sg      = int(thread_position_in_threadgroup.y); // 0..3
    const int wi_base = (int(threadgroup_position_in_grid.x) * 4 + sg) * 4;
    const int hi      = int(threadgroup_position_in_grid.y);
    const int thz     = int(threadgroup_position_in_grid.z);
    const int ti      = thz / heads;
    const int head    = thz - ti * heads;

    if (wi_base >= W_len || hi >= H_len || ti >= T_len) return;

    const int n_valid = min(4, W_len - wi_base);
    const int kt_eff = min(kt, T_len);
    const int kh_eff = min(kh, H_len);
    const int kw_eff = min(kw, W_len);
    const int t0 = clamp(ti - (kt_eff >> 1), 0, T_len - kt_eff);
    const int h0 = clamp(hi - (kh_eff >> 1), 0, H_len - kh_eff);

    const long s_w = long(heads) * 64L;
    const long s_h = long(W_len) * s_w;
    const long s_t = long(H_len) * s_h;
    const long h_off = long(head) * 64L + long(lane * 2);
    const long q_row_base = long(ti) * s_t + long(hi) * s_h + h_off;

    const float LOG2E = 1.4426950408889634f;
    float q0[4], q1[4], m[4], l[4], acc0[4], acc1[4];
    int w0_arr[4];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int wi = min(wi_base + r, W_len - 1);
        long q_idx = q_row_base + long(wi) * s_w;
        q0[r] = float(q[q_idx])     * LOG2E;
        q1[r] = float(q[q_idx + 1]) * LOG2E;
        m[r] = -1e30f;
        l[r] = 0.0f;
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        w0_arr[r] = clamp(wi - (kw_eff >> 1), 0, W_len - kw_eff);
    }

    const int w_min = w0_arr[0];
    const int w_max = w0_arr[n_valid - 1] + kw_eff;

    long t_base = long(t0) * s_t + long(h0) * s_h + long(w_min) * s_w + h_off;
    for (int dt = 0; dt < kt_eff; ++dt) {
        long h_base = t_base;
        for (int dh = 0; dh < kh_eff; ++dh) {
            long n_idx = h_base;
            for (int w_col = w_min; w_col < w_max; ++w_col) {
                float k0 = float(k[n_idx]);
                float k1 = float(k[n_idx + 1]);
                float v0 = float(v[n_idx]);
                float v1 = float(v[n_idx + 1]);

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < n_valid && w_col >= w0_arr[r] && w_col < w0_arr[r] + kw_eff) {
                        float dot = simd_sum(fma(q0[r], k0, q1[r] * k1));
                        if (dot > m[r]) {
                            float alpha = exp2(m[r] - dot);
                            l[r] = fma(l[r], alpha, 1.0f);
                            acc0[r] = fma(acc0[r], alpha, v0);
                            acc1[r] = fma(acc1[r], alpha, v1);
                            m[r] = dot;
                        } else {
                            float p = exp2(dot - m[r]);
                            l[r] += p;
                            acc0[r] = fma(p, v0, acc0[r]);
                            acc1[r] = fma(p, v1, acc1[r]);
                        }
                    }
                }
                n_idx += s_w;
            }
            h_base += s_h;
        }
        t_base += s_t;
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_valid) {
            long q_idx = q_row_base + long(wi_base + r) * s_w;
            float inv_l = 1.0f / l[r];
            out[q_idx]     = T(acc0[r] * inv_l);
            out[q_idx + 1] = T(acc1[r] * inv_l);
        }
    }
"#;

#[cfg(feature = "metal")]
const QKNORM_ROPE_BODY: &str = r#"
    const int T_len = params[0];
    const int H_len = params[1];
    const int W_len = params[2];
    const int heads = params[3];

    const int lane = int(thread_position_in_threadgroup.x); // 0..31
    const int sg   = int(thread_position_in_threadgroup.y); // 0..3
    const int wi   = int(threadgroup_position_in_grid.x) * 4 + sg;
    const int hi   = int(threadgroup_position_in_grid.y);
    const int thz  = int(threadgroup_position_in_grid.z);
    const int ti   = thz / heads;
    const int head = thz - ti * heads;

    if (wi >= W_len || hi >= H_len || ti >= T_len) return;

    const long dim = long(heads) * 64L;
    const long tok = (long(ti) * long(H_len) + long(hi)) * long(W_len) + long(wi);
    const long q_in = tok * (3L * dim) + long(head) * 64L + long(lane * 2);
    const long k_in = q_in + dim;
    const long v_in = k_in + dim;
    const long out_idx = (tok * long(heads) + long(head)) * 64L + long(lane * 2);

    // Axial 3D RoPE angle for this lane's interleaved pair (2*lane, 2*lane+1):
    // lanes 0..7 -> T (16 dims), lanes 8..19 -> H (24 dims), lanes 20..31 -> W (24 dims)
    const float pos = (lane < 8) ? float(ti) : ((lane < 20) ? float(hi) : w_pos[wi]);
    const float theta = pos * inv[lane];
    const float c = cos(theta);
    const float s = sin(theta);

    // Q: FP32 RMSNorm + scale (64^-0.5 = 0.125) + RoPE
    float q0 = float(qkv[q_in]);
    float q1 = float(qkv[q_in + 1]);
    float q_ss = simd_sum(fma(q0, q0, q1 * q1));
    float q_inv = rsqrt(q_ss * 0.015625f + 1e-6f) * 0.125f;
    q0 = q0 * q_inv * qw[lane * 2];
    q1 = q1 * q_inv * qw[lane * 2 + 1];
    q_out[out_idx]     = T(fma(q0, c, -q1 * s));
    q_out[out_idx + 1] = T(fma(q0, s,  q1 * c));

    // K: FP32 RMSNorm + RoPE
    float k0 = float(qkv[k_in]);
    float k1 = float(qkv[k_in + 1]);
    float k_ss = simd_sum(fma(k0, k0, k1 * k1));
    float k_inv = rsqrt(k_ss * 0.015625f + 1e-6f);
    k0 = k0 * k_inv * kw[lane * 2];
    k1 = k1 * k_inv * kw[lane * 2 + 1];
    k_out[out_idx]     = T(fma(k0, c, -k1 * s));
    k_out[out_idx + 1] = T(fma(k0, s,  k1 * c));

    // V: direct copy
    v_out[out_idx]     = qkv[v_in];
    v_out[out_idx + 1] = qkv[v_in + 1];
"#;

#[cfg(feature = "metal")]
const RMS_NORM_BODY: &str = r#"
    const int T_len = params[0];
    const int H_len = params[1];
    const int W_len = params[2];
    const int dim   = params[3];

    const int lane = int(thread_position_in_threadgroup.x); // 0..31
    const int sg   = int(thread_position_in_threadgroup.y); // 0..3
    const int wi   = int(threadgroup_position_in_grid.x) * 4 + sg;
    const int hi   = int(threadgroup_position_in_grid.y);
    const int ti   = int(threadgroup_position_in_grid.z);

    if (wi >= W_len || hi >= H_len || ti >= T_len) return;

    const long base = ((long(ti) * long(H_len) + long(hi)) * long(W_len) + long(wi)) * long(dim);

    float ss = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float v = float(x[base + d]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv_rms = rsqrt(ss / float(dim) + 1e-6f);

    for (int d = lane; d < dim; d += 32) {
        float v = float(x[base + d]) * inv_rms * w[d];
        out[base + d] = T(v);
    }
"#;

#[cfg(feature = "metal")]
const RMS_NORM_ADALN_BODY: &str = r#"
    const int T_len = params[0];
    const int H_len = params[1];
    const int W_len = params[2];
    const int dim   = params[3];

    const int lane = int(thread_position_in_threadgroup.x); // 0..31
    const int sg   = int(thread_position_in_threadgroup.y); // 0..3
    const int wi   = int(threadgroup_position_in_grid.x) * 4 + sg;
    const int hi   = int(threadgroup_position_in_grid.y);
    const int ti   = int(threadgroup_position_in_grid.z);

    if (wi >= W_len || hi >= H_len || ti >= T_len) return;

    const long base = ((long(ti) * long(H_len) + long(hi)) * long(W_len) + long(wi)) * long(dim);

    float ss = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float v = float(x[base + d]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv_rms = rsqrt(ss / float(dim) + 1e-6f);

    for (int d = lane; d < dim; d += 32) {
        float y = float(x[base + d]) * inv_rms * w[d];
        out[base + d] = T(fma(y, scale1[d], shift[d]));
    }
"#;

#[cfg(feature = "metal")]
const SWIGLU_ACT_BODY: &str = r#"
    const int T_len = params[0];
    const int H_len = params[1];
    const int W_len = params[2];
    const int hdim  = params[3];

    const int d  = int(thread_position_in_grid.x);
    const int hw = int(thread_position_in_grid.y);
    const int ti = int(thread_position_in_grid.z);

    if (d >= hdim || hw >= H_len * W_len || ti >= T_len) return;

    const long tok = long(ti) * long(H_len * W_len) + long(hw);
    const long in_base = tok * long(2 * hdim);
    const long out_idx = tok * long(hdim) + long(d);

    const float g = float(gu[in_base + d]);
    const float u = float(gu[in_base + hdim + d]);
    const float sg = g / (1.0f + exp(-g));
    out[out_idx] = T(sg * u);
"#;

#[cfg(feature = "metal")]
const COORD_NOISE_BODY: &str = r#"
    // Deterministic N(0, 1) noise keyed purely on global pixel coordinates (gf, gy, gx, c) + seed.
    // Guarantees 100% identical initial noise across overlapping temporal/spatial tiles!
    const int F_len  = params[0];
    const int H_len  = params[1];
    const int W_len  = params[2];
    const int f0_px  = params[3];
    const int y0_px  = params[4];
    const int x0_px  = params[5];
    const uint s_lo  = uint(params[6]);
    const uint s_hi  = uint(params[7]);

    const int xc = int(thread_position_in_grid.x);
    const int dy = int(thread_position_in_grid.y);
    const int df = int(thread_position_in_grid.z);
    if (xc >= W_len * 3 || dy >= H_len || df >= F_len) return;

    const int dx = xc / 3;
    const int c  = xc - dx * 3;
    const uint gf = uint(f0_px + df);
    const uint gy = uint(y0_px + dy);
    const uint gx = uint(x0_px + dx);

    // Two independent 32-bit hashes via Murmur3/PCG-style mixing
    uint h1 = s_lo ^ (gf * 0x9E3779B1u) ^ (gy * 0x85EBCA77u) ^ (gx * 0xC2B2AE3Du) ^ (uint(c) * 0x27D4EB2Fu);
    h1 ^= h1 >> 16; h1 *= 0x7FEB352Du;
    h1 ^= h1 >> 15; h1 *= 0x846CA68Bu;
    h1 ^= h1 >> 16;

    uint h2 = (s_hi + 0x6D2B79F5u) ^ (gf * 0x27D4EB2Fu) ^ (gy * 0xC2B2AE3Du) ^ (gx * 0x85EBCA77u) ^ (uint(c) * 0x9E3779B1u) ^ h1;
    h2 ^= h2 >> 16; h2 *= 0x7FEB352Du;
    h2 ^= h2 >> 15; h2 *= 0x846CA68Bu;
    h2 ^= h2 >> 16;

    // Box-Muller transform -> exact N(0, 1)
    const float u1 = (float(h1) + 0.5f) * 2.3283064365386963e-10f; // (0, 1)
    const float u2 = (float(h2) + 0.5f) * 2.3283064365386963e-10f; // (0, 1)
    const float z  = sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);

    const long idx = ((long(df) * long(H_len) + long(dy)) * long(W_len) + long(dx)) * 3L + long(c);
    out[idx] = T(z);
"#;

#[cfg(feature = "metal")]
fn kernels() -> Result<Rc<DiffVaeKernels>> {
    KERNELS.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            let build = || -> Result<DiffVaeKernels> {
                let opts = || MetalKernelOptions {
                    header: String::new(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                };
                let na3d = MetalKernel::new(
                    "ltx_diff_vae_na3d",
                    &["q", "k", "v", "params"],
                    &["out"],
                    NA3D_BODY,
                    opts(),
                )
                .map_err(e)?;
                let qknorm_rope = MetalKernel::new(
                    "ltx_diff_vae_qknorm_rope",
                    &["qkv", "qw", "kw", "w_pos", "inv", "params"],
                    &["q_out", "k_out", "v_out"],
                    QKNORM_ROPE_BODY,
                    opts(),
                )
                .map_err(e)?;
                let rms_norm = MetalKernel::new(
                    "ltx_diff_vae_rms_norm",
                    &["x", "w", "params"],
                    &["out"],
                    RMS_NORM_BODY,
                    opts(),
                )
                .map_err(e)?;
                let rms_norm_adaln = MetalKernel::new(
                    "ltx_diff_vae_rms_norm_adaln",
                    &["x", "w", "scale1", "shift", "params"],
                    &["out"],
                    RMS_NORM_ADALN_BODY,
                    opts(),
                )
                .map_err(e)?;
                let swiglu_act = MetalKernel::new(
                    "ltx_diff_vae_swiglu_act",
                    &["gu", "params"],
                    &["out"],
                    SWIGLU_ACT_BODY,
                    opts(),
                )
                .map_err(e)?;
                let coord_noise = MetalKernel::new(
                    "ltx_diff_vae_coord_noise",
                    &["params"],
                    &["out"],
                    COORD_NOISE_BODY,
                    opts(),
                )
                .map_err(e)?;
                Ok(DiffVaeKernels {
                    na3d,
                    qknorm_rope,
                    rms_norm,
                    rms_norm_adaln,
                    swiglu_act,
                    coord_noise,
                })
            };
            *slot = Some(build().map(Rc::new).map_err(|x| format!("{x:#}")));
        }
        slot.as_ref().unwrap().clone().map_err(|s| anyhow!(s))
    })
}

/// Fused 3D Neighborhood Attention Metal kernel for `(1, T, H, W, heads, 64)`.
#[cfg(feature = "metal")]
pub fn na3d_metal(q: &Array, k: &Array, v: &Array, kernel: (i32, i32, i32)) -> Result<Array> {
    let sh = q.shape();
    let (t, h, w, heads, hdim) = (sh[1], sh[2], sh[3], sh[4], sh[5]);
    debug_assert_eq!(hdim, 64);
    let dt = q.dtype();
    let kern = kernels()?;
    let params = Array::from_slice(&[t, h, w, heads, kernel.0, kernel.1, kernel.2], &[7]);
    // Each simdgroup handles 4 consecutive W queries, 4 simdgroups/TG -> 16 W queries per TG!
    let n_w_groups = (w + 3) / 4;
    let grid = (((n_w_groups + 3) / 4) * 32, h * 4, t * heads);
    let tg = (32, 4, 1);
    let outs = unsafe {
        kern.na3d.apply(
            &[q, k, v, &params],
            &[MetalKernelOutput {
                shape: sh.to_vec(),
                dtype: dt,
            }],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused QKV split + FP32 Q/K RMSNorm + Q scale (1/8) + 3D Axial RoPE (16/24/24).
/// `qkv`: `(1, T, H, W, 3*heads*64)`, returns `(q, k, v)` each `(1, T, H, W, heads, 64)`.
#[cfg(feature = "metal")]
pub fn qknorm_rope_metal(
    qkv: &Array,
    qw: &Array,
    kw: &Array,
    w_pos: &Array,
    inv32: &Array,
    heads: i32,
) -> Result<(Array, Array, Array)> {
    let sh = qkv.shape();
    let (b, t, h, w) = (sh[0], sh[1], sh[2], sh[3]);
    let dt = qkv.dtype();
    let kern = kernels()?;
    let params = Array::from_slice(&[t, h, w, heads], &[4]);
    let out_sh = vec![b, t, h, w, heads, 64];
    let grid = (((w + 3) / 4) * 32, h * 4, t * heads);
    let tg = (32, 4, 1);
    let outs = unsafe {
        kern.qknorm_rope.apply(
            &[qkv, qw, kw, w_pos, inv32, &params],
            &[
                MetalKernelOutput {
                    shape: out_sh.clone(),
                    dtype: dt,
                },
                MetalKernelOutput {
                    shape: out_sh.clone(),
                    dtype: dt,
                },
                MetalKernelOutput {
                    shape: out_sh,
                    dtype: dt,
                },
            ],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    let mut it = outs.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap(), it.next().unwrap()))
}

/// Fused FP32-accumulated RMSNorm directly on `(1, T, H, W, dim)` in `T`.
#[cfg(feature = "metal")]
pub fn rms_norm_metal(x: &Array, w: &Array) -> Result<Array> {
    let sh = x.shape();
    let (t, h, ww, dim) = (sh[1], sh[2], sh[3], sh[4]);
    let dt = x.dtype();
    let kern = kernels()?;
    let params = Array::from_slice(&[t, h, ww, dim], &[4]);
    let grid = (((ww + 3) / 4) * 32, h * 4, t);
    let tg = (32, 4, 1);
    let outs = unsafe {
        kern.rms_norm.apply(
            &[x, w, &params],
            &[MetalKernelOutput {
                shape: sh.to_vec(),
                dtype: dt,
            }],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused FP32-accumulated RMSNorm + AdaLN (`y * scale1 + shift`) on `(1, T, H, W, dim)` in `T`.
#[cfg(feature = "metal")]
pub fn rms_norm_adaln_metal(
    x: &Array,
    w: &Array,
    scale1: &Array,
    shift: &Array,
) -> Result<Array> {
    let sh = x.shape();
    let (t, h, ww, dim) = (sh[1], sh[2], sh[3], sh[4]);
    let dt = x.dtype();
    let kern = kernels()?;
    let params = Array::from_slice(&[t, h, ww, dim], &[4]);
    let grid = (((ww + 3) / 4) * 32, h * 4, t);
    let tg = (32, 4, 1);
    let outs = unsafe {
        kern.rms_norm_adaln.apply(
            &[x, w, scale1, shift, &params],
            &[MetalKernelOutput {
                shape: sh.to_vec(),
                dtype: dt,
            }],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused SwiGLU activation (`silu(a) * b`) from `(1, T, H, W, 2*hdim)` -> `(1, T, H, W, hdim)`.
#[cfg(feature = "metal")]
pub fn swiglu_act_metal(gate_up: &Array) -> Result<Array> {
    let sh = gate_up.shape();
    let (b, t, h, w, two_h) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let hdim = two_h / 2;
    let dt = gate_up.dtype();
    let kern = kernels()?;
    let params = Array::from_slice(&[t, h, w, hdim], &[4]);
    let tg_x = hdim.min(256);
    let grid = (((hdim + tg_x - 1) / tg_x) * tg_x, h * w, t);
    let tg = (tg_x, 1, 1);
    let outs = unsafe {
        kern.swiglu_act.apply(
            &[gate_up, &params],
            &[MetalKernelOutput {
                shape: vec![b, t, h, w, hdim],
                dtype: dt,
            }],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    Ok(outs.into_iter().next().unwrap())
}

/// Global coordinate-locked N(0, 1) noise `(1, f_len, h_px, w_px, 3)` in `dt`.
/// Overlapping tiles at the same global `(f0_px + df, y0_px + dy, x0_px + dx, c)` receive identical noise.
#[cfg(feature = "metal")]
pub fn coord_noise_metal(
    f_len: i32,
    h_px: i32,
    w_px: i32,
    f0_px: i32,
    y0_px: i32,
    x0_px: i32,
    seed: u64,
    dt: mlx_rs::Dtype,
) -> Result<Array> {
    let kern = kernels()?;
    let s_lo = (seed & 0xFFFF_FFFF) as i32;
    let s_hi = (seed >> 32) as i32;
    let params = Array::from_slice(&[f_len, h_px, w_px, f0_px, y0_px, x0_px, s_lo, s_hi], &[8]);
    let w3 = w_px * 3;
    let tg_x = 128i32;
    let grid = (((w3 + tg_x - 1) / tg_x) * tg_x, h_px, f_len);
    let tg = (tg_x, 1, 1);
    let outs = unsafe {
        kern.coord_noise.apply(
            &[&params],
            &[MetalKernelOutput {
                shape: vec![1, f_len, h_px, w_px, 3],
                dtype: dt,
            }],
            grid,
            tg,
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt))],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    Ok(outs.into_iter().next().unwrap())
}
