//! Sol Block-Sparse Video Self-Attention for LTX-2.5 (stage-2 `--sol-tau2`, opt-in).
//!
//! Uses MLX's `steel/attn/attn.h` flash-attention kernel via `mlx_rs::fast::MetalKernel`:
//! - 64-token blocks; routed blocks run exact attention, skipped blocks enter the same online
//!   softmax as centroid keys with a `log2(block_len)` bias.
//! - Routed set per query block `i`:
//!   1. Centroid score `> mean + tau * std`
//!   2. Local block neighbours `|i - j| <= 1`
//!   3. Temporal neighbours (same spatial offset, ±1 latent frame)
//! - Block 0 stays dense (NVIDIA LTX-2.5 distilled config).
//! - Sequences shorter than `min_tokens` (default 4096) or `tau = -inf` stay dense.
use crate::nnx::e;
use anyhow::{anyhow, bail, Result};
#[cfg(feature = "metal")]
use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::{ops, Array, Dtype};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
#[cfg(feature = "metal")]
use std::rc::Rc;

pub const BLOCK: i32 = 64;
pub const DEFAULT_MIN_TOKENS: i32 = 4096;

#[derive(Debug, Clone)]
pub struct SolRuntime {
    pub tau: f32,
    pub tokens_per_frame: i32,
    pub min_tokens: i32,
}

/// Parse `--sol-tau2` / `--sol-tau1` comma-separated list (e.g. `1,1,1`, `1.0,1.25,1.5`, `dense,1,1`).
pub fn parse_sol_taus(text: &str) -> Result<Vec<f32>> {
    let raw = text.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("off") {
        return Ok(vec![]);
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let p = part.trim().to_lowercase();
        if p.is_empty() {
            bail!("invalid --sol-tau spec {text:?}: empty entry");
        }
        if p == "dense" || p == "-inf" || p == "-infinity" {
            out.push(f32::NEG_INFINITY);
        } else {
            let v: f32 = p
                .parse()
                .map_err(|_| anyhow!("invalid --sol-tau value {p:?}"))?;
            if !v.is_finite() {
                bail!("--sol-tau value must be finite or 'dense'/-inf, got {p:?}");
            }
            out.push(v);
        }
    }
    Ok(out)
}

#[cfg(feature = "metal")]
struct Kernels {
    attn: MetalKernel,
    sum: MetalKernel,
}

#[cfg(feature = "metal")]
thread_local! {
    static KERNELS: RefCell<Option<std::result::Result<Rc<Kernels>, String>>> = const { RefCell::new(None) };
}
thread_local! {
    static AVAILABLE: RefCell<HashMap<String, bool>> = RefCell::new(HashMap::new());
    static WARNED: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
    static NEIGH_CACHE: RefCell<HashMap<(i32, i32), Array>> = RefCell::new(HashMap::new());
}

fn warn_once(key: &str, msg: &str) {
    WARNED.with(|w| {
        if w.borrow_mut().insert(key.to_string()) {
            eprintln!("[sol] warning: {msg}");
        }
    });
}

fn find_mlx_include_dir() -> Result<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("LTX_MLX_INCLUDE") {
        cands.push(PathBuf::from(p));
    }
    if let Ok(home) = std::env::var("HOME") {
        for py in ["python3.13", "python3.12", "python3.11"] {
            cands.push(
                PathBuf::from(&home)
                    .join(".venv/lib")
                    .join(py)
                    .join("site-packages/mlx/include"),
            );
        }
    }
    // Also check cargo target build output beside the binary (target/release/build/mlx-sys-*)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(release_dir) = exe.parent() {
            let build_dir = release_dir.join("build");
            if let Ok(entries) = std::fs::read_dir(&build_dir) {
                for ent in entries.flatten() {
                    if ent.file_name().to_string_lossy().starts_with("mlx-sys-") {
                        cands.push(ent.path().join("out/build/include"));
                    }
                }
            }
        }
    }
    for c in &cands {
        if c.join("mlx/backend/metal/kernels/steel/attn/attn.h").exists() {
            return Ok(c.clone());
        }
    }
    bail!("mlx include/mlx/backend/metal/kernels/steel/attn/attn.h not found (set LTX_MLX_INCLUDE)")
}

fn inline_headers(inc: &Path, path: &Path, seen: &mut BTreeSet<PathBuf>) -> Result<String> {
    let text = std::fs::read_to_string(path).map_err(|x| anyhow!("{}: {x}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("#include") {
            if rest.starts_with(|c: char| c.is_whitespace()) {
                if let Some(body) = rest.trim_start().strip_prefix('"') {
                    if let Some(j) = body.rfind('"') {
                        if j >= 1 {
                            let p = inc.join(&body[..j]);
                            if !seen.contains(&p) {
                                seen.insert(p.clone());
                                out.push(inline_headers(inc, &p, seen)?);
                            }
                            continue;
                        }
                    }
                }
            }
        }
        if line.trim() == "#pragma once" {
            continue;
        }
        out.push(line.to_string());
    }
    Ok(out.join("\n"))
}

fn header_source() -> Result<String> {
    let inc = find_mlx_include_dir()?;
    let mut seen = BTreeSet::new();
    let steel = inline_headers(
        &inc,
        &inc.join("mlx/backend/metal/kernels/steel/attn/attn.h"),
        &mut seen,
    )?;
    Ok(format!(
        "{steel}\nusing namespace mlx::steel;\n{}{}",
        include_str!("sol_kernels/ops.metal"),
        include_str!("sol_kernels/tile.metal")
    ))
}

#[cfg(feature = "metal")]
fn kernels() -> Result<Rc<Kernels>> {
    KERNELS.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            let build = || -> Result<Kernels> {
                let header = header_source()?;
                let attn = MetalKernel::new(
                    "ltx_sol_attention",
                    &["q", "k", "v", "kc", "vc", "cb", "route", "bl", "ip", "sc"],
                    &["out"],
                    include_str!("sol_kernels/attn_body.metal"),
                    MetalKernelOptions {
                        header,
                        ensure_row_contiguous: false,
                        atomic_outputs: false,
                    },
                )
                .map_err(e)?;
                let sum = MetalKernel::new(
                    "ltx_sol_block_sums",
                    &["q", "k", "v", "bl", "ip"],
                    &["qs", "ks", "vs"],
                    include_str!("sol_kernels/sum_body.metal"),
                    MetalKernelOptions {
                        header: String::new(),
                        ensure_row_contiguous: false,
                        atomic_outputs: false,
                    },
                )
                .map_err(e)?;
                Ok(Kernels { attn, sum })
            };
            *k = Some(build().map(Rc::new).map_err(|x| format!("{x:#}")));
        }
        k.as_ref().unwrap().clone().map_err(|s| anyhow!(s))
    })
}

#[cfg(feature = "metal")]
fn run_sum(
    q: &Array,
    k: &Array,
    v: &Array,
    bl: &Array,
    ip: &Array,
    shape: Vec<i32>,
) -> Result<Vec<Array>> {
    let kern = kernels()?;
    let d = shape[3];
    let o = || MetalKernelOutput {
        shape: shape.clone(),
        dtype: Dtype::Float32,
    };
    let grid = shape.iter().product::<i32>();
    unsafe {
        kern.sum.apply(
            &[q, k, v, bl, ip],
            &[o(), o(), o()],
            (grid, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("BD".into(), TemplateArg::Int(d))],
                ..Default::default()
            },
        )
    }
    .map_err(e)
}

#[cfg(feature = "metal")]
fn run_attn(inputs: &[&Array], out_shape: Vec<i32>, dt: Dtype, b: i32) -> Result<Array> {
    let kern = kernels()?;
    let (n, h, d) = (out_shape[1], out_shape[2], out_shape[3]);
    let (bq, bk, wm) = (32, 16, 4);
    let out = unsafe {
        kern.attn.apply(
            inputs,
            &[MetalKernelOutput {
                shape: out_shape.clone(),
                dtype: dt,
            }],
            ((n + bq - 1) / bq * 32, h * wm, b),
            (32, wm, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    ("T".into(), TemplateArg::Dtype(dt)),
                    ("BQ".into(), TemplateArg::Int(bq)),
                    ("BK".into(), TemplateArg::Int(bk)),
                    ("BD".into(), TemplateArg::Int(d)),
                    ("WM".into(), TemplateArg::Int(wm)),
                ],
                ..Default::default()
            },
        )
    }
    .map_err(e)?;
    out.into_iter()
        .next()
        .ok_or_else(|| anyhow!("sol kernel returned nothing"))
}

#[cfg(not(feature = "metal"))]
fn run_sum(_: &Array, _: &Array, _: &Array, _: &Array, _: &Array, _: Vec<i32>) -> Result<Vec<Array>> {
    bail!("Sol-Attn requires the `metal` feature")
}
#[cfg(not(feature = "metal"))]
fn run_attn(_: &[&Array], _: Vec<i32>, _: Dtype, _: i32) -> Result<Array> {
    bail!("Sol-Attn requires the `metal` feature")
}

/// Build cached `(1, 1, nb, nb)` bool mask of local (`|i - j| <= 1`) + ±1 temporal-frame neighbours.
fn neighbour_mask(nb: i32, tokens_per_frame: i32) -> Array {
    NEIGH_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if let Some(arr) = map.get(&(nb, tokens_per_frame)) {
            return arr.clone();
        }
        let nbu = nb as usize;
        let mut mask = vec![false; nbu * nbu];
        let tpf = tokens_per_frame;
        for i in 0..nbu {
            mask[i * nbu + i] = true;
            if i > 0 {
                mask[i * nbu + (i - 1)] = true;
            }
            if i + 1 < nbu {
                mask[i * nbu + (i + 1)] = true;
            }
            if tpf > 0 {
                let s_i = (i as i32) * BLOCK;
                let e_i = s_i + BLOCK - 1;
                for dt in [-tpf, tpf] {
                    let s_j = s_i + dt;
                    let e_j = e_i + dt;
                    if e_j < 0 {
                        continue;
                    }
                    let b0 = (s_j.max(0) / BLOCK) as usize;
                    let b1 = ((e_j / BLOCK) as usize).min(nbu - 1);
                    for j in b0..=b1 {
                        mask[i * nbu + j] = true;
                    }
                }
            }
        }
        let arr = Array::from_slice(&mask, &[1, 1, nb, nb]);
        arr.eval().ok();
        map.insert((nb, tokens_per_frame), arr.clone());
        arr
    })
}

fn self_check_attention(q: &Array, k: &Array, v: &Array, scale: f32) -> Result<Array> {
    let sh = q.shape();
    let (b, h, n, d) = (sh[0], sh[1], sh[2], sh[3]);
    let nb = (n + BLOCK - 1) / BLOCK;
    let bl_vec: Vec<i32> = (0..nb).map(|i| BLOCK.min(n - i * BLOCK)).collect();
    let bl = Array::from_slice(&bl_vec, &[nb]);
    let ip = Array::from_slice(&[h, n, nb], &[3]);
    let sums = run_sum(q, k, v, &bl, &ip, vec![b, h, nb, d])?;
    let lengths = ops::maximum(bl.as_dtype(Dtype::Float32).map_err(e)?, Array::from_f32(1.0))
        .map_err(e)?;
    let lcol = lengths.expand_dims(1).map_err(e)?;
    let kc = sums[1].divide(&lcol).map_err(e)?;
    let vmean = sums[2]
        .divide(&lcol)
        .map_err(e)?
        .as_dtype(v.dtype())
        .map_err(e)?;
    let log2_len = lengths.log2().map_err(e)?;
    let route = ops::ones_dtype(&[b, h, nb, nb], Dtype::Uint8).map_err(e)?;
    let sc = Array::from_slice(&[scale], &[1]);
    let kcc = kc.as_dtype(k.dtype()).map_err(e)?;
    let dt = q.dtype();
    run_attn(
        &[q, k, v, &kcc, &vmean, &log2_len, &route, &bl, &ip, &sc],
        vec![b, n, h, d],
        dt,
        b,
    )
}

/// Compile Sol Metal kernels once and verify against dense SDPA for `dt`.
pub fn kernel_available(dt: Dtype) -> bool {
    let key = format!("{dt:?}");
    if let Some(v) = AVAILABLE.with(|a| a.borrow().get(&key).copied()) {
        return v;
    }
    let atol = match dt {
        Dtype::Float16 => 2e-3,
        Dtype::Bfloat16 => 1.6e-2,
        Dtype::Float32 => 1e-4,
        _ => 2e-3,
    };
    let probe = 8 * BLOCK + 3;
    let run = || -> Result<bool> {
        let mk = |i: u64| -> Result<Array> {
            let k = mlx_rs::random::key(i).map_err(e)?;
            mlx_rs::random::normal::<f32>(&[1, probe, 2, 128][..], None, None, Some(&k))
                .map_err(e)?
                .as_dtype(dt)
                .map_err(e)?
                .transpose_axes(&[0, 2, 1, 3])
                .map_err(e)
        };
        let (q, k, v) = (mk(0)?, mk(1)?, mk(2)?);
        let scale = (128f64).powf(-0.5) as f32;
        let out = self_check_attention(&q, &k, &v, scale)?;
        let r = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        let ok = out
            .as_dtype(Dtype::Float32)
            .map_err(e)?
            .all_close(r.as_dtype(Dtype::Float32).map_err(e)?, None, atol, None)
            .map_err(e)?;
        Ok(ok)
    };
    let ok = match run() {
        Ok(true) => {
            println!("[sol] Metal kernel verified for {dt:?}");
            true
        }
        Ok(false) => {
            warn_once(
                &key,
                &format!("Sol kernel self-check failed for {dt:?}; falling back to dense SDPA"),
            );
            false
        }
        Err(x) => {
            warn_once(
                &key,
                &format!("Sol kernel unavailable for {dt:?} ({x:#}); falling back to dense SDPA"),
            );
            false
        }
    };
    AVAILABLE.with(|a| {
        a.borrow_mut().insert(key, ok);
    });
    ok
}

/// Run Sol block-sparse self-attention on `(B, H, N, D)` tensors.
/// Returns `Ok(Some(out_bhnd))` when sparse ran, or `Ok(None)` when caller should run dense SDPA.
pub fn sparse_self_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    rt: &SolRuntime,
) -> Result<Option<Array>> {
    let sh = q.shape();
    let (b, h, n, d) = (sh[0], sh[1], sh[2], sh[3]);
    if !rt.tau.is_finite() || n < rt.min_tokens || d != 128 {
        return Ok(None);
    }
    let dt = q.dtype();
    if !kernel_available(dt) {
        return Ok(None);
    }

    let nb = (n + BLOCK - 1) / BLOCK;
    let bl_vec: Vec<i32> = (0..nb).map(|i| BLOCK.min(n - i * BLOCK)).collect();
    let bl = Array::from_slice(&bl_vec, &[nb]);
    let ip = Array::from_slice(&[h, n, nb], &[3]);

    let sums = run_sum(q, k, v, &bl, &ip, vec![b, h, nb, d])?;
    let lengths = ops::maximum(bl.as_dtype(Dtype::Float32).map_err(e)?, Array::from_f32(1.0))
        .map_err(e)?;
    let lcol = lengths.expand_dims(1).map_err(e)?;
    let qc = sums[0].divide(&lcol).map_err(e)?; // (B, H, nb, D) f32
    let kc = sums[1].divide(&lcol).map_err(e)?; // (B, H, nb, D) f32
    let vmean = sums[2]
        .divide(&lcol)
        .map_err(e)?
        .as_dtype(dt)
        .map_err(e)?;
    let log2_len = lengths.log2().map_err(e)?;

    // Centroid scores (B, H, nb, nb) with per-query-block threshold = mean + tau * std
    let l2 = (scale as f64 * std::f64::consts::E.log2()) as f32;
    let scores = qc
        .matmul(kc.swap_axes(-1, -2).map_err(e)?)
        .map_err(e)?
        .multiply(Array::from_f32(l2))
        .map_err(e)?;
    let mean = scores.mean_axis(-1, true).map_err(e)?;
    let diff = scores.subtract(&mean).map_err(e)?;
    let var = diff
        .multiply(&diff)
        .map_err(e)?
        .mean_axis(-1, true)
        .map_err(e)?;
    let std = var.add(Array::from_f32(1e-6)).map_err(e)?.sqrt().map_err(e)?;
    let thresh = mean
        .add(std.multiply(Array::from_f32(rt.tau)).map_err(e)?)
        .map_err(e)?;

    let neigh = neighbour_mask(nb, rt.tokens_per_frame);
    let route = scores
        .gt(&thresh)
        .map_err(e)?
        .logical_or(&neigh)
        .map_err(e)?
        .as_dtype(Dtype::Uint8)
        .map_err(e)?;

    let sc = Array::from_slice(&[scale], &[1]);
    let kcc = kc.as_dtype(dt).map_err(e)?;
    let out_bnhd = run_attn(
        &[q, k, v, &kcc, &vmean, &log2_len, &route, &bl, &ip, &sc],
        vec![b, n, h, d],
        dt,
        b,
    )?;
    let out_bhnd = out_bnhd.transpose_axes(&[0, 2, 1, 3]).map_err(e)?;
    Ok(Some(out_bhnd))
}
