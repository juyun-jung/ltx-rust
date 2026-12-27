//! LTX-2.5 LoRA loader & on-the-fly streaming weight fuser for `LtxDit`.
//!
//! Supports all standard LTX-2 / LTX-2.5 LoRA safetensors conventions:
//! - Prefixes: `diffusion_model.`, `model.diffusion_model.`, `base_model.model.`, `transformer.`
//! - Suffixes: `.lora_A.weight`/`.lora_B.weight` and `.lora_down.weight`/`.lora_up.weight` (+ optional `.alpha`)
//! - Module path aliases: `.to_out.0` <-> `.to_out`, `.ff.net.0.proj` <-> `.ff.proj_in`,
//!   `.ff.net.2` <-> `.ff.proj_out` (and `audio_ff` equivalents)
use crate::nnx::{e, sc};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{ops, Array, Dtype};
use std::collections::HashMap;
use std::path::PathBuf;

pub struct LoraEntry {
    pub a: Array,     // (rank, in_dim)
    pub b: Array,     // (out_dim, rank)
    pub scale: f32,   // strength * (alpha / rank) if alpha present, else strength
}

pub struct LoraBank {
    /// Keyed by canonical base weight key (WITHOUT `.weight`), e.g.
    /// `transformer.transformer_blocks.0.attn1.to_q`
    pub by_key: HashMap<String, Vec<LoraEntry>>,
}

/// Normalize any LTX LoRA module prefix to canonical `transformer.<path>` (without `.weight`).
fn canonical_target(raw_prefix: &str) -> String {
    let mut s = raw_prefix.to_string();
    for strip in [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
    ] {
        if let Some(rest) = s.strip_prefix(strip) {
            s = rest.to_string();
        }
    }
    // Normalize ComfyUI / diffusers layer names to MLX pack names
    s = s
        .replace(".to_out.0", ".to_out")
        .replace(".ff.net.0.proj", ".ff.proj_in")
        .replace(".ff.net.2", ".ff.proj_out")
        .replace(".audio_ff.net.0.proj", ".audio_ff.proj_in")
        .replace(".audio_ff.net.2", ".audio_ff.proj_out");
    format!("transformer.{s}")
}

/// Alternate weight key aliases in case the base checkpoint uses diffusers-style names.
fn alt_weight_keys(canon: &str) -> Vec<String> {
    let mut keys = vec![format!("{canon}.weight")];
    if canon.ends_with(".to_out") {
        keys.push(format!("{canon}.0.weight"));
    } else if canon.ends_with(".ff.proj_in") {
        keys.push(format!("{}.ff.net.0.proj.weight", &canon[..canon.len() - ".ff.proj_in".len()]));
    } else if canon.ends_with(".ff.proj_out") {
        keys.push(format!("{}.ff.net.2.weight", &canon[..canon.len() - ".ff.proj_out".len()]));
    } else if canon.ends_with(".audio_ff.proj_in") {
        keys.push(format!(
            "{}.audio_ff.net.0.proj.weight",
            &canon[..canon.len() - ".audio_ff.proj_in".len()]
        ));
    } else if canon.ends_with(".audio_ff.proj_out") {
        keys.push(format!(
            "{}.audio_ff.net.2.weight",
            &canon[..canon.len() - ".audio_ff.proj_out".len()]
        ));
    }
    keys
}

impl LoraBank {
    pub fn load_all(specs: &[(PathBuf, f32)]) -> Result<Option<Self>> {
        if specs.is_empty() {
            return Ok(None);
        }
        let mut by_key: HashMap<String, Vec<LoraEntry>> = HashMap::new();
        for (path, strength) in specs {
            if strength.abs() < 1e-6 {
                continue;
            }
            let w = Weights::load_file(path)?;
            let mut pairs = 0usize;
            for (k, a_arr) in &w.map {
                let (raw_prefix, b_key, alpha_key) = if let Some(p) = k.strip_suffix(".lora_A.weight") {
                    (p, format!("{p}.lora_B.weight"), format!("{p}.alpha"))
                } else if let Some(p) = k.strip_suffix(".lora_down.weight") {
                    (p, format!("{p}.lora_up.weight"), format!("{p}.alpha"))
                } else {
                    continue;
                };
                let Some(b_arr) = w.map.get(&b_key) else {
                    continue;
                };
                let rank = a_arr.shape()[0].max(1) as f32;
                let alpha_scale = if let Some(alpha_arr) = w.map.get(&alpha_key) {
                    let af = alpha_arr.as_dtype(Dtype::Float32).map_err(e)?;
                    af.eval().map_err(e)?;
                    let a_val = af.as_slice::<f32>().first().copied().unwrap_or(rank);
                    a_val / rank
                } else {
                    1.0
                };
                let canon = canonical_target(raw_prefix);
                let a = a_arr.as_dtype(Dtype::Float32).map_err(e)?;
                let b = b_arr.as_dtype(Dtype::Float32).map_err(e)?;
                mlx_rs::transforms::eval([&a, &b]).map_err(e)?;
                by_key.entry(canon).or_default().push(LoraEntry {
                    a,
                    b,
                    scale: strength * alpha_scale,
                });
                pairs += 1;
            }
            println!(
                "[lora] loaded {} (strength={:.2}, {pairs} layer pairs)",
                path.display(),
                strength
            );
        }
        if by_key.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Self { by_key }))
        }
    }

    /// Fuse all LoRA deltas matching `pred` into `w` in-place (supports Dense BF16/F16/F32 and affine Q8/Q4).
    fn apply_matching<F>(&self, w: &mut Weights, pred: F) -> Result<usize>
    where
        F: Fn(&str) -> bool,
    {
        let mut applied = 0usize;
        for (canon, entries) in &self.by_key {
            if !pred(canon) {
                continue;
            }
            let target_key = alt_weight_keys(canon).into_iter().find(|k| w.map.contains_key(k));
            let Some(wkey) = target_key else {
                continue;
            };
            let base_prefix = wkey.strip_suffix(".weight").unwrap_or(&wkey).to_string();
            let scales_key = format!("{base_prefix}.scales");
            let biases_key = format!("{base_prefix}.biases");

            let quant_info = w.map.get(&scales_key).map(|scales| {
                let base = w.map.get(&wkey).unwrap();
                let w_cols = base.shape()[1];
                let s_cols = scales.shape()[1];
                let (group_size, bits) = if s_cols > 0 && w_cols % s_cols == 0 {
                    match w_cols / s_cols {
                        16 => (64, 8),
                        8 => (64, 4),
                        32 => (128, 8),
                        4 => (32, 4),
                        _ => (64, 8),
                    }
                } else {
                    (64, 8)
                };
                let scale_dt = scales.dtype();
                let biases = w.map.get(&biases_key).cloned();
                (scales.clone(), biases, group_size, bits, scale_dt)
            });

            let orig_dt = w.map.get(&wkey).unwrap().dtype();
            let mut acc = if let Some((ref scales, ref biases, gs, bits, _)) = quant_info {
                let base = w.map.get(&wkey).unwrap();
                let deq = ops::dequantize(
                    base,
                    scales,
                    biases.as_ref(),
                    ops::DequantizeOptions {
                        mode: ops::QuantizationMode::Affine,
                        group_size: Some(gs),
                        bits: Some(bits),
                    },
                )
                .map_err(e)?;
                deq.as_dtype(Dtype::Float32).map_err(e)?
            } else {
                w.map.get(&wkey).unwrap().as_dtype(Dtype::Float32).map_err(e)?
            };

            let mut matched = 0usize;
            for entry in entries {
                let delta = entry
                    .b
                    .multiply(sc(entry.scale, Dtype::Float32)?)
                    .map_err(e)?
                    .matmul(&entry.a)
                    .map_err(e)?;
                if delta.shape() == acc.shape() {
                    acc = acc.add(&delta).map_err(e)?;
                    matched += 1;
                } else {
                    eprintln!(
                        "[lora] warning: shape mismatch for {wkey}: base={:?} delta={:?} (skipped)",
                        acc.shape(),
                        delta.shape()
                    );
                }
            }
            if matched == 0 {
                continue;
            }

            if let Some((_, _, gs, bits, scale_dt)) = quant_info {
                let fused_in = acc.as_dtype(scale_dt).map_err(e)?;
                let (qw, qs, qb) = ops::quantize(
                    &fused_in,
                    ops::QuantizeOptions {
                        mode: ops::QuantizationMode::Affine,
                        group_size: Some(gs),
                        bits: Some(bits),
                    },
                )
                .map_err(e)?;
                w.map.insert(wkey, qw);
                w.map.insert(scales_key, qs);
                if let Some(b_arr) = qb {
                    w.map.insert(biases_key, b_arr);
                }
            } else {
                let fused = acc.as_dtype(orig_dt).map_err(e)?;
                w.map.insert(wkey, fused);
            }
            applied += 1;
        }
        Ok(applied)
    }

    /// Fuse all LoRA deltas whose canonical key starts with `prefix` into `w` in-place.
    pub fn apply_to_prefix(&self, w: &mut Weights, prefix: &str) -> Result<usize> {
        self.apply_matching(w, |canon| canon.starts_with(prefix))
    }

    /// Fuse all non-block LoRA deltas (everything outside `transformer.transformer_blocks.`).
    pub fn apply_to_non_blocks(&self, w: &mut Weights) -> Result<usize> {
        self.apply_matching(w, |canon| !canon.starts_with("transformer.transformer_blocks."))
    }
}
