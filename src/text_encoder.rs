//! Streamed Gemma-4 12B Q8 Text Encoder (<4.5 GB peak RAM vs 18.8 GB!) +
//! FeatureExtractorV2 (D-interleaved per-token RMSNorm) +
//! 8-layer Video/Audio Embeddings Connectors (in-place register replacement) + Cond Cache I/O.
use crate::config::{Gemma4TextConfig, TransformerConfig};
use crate::dit::{Attention, FeedForward};
use crate::nnx::{e, gelu_approx, sc, sl, Linear, RmsNorm};
use crate::rope::precompute_rope_split;
use crate::weights::{prefetch_ranges, BlockIndex, Weights};
use anyhow::{anyhow, Result};
use mlx_rs::{fast, ops, Array, Dtype};
use std::collections::HashMap;
use std::path::Path;

/// Lightweight SentencePiece/BPE tokenizer reading HuggingFace `tokenizer.json` with `<0xXX>` UTF-8 byte fallback
/// and LEFT-padding (exact match to `Gemma4TextEncoder.tokenize`).
pub struct SimpleTokenizer {
    vocab: HashMap<String, i32>,
    byte_tokens: [Option<i32>; 256],
    pad_id: i32,
    max_piece_len: usize,
}

impl SimpleTokenizer {
    pub fn load(path: &Path, pad_id: i32) -> Result<Self> {
        let s = std::fs::read_to_string(path)?;
        let v: serde_json::Value = serde_json::from_str(&s)?;
        let mut vocab = HashMap::new();
        let mut max_piece_len = 1usize;
        if let Some(obj) = v["model"]["vocab"].as_object() {
            for (tok, id) in obj {
                if let Some(i) = id.as_i64() {
                    max_piece_len = max_piece_len.max(tok.len());
                    vocab.insert(tok.clone(), i as i32);
                }
            }
        }
        if let Some(arr) = v["added_tokens"].as_array() {
            for item in arr {
                if let (Some(c), Some(i)) = (item["content"].as_str(), item["id"].as_i64()) {
                    max_piece_len = max_piece_len.max(c.len());
                    vocab.insert(c.to_string(), i as i32);
                }
            }
        }
        let mut byte_tokens = [None; 256];
        for b in 0..=255u8 {
            let key = format!("<0x{b:02X}>");
            if let Some(&id) = vocab.get(&key) {
                byte_tokens[b as usize] = Some(id);
            }
        }
        Ok(Self {
            vocab,
            byte_tokens,
            pad_id,
            max_piece_len: max_piece_len.min(64),
        })
    }

    /// Encode text into `(token_ids: [1, max_len], attn_mask: [1, max_len], n_valid)` LEFT-padded with `pad_id`.
    /// Matches `AutoTokenizer.from_pretrained('<model_dir>')`: no extra `<bos>` and no leading `▁`.
    pub fn encode_left_padded(&self, text: &str, max_len: usize) -> (Array, Vec<i32>, usize) {
        let trimmed = text.trim();
        let sp = trimmed.replace(' ', "\u{2581}");
        let bytes = sp.as_bytes();
        let mut ids: Vec<i32> = Vec::with_capacity(trimmed.len() / 2 + 4);
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut matched = None;
            let max_end = (pos + self.max_piece_len).min(bytes.len());
            for end in (pos + 1..=max_end).rev() {
                if let Ok(sub) = std::str::from_utf8(&bytes[pos..end]) {
                    if let Some(&id) = self.vocab.get(sub) {
                        matched = Some((end, id));
                        break;
                    }
                }
            }
            if let Some((end, id)) = matched {
                ids.push(id);
                pos = end;
            } else {
                // UTF-8 byte fallback (<0xXX>) so Japanese/Korean/punctuation are NEVER dropped
                let ch_len = std::str::from_utf8(&bytes[pos..])
                    .ok()
                    .and_then(|s| s.chars().next())
                    .map(|c| c.len_utf8())
                    .unwrap_or(1);
                for &b in &bytes[pos..pos + ch_len] {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        ids.push(bid);
                    }
                }
                pos += ch_len;
            }
        }
        if ids.len() > max_len {
            let start = ids.len() - max_len;
            ids = ids[start..].to_vec();
        }
        let n_valid = ids.len();
        let pad_len = max_len - n_valid;
        let mut padded = Vec::with_capacity(max_len);
        let mut mask = Vec::with_capacity(max_len);
        padded.resize(pad_len, self.pad_id);
        padded.extend_from_slice(&ids);
        mask.resize(pad_len, 0i32);
        mask.resize(max_len, 1i32);
        (
            Array::from_slice(&padded, &[1, max_len as i32]),
            mask,
            n_valid,
        )
    }
}

/// Precompute Gemma-4 `(cos, sin)` tables of shape `(1, T, 1, head_dim)` for either:
/// - `default` RoPE (`partial_rotary_factor = 1.0`, sliding layers)
/// - `proportional` RoPE (`partial_rotary_factor = 0.25`, full-attention layers)
fn precompute_gemma4_rope(
    seq_len: i32,
    head_dim: i32,
    theta: f64,
    partial_rotary_factor: f64,
    dtype: Dtype,
) -> Result<(Array, Array)> {
    let half = (head_dim / 2) as usize;
    let rope_angles = ((partial_rotary_factor * (head_dim as f64) / 2.0) as usize).min(half);
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..rope_angles {
        let exp = (2 * i) as f64 / (head_dim as f64);
        inv_freq[i] = 1.0 / theta.powf(exp);
    }
    let t = seq_len as usize;
    let d = head_dim as usize;
    let mut cos_v = vec![0.0f32; t * d];
    let mut sin_v = vec![0.0f32; t * d];
    for pos in 0..t {
        let p = pos as f64;
        for i in 0..half {
            let ang = p * inv_freq[i];
            let c = ang.cos() as f32;
            let s = ang.sin() as f32;
            cos_v[pos * d + i] = c;
            cos_v[pos * d + half + i] = c;
            sin_v[pos * d + i] = s;
            sin_v[pos * d + half + i] = s;
        }
    }
    let cos = Array::from_slice(&cos_v, &[1, seq_len, 1, head_dim])
        .as_dtype(dtype)
        .map_err(e)?;
    let sin = Array::from_slice(&sin_v, &[1, seq_len, 1, head_dim])
        .as_dtype(dtype)
        .map_err(e)?;
    mlx_rs::transforms::eval([&cos, &sin]).map_err(e)?;
    Ok((cos, sin))
}

/// Apply Gemma-4 rotary embedding on `(B, T, H, D)`: `(x * cos) + (rotate_half(x) * sin)`.
fn apply_gemma4_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let d = x.shape()[3];
    let half = d / 2;
    let x1 = sl(x, 3, 0, half)?;
    let x2 = sl(x, 3, half, d)?;
    let neg_x2 = x2.multiply(sc(-1.0, x.dtype())?).map_err(e)?;
    let rot = ops::concatenate(&[neg_x2, x1], 3).map_err(e)?;
    x.multiply(cos)
        .map_err(e)?
        .add(rot.multiply(sin).map_err(e)?)
        .map_err(e)
}

/// Build `(1, 1, L, L)` additive causal + left-padding attention mask (exact match to `gemma4.py:246-292`).
fn build_gemma4_mask(mask_bits: &[i32], dtype: Dtype) -> Result<Array> {
    let l = mask_bits.len();
    let mut cm = vec![f32::NEG_INFINITY; l * l];
    for i in 0..l {
        let mut any_vis = false;
        for j in 0..=i {
            if mask_bits[j] != 0 {
                cm[i * l + j] = 0.0;
                any_vis = true;
            }
        }
        // Keep diagonal visible on all-masked padding rows so softmax never produces NaN
        if !any_vis {
            cm[i * l + i] = 0.0;
        }
    }
    let arr = Array::from_slice(&cm, &[1, 1, l as i32, l as i32])
        .as_dtype(dtype)
        .map_err(e)?;
    arr.eval().map_err(e)?;
    Ok(arr)
}

struct Gemma4Layer {
    input_ln: RmsNorm,
    post_attn_ln: RmsNorm,
    pre_ff_ln: RmsNorm,
    post_ff_ln: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Option<Linear>,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    v_norm_eps: f32,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    layer_scalar: Option<Array>,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    is_full: bool,
}

impl Gemma4Layer {
    fn load(w: &Weights, p: &str, cfg: &Gemma4TextConfig, idx: usize) -> Result<Self> {
        let is_full = cfg
            .layer_types
            .get(idx)
            .map(|s| s == "full_attention")
            .unwrap_or(false);
        let head_dim = if is_full { cfg.global_head_dim } else { cfg.head_dim };
        let num_kv_heads = if is_full {
            cfg.num_global_key_value_heads
        } else {
            cfg.num_key_value_heads
        };
        let eps = cfg.rms_norm_eps;
        let v_proj = if w.opt(&format!("{p}.self_attn.v_proj.weight")).is_some() {
            Some(Linear::load(w, &format!("{p}.self_attn.v_proj"))?)
        } else {
            None
        };
        Ok(Self {
            input_ln: RmsNorm::load(w, &format!("{p}.input_layernorm"), eps)?,
            post_attn_ln: RmsNorm::load(w, &format!("{p}.post_attention_layernorm"), eps)?,
            pre_ff_ln: RmsNorm::load(w, &format!("{p}.pre_feedforward_layernorm"), eps)?,
            post_ff_ln: RmsNorm::load(w, &format!("{p}.post_feedforward_layernorm"), eps)?,
            q_proj: Linear::load(w, &format!("{p}.self_attn.q_proj"))?,
            k_proj: Linear::load(w, &format!("{p}.self_attn.k_proj"))?,
            v_proj,
            o_proj: Linear::load(w, &format!("{p}.self_attn.o_proj"))?,
            q_norm: RmsNorm::load(w, &format!("{p}.self_attn.q_norm"), eps)?,
            k_norm: RmsNorm::load(w, &format!("{p}.self_attn.k_norm"), eps)?,
            v_norm_eps: eps,
            gate_proj: Linear::load(w, &format!("{p}.mlp.gate_proj"))?,
            up_proj: Linear::load(w, &format!("{p}.mlp.up_proj"))?,
            down_proj: Linear::load(w, &format!("{p}.mlp.down_proj"))?,
            layer_scalar: w.opt(&format!("{p}.layer_scalar")),
            num_heads: cfg.num_attention_heads,
            num_kv_heads,
            head_dim,
            is_full,
        })
    }

    fn forward(
        &self,
        x: &Array,
        attn_mask: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, l) = (sh[0], sh[1]);
        let h = self.input_ln.forward(x)?;

        let q = self
            .q_proj
            .forward(&h)?
            .reshape(&[b, l, self.num_heads, self.head_dim])
            .map_err(e)?;
        let q = self.q_norm.forward(&q)?;
        let q = apply_gemma4_rope(&q, cos, sin)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;

        let k_raw = self
            .k_proj
            .forward(&h)?
            .reshape(&[b, l, self.num_kv_heads, self.head_dim])
            .map_err(e)?;
        // On k_eq_v (full_attention) layers, v is raw pre-k_norm un-roped k_proj output
        let v_raw = match &self.v_proj {
            Some(vp) => vp
                .forward(&h)?
                .reshape(&[b, l, self.num_kv_heads, self.head_dim])
                .map_err(e)?,
            None => k_raw.clone(),
        };
        let k = self.k_norm.forward(&k_raw)?;
        let k = apply_gemma4_rope(&k, cos, sin)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;

        // Gemma-4 scale-free v_norm + attention scaling = 1.0!
        let v = RmsNorm::bare(self.v_norm_eps)
            .forward(&v_raw)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;

        let attn = fast::scaled_dot_product_attention(&q, &k, &v, 1.0, Some(attn_mask.into()), None)
            .map_err(e)?;
        let attn = attn
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?
            .reshape(&[b, l, self.num_heads * self.head_dim])
            .map_err(e)?;
        let o = self.post_attn_ln.forward(&self.o_proj.forward(&attn)?)?;
        let x = x.add(&o).map_err(e)?;

        let hf = self.pre_ff_ln.forward(&x)?;
        let gate = gelu_approx(&self.gate_proj.forward(&hf)?)?;
        let up = self.up_proj.forward(&hf)?;
        let ff = self
            .post_ff_ln
            .forward(&self.down_proj.forward(&gate.multiply(&up).map_err(e)?)?)?;
        let mut out = x.add(&ff).map_err(e)?;
        if let Some(s) = &self.layer_scalar {
            out = out
                .multiply(&s.as_dtype(out.dtype()).map_err(e)?)
                .map_err(e)?;
        }
        Ok(out)
    }
}

struct Connector1DBlock {
    attn1: Attention,
    ff: FeedForward,
    eps: f32,
}

impl Connector1DBlock {
    fn load(w: &Weights, p: &str, heads: i32, hdim: i32, eps: f32) -> Result<Self> {
        Ok(Self {
            attn1: Attention::load(w, &format!("{p}.attn1"), heads, hdim, true, eps)?,
            ff: FeedForward::load(w, &format!("{p}.ff"))?,
            eps,
        })
    }

    fn forward(&self, x: &Array, rope: &crate::rope::RopeFreqs) -> Result<Array> {
        let rms = RmsNorm::bare(self.eps);
        let h = x
            .add(&self.attn1.forward(&rms.forward(x)?, None, Some(rope), None, x.dtype(), None)?)
            .map_err(e)?;
        let o = self.ff.forward(&rms.forward(&h)?, h.dtype(), None)?;
        h.add(&o).map_err(e)
    }
}

/// Exact match to `Embeddings1DConnector`:
/// Move `n_valid` valid tokens from the END of left-padded `embeds` to the FRONT `[0..n_valid]`,
/// and fill `[n_valid..seq_len]` with tiled `learnable_registers`, preserving `seq_len`.
fn run_connector(
    w: &Weights,
    prefix: &str,
    embeds: &Array,
    n_valid: usize,
    num_layers: usize,
    heads: i32,
    hdim: i32,
    eps: f32,
) -> Result<Array> {
    let seq_len = embeds.shape()[1];
    let dim = heads * hdim;
    let regs = w
        .get(&format!("{prefix}.learnable_registers"))?
        .as_dtype(embeds.dtype())
        .map_err(e)?;
    let n_reg = regs.shape()[0];
    let num_tiles = (seq_len + n_reg - 1) / n_reg;
    let mut tile_parts = Vec::with_capacity(num_tiles as usize);
    for _ in 0..num_tiles {
        tile_parts.push(regs.clone());
    }
    let tiled_regs = sl(&ops::concatenate(&tile_parts, 0).map_err(e)?, 0, 0, seq_len)?
        .reshape(&[1, seq_len, dim])
        .map_err(e)?;

    let nv = (n_valid as i32).min(seq_len);
    let mut x = if nv < seq_len {
        let valid_tokens = sl(embeds, 1, seq_len - nv, seq_len)?;
        let reg_tail = sl(&tiled_regs, 1, nv, seq_len)?;
        ops::concatenate(&[valid_tokens, reg_tail], 1).map_err(e)?
    } else {
        embeds.clone()
    };

    let pos_vals: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
    let pos = Array::from_slice(&pos_vals, &[1, seq_len, 1]);
    let rope = precompute_rope_split(&pos, dim, heads, 10000.0, &[4096])?;
    for i in 0..num_layers {
        let blk =
            Connector1DBlock::load(w, &format!("{prefix}.transformer_1d_blocks.{i}"), heads, hdim, eps)?;
        x = blk.forward(&x, &rope)?;
        x.eval().map_err(e)?;
    }
    let out = RmsNorm::bare(eps).forward(&x)?;
    out.eval().map_err(e)?;
    Ok(out)
}

/// Streamed pure-Rust Gemma-4 + FeatureExtractorV2 + Embeddings Connector encoding.
pub fn encode_prompt_gemma4(
    model_dir: &Path,
    prompt: &str,
    g_cfg: &Gemma4TextConfig,
    t_cfg: &TransformerConfig,
    max_len: usize,
) -> Result<(Array, Array)> {
    let t0 = std::time::Instant::now();
    let tok = SimpleTokenizer::load(&model_dir.join("tokenizer.json"), 0)?;
    let (token_ids, mask_bits, n_valid) = tok.encode_left_padded(prompt, max_len);
    let te_path = model_dir.join("text_encoder.safetensors");
    let layer_idx = BlockIndex::build(&te_path, "text_encoder.model.layers.", g_cfg.num_hidden_layers)?;
    let mut te_w = Weights::load_file(&te_path)?;

    // 1. Embedding lookup only -> take & drop 2 GB embed_tokens immediately
    let mut hidden = {
        let ew = te_w.take_prefix("text_encoder.model.embed_tokens.");
        let emb_w = ew.get("text_encoder.model.embed_tokens.weight")?;
        let scale = sc((g_cfg.hidden_size as f32).sqrt(), emb_w.dtype())?;
        let x = emb_w
            .take_axis(&token_ids.reshape(&[max_len as i32]).map_err(e)?, 0)
            .map_err(e)?;
        let x = x
            .reshape(&[1, max_len as i32, g_cfg.hidden_size])
            .map_err(e)?
            .multiply(&scale)
            .map_err(e)?;
        x.eval().map_err(e)?;
        x
    };
    let _ = mlx_rs::memory::clear_cache();

    let l = max_len as i32;
    let h_dt = hidden.dtype();
    let attn_mask = build_gemma4_mask(&mask_bits, h_dt)?;
    let (cos_local, sin_local) =
        precompute_gemma4_rope(l, g_cfg.head_dim, 10_000.0, 1.0, h_dt)?;
    let (cos_global, sin_global) =
        precompute_gemma4_rope(l, g_cfg.global_head_dim, 1_000_000.0, 0.25, h_dt)?;

    let mut all_states: Vec<Array> = Vec::with_capacity(g_cfg.num_hidden_layers + 1);
    all_states.push(hidden.clone());

    // 2. Stream all 48 Gemma-4 layers one by one (<1.2 GB peak!) via take_prefix
    let mut pending = Some(prefetch_ranges(layer_idx.ranges[0].clone()));
    for i in 0..g_cfg.num_hidden_layers {
        if let Some(h) = pending.take() {
            let _ = h.join();
        }
        if i + 1 < g_cfg.num_hidden_layers {
            pending = Some(prefetch_ranges(layer_idx.ranges[i + 1].clone()));
        }
        let prefix = format!("text_encoder.model.layers.{i}");
        let lw = te_w.take_prefix(&format!("{prefix}."));
        let layer = Gemma4Layer::load(&lw, &prefix, g_cfg, i)?;
        drop(lw);
        let (cos, sin) = if layer.is_full {
            (&cos_global, &sin_global)
        } else {
            (&cos_local, &sin_local)
        };
        hidden = layer.forward(&hidden, &attn_mask, cos, sin)?;
        hidden.eval().map_err(e)?;
        all_states.push(hidden.clone());
        if (i + 1) % 8 == 0 || i + 1 == g_cfg.num_hidden_layers {
            println!(
                "[text encoder] layer {}/{} ({:.1}s)",
                i + 1,
                g_cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(h) = pending.take() {
        let _ = h.join();
    }

    // Apply tower.norm ONLY to the final hidden state (entries 0..47 remain raw, entry 48 is post-norm!)
    {
        let nw = te_w.take_prefix("text_encoder.model.norm.");
        let final_norm = RmsNorm::load(&nw, "text_encoder.model.norm", g_cfg.rms_norm_eps)?;
        if let Some(last) = all_states.last_mut() {
            *last = final_norm.forward(last)?;
            last.eval().map_err(e)?;
        }
    }

    // 3. FeatureExtractorV2: per-token RMSNorm over D, D-interleaved stack [B, T, D, L] -> [B, T, D*L],
    //    zeroing left-padded positions!
    let d_dim = g_cfg.hidden_size;
    let n_st = all_states.len() as i32;
    let rms = RmsNorm::bare(1e-6);
    let mut normed_4d = Vec::with_capacity(all_states.len());
    for st in all_states {
        let n = rms
            .forward(&st)?
            .reshape(&[1, l, d_dim, 1])
            .map_err(e)?;
        normed_4d.push(n);
    }
    let mask_f32: Vec<f32> = mask_bits.iter().map(|&m| m as f32).collect();
    let mask_3d = Array::from_slice(&mask_f32, &[1, l, 1])
        .as_dtype(h_dt)
        .map_err(e)?;
    let stacked = ops::concatenate(&normed_4d, 3)
        .map_err(e)?
        .reshape(&[1, l, d_dim * n_st])
        .map_err(e)?
        .multiply(&mask_3d)
        .map_err(e)?;
    stacked.eval().map_err(e)?;

    let (v_proj, a_proj) = {
        let pw = te_w.take_prefix("text_encoder.text_embedding_projection.");
        let vp = Linear::load(&pw, "text_encoder.text_embedding_projection.video_aggregate_embed")?;
        let ap = Linear::load(&pw, "text_encoder.text_embedding_projection.audio_aggregate_embed")?;
        let v_scale = sc(
            (t_cfg.video_dim() as f32 / g_cfg.hidden_size as f32).sqrt(),
            stacked.dtype(),
        )?;
        let a_scale = sc(
            (t_cfg.audio_dim() as f32 / g_cfg.hidden_size as f32).sqrt(),
            stacked.dtype(),
        )?;
        let vo = vp.forward(&stacked.multiply(&v_scale).map_err(e)?)?;
        let ao = ap.forward(&stacked.multiply(&a_scale).map_err(e)?)?;
        mlx_rs::transforms::eval([&vo, &ao]).map_err(e)?;
        (vo, ao)
    };
    drop(te_w);
    drop(stacked);
    let _ = mlx_rs::memory::clear_cache();

    // 4. 8-layer Video & Audio Embeddings Connectors (in-place register replacement!)
    let conn_w = Weights::load_file(&model_dir.join("connector.safetensors"))?;
    let v_embeds = run_connector(
        &conn_w,
        "connector.video_embeddings_connector",
        &v_proj,
        n_valid,
        t_cfg.connector_num_layers,
        t_cfg.connector_num_attention_heads,
        t_cfg.connector_attention_head_dim,
        t_cfg.norm_eps,
    )?;
    let a_embeds = run_connector(
        &conn_w,
        "connector.audio_embeddings_connector",
        &a_proj,
        n_valid,
        t_cfg.connector_num_layers,
        t_cfg.audio_connector_num_attention_heads,
        t_cfg.audio_connector_attention_head_dim,
        t_cfg.norm_eps,
    )?;
    drop(conn_w);
    let _ = mlx_rs::memory::clear_cache();
    println!(
        "[text encoder] done in {:.1}s ({n_valid} tokens): video={:?} audio={:?}",
        t0.elapsed().as_secs_f64(),
        v_embeds.shape(),
        a_embeds.shape(),
    );
    Ok((v_embeds, a_embeds))
}

/// Load pre-encoded `(video_embeds, audio_embeds)` from a `.safetensors` file (e.g. `neg_prompt.safetensors` or cond cache).
pub fn load_cond_file(path: &Path) -> Result<(Array, Array)> {
    let w = Weights::load_file(path)?;
    let v = w
        .get("video_embeds")
        .map_err(|_| anyhow!("missing video_embeds in {}", path.display()))?;
    let a = w
        .get("audio_embeds")
        .map_err(|_| anyhow!("missing audio_embeds in {}", path.display()))?;
    mlx_rs::transforms::eval([&v, &a]).map_err(e)?;
    Ok((v, a))
}
