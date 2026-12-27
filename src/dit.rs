//! LTX-2.5 Joint Audio+Video DiT (48 blocks) with:
//! - Block-by-block disk streaming + configurable hot-block residency (`keep_blocks`)
//! - OS background `pread` page-cache prefetch thread (zero GIL)
//! - Stage 2 token-chunked FeedForward (`LTX_CHUNK_TOKENS`, saves 2~4 GB peak RAM)
//! - Per-block real-time progress logging (`[dit] block i/48 (t.ts)`)
use crate::adaln::{get_timestep_embedding, unpack_adaln, AdaLayerNormSingle};
use crate::config::TransformerConfig;
use crate::lora::LoraBank;
use crate::nnx::{e, gelu_approx, sc, sl, Linear, RmsNorm};
use crate::rope::{apply_rope_split, precompute_rope_split, RopeFreqs};
use crate::weights::{prefetch_ranges, BlockIndex, Weights};
use anyhow::Result;
use mlx_rs::{fast, ops, Array, Dtype};
use std::collections::HashMap;
use std::path::Path;

pub struct Attention {
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub to_gate_logits: Option<Linear>,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub num_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub use_rope: bool,
}

impl Attention {
    pub fn load(w: &Weights, p: &str, num_heads: i32, head_dim: i32, use_rope: bool, eps: f32) -> Result<Self> {
        let to_out = if w.opt(&format!("{p}.to_out.weight")).is_some() {
            Linear::load(w, &format!("{p}.to_out"))?
        } else {
            Linear::load(w, &format!("{p}.to_out.0"))?
        };
        let to_gate_logits = if w.opt(&format!("{p}.to_gate_logits.weight")).is_some() {
            Some(Linear::load(w, &format!("{p}.to_gate_logits"))?)
        } else {
            None
        };
        Ok(Self {
            to_q: Linear::load(w, &format!("{p}.to_q"))?,
            to_k: Linear::load(w, &format!("{p}.to_k"))?,
            to_v: Linear::load(w, &format!("{p}.to_v"))?,
            to_out,
            to_gate_logits,
            q_norm: RmsNorm::load(w, &format!("{p}.q_norm"), eps)?,
            k_norm: RmsNorm::load(w, &format!("{p}.k_norm"), eps)?,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            use_rope,
        })
    }

    pub fn forward(
        &self,
        x: &Array,
        enc: Option<&Array>,
        rope_q: Option<&RopeFreqs>,
        rope_k: Option<&RopeFreqs>,
        compute_dtype: Dtype,
        sol: Option<&crate::sol::SolRuntime>,
    ) -> Result<Array> {
        let b = x.shape()[0];
        let x_c = if x.dtype() != compute_dtype {
            x.as_dtype(compute_dtype).map_err(e)?
        } else {
            x.clone()
        };
        let kv_c = match enc {
            Some(eh) => {
                if eh.dtype() != compute_dtype {
                    eh.as_dtype(compute_dtype).map_err(e)?
                } else {
                    eh.clone()
                }
            }
            None => x_c.clone(),
        };

        let mut q = self.q_norm.forward(&self.to_q.forward(&x_c)?)?;
        let mut k = self.k_norm.forward(&self.to_k.forward(&kv_c)?)?;
        let v = self.to_v.forward(&kv_c)?;

        q = q
            .reshape(&[b, -1, self.num_heads, self.head_dim])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        k = k
            .reshape(&[b, -1, self.num_heads, self.head_dim])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;
        let v = v
            .reshape(&[b, -1, self.num_heads, self.head_dim])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?;

        if self.use_rope {
            if let Some(rq) = rope_q {
                q = apply_rope_split(&q, rq)?;
                let rk = rope_k.unwrap_or(rq);
                k = apply_rope_split(&k, rk)?;
            }
        }

        let mut out = if let Some(rt) = sol {
            match crate::sol::sparse_self_attention(&q, &k, &v, self.scale, rt)? {
                Some(sp) => sp,
                None => fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None, None).map_err(e)?,
            }
        } else {
            fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None, None).map_err(e)?
        };

        if let Some(gate_lin) = &self.to_gate_logits {
            let logits = gate_lin.forward(&x_c)?; // (B, N, H)
            let two = sc(2.0, logits.dtype())?;
            let gate = ops::sigmoid(&logits)
                .map_err(e)?
                .multiply(&two)
                .map_err(e)?
                .transpose_axes(&[0, 2, 1])
                .map_err(e)?;
            let gsh = gate.shape();
            let gate = gate.reshape(&[gsh[0], gsh[1], gsh[2], 1]).map_err(e)?;
            out = out.multiply(&gate).map_err(e)?;
        }

        let out = out
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?
            .reshape(&[b, -1, self.num_heads * self.head_dim])
            .map_err(e)?;
        self.to_out.forward(&out)
    }
}

pub struct FeedForward {
    pub proj_in: Linear,
    pub proj_out: Linear,
}

impl FeedForward {
    pub fn load(w: &Weights, p: &str) -> Result<Self> {
        let proj_in = if w.opt(&format!("{p}.proj_in.weight")).is_some() {
            Linear::load(w, &format!("{p}.proj_in"))?
        } else {
            Linear::load(w, &format!("{p}.net.0.proj"))?
        };
        let proj_out = if w.opt(&format!("{p}.proj_out.weight")).is_some() {
            Linear::load(w, &format!("{p}.proj_out"))?
        } else {
            Linear::load(w, &format!("{p}.net.2"))?
        };
        Ok(Self { proj_in, proj_out })
    }

    pub fn forward(&self, x: &Array, compute_dtype: Dtype, chunk_tokens: Option<i32>) -> Result<Array> {
        let n = x.shape()[1];
        if let Some(cs) = chunk_tokens {
            if cs > 0 && n > cs {
                let mut parts = Vec::new();
                let mut start = 0;
                while start < n {
                    let stop = (start + cs).min(n);
                    let xc = sl(x, 1, start, stop)?;
                    let xc = if xc.dtype() != compute_dtype {
                        xc.as_dtype(compute_dtype).map_err(e)?
                    } else {
                        xc
                    };
                    let h = gelu_approx(&self.proj_in.forward(&xc)?)?;
                    let o = self.proj_out.forward(&h)?;
                    o.eval().map_err(e)?;
                    parts.push(o);
                    start = stop;
                }
                return ops::concatenate(&parts, 1).map_err(e);
            }
        }
        let x_c = if x.dtype() != compute_dtype {
            x.as_dtype(compute_dtype).map_err(e)?
        } else {
            x.clone()
        };
        let h = gelu_approx(&self.proj_in.forward(&x_c)?)?;
        self.proj_out.forward(&h)
    }
}

pub struct BasicAVBlock {
    pub attn1: Attention,
    pub audio_attn1: Attention,
    pub attn2: Attention,
    pub audio_attn2: Attention,
    pub audio_to_video_attn: Attention,
    pub video_to_audio_attn: Attention,
    pub ff: FeedForward,
    pub audio_ff: FeedForward,
    pub scale_shift_table: Array,
    pub audio_scale_shift_table: Array,
    pub prompt_scale_shift_table: Array,
    pub audio_prompt_scale_shift_table: Array,
    pub scale_shift_table_a2v_ca_video: Array,
    pub scale_shift_table_a2v_ca_audio: Array,
    pub norm_eps: f32,
}

impl BasicAVBlock {
    pub fn load(w: &Weights, p: &str, cfg: &TransformerConfig) -> Result<Self> {
        let eps = cfg.norm_eps;
        Ok(Self {
            attn1: Attention::load(w, &format!("{p}.attn1"), cfg.num_attention_heads, cfg.attention_head_dim, true, eps)?,
            audio_attn1: Attention::load(w, &format!("{p}.audio_attn1"), cfg.audio_num_attention_heads, cfg.audio_attention_head_dim, true, eps)?,
            attn2: Attention::load(w, &format!("{p}.attn2"), cfg.num_attention_heads, cfg.attention_head_dim, false, eps)?,
            audio_attn2: Attention::load(w, &format!("{p}.audio_attn2"), cfg.audio_num_attention_heads, cfg.audio_attention_head_dim, false, eps)?,
            audio_to_video_attn: Attention::load(w, &format!("{p}.audio_to_video_attn"), cfg.audio_num_attention_heads, cfg.audio_attention_head_dim, true, eps)?,
            video_to_audio_attn: Attention::load(w, &format!("{p}.video_to_audio_attn"), cfg.audio_num_attention_heads, cfg.audio_attention_head_dim, true, eps)?,
            ff: FeedForward::load(w, &format!("{p}.ff"))?,
            audio_ff: FeedForward::load(w, &format!("{p}.audio_ff"))?,
            scale_shift_table: w.get(&format!("{p}.scale_shift_table"))?,
            audio_scale_shift_table: w.get(&format!("{p}.audio_scale_shift_table"))?,
            prompt_scale_shift_table: w.get(&format!("{p}.prompt_scale_shift_table"))?,
            audio_prompt_scale_shift_table: w.get(&format!("{p}.audio_prompt_scale_shift_table"))?,
            scale_shift_table_a2v_ca_video: w.get(&format!("{p}.scale_shift_table_a2v_ca_video"))?,
            scale_shift_table_a2v_ca_audio: w.get(&format!("{p}.scale_shift_table_a2v_ca_audio"))?,
            norm_eps: eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        mut vh: Array,
        mut ah: Array,
        v_adaln: &Array,
        a_adaln: &Array,
        vp_adaln: &Array,
        ap_adaln: &Array,
        av_v_params: &Array,
        av_a_params: &Array,
        av_a2v_gate: &Array,
        av_v2a_gate: &Array,
        v_text: &Array,
        a_text: &Array,
        v_rope: &RopeFreqs,
        a_rope: &RopeFreqs,
        v_xrope: &RopeFreqs,
        a_xrope: &RopeFreqs,
        compute_dtype: Dtype,
        chunk_tokens: Option<i32>,
        sol: Option<&crate::sol::SolRuntime>,
    ) -> Result<(Array, Array)> {
        let vdim = vh.shape()[2];
        let adim = ah.shape()[2];
        let one_v = sc(1.0, vh.dtype())?;
        let one_a = sc(1.0, ah.dtype())?;
        let rms = RmsNorm::bare(self.norm_eps);

        let v_p = unpack_adaln(v_adaln, &self.scale_shift_table, 9, vdim)?;
        let a_p = unpack_adaln(a_adaln, &self.audio_scale_shift_table, 9, adim)?;
        let av_vp = unpack_adaln(av_v_params, &self.scale_shift_table_a2v_ca_video, 4, vdim)?;
        let av_ap = unpack_adaln(av_a_params, &self.scale_shift_table_a2v_ca_audio, 4, adim)?;

        let v_gate_row = sl(&self.scale_shift_table_a2v_ca_video, 0, 4, 5)?.as_dtype(av_a2v_gate.dtype()).map_err(e)?;
        let av_v_gate = if av_a2v_gate.ndim() == 2 {
            av_a2v_gate.add(&v_gate_row).map_err(e)?.reshape(&[av_a2v_gate.shape()[0], 1, vdim]).map_err(e)?
        } else {
            av_a2v_gate.add(&v_gate_row.reshape(&[1, 1, vdim]).map_err(e)?).map_err(e)?
        };
        let a_gate_row = sl(&self.scale_shift_table_a2v_ca_audio, 0, 4, 5)?.as_dtype(av_v2a_gate.dtype()).map_err(e)?;
        let av_a_gate = if av_v2a_gate.ndim() == 2 {
            av_v2a_gate.add(&a_gate_row).map_err(e)?.reshape(&[av_v2a_gate.shape()[0], 1, adim]).map_err(e)?
        } else {
            av_v2a_gate.add(&a_gate_row.reshape(&[1, 1, adim]).map_err(e)?).map_err(e)?
        };

        // 1. Video self-attention (optional Sol block-sparse attention in Stage 2, block > 0)
        let vn = rms.forward(&vh)?.multiply(one_v.add(&v_p[1]).map_err(e)?).map_err(e)?.add(&v_p[0]).map_err(e)?;
        let vsa = self.attn1.forward(&vn, None, Some(v_rope), None, compute_dtype, sol)?;
        vh = vh.add(vsa.as_dtype(vh.dtype()).map_err(e)?.multiply(&v_p[2]).map_err(e)?).map_err(e)?;

        // 2. Audio self-attention
        let an = rms.forward(&ah)?.multiply(one_a.add(&a_p[1]).map_err(e)?).map_err(e)?.add(&a_p[0]).map_err(e)?;
        let asa = self.audio_attn1.forward(&an, None, Some(a_rope), None, compute_dtype, None)?;
        ah = ah.add(asa.as_dtype(ah.dtype()).map_err(e)?.multiply(&a_p[2]).map_err(e)?).map_err(e)?;

        // 3. Video text cross-attention
        let vn = rms.forward(&vh)?.multiply(one_v.add(&v_p[7]).map_err(e)?).map_err(e)?.add(&v_p[6]).map_err(e)?;
        let vp = unpack_adaln(vp_adaln, &self.prompt_scale_shift_table, 2, vdim)?;
        let vt_scaled = v_text.as_dtype(vh.dtype()).map_err(e)?.multiply(one_v.add(&vp[1]).map_err(e)?).map_err(e)?.add(&vp[0]).map_err(e)?;
        let vca = self.attn2.forward(&vn, Some(&vt_scaled), None, None, compute_dtype, None)?;
        vh = vh.add(vca.as_dtype(vh.dtype()).map_err(e)?.multiply(&v_p[8]).map_err(e)?).map_err(e)?;

        // 4. Audio text cross-attention
        let an = rms.forward(&ah)?.multiply(one_a.add(&a_p[7]).map_err(e)?).map_err(e)?.add(&a_p[6]).map_err(e)?;
        let ap = unpack_adaln(ap_adaln, &self.audio_prompt_scale_shift_table, 2, adim)?;
        let at_scaled = a_text.as_dtype(ah.dtype()).map_err(e)?.multiply(one_a.add(&ap[1]).map_err(e)?).map_err(e)?.add(&ap[0]).map_err(e)?;
        let aca = self.audio_attn2.forward(&an, Some(&at_scaled), None, None, compute_dtype, None)?;
        ah = ah.add(aca.as_dtype(ah.dtype()).map_err(e)?.multiply(&a_p[8]).map_err(e)?).map_err(e)?;

        // 5-6. Audio-Video bidirectional cross-modal attention (shared norms)
        let vn3 = rms.forward(&vh)?;
        let an3 = rms.forward(&ah)?;
        let vq_a2v = vn3.multiply(one_v.add(&av_vp[0]).map_err(e)?).map_err(e)?.add(&av_vp[1]).map_err(e)?;
        let akv_a2v = an3.multiply(one_a.add(&av_ap[0]).map_err(e)?).map_err(e)?.add(&av_ap[1]).map_err(e)?;
        let a2v = self.audio_to_video_attn.forward(&vq_a2v, Some(&akv_a2v), Some(v_xrope), Some(a_xrope), compute_dtype, None)?;
        vh = vh.add(a2v.as_dtype(vh.dtype()).map_err(e)?.multiply(&av_v_gate).map_err(e)?).map_err(e)?;

        let aq_v2a = an3.multiply(one_a.add(&av_ap[2]).map_err(e)?).map_err(e)?.add(&av_ap[3]).map_err(e)?;
        let vkv_v2a = vn3.multiply(one_v.add(&av_vp[2]).map_err(e)?).map_err(e)?.add(&av_vp[3]).map_err(e)?;
        let v2a = self.video_to_audio_attn.forward(&aq_v2a, Some(&vkv_v2a), Some(a_xrope), Some(v_xrope), compute_dtype, None)?;
        ah = ah.add(v2a.as_dtype(ah.dtype()).map_err(e)?.multiply(&av_a_gate).map_err(e)?).map_err(e)?;

        // 7. Video feed-forward (indices 3-5, optionally token-chunked in Stage 2)
        let vn = rms.forward(&vh)?.multiply(one_v.add(&v_p[4]).map_err(e)?).map_err(e)?.add(&v_p[3]).map_err(e)?;
        let vff = self.ff.forward(&vn, compute_dtype, chunk_tokens)?;
        vh = vh.add(vff.as_dtype(vh.dtype()).map_err(e)?.multiply(&v_p[5]).map_err(e)?).map_err(e)?;

        // 8. Audio feed-forward (indices 3-5)
        let an = rms.forward(&ah)?.multiply(one_a.add(&a_p[4]).map_err(e)?).map_err(e)?.add(&a_p[3]).map_err(e)?;
        let aff = self.audio_ff.forward(&an, compute_dtype, None)?;
        ah = ah.add(aff.as_dtype(ah.dtype()).map_err(e)?.multiply(&a_p[5]).map_err(e)?).map_err(e)?;

        Ok((vh, ah))
    }
}

pub struct LtxDit {
    pub cfg: TransformerConfig,
    pub patchify_proj: Linear,
    pub audio_patchify_proj: Linear,
    pub keyframes_abs_pos_embedding: Option<Array>,
    pub adaln_single: AdaLayerNormSingle,
    pub audio_adaln_single: AdaLayerNormSingle,
    pub prompt_adaln_single: AdaLayerNormSingle,
    pub audio_prompt_adaln_single: AdaLayerNormSingle,
    pub av_ca_video_scale_shift_adaln: AdaLayerNormSingle,
    pub av_ca_audio_scale_shift_adaln: AdaLayerNormSingle,
    pub av_ca_a2v_gate_adaln: AdaLayerNormSingle,
    pub av_ca_v2a_gate_adaln: AdaLayerNormSingle,
    pub scale_shift_table: Array,
    pub proj_out: Linear,
    pub audio_scale_shift_table: Array,
    pub audio_proj_out: Linear,
    pub block_index: BlockIndex,
    pub hot_blocks: HashMap<usize, BasicAVBlock>,
    pub rope_cache: HashMap<(i32, i32), (RopeFreqs, RopeFreqs, RopeFreqs, RopeFreqs)>,
    pub keep_blocks: usize,
    pub compute_dtype: Dtype,
    pub lora: Option<LoraBank>,
}

impl LtxDit {
    pub fn load(
        path: &Path,
        cfg: TransformerConfig,
        keep_blocks: usize,
        compute_dtype: Dtype,
        lora: Option<LoraBank>,
    ) -> Result<Self> {
        let p = "transformer";
        let vdim = cfg.video_dim();
        let adim = cfg.audio_dim();
        let block_index = BlockIndex::build(path, "transformer.transformer_blocks.", cfg.num_layers)?;
        let mut w = Weights::load_file(path)?;
        if let Some(ref lb) = lora {
            let n_nb = lb.apply_to_non_blocks(&mut w)?;
            if n_nb > 0 {
                println!("[lora] fused {n_nb} non-block layers");
            }
        }

        let dit = Self {
            patchify_proj: Linear::load(&w, &format!("{p}.patchify_proj"))?,
            audio_patchify_proj: Linear::load(&w, &format!("{p}.audio_patchify_proj"))?,
            keyframes_abs_pos_embedding: w.opt(&format!("{p}.keyframes_abs_pos_embedding")),
            adaln_single: AdaLayerNormSingle::load(&w, &format!("{p}.adaln_single"), vdim, 9)?,
            audio_adaln_single: AdaLayerNormSingle::load(&w, &format!("{p}.audio_adaln_single"), adim, 9)?,
            prompt_adaln_single: AdaLayerNormSingle::load(&w, &format!("{p}.prompt_adaln_single"), vdim, 2)?,
            audio_prompt_adaln_single: AdaLayerNormSingle::load(&w, &format!("{p}.audio_prompt_adaln_single"), adim, 2)?,
            av_ca_video_scale_shift_adaln: AdaLayerNormSingle::load(&w, &format!("{p}.av_ca_video_scale_shift_adaln_single"), vdim, 4)?,
            av_ca_audio_scale_shift_adaln: AdaLayerNormSingle::load(&w, &format!("{p}.av_ca_audio_scale_shift_adaln_single"), adim, 4)?,
            av_ca_a2v_gate_adaln: AdaLayerNormSingle::load(&w, &format!("{p}.av_ca_a2v_gate_adaln_single"), vdim, 1)?,
            av_ca_v2a_gate_adaln: AdaLayerNormSingle::load(&w, &format!("{p}.av_ca_v2a_gate_adaln_single"), adim, 1)?,
            scale_shift_table: w.get(&format!("{p}.scale_shift_table"))?,
            proj_out: Linear::load(&w, &format!("{p}.proj_out"))?,
            audio_scale_shift_table: w.get(&format!("{p}.audio_scale_shift_table"))?,
            audio_proj_out: Linear::load(&w, &format!("{p}.audio_proj_out"))?,
            cfg,
            block_index,
            hot_blocks: HashMap::new(),
            rope_cache: HashMap::new(),
            keep_blocks,
            compute_dtype,
            lora,
        };
        drop(w);
        Ok(dit)
    }

    pub fn set_keep_blocks(&mut self, keep_blocks: usize) {
        self.keep_blocks = keep_blocks;
        self.hot_blocks.retain(|&idx, _| idx < keep_blocks);
        let _ = mlx_rs::memory::clear_cache();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        video_latent: &Array,
        audio_latent: &Array,
        video_positions: &Array,
        audio_positions: &Array,
        video_text_embeds: &Array,
        audio_text_embeds: &Array,
        step_sigma: f32,
        audio_sigma: f32,
        i2v_frame0: Option<(i32, f32)>,
        chunk_tokens: Option<i32>,
        sol: Option<&crate::sol::SolRuntime>,
    ) -> Result<(Array, Array)> {
        let vdim = self.cfg.video_dim();
        let adim = self.cfg.audio_dim();
        let n_layers = self.cfg.num_layers;
        let n_vid = video_latent.shape()[1];

        // 1. Patchify projections + LTX-2.5 learned keyframe marker on I2V frame-0 tokens
        let mut vh = self.patchify_proj.forward(video_latent)?;
        if let (Some((n0, _)), Some(kf_emb)) = (i2v_frame0, &self.keyframes_abs_pos_embedding) {
            if n0 > 0 && n0 <= n_vid {
                let kf = kf_emb.reshape(&[1, 1, vdim]).map_err(e)?.as_dtype(vh.dtype()).map_err(e)?;
                let head = sl(&vh, 1, 0, n0)?.add(&kf).map_err(e)?;
                vh = if n0 < n_vid {
                    let tail = sl(&vh, 1, n0, n_vid)?;
                    ops::concatenate(&[head, tail], 1).map_err(e)?
                } else {
                    head
                };
            }
        }
        let mut ah = self.audio_patchify_proj.forward(audio_latent)?;

        // 2. Timestep embeddings & AdaLN params
        //    - Scalar step_sigma ALWAYS feeds video prompt_adaln_single & v2a_gate_adaln.
        //    - Scalar audio_sigma (= step_sigma, or 0.0 when --no-refine-audio freezes Stage 2 audio)
        //      feeds audio_adaln_single, audio_prompt_adaln_single, av_ca_audio_scale_shift_adaln, & a2v_gate_adaln.
        //    - Deduplicated 2-row AdaLN for I2V ([f0_sigma, step_sigma] -> broadcast) saves 8000x FLOPs!
        let ts_mult = Array::from_f32(self.cfg.timestep_scale_multiplier);
        let av_mult = Array::from_f32(self.cfg.av_ca_timestep_scale_multiplier);
        let vs_arr = Array::from_slice(&[step_sigma], &[1]);
        let v_scalar_ts_emb = get_timestep_embedding(&vs_arr.multiply(&ts_mult).map_err(e)?, 256)?;
        let v_scalar_av_emb = get_timestep_embedding(&vs_arr.multiply(&av_mult).map_err(e)?, 256)?;
        let (a_scalar_ts_emb, a_scalar_av_emb) = if (audio_sigma - step_sigma).abs() < 1e-6 {
            (v_scalar_ts_emb.clone(), v_scalar_av_emb.clone())
        } else {
            let as_arr = Array::from_slice(&[audio_sigma], &[1]);
            (
                get_timestep_embedding(&as_arr.multiply(&ts_mult).map_err(e)?, 256)?,
                get_timestep_embedding(&as_arr.multiply(&av_mult).map_err(e)?, 256)?,
            )
        };

        let (a_adaln, a_emb_ts) = self.audio_adaln_single.forward(&a_scalar_ts_emb)?;
        let (vp_adaln, _) = self.prompt_adaln_single.forward(&v_scalar_ts_emb)?;
        let (ap_adaln, _) = self.audio_prompt_adaln_single.forward(&a_scalar_ts_emb)?;
        let (av_a_params, _) = self.av_ca_audio_scale_shift_adaln.forward(&a_scalar_ts_emb)?;
        let (av_a2v_gate, _) = self.av_ca_a2v_gate_adaln.forward(&a_scalar_av_emb)?;
        let (av_v2a_gate, _) = self.av_ca_v2a_gate_adaln.forward(&v_scalar_av_emb)?;

        let expand_2row = |pair: &Array, n0: i32| -> Result<Array> {
            let d = pair.shape()[1];
            let r0 = ops::broadcast_to(&sl(pair, 0, 0, 1)?.reshape(&[1, 1, d]).map_err(e)?, &[1, n0, d]).map_err(e)?;
            let r1 = ops::broadcast_to(&sl(pair, 0, 1, 2)?.reshape(&[1, 1, d]).map_err(e)?, &[1, n_vid - n0, d]).map_err(e)?;
            ops::concatenate(&[r0, r1], 1).map_err(e)
        };

        let (v_adaln, v_emb_ts, av_v_params) = if let Some((n0, f0_sigma)) = i2v_frame0 {
            if n0 > 0 && n0 < n_vid && (f0_sigma - step_sigma).abs() > 1e-6 {
                let pair_ts = Array::from_slice(&[f0_sigma, step_sigma], &[2]);
                let pair_emb = get_timestep_embedding(&pair_ts.multiply(&ts_mult).map_err(e)?, 256)?;
                let (va2, ve2) = self.adaln_single.forward(&pair_emb)?;
                let (av2, _) = self.av_ca_video_scale_shift_adaln.forward(&pair_emb)?;
                (expand_2row(&va2, n0)?, expand_2row(&ve2, n0)?, expand_2row(&av2, n0)?)
            } else {
                let (va, ve) = self.adaln_single.forward(&v_scalar_ts_emb)?;
                let (av, _) = self.av_ca_video_scale_shift_adaln.forward(&v_scalar_ts_emb)?;
                (va, ve, av)
            }
        } else {
            let (va, ve) = self.adaln_single.forward(&v_scalar_ts_emb)?;
            let (av, _) = self.av_ca_video_scale_shift_adaln.forward(&v_scalar_ts_emb)?;
            (va, ve, av)
        };

        // 3. Cached SPLIT RoPE (video 3D, audio 1D, cross-modal 1D), keyed by (n_vid, n_aud)
        let n_aud = audio_latent.shape()[1];
        let rope_key = (n_vid, n_aud);
        if !self.rope_cache.contains_key(&rope_key) {
            let v_rope = precompute_rope_split(
                video_positions,
                vdim,
                self.cfg.num_attention_heads,
                self.cfg.positional_embedding_theta,
                &self.cfg.positional_embedding_max_pos,
            )?;
            let a_rope = precompute_rope_split(
                audio_positions,
                adim,
                self.cfg.audio_num_attention_heads,
                self.cfg.positional_embedding_theta,
                &self.cfg.audio_positional_embedding_max_pos,
            )?;
            let cross_max_pos = self.cfg.positional_embedding_max_pos[0]
                .max(self.cfg.audio_positional_embedding_max_pos[0]);
            let v_time_only = sl(video_positions, 2, 0, 1)?;
            let v_xrope = precompute_rope_split(
                &v_time_only,
                adim,
                self.cfg.audio_num_attention_heads,
                self.cfg.positional_embedding_theta,
                &[cross_max_pos],
            )?;
            let a_xrope = precompute_rope_split(
                audio_positions,
                adim,
                self.cfg.audio_num_attention_heads,
                self.cfg.positional_embedding_theta,
                &[cross_max_pos],
            )?;
            self.rope_cache.insert(rope_key, (v_rope, a_rope, v_xrope, a_xrope));
        }
        let (v_rope, a_rope, v_xrope, a_xrope) = self.rope_cache.get(&rope_key).unwrap().clone();

        // 4. Streamed 48-block loop with single safetensors open, take_prefix, OS prefetch & immediate Drop
        let mut stream_w = if self.hot_blocks.len() < n_layers {
            Some(Weights::load_file(&self.block_index.path)?)
        } else {
            None
        };
        let t_step = std::time::Instant::now();
        let mut pending_io = if n_layers > 0 && !self.hot_blocks.contains_key(&0) {
            Some(prefetch_ranges(self.block_index.ranges[0].clone()))
        } else {
            None
        };

        for i in 0..n_layers {
            if let Some(h) = pending_io.take() {
                let _ = h.join();
            }
            // Start prefetching block i+1 on OS thread while GPU computes block i
            if i + 1 < n_layers && !self.hot_blocks.contains_key(&(i + 1)) {
                pending_io = Some(prefetch_ranges(self.block_index.ranges[i + 1].clone()));
            }

            // Block 0 stays dense (NVIDIA LTX-2.5 distilled Sol config)
            let blk_sol = if i == 0 { None } else { sol };
            let (next_vh, next_ah) = if let Some(blk) = self.hot_blocks.get(&i) {
                blk.forward(
                    vh,
                    ah,
                    &v_adaln,
                    &a_adaln,
                    &vp_adaln,
                    &ap_adaln,
                    &av_v_params,
                    &av_a_params,
                    &av_a2v_gate,
                    &av_v2a_gate,
                    video_text_embeds,
                    audio_text_embeds,
                    &v_rope,
                    &a_rope,
                    &v_xrope,
                    &a_xrope,
                    self.compute_dtype,
                    chunk_tokens,
                    blk_sol,
                )?
            } else {
                let blk_prefix = format!("transformer.transformer_blocks.{i}");
                let take_key = format!("{blk_prefix}.");
                let mut bw = stream_w
                    .as_mut()
                    .expect("stream_w opened when non-hot blocks remain")
                    .take_prefix(&take_key);
                if let Some(ref lb) = self.lora {
                    lb.apply_to_prefix(&mut bw, &take_key)?;
                }
                let blk = BasicAVBlock::load(&bw, &blk_prefix, &self.cfg)?;
                drop(bw);
                let out = blk.forward(
                    vh,
                    ah,
                    &v_adaln,
                    &a_adaln,
                    &vp_adaln,
                    &ap_adaln,
                    &av_v_params,
                    &av_a_params,
                    &av_a2v_gate,
                    &av_v2a_gate,
                    video_text_embeds,
                    audio_text_embeds,
                    &v_rope,
                    &a_rope,
                    &v_xrope,
                    &a_xrope,
                    self.compute_dtype,
                    chunk_tokens,
                    blk_sol,
                )?;
                if i < self.keep_blocks {
                    self.hot_blocks.insert(i, blk);
                }
                // Non-hot `blk` is dropped IMMEDIATELY here, releasing ~730 MB BF16 weights!
                out
            };
            vh = next_vh;
            ah = next_ah;
            mlx_rs::transforms::eval([&vh, &ah]).map_err(e)?;
            println!("[dit] block {}/{} ({:.1}s)", i + 1, n_layers, t_step.elapsed().as_secs_f64());
        }
        drop(stream_w);
        if let Some(h) = pending_io.take() {
            let _ = h.join();
        }

        // 5. Output blocks (LayerNorm(affine=False) * (1 + scale) + shift -> proj_out)
        let v_out = Self::output_block(&vh, &v_emb_ts, &self.scale_shift_table, &self.proj_out, self.cfg.norm_eps)?;
        let a_out = Self::output_block(&ah, &a_emb_ts, &self.audio_scale_shift_table, &self.audio_proj_out, self.cfg.norm_eps)?;
        Ok((v_out, a_out))
    }

    fn output_block(x: &Array, emb_ts: &Array, table: &Array, proj: &Linear, eps: f32) -> Result<Array> {
        let dim = x.shape()[2];
        let b = x.shape()[0];
        let emb_exp = if emb_ts.ndim() == 2 {
            emb_ts.reshape(&[b, 1, 1, dim]).map_err(e)?
        } else {
            emb_ts.reshape(&[b, emb_ts.shape()[1], 1, dim]).map_err(e)?
        };
        let tbl = table.reshape(&[1, 1, 2, dim]).map_err(e)?.as_dtype(emb_exp.dtype()).map_err(e)?;
        let ss = tbl.add(&emb_exp).map_err(e)?;
        let shift = sl(&ss, 2, 0, 1)?.reshape(&[b, -1, dim]).map_err(e)?;
        let scale = sl(&ss, 2, 1, 2)?.reshape(&[b, -1, dim]).map_err(e)?;
        let one = sc(1.0, x.dtype())?;
        let xn = fast::layer_norm(x, None, None, eps)
            .map_err(e)?
            .multiply(one.add(&scale.as_dtype(x.dtype()).map_err(e)?).map_err(e)?)
            .map_err(e)?
            .add(&shift.as_dtype(x.dtype()).map_err(e)?)
            .map_err(e)?;
        proj.forward(&xn)
    }
}
