//! LTX-2.5 configuration structs parsed directly from model_dir JSON files.
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddedConfig {
    pub transformer: TransformerConfig,
    #[serde(default)]
    pub model_version: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerConfig {
    pub num_layers: usize,
    pub num_attention_heads: i32,
    pub attention_head_dim: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub cross_attention_dim: i32,
    pub norm_eps: f32,
    pub positional_embedding_theta: f64,
    pub positional_embedding_max_pos: Vec<i32>,
    #[serde(default = "default_ts_mult")]
    pub timestep_scale_multiplier: f32,
    #[serde(default = "default_ts_mult")]
    pub av_ca_timestep_scale_multiplier: f32,
    #[serde(default = "default_true")]
    pub causal_temporal_positioning: bool,
    pub audio_num_attention_heads: i32,
    pub audio_attention_head_dim: i32,
    pub audio_out_channels: i32,
    pub audio_cross_attention_dim: i32,
    pub audio_positional_embedding_max_pos: Vec<i32>,
    #[serde(default)]
    pub apply_gated_attention: bool,
    #[serde(default)]
    pub cross_attention_adaln: bool,
    #[serde(default)]
    pub av_cross_ada_norm: bool,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_true")]
    pub use_middle_indices_grid: bool,
    #[serde(default = "default_conn_layers")]
    pub connector_num_layers: usize,
    #[serde(default = "default_conn_heads")]
    pub connector_num_attention_heads: i32,
    #[serde(default = "default_conn_hdim")]
    pub connector_attention_head_dim: i32,
    #[serde(default = "default_conn_heads")]
    pub audio_connector_num_attention_heads: i32,
    #[serde(default = "default_audio_conn_hdim")]
    pub audio_connector_attention_head_dim: i32,
    #[serde(default = "default_conn_regs")]
    pub connector_num_learnable_registers: i32,
    #[serde(default)]
    pub connector_apply_gated_attention: bool,
    #[serde(default = "default_true")]
    pub connector_norm_output: bool,
}

fn default_ts_mult() -> f32 { 1000.0 }
fn default_true() -> bool { true }
fn default_rope_type() -> String { "split".into() }
fn default_conn_layers() -> usize { 8 }
fn default_conn_heads() -> i32 { 32 }
fn default_conn_hdim() -> i32 { 128 }
fn default_audio_conn_hdim() -> i32 { 64 }
fn default_conn_regs() -> i32 { 128 }

impl TransformerConfig {
    pub fn video_dim(&self) -> i32 {
        self.num_attention_heads * self.attention_head_dim
    }
    pub fn audio_dim(&self) -> i32 {
        self.audio_num_attention_heads * self.audio_attention_head_dim
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsamplerConfigFile {
    pub config: UpsamplerConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsamplerConfig {
    pub in_channels: i32,
    pub mid_channels: i32,
    pub num_blocks_per_stage: usize,
    pub dims: i32,
    pub spatial_upsample: bool,
    pub temporal_upsample: bool,
    pub spatial_scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextEncoderConfigFile {
    pub text_config: Gemma4TextConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Gemma4TextConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    #[serde(default = "default_global_kv")]
    pub num_global_key_value_heads: i32,
    pub head_dim: i32,
    #[serde(default = "default_global_hd")]
    pub global_head_dim: i32,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_vocab")]
    pub vocab_size: i32,
    #[serde(default = "default_sliding")]
    pub sliding_window: i32,
}

fn default_global_kv() -> i32 { 1 }
fn default_global_hd() -> i32 { 512 }
fn default_vocab() -> i32 { 262144 }
fn default_sliding() -> i32 { 1024 }

impl EmbeddedConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let p = model_dir.join("embedded_config.json");
        let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Ok(serde_json::from_str(&s)?)
    }
}

impl UpsamplerConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let p = model_dir.join("spatial_upscaler_x2_v1_0_config.json");
        let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let f: UpsamplerConfigFile = serde_json::from_str(&s)?;
        Ok(f.config)
    }
}

impl Gemma4TextConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let p = model_dir.join("text_encoder_config.json");
        let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let f: TextEncoderConfigFile = serde_json::from_str(&s)?;
        Ok(f.text_config)
    }
}
