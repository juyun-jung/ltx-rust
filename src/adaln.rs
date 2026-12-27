//! Sinusoidal timestep embeddings and AdaLayerNormSingle (scalar & per-token).
use crate::nnx::{e, silu, sl, Linear};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{ops, Array, Dtype};

/// Diffusers / mlx_arsenal sinusoidal timestep embedding (flip_sin_to_cos=true, downscale_freq_shift=0).
/// `timesteps`: `(B,)` or `(B, N)` float32 -> `(B, dim)` or `(B, N, dim)` float32.
pub fn get_timestep_embedding(timesteps: &Array, dim: i32) -> Result<Array> {
    let half = dim / 2;
    let max_period = 10000.0f64;
    let mut freqs = Vec::with_capacity(half as usize);
    for i in 0..half {
        let exp = -(max_period.ln()) * (i as f64) / (half as f64);
        freqs.push(exp.exp() as f32);
    }
    let freq_arr = Array::from_slice(&freqs, &[half]);
    let ts = timesteps.as_dtype(Dtype::Float32).map_err(e)?;
    let mut exp_shape = ts.shape().to_vec();
    exp_shape.push(1);
    let args = ts.reshape(&exp_shape).map_err(e)?.multiply(&freq_arr).map_err(e)?;
    let cos_part = ops::cos(&args).map_err(e)?;
    let sin_part = ops::sin(&args).map_err(e)?;
    let last_axis = (args.ndim() - 1) as i32;
    ops::concatenate(&[cos_part, sin_part], last_axis).map_err(e)
}

pub struct AdaLayerNormSingle {
    pub linear1: Linear,
    pub linear2: Linear,
    pub linear: Linear,
    pub num_params: i32,
    pub dim: i32,
}

impl AdaLayerNormSingle {
    pub fn load(w: &Weights, prefix: &str, dim: i32, num_params: i32) -> Result<Self> {
        Ok(Self {
            linear1: Linear::load(w, &format!("{prefix}.emb.timestep_embedder.linear1"))?,
            linear2: Linear::load(w, &format!("{prefix}.emb.timestep_embedder.linear2"))?,
            linear: Linear::load(w, &format!("{prefix}.linear"))?,
            num_params,
            dim,
        })
    }

    /// Returns `(modulation_params, embedded_timestep)` where:
    /// - `modulation_params`: `(..., num_params * dim)`
    /// - `embedded_timestep`: `(..., dim)`
    pub fn forward(&self, timestep_emb: &Array) -> Result<(Array, Array)> {
        let h = silu(&self.linear1.forward(timestep_emb)?)?;
        let embedded = self.linear2.forward(&h)?;
        let params = self.linear.forward(&silu(&embedded)?)?;
        Ok((params, embedded))
    }
}

/// Unpack AdaLN modulation params `(B, P*D)` or `(B, N, P*D)` + block `table: (T, D)` -> `Vec<(B, 1_or_N, D)>`.
pub fn unpack_adaln(params: &Array, table: &Array, num_params: i32, dim: i32) -> Result<Vec<Array>> {
    let tbl = sl(table, 0, 0, num_params)?;
    let nd = params.ndim();
    if nd == 2 {
        let b = params.shape()[0];
        let p = params.reshape(&[b, num_params, dim]).map_err(e)?;
        let tbl_b = tbl.reshape(&[1, num_params, dim]).map_err(e)?.as_dtype(p.dtype()).map_err(e)?;
        let added = p.add(&tbl_b).map_err(e)?;
        let mut out = Vec::with_capacity(num_params as usize);
        for i in 0..num_params {
            out.push(sl(&added, 1, i, i + 1)?); // (B, 1, D)
        }
        Ok(out)
    } else {
        let b = params.shape()[0];
        let n = params.shape()[1];
        let p = params.reshape(&[b, n, num_params, dim]).map_err(e)?;
        let tbl_b = tbl.reshape(&[1, 1, num_params, dim]).map_err(e)?.as_dtype(p.dtype()).map_err(e)?;
        let added = p.add(&tbl_b).map_err(e)?;
        let mut out = Vec::with_capacity(num_params as usize);
        for i in 0..num_params {
            out.push(sl(&added, 2, i, i + 1)?.reshape(&[b, n, dim]).map_err(e)?);
        }
        Ok(out)
    }
}
