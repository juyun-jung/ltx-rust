//! 2x Spatial LatentUpsampler (Conv3d ResBlocks + Conv2d + PixelShuffle2D(2)).
//! Weights in `spatial_upscaler_x2_v1_0.safetensors` are already MLX channels-last!
use crate::config::UpsamplerConfig;
use crate::nnx::{e, silu, GroupNorm};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{ops, Array};
use std::path::Path;

struct Conv3d {
    w: Array,
    b: Option<Array>,
}

impl Conv3d {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{p}.weight"))?,
            b: w.opt(&format!("{p}.bias")),
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let x_in = if x.dtype() != self.w.dtype() {
            x.as_dtype(self.w.dtype()).map_err(e)?
        } else {
            x.clone()
        };
        let y = ops::conv3d(&x_in, &self.w, (1, 1, 1), (1, 1, 1), (1, 1, 1), 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct Conv2d {
    w: Array,
    b: Option<Array>,
}

impl Conv2d {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{p}.weight"))?,
            b: w.opt(&format!("{p}.bias")),
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let x_in = if x.dtype() != self.w.dtype() {
            x.as_dtype(self.w.dtype()).map_err(e)?
        } else {
            x.clone()
        };
        let y = ops::conv2d(&x_in, &self.w, (1, 1), (1, 1), (1, 1), 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct ResBlock3d {
    conv1: Conv3d,
    norm1: GroupNorm,
    conv2: Conv3d,
    norm2: GroupNorm,
}

impl ResBlock3d {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            conv1: Conv3d::load(w, &format!("{p}.conv1"))?,
            norm1: GroupNorm::load(w, &format!("{p}.norm1"), 32, 1e-5)?,
            conv2: Conv3d::load(w, &format!("{p}.conv2"))?,
            norm2: GroupNorm::load(w, &format!("{p}.norm2"), 32, 1e-5)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let h = silu(&self.norm1.forward(&self.conv1.forward(x)?)?)?;
        let h = self.norm2.forward(&self.conv2.forward(&h)?)?;
        silu(&h.add(x).map_err(e)?)
    }
}

fn pixel_shuffle_2d(x: &Array, factor: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, h, w, c_tot) = (sh[0], sh[1], sh[2], sh[3]);
    let c = c_tot / (factor * factor);
    x.reshape(&[b, h, w, c, factor, factor])
        .map_err(e)?
        .transpose_axes(&[0, 1, 4, 2, 5, 3])
        .map_err(e)?
        .reshape(&[b, h * factor, w * factor, c])
        .map_err(e)
}

pub struct LatentUpsampler {
    initial_conv: Conv3d,
    initial_norm: GroupNorm,
    res_blocks: Vec<ResBlock3d>,
    up_conv: Conv2d,
    post_res_blocks: Vec<ResBlock3d>,
    final_conv: Conv3d,
}

impl LatentUpsampler {
    pub fn load(path: &Path, cfg: &UpsamplerConfig) -> Result<Self> {
        let w = Weights::load_file(path)?;
        let p = "spatial_upscaler_x2_v1_0";
        let mut res_blocks = Vec::with_capacity(cfg.num_blocks_per_stage);
        let mut post_res_blocks = Vec::with_capacity(cfg.num_blocks_per_stage);
        for i in 0..cfg.num_blocks_per_stage {
            res_blocks.push(ResBlock3d::load(&w, &format!("{p}.res_blocks.{i}"))?);
            post_res_blocks.push(ResBlock3d::load(&w, &format!("{p}.post_upsample_res_blocks.{i}"))?);
        }
        Ok(Self {
            initial_conv: Conv3d::load(&w, &format!("{p}.initial_conv"))?,
            initial_norm: GroupNorm::load(&w, &format!("{p}.initial_norm"), 32, 1e-5)?,
            res_blocks,
            up_conv: Conv2d::load(&w, &format!("{p}.upsampler.0"))?,
            post_res_blocks,
            final_conv: Conv3d::load(&w, &format!("{p}.final_conv"))?,
        })
    }

    /// Input/output in MLX channels-last `(B, F, H, W, C)` denormalized latent space.
    pub fn forward_bdhwc(&self, x: &Array) -> Result<Array> {
        let mut h = silu(&self.initial_norm.forward(&self.initial_conv.forward(x)?)?)?;
        for blk in &self.res_blocks {
            h = blk.forward(&h)?;
        }
        // Spatial 2x via per-frame Conv2d + PixelShuffle2D(2)
        let sh = h.shape();
        let (b, f, hh, ww, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let h2d = h.reshape(&[b * f, hh, ww, c]).map_err(e)?;
        let u2d = pixel_shuffle_2d(&self.up_conv.forward(&h2d)?, 2)?;
        let c_out = u2d.shape()[3];
        let mut h = u2d.reshape(&[b, f, hh * 2, ww * 2, c_out]).map_err(e)?;
        for blk in &self.post_res_blocks {
            h = blk.forward(&h)?;
        }
        let out = self.final_conv.forward(&h)?;
        out.eval().map_err(e)?;
        Ok(out)
    }
}
