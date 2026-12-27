//! Core MLX neural-network primitives for LTX-2.5 (Dense + Quantized Linear, Norms, Activations, Slicing).
use crate::weights::Weights;
use anyhow::{anyhow, Result};
use mlx_rs::{fast, ops, Array, Dtype};

pub fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error {
    anyhow!("mlx: {x:?}")
}

pub fn sc(v: f32, dt: Dtype) -> Result<Array> {
    Array::from_f32(v).as_dtype(dt).map_err(e)
}

pub fn silu(x: &Array) -> Result<Array> {
    mlx_rs::nn::silu(x).map_err(e)
}

pub fn gelu_approx(x: &Array) -> Result<Array> {
    let dt = x.dtype();
    let c0 = sc(0.5, dt)?;
    let c1 = sc(1.0, dt)?;
    let c_sqrt = sc(0.7978845608028654, dt)?; // sqrt(2/pi)
    let c_k = sc(0.044715, dt)?;
    let x3 = x.multiply(x).map_err(e)?.multiply(x).map_err(e)?;
    let inner = x.add(x3.multiply(&c_k).map_err(e)?).map_err(e)?.multiply(&c_sqrt).map_err(e)?;
    let t = ops::tanh(&inner).map_err(e)?;
    x.multiply(&c0).map_err(e)?.multiply(t.add(&c1).map_err(e)?).map_err(e)
}

/// `x[(:,)*axis, start:stop]`
pub fn sl(x: &Array, axis: i32, start: i32, stop: i32) -> Result<Array> {
    let ax = if axis < 0 { x.ndim() as i32 + axis } else { axis };
    let n = x.shape()[ax as usize];
    let start = start.clamp(0, n);
    let stop = stop.clamp(start, n);
    if start == 0 && stop == n {
        return Ok(x.clone());
    }
    let mut idx = Vec::with_capacity(2);
    if start > 0 {
        idx.push(start);
    }
    if stop < n {
        idx.push(stop);
    }
    let parts = x.split_at_indices(&idx, ax).map_err(e)?;
    Ok(parts[if start > 0 { 1 } else { 0 }].clone())
}

/// Dense or Quantized (Q4/Q8 affine) Linear layer.
pub enum Linear {
    Dense {
        weight: Array,
        bias: Option<Array>,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        group_size: i32,
        bits: i32,
    },
}

impl Linear {
    pub fn load(w: &Weights, p: &str) -> Result<Self> {
        let weight = w.get(&format!("{p}.weight"))?;
        let bias = w.opt(&format!("{p}.bias"));
        if let Some(scales) = w.opt(&format!("{p}.scales")) {
            let biases = w.opt(&format!("{p}.biases"));
            let w_cols = weight.shape()[1];
            let s_cols = scales.shape()[1];
            // Infer bits & group_size from packed U32 width vs scales width
            // For Q8: w_cols = in_dim / 4, s_cols = in_dim / gs -> ratio w_cols/s_cols = gs/4 (gs=64 -> 16)
            // For Q4: w_cols = in_dim / 8, s_cols = in_dim / gs -> ratio w_cols/s_cols = gs/8 (gs=64 -> 8)
            let (group_size, bits) = if s_cols > 0 && w_cols % s_cols == 0 {
                let ratio = w_cols / s_cols;
                match ratio {
                    16 => (64, 8),
                    8 => (64, 4),
                    32 => (128, 8),
                    4 => (32, 4),
                    _ => (64, 8),
                }
            } else {
                (64, 8)
            };
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
            })
        } else {
            Ok(Self::Dense { weight, bias })
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight, bias } => {
                let x_in = if x.dtype() != weight.dtype() {
                    x.as_dtype(weight.dtype()).map_err(e)?
                } else {
                    x.clone()
                };
                let wt = weight.transpose().map_err(e)?;
                match bias {
                    Some(b) => ops::addmm(b, &x_in, &wt, None, None).map_err(e),
                    None => x_in.matmul(&wt).map_err(e),
                }
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
            } => {
                let x_in = if x.dtype() != scales.dtype() {
                    x.as_dtype(scales.dtype()).map_err(e)?
                } else {
                    x.clone()
                };
                let y = ops::quantized_matmul(
                    &x_in,
                    weight,
                    scales,
                    biases.as_ref(),
                    ops::QuantizedMatmulOptions {
                        transpose: true,
                        group_size: Some(*group_size),
                        bits: Some(*bits),
                        ..Default::default()
                    },
                )
                .map_err(e)?;
                match bias {
                    Some(b) => y.add(b).map_err(e),
                    None => Ok(y),
                }
            }
        }
    }

    /// Fuse two dense linear layers sharing the same input by concatenating output rows (`axis=0`).
    pub fn concat_rows(a: Self, b: Self) -> Result<Self> {
        match (a, b) {
            (
                Self::Dense {
                    weight: wa,
                    bias: ba,
                },
                Self::Dense {
                    weight: wb,
                    bias: bb,
                },
            ) => {
                let weight = ops::concatenate(&[&wa, &wb], 0).map_err(e)?;
                let bias = match (ba, bb) {
                    (Some(ba), Some(bb)) => Some(ops::concatenate(&[&ba, &bb], 0).map_err(e)?),
                    (None, None) => None,
                    (Some(ba), None) => {
                        let zb = ops::zeros_dtype(&[wb.shape()[0]], ba.dtype()).map_err(e)?;
                        Some(ops::concatenate(&[&ba, &zb], 0).map_err(e)?)
                    }
                    (None, Some(bb)) => {
                        let za = ops::zeros_dtype(&[wa.shape()[0]], bb.dtype()).map_err(e)?;
                        Some(ops::concatenate(&[&za, &bb], 0).map_err(e)?)
                    }
                };
                Ok(Self::Dense { weight, bias })
            }
            _ => Err(anyhow!("Linear::concat_rows only supports Dense layers")),
        }
    }
}

pub struct RmsNorm {
    pub weight: Option<Array>,
    pub eps: f32,
}

impl RmsNorm {
    pub fn load(w: &Weights, p: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: w.opt(&format!("{p}.weight")),
            eps,
        })
    }

    pub fn bare(eps: f32) -> Self {
        Self { weight: None, eps }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        fast::rms_norm(x, self.weight.as_ref(), self.eps).map_err(e)
    }
}

pub struct LayerNorm {
    pub weight: Option<Array>,
    pub bias: Option<Array>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn load(w: &Weights, p: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: w.opt(&format!("{p}.weight")),
            bias: w.opt(&format!("{p}.bias")),
            eps,
        })
    }

    pub fn bare(eps: f32) -> Self {
        Self {
            weight: None,
            bias: None,
            eps,
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        fast::layer_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps).map_err(e)
    }
}

pub struct GroupNorm {
    pub weight: Array,
    pub bias: Array,
    pub groups: i32,
    pub eps: f32,
}

impl GroupNorm {
    pub fn load(w: &Weights, p: &str, groups: i32, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{p}.weight"))?,
            bias: w.get(&format!("{p}.bias"))?,
            groups,
            eps,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape().to_vec();
        let (b, dims) = (sh[0], *sh.last().unwrap());
        let gs = dims / self.groups;
        let y = x.reshape(&[b, -1, self.groups, gs]).map_err(e)?;
        let y = y
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?
            .reshape(&[b, self.groups, -1])
            .map_err(e)?;
        let y = fast::layer_norm(&y, None, None, self.eps).map_err(e)?;
        let y = y.reshape(&[b, self.groups, -1, gs]).map_err(e)?;
        let y = y
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(e)?
            .reshape(&sh)
            .map_err(e)?;
        self.weight
            .multiply(&y)
            .map_err(e)?
            .add(&self.bias)
            .map_err(e)
    }
}

/// MLX memory counters in bytes: (active, peak, cache).
pub fn mem() -> (usize, usize, usize) {
    (
        mlx_rs::memory::active_memory().unwrap_or(0),
        mlx_rs::memory::peak_memory().unwrap_or(0),
        mlx_rs::memory::cache_memory().unwrap_or(0),
    )
}

pub fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}
