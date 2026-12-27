//! LTX-2.5 Audio VAE Decoder (causal Conv2d -> mel spectrogram) +
//! BigVGANv2 Vocoder (FP32 + anti-aliased Activation1d UpSample1d/SnakeBeta/DownSample1d -> 16 kHz stereo waveform).
use crate::nnx::{e, sc, silu, sl};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{fast, ops, Array, Dtype};
use std::path::Path;

fn pixel_norm(x: &Array) -> Result<Array> {
    fast::rms_norm(x, None, 1e-6).map_err(e)
}

struct Conv2d {
    w: Array,
    b: Option<Array>,
    causal: bool,
    pad_w: i32,
}

impl Conv2d {
    fn load(w: &Weights, p: &str, causal: bool, pad_w: i32) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{p}.weight"))?,
            b: w.opt(&format!("{p}.bias")),
            causal,
            pad_w,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut x_in = if x.dtype() != self.w.dtype() {
            x.as_dtype(self.w.dtype()).map_err(e)?
        } else {
            x.clone()
        };
        let kh = self.w.shape()[1];
        let y = if self.causal && kh > 1 {
            // Causal height padding: (kh - 1) zeros on top, 0 on bottom; symmetric pad_w on width
            let top = kh - 1;
            x_in = ops::pad(
                &x_in,
                &[(0, 0), (top, 0), (self.pad_w, self.pad_w), (0, 0)],
                None,
                None,
            )
            .map_err(e)?;
            ops::conv2d(&x_in, &self.w, (1, 1), (0, 0), (1, 1), 1).map_err(e)?
        } else {
            ops::conv2d(&x_in, &self.w, (1, 1), (self.pad_w, self.pad_w), (1, 1), 1).map_err(e)?
        };
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct AudioResBlock {
    conv1: Conv2d,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl AudioResBlock {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let shortcut = if w.opt(&format!("{p}.nin_shortcut.conv.weight")).is_some() {
            Some(Conv2d::load(w, &format!("{p}.nin_shortcut.conv"), false, 0)?)
        } else {
            None
        };
        Ok(Self {
            conv1: Conv2d::load(w, &format!("{p}.conv1.conv"), true, 1)?,
            conv2: Conv2d::load(w, &format!("{p}.conv2.conv"), true, 1)?,
            shortcut,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv1.forward(&silu(&pixel_norm(x)?)?)?;
        let h = self.conv2.forward(&silu(&pixel_norm(&h)?)?)?;
        let skip = match &self.shortcut {
            Some(sc_conv) => sc_conv.forward(x)?,
            None => x.clone(),
        };
        h.add(&skip).map_err(e)
    }
}

fn upsample_2x_nhwc(x: &Array) -> Result<Array> {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let y = ops::broadcast_to(
        &x.reshape(&[b, h, 1, w, 1, c]).map_err(e)?,
        &[b, h, 2, w, 2, c],
    )
    .map_err(e)?;
    y.reshape(&[b, h * 2, w * 2, c]).map_err(e)
}

struct AudioUpStage {
    blocks: Vec<AudioResBlock>,
    upsample: Option<Conv2d>,
}

pub struct AudioDecoder {
    conv_in: Conv2d,
    mid1: AudioResBlock,
    mid2: AudioResBlock,
    up: Vec<AudioUpStage>,
    conv_out: Conv2d,
    mean: Array,
    std: Array,
}

impl AudioDecoder {
    pub fn load(path: &Path) -> Result<Self> {
        let w = Weights::load_file(path)?;
        let p = "audio_vae.decoder";
        let mut up = Vec::new();
        for idx in 0..3 {
            let mut blocks = Vec::new();
            let mut bi = 0usize;
            while w
                .opt(&format!("{p}.up.{idx}.block.{bi}.conv1.conv.weight"))
                .is_some()
            {
                blocks.push(AudioResBlock::load(&w, &format!("{p}.up.{idx}.block.{bi}"))?);
                bi += 1;
            }
            if blocks.is_empty() {
                break;
            }
            let upsample = if w
                .opt(&format!("{p}.up.{idx}.upsample.conv.conv.weight"))
                .is_some()
            {
                Some(Conv2d::load(
                    &w,
                    &format!("{p}.up.{idx}.upsample.conv.conv"),
                    true,
                    1,
                )?)
            } else {
                None
            };
            up.push(AudioUpStage { blocks, upsample });
        }
        Ok(Self {
            conv_in: Conv2d::load(&w, &format!("{p}.conv_in.conv"), true, 1)?,
            mid1: AudioResBlock::load(&w, &format!("{p}.mid.block_1"))?,
            mid2: AudioResBlock::load(&w, &format!("{p}.mid.block_2"))?,
            up,
            conv_out: Conv2d::load(&w, &format!("{p}.conv_out.conv"), true, 1)?,
            mean: w
                .get("audio_vae.per_channel_statistics._mean_of_means")?
                .reshape(&[1, 1, -1])
                .map_err(e)?,
            std: w
                .get("audio_vae.per_channel_statistics._std_of_means")?
                .reshape(&[1, 1, -1])
                .map_err(e)?,
        })
    }

    /// Decode `(1, T_a, 128)` audio latent -> `(1, T_mel, 128)` stereo mel concatenated `(L64 | R64)`.
    pub fn decode_mel(&self, x_tokens: &Array) -> Result<Array> {
        let b = x_tokens.shape()[0];
        let t = x_tokens.shape()[1];
        let xf = x_tokens
            .multiply(&self.std.as_dtype(x_tokens.dtype()).map_err(e)?)
            .map_err(e)?
            .add(&self.mean.as_dtype(x_tokens.dtype()).map_err(e)?)
            .map_err(e)?;
        // (B, T, 8, 16) -> (B, T, 16, 8) NHWC
        let mut h = xf
            .reshape(&[b, t, 8, 16])
            .map_err(e)?
            .transpose_axes(&[0, 1, 3, 2])
            .map_err(e)?;
        h = self.conv_in.forward(&h)?;
        h = self.mid1.forward(&h)?;
        h = self.mid2.forward(&h)?;
        for stage in self.up.iter().rev() {
            for blk in &stage.blocks {
                h = blk.forward(&h)?;
            }
            if let Some(up_conv) = &stage.upsample {
                h = up_conv.forward(&upsample_2x_nhwc(&h)?)?;
                // Causal alignment: drop first row after upsample conv (matches audio_vae.py line 177)
                let h_len = h.shape()[1];
                if h_len > 1 {
                    h = sl(&h, 1, 1, h_len)?;
                }
            }
            h.eval().map_err(e)?;
        }
        let mel = self.conv_out.forward(&silu(&pixel_norm(&h)?)?)?; // (B, T_mel, 64, 2)
        // Concat stereo channels into (B, T_mel, 128) = (L64 | R64) in Float32 for BigVGANv2
        let t_mel = mel.shape()[1];
        let mel_cat = mel
            .transpose_axes(&[0, 1, 3, 2])
            .map_err(e)?
            .reshape(&[b, t_mel, 128])
            .map_err(e)?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        mel_cat.eval().map_err(e)?;
        Ok(mel_cat)
    }
}

/// Anti-aliased Activation1d: UpSample1d(2x) -> SnakeBeta -> DownSample1d(2x), all in FP32.
struct Activation1d {
    alpha: Array,
    beta: Array,
    up_filter: Array,   // (1, K, 1) f32
    down_filter: Array, // (1, K, 1) f32
}

impl Activation1d {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let alpha = ops::exp(
            &w.get(&format!("{p}.act.alpha"))?
                .as_dtype(Dtype::Float32)
                .map_err(e)?,
        )
        .map_err(e)?
        .reshape(&[1, 1, -1])
        .map_err(e)?;
        let beta = ops::exp(
            &w.get(&format!("{p}.act.beta"))?
                .as_dtype(Dtype::Float32)
                .map_err(e)?,
        )
        .map_err(e)?
        .reshape(&[1, 1, -1])
        .map_err(e)?;
        let up_filter = w
            .get(&format!("{p}.upsample.filter"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        let down_filter = w
            .get(&format!("{p}.downsample.lowpass.filter"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        mlx_rs::transforms::eval([&alpha, &beta, &up_filter, &down_filter]).map_err(e)?;
        Ok(Self {
            alpha,
            beta,
            up_filter,
            down_filter,
        })
    }

    fn upsample_2x(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, t, c) = (sh[0], sh[1], sh[2]);
        // Zero-insert between samples: stack([x, zeros], axis=2) -> (B, T*2, C)
        let z = ops::zeros_dtype(&[b, t, 1, c], Dtype::Float32).map_err(e)?;
        let x_up = ops::concatenate(&[x.reshape(&[b, t, 1, c]).map_err(e)?, z], 2)
            .map_err(e)?
            .reshape(&[b, t * 2, c])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1])
            .map_err(e)?
            .reshape(&[b * c, t * 2, 1])
            .map_err(e)?;
        let k = self.up_filter.shape()[1];
        let pad_l = k / 2;
        let pad_r = pad_l - 1;
        let first = sl(&x_up, 1, 0, 1)?;
        let last = sl(&x_up, 1, t * 2 - 1, t * 2)?;
        let mut parts = Vec::with_capacity((pad_l + pad_r + 1) as usize);
        for _ in 0..pad_l {
            parts.push(first.clone());
        }
        parts.push(x_up);
        for _ in 0..pad_r {
            parts.push(last.clone());
        }
        let x_pad = ops::concatenate(&parts, 1).map_err(e)?;
        let y = ops::conv1d(&x_pad, &self.up_filter, 1, 0, 1, 1).map_err(e)?;
        let t_out = y.shape()[1];
        y.reshape(&[b, c, t_out])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1])
            .map_err(e)?
            .multiply(sc(2.0, Dtype::Float32)?)
            .map_err(e)
    }

    fn downsample_2x(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, t, c) = (sh[0], sh[1], sh[2]);
        let x_flat = x
            .transpose_axes(&[0, 2, 1])
            .map_err(e)?
            .reshape(&[b * c, t, 1])
            .map_err(e)?;
        let k = self.down_filter.shape()[1];
        let even = if k % 2 == 0 { 1 } else { 0 };
        let pad_l = k / 2 - even;
        let pad_r = k / 2;
        let first = sl(&x_flat, 1, 0, 1)?;
        let last = sl(&x_flat, 1, t - 1, t)?;
        let mut parts = Vec::with_capacity((pad_l + pad_r + 1) as usize);
        for _ in 0..pad_l {
            parts.push(first.clone());
        }
        parts.push(x_flat);
        for _ in 0..pad_r {
            parts.push(last.clone());
        }
        let x_pad = ops::concatenate(&parts, 1).map_err(e)?;
        let y = ops::conv1d(&x_pad, &self.down_filter, 2, 0, 1, 1).map_err(e)?;
        let t_out = y.shape()[1];
        y.reshape(&[b, c, t_out])
            .map_err(e)?
            .transpose_axes(&[0, 2, 1])
            .map_err(e)
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let xu = self.upsample_2x(x)?;
        let s = ops::sin(&xu.multiply(&self.alpha).map_err(e)?).map_err(e)?;
        let s2 = s.multiply(&s).map_err(e)?;
        let inv_b = sc(1.0, Dtype::Float32)?
            .divide(self.beta.add(sc(1e-9, Dtype::Float32)?).map_err(e)?)
            .map_err(e)?;
        let act = xu.add(s2.multiply(&inv_b).map_err(e)?).map_err(e)?;
        self.downsample_2x(&act)
    }
}

struct Conv1d {
    w: Array,
    b: Option<Array>,
    pad: i32,
    dilation: i32,
}

impl Conv1d {
    fn load(w: &Weights, p: &str, dilation: i32) -> Result<Self> {
        let wt = w
            .get(&format!("{p}.weight"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        let b = match w.opt(&format!("{p}.bias")) {
            Some(arr) => Some(arr.as_dtype(Dtype::Float32).map_err(e)?),
            None => None,
        };
        let k = wt.shape()[1];
        let pad = (k * dilation - dilation) / 2;
        Ok(Self {
            w: wt,
            b,
            pad,
            dilation,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = ops::conv1d(x, &self.w, 1, self.pad, self.dilation, 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct ConvTranspose1d {
    w: Array,
    b: Option<Array>,
    stride: i32,
    pad: i32,
}

impl ConvTranspose1d {
    fn load(w: &Weights, p: &str, stride: i32) -> Result<Self> {
        let wt = w
            .get(&format!("{p}.weight"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        let b = match w.opt(&format!("{p}.bias")) {
            Some(arr) => Some(arr.as_dtype(Dtype::Float32).map_err(e)?),
            None => None,
        };
        let k = wt.shape()[1];
        let pad = (k - stride) / 2;
        Ok(Self {
            w: wt,
            b,
            stride,
            pad,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = ops::conv_transpose1d(x, &self.w, self.stride, self.pad, 1, 0, 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct AMPBlock {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    acts1: Vec<Activation1d>,
    acts2: Vec<Activation1d>,
}

impl AMPBlock {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let dilations = [1, 3, 5];
        let mut convs1 = Vec::new();
        let mut convs2 = Vec::new();
        let mut acts1 = Vec::new();
        let mut acts2 = Vec::new();
        for (i, &d) in dilations.iter().enumerate() {
            convs1.push(Conv1d::load(w, &format!("{p}.convs1.{i}"), d)?);
            convs2.push(Conv1d::load(w, &format!("{p}.convs2.{i}"), 1)?);
            acts1.push(Activation1d::load(w, &format!("{p}.acts1.{i}"))?);
            acts2.push(Activation1d::load(w, &format!("{p}.acts2.{i}"))?);
        }
        Ok(Self {
            convs1,
            convs2,
            acts1,
            acts2,
        })
    }

    fn forward(&self, mut x: Array) -> Result<Array> {
        for i in 0..self.convs1.len() {
            let h = self.convs1[i].forward(&self.acts1[i].forward(&x)?)?;
            let h = self.convs2[i].forward(&self.acts2[i].forward(&h)?)?;
            x = x.add(&h).map_err(e)?;
        }
        Ok(x)
    }
}

struct BigVGANNet {
    conv_pre: Conv1d,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<AMPBlock>,
    act_post: Activation1d,
    conv_post: Conv1d,
    apply_tanh: bool,
}

impl BigVGANNet {
    fn load(w: &Weights, p: &str, strides: &[i32], apply_tanh: bool) -> Result<Self> {
        let mut ups = Vec::with_capacity(strides.len());
        for (i, &st) in strides.iter().enumerate() {
            ups.push(ConvTranspose1d::load(w, &format!("{p}.ups.{i}"), st)?);
        }
        let n_res = strides.len() * 3;
        let mut resblocks = Vec::with_capacity(n_res);
        for i in 0..n_res {
            resblocks.push(AMPBlock::load(w, &format!("{p}.resblocks.{i}"))?);
        }
        Ok(Self {
            conv_pre: Conv1d::load(w, &format!("{p}.conv_pre"), 1)?,
            ups,
            resblocks,
            act_post: Activation1d::load(w, &format!("{p}.act_post"))?,
            conv_post: Conv1d::load(w, &format!("{p}.conv_post"), 1)?,
            apply_tanh,
        })
    }

    /// Decode `(1, T_mel, 128)` Float32 -> `(1, T_audio, 2)` Float32.
    fn forward(&self, mel: &Array) -> Result<Array> {
        let mel_f = mel.as_dtype(Dtype::Float32).map_err(e)?;
        let mut x = self.conv_pre.forward(&mel_f)?;
        for (i, up) in self.ups.iter().enumerate() {
            x = up.forward(&x)?;
            let mut acc: Option<Array> = None;
            for k in 0..3 {
                let r = self.resblocks[i * 3 + k].forward(x.clone())?;
                acc = Some(match acc {
                    Some(a) => a.add(&r).map_err(e)?,
                    None => r,
                });
            }
            x = acc
                .unwrap()
                .multiply(sc(1.0 / 3.0, Dtype::Float32)?)
                .map_err(e)?;
            x.eval().map_err(e)?;
        }
        let x = self.conv_post.forward(&self.act_post.forward(&x)?)?;
        if self.apply_tanh {
            ops::tanh(&x).map_err(e)
        } else {
            Ok(x)
        }
    }
}

struct MelSTFT {
    mel_basis_t: Array,   // (257, 64) f32
    forward_basis: Array, // (514, 512, 1) f32
    n_fft: i32,
    hop_length: i32,
}

impl MelSTFT {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let mb = w
            .get(&format!("{p}.mel_basis"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?
            .transpose_axes(&[1, 0])
            .map_err(e)?;
        let fb = w
            .get(&format!("{p}.stft_fn.forward_basis"))?
            .as_dtype(Dtype::Float32)
            .map_err(e)?;
        mlx_rs::transforms::eval([&mb, &fb]).map_err(e)?;
        Ok(Self {
            mel_basis_t: mb,
            forward_basis: fb,
            n_fft: 512,
            hop_length: 80,
        })
    }

    /// `(B, T)` Float32 -> `(B, T', 64)` log-mel Float32.
    fn forward(&self, waveform: &Array) -> Result<Array> {
        let sh = waveform.shape();
        let (b, t) = (sh[0], sh[1]);
        let x = waveform.reshape(&[b, t, 1]).map_err(e)?;
        let left_pad = (self.n_fft - self.hop_length).max(0); // 432
        let x = ops::pad(&x, &[(0, 0), (left_pad, 0), (0, 0)], None, None).map_err(e)?;
        let stft = ops::conv1d(&x, &self.forward_basis, self.hop_length, 0, 1, 1).map_err(e)?;
        let bins = self.n_fft / 2 + 1; // 257
        let real = sl(&stft, 2, 0, bins)?;
        let imag = sl(&stft, 2, bins, bins * 2)?;
        let mag = real
            .multiply(&real)
            .map_err(e)?
            .add(imag.multiply(&imag).map_err(e)?)
            .map_err(e)?
            .add(sc(1e-9, Dtype::Float32)?)
            .map_err(e)?
            .sqrt()
            .map_err(e)?;
        let mel = mag.matmul(&self.mel_basis_t).map_err(e)?;
        ops::log(&ops::maximum(&mel, sc(1e-5, Dtype::Float32)?).map_err(e)?).map_err(e)
    }
}

/// Hann-windowed sinc 3x resampler (16 kHz -> 48 kHz, exact match to `bwe.py:HannSincResampler`).
fn hann_sinc_3x_upsample(x_bt: &Array) -> Result<Array> {
    let ratio: i32 = 3;
    let rolloff: f64 = 0.99;
    let lpfw: f64 = 6.0;
    let width: i32 = 7; // ceil(6 / 0.99)
    let k_size: usize = (2 * width * ratio + 1) as usize; // 43
    let pad_left: i32 = 2 * width * ratio; // 42
    let pad_right: i32 = (k_size as i32) - ratio; // 40

    let mut kern = vec![0.0f32; k_size];
    for i in 0..k_size {
        let ta = (i as f64 / ratio as f64 - width as f64) * rolloff;
        let tc = ta.clamp(-lpfw, lpfw);
        let win = (tc * std::f64::consts::PI / lpfw / 2.0).cos().powi(2);
        let sinc = if ta.abs() < 1e-12 {
            1.0
        } else {
            let p = std::f64::consts::PI * ta;
            p.sin() / p
        };
        kern[i] = (sinc * win * rolloff / ratio as f64) as f32;
    }
    let filt = Array::from_slice(&kern, &[1, k_size as i32, 1]);

    let sh = x_bt.shape();
    let (b, t) = (sh[0], sh[1]);
    // 1. Replicate pad by width=7 on both sides
    let first = sl(x_bt, 1, 0, 1)?;
    let last = sl(x_bt, 1, t - 1, t)?;
    let mut parts = Vec::with_capacity((width * 2 + 1) as usize);
    for _ in 0..width {
        parts.push(first.clone());
    }
    parts.push(x_bt.clone());
    for _ in 0..width {
        parts.push(last.clone());
    }
    let xp = ops::concatenate(&parts, 1).map_err(e)?;
    let tp = xp.shape()[1];

    // 2. Zero-insert ratio=3 between samples -> length (tp - 1) * 3 + 1
    let z = ops::zeros_dtype(&[b, tp, ratio - 1], Dtype::Float32).map_err(e)?;
    let zi_full = ops::concatenate(&[xp.reshape(&[b, tp, 1]).map_err(e)?, z], 2)
        .map_err(e)?
        .reshape(&[b, tp * ratio])
        .map_err(e)?;
    let zi_len = (tp - 1) * ratio + 1;
    let zi = sl(&zi_full, 1, 0, zi_len)?.reshape(&[b, zi_len, 1]).map_err(e)?;

    // 3. Full conv1d via zero-pad (K-1, K-1)
    let km1 = (k_size as i32) - 1;
    let zi_pad = ops::pad(&zi, &[(0, 0), (km1, km1), (0, 0)], None, None).map_err(e)?;
    let conv = ops::conv1d(&zi_pad, &filt, 1, 0, 1, 1)
        .map_err(e)?
        .reshape(&[b, zi_len + km1])
        .map_err(e)?
        .multiply(sc(ratio as f32, Dtype::Float32)?)
        .map_err(e)?;

    // 4. Slice [pad_left .. total - pad_right] then [: t * 3]
    let total = conv.shape()[1];
    let sliced = sl(&conv, 1, pad_left, total - pad_right)?;
    let target = (t * ratio).min(sliced.shape()[1]);
    sl(&sliced, 1, 0, target)
}

pub struct BigVGANVocoder {
    base: BigVGANNet,
    bwe: Option<(BigVGANNet, MelSTFT)>,
}

impl BigVGANVocoder {
    pub fn load(path: &Path) -> Result<Self> {
        let w = Weights::load_file(path)?;
        let base = BigVGANNet::load(&w, "vocoder", &[5, 2, 2, 2, 2, 2], true)?;
        let bwe = if w.opt("vocoder.bwe_generator.conv_pre.weight").is_some()
            && w.opt("vocoder.mel_stft.mel_basis").is_some()
        {
            let bwe_net = BigVGANNet::load(&w, "vocoder.bwe_generator", &[6, 5, 2, 2, 2], false)?;
            let stft = MelSTFT::load(&w, "vocoder.mel_stft")?;
            Some((bwe_net, stft))
        } else {
            None
        };
        Ok(Self { base, bwe })
    }

    /// Decode `(1, T_mel, 128)` Float32 -> `((N_samples, 2) Float32 in [-1, 1], sample_rate_hz)`.
    /// Uses 48 kHz BWE when `bwe_generator` weights are present, else 16 kHz base vocoder.
    pub fn forward(&self, mel: &Array) -> Result<(Array, u32)> {
        let wav16_bt2 = self.base.forward(mel)?; // (1, T_16k, 2)
        if let Some((bwe_gen, mel_stft)) = &self.bwe {
            let wav16_2t = wav16_bt2
                .transpose_axes(&[0, 2, 1])
                .map_err(e)?
                .reshape(&[2, wav16_bt2.shape()[1]])
                .map_err(e)?; // (2, T_16k)
            let len_16k = wav16_2t.shape()[1];
            let out_len_48k = len_16k * 3;
            let hop = mel_stft.hop_length;
            let rem = len_16k % hop;
            let wav16_pad = if rem != 0 {
                ops::pad(&wav16_2t, &[(0, 0), (0, hop - rem)], None, None).map_err(e)?
            } else {
                wav16_2t
            };

            // 1. Mel of 16 kHz base output -> (2, T', 64) -> (1, T', 128)
            let bwe_mel_2 = mel_stft.forward(&wav16_pad)?; // (2, T', 64)
            let tf = bwe_mel_2.shape()[1];
            let bwe_mel_cat = bwe_mel_2
                .transpose_axes(&[1, 0, 2])
                .map_err(e)?
                .reshape(&[1, tf, 128])
                .map_err(e)?;

            // 2. BWE high-frequency residual -> (1, T_bwe, 2) -> (2, T_bwe)
            let res_bt2 = bwe_gen.forward(&bwe_mel_cat)?;
            let res_2t = res_bt2
                .transpose_axes(&[0, 2, 1])
                .map_err(e)?
                .reshape(&[2, res_bt2.shape()[1]])
                .map_err(e)?;

            // 3. Hann-sinc 3x resample base 16 kHz -> (2, T_48k)
            let skip_2t = hann_sinc_3x_upsample(&wav16_pad)?;
            let min_len = skip_2t.shape()[1].min(res_2t.shape()[1]).min(out_len_48k);
            let sum = sl(&skip_2t, 1, 0, min_len)?
                .add(sl(&res_2t, 1, 0, min_len)?)
                .map_err(e)?;
            let clipped = ops::clip(&sum, (-1.0f32, 1.0f32))
                .map_err(e)?
                .transpose_axes(&[1, 0])
                .map_err(e)?; // (N_48k, 2)
            clipped.eval().map_err(e)?;
            Ok((clipped, 48_000))
        } else {
            let n = wav16_bt2.shape()[1];
            let out = wav16_bt2.reshape(&[n, 2]).map_err(e)?;
            out.eval().map_err(e)?;
            Ok((out, 16_000))
        }
    }
}
