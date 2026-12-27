//! Real-time per-step animated GIF preview using TAEHV (`taeltx2_3_mlx.safetensors`, 22 MB).
//!
//! Uses `decoder_time_upscale=(False, False, False)` (official `patch_tgrow_layers`: keep last `C`
//! channels of each `TGrow` 1x1 conv), decoding `F_lat` latent frames -> `F_lat` crisp RGB frames
//! in <50 ms and <40 MB VRAM, then piping to ffmpeg animated GIF for WebUI live preview.
use crate::nnx::{e, sc, sl};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{ops, Array, Dtype};
use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn relu(x: &Array) -> Result<Array> {
    ops::maximum(x, sc(0.0, x.dtype())?).map_err(e)
}

fn clamp_tanh3(x: &Array) -> Result<Array> {
    let three = sc(3.0, x.dtype())?;
    let t = ops::tanh(&x.divide(&three).map_err(e)?).map_err(e)?;
    t.multiply(&three).map_err(e)
}

fn upsample_2x_nhwc(x: &Array) -> Result<Array> {
    let sh = x.shape();
    let (n, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let x1 = ops::broadcast_to(
        &x.reshape(&[n, h, 1, w, 1, c]).map_err(e)?,
        &[n, h, 2, w, 2, c],
    )
    .map_err(e)?;
    x1.reshape(&[n, h * 2, w * 2, c]).map_err(e)
}

fn pixel_shuffle_nhwc(x: &Array, p: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, h, w, cpp) = (sh[0], sh[1], sh[2], sh[3]);
    let c = cpp / (p * p);
    x.reshape(&[b, h, w, c, p, p])
        .map_err(e)?
        .transpose_axes(&[0, 1, 4, 2, 5, 3])
        .map_err(e)?
        .reshape(&[b, h * p, w * p, c])
        .map_err(e)
}

struct Conv2d {
    w: Array,
    b: Option<Array>,
    pad: (i32, i32),
}

impl Conv2d {
    fn load(w: &Weights, p: &str, pad: (i32, i32)) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{p}.weight"))?,
            b: w.opt(&format!("{p}.bias")),
            pad,
        })
    }

    /// Load full TGrow(stride=2) 1x1 conv `(2*C, 1, 1, C)` for exact trained temporal upscaling.
    fn load_tgrow_2x(w: &Weights, p: &str) -> Result<Self> {
        let wt = w.get(&format!("{p}.conv.weight"))?;
        Ok(Self {
            w: wt,
            b: None,
            pad: (0, 0),
        })
    }

    /// Run `TGrow(stride=2)`: `(T, H, W, C)` -> `(2*T, H, W, C)`.
    fn forward_tgrow_2x(&self, x: &Array) -> Result<Array> {
        let y = self.forward(x)?;
        let sh = y.shape();
        let (t, h, w, c2) = (sh[0], sh[1], sh[2], sh[3]);
        let c = c2 / 2;
        y.reshape(&[t, h, w, 2, c])
            .map_err(e)?
            .transpose_axes(&[0, 3, 1, 2, 4])
            .map_err(e)?
            .reshape(&[t * 2, h, w, c])
            .map_err(e)
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let x_in = if x.dtype() != self.w.dtype() {
            x.as_dtype(self.w.dtype()).map_err(e)?
        } else {
            x.clone()
        };
        let y = ops::conv2d(&x_in, &self.w, (1, 1), self.pad, (1, 1), 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct MemBlock {
    c0: Conv2d,
    c2: Conv2d,
    c4: Conv2d,
}

impl MemBlock {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            c0: Conv2d::load(w, &format!("{p}.conv.0"), (1, 1))?,
            c2: Conv2d::load(w, &format!("{p}.conv.2"), (1, 1))?,
            c4: Conv2d::load(w, &format!("{p}.conv.4"), (1, 1))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        // x: (T, H, W, C), past = [zeros(1, H, W, C), x[0..T-1]]
        let sh = x.shape();
        let t = sh[0];
        let z0 = ops::zeros_dtype(&[1, sh[1], sh[2], sh[3]], x.dtype()).map_err(e)?;
        let past = if t > 1 {
            let prev = sl(x, 0, 0, t - 1)?;
            ops::concatenate(&[z0, prev], 0).map_err(e)?
        } else {
            z0
        };
        let cat = ops::concatenate(&[x.clone(), past], -1).map_err(e)?;
        let h = relu(&self.c0.forward(&cat)?)?;
        let h = relu(&self.c2.forward(&h)?)?;
        let h = self.c4.forward(&h)?;
        relu(&h.add(x).map_err(e)?)
    }
}

struct TaeDecoder {
    in_conv: Conv2d,
    m1: [MemBlock; 3],
    tg1: Conv2d,
    up1: Conv2d,
    m2: [MemBlock; 3],
    tg2: Conv2d,
    up2: Conv2d,
    m3: [MemBlock; 3],
    tg3: Conv2d,
    up3: Conv2d,
    out_conv: Conv2d,
}

impl TaeDecoder {
    fn load(path: &Path) -> Result<Self> {
        let w = Weights::load_file(path)?;
        Ok(Self {
            in_conv: Conv2d::load(&w, "decoder.1", (1, 1))?,
            m1: [
                MemBlock::load(&w, "decoder.3")?,
                MemBlock::load(&w, "decoder.4")?,
                MemBlock::load(&w, "decoder.5")?,
            ],
            tg1: Conv2d::load_tgrow_2x(&w, "decoder.7")?,
            up1: Conv2d::load(&w, "decoder.8", (1, 1))?,
            m2: [
                MemBlock::load(&w, "decoder.9")?,
                MemBlock::load(&w, "decoder.10")?,
                MemBlock::load(&w, "decoder.11")?,
            ],
            tg2: Conv2d::load_tgrow_2x(&w, "decoder.13")?,
            up2: Conv2d::load(&w, "decoder.14", (1, 1))?,
            m3: [
                MemBlock::load(&w, "decoder.15")?,
                MemBlock::load(&w, "decoder.16")?,
                MemBlock::load(&w, "decoder.17")?,
            ],
            tg3: Conv2d::load_tgrow_2x(&w, "decoder.19")?,
            up3: Conv2d::load(&w, "decoder.20", (1, 1))?,
            out_conv: Conv2d::load(&w, "decoder.22", (1, 1))?,
        })
    }

    /// Decode `(T, H_lat, W_lat, 128)` normalized diffusion latent with full 8x temporal TAEHV
    /// (`decoder_time_upscale=(True, True, True)`), then sample up to 16 evenly spaced frames
    /// before `out_conv` + `pixel_shuffle(4)` for crisp quality & low VRAM.
    fn decode_u8(&self, lat_thwc: &Array) -> Result<Array> {
        let dt = self.in_conv.w.dtype();
        let mut x = clamp_tanh3(&lat_thwc.as_dtype(dt).map_err(e)?)?;
        x = relu(&self.in_conv.forward(&x)?)?;
        for m in &self.m1 {
            x = m.forward(&x)?;
        }
        x = self.up1.forward(&self.tg1.forward_tgrow_2x(&upsample_2x_nhwc(&x)?)?)?;
        x.eval().map_err(e)?;
        for m in &self.m2 {
            x = m.forward(&x)?;
        }
        x = self.up2.forward(&self.tg2.forward_tgrow_2x(&upsample_2x_nhwc(&x)?)?)?;
        x.eval().map_err(e)?;
        for m in &self.m3 {
            x = m.forward(&x)?;
        }
        x = self.up3.forward(&self.tg3.forward_tgrow_2x(&upsample_2x_nhwc(&x)?)?)?;
        // Trim first 7 warm-up frames (frames_to_trim = 8 - 1 = 7) and pick up to 16 evenly spaced frames
        let t_tot = x.shape()[0];
        let t_start = 7.min((t_tot - 1).max(0));
        x = sl(&x, 0, t_start, t_tot)?;
        let t_valid = x.shape()[0];
        let max_frames = 16i32;
        if t_valid > max_frames {
            let mut idx = Vec::with_capacity(max_frames as usize);
            for k in 0..max_frames {
                let fi = ((k as f64) * ((t_valid - 1) as f64) / ((max_frames - 1) as f64)).round() as i32;
                idx.push(fi.clamp(0, t_valid - 1));
            }
            let idx_arr = Array::from_slice(&idx, &[max_frames]);
            x = x.take_axis(&idx_arr, 0).map_err(e)?;
        }
        x = self.out_conv.forward(&relu(&x)?)?;
        x = pixel_shuffle_nhwc(&x, 4)?;
        let xf = ops::clip(&x.as_dtype(Dtype::Float32).map_err(e)?, (0.0f32, 1.0f32)).map_err(e)?;
        let u8_f = xf
            .multiply(sc(255.0, Dtype::Float32)?)
            .map_err(e)?
            .as_dtype(Dtype::Uint8)
            .map_err(e)?
            .contiguous()
            .map_err(e)?;
        u8_f.eval().map_err(e)?;
        let _ = mlx_rs::memory::clear_cache();
        Ok(u8_f)
    }
}

thread_local! {
    static TAE_CACHE: RefCell<Option<Option<TaeDecoder>>> = const { RefCell::new(None) };
}

pub fn clear_tae_cache() {
    TAE_CACHE.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

fn find_tae_path() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("LTX_PREVIEW_TAE") {
        cands.push(PathBuf::from(p));
    }
    cands.push(PathBuf::from("./taeltx2_3_mlx.safetensors"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            cands.push(root.join("taeltx2_3_mlx.safetensors"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        cands.push(PathBuf::from(&home).join("models/ltx-2.5-mlx/taeltx2_3_mlx.safetensors"));
        cands.push(PathBuf::from(&home).join("ltx-2.5-mlx/taeltx2_3_mlx.safetensors"));
    }
    cands.into_iter().find(|p| p.is_file())
}

fn decode_with_tae(lat_thwc: &Array) -> Option<Array> {
    TAE_CACHE.with(|cell| {
        let mut opt = cell.borrow_mut();
        if opt.is_none() {
            let loaded = find_tae_path().and_then(|p| match TaeDecoder::load(&p) {
                Ok(t) => {
                    println!("[preview] loaded TAEHV {}", p.display());
                    Some(t)
                }
                Err(err) => {
                    eprintln!("[preview] failed loading TAEHV {}: {err}", p.display());
                    None
                }
            });
            *opt = Some(loaded);
        }
        opt.as_ref()
            .and_then(|inner| inner.as_ref())
            .and_then(|tae| tae.decode_u8(lat_thwc).ok())
    })
}

/// Decode `x0` denoised latent via TAEHV (22 MB) and write an animated GIF preview.
pub fn save_latent_preview_webp(
    x0_tokens: &Array,
    f_lat: i32,
    h_lat: i32,
    w_lat: i32,
    fps: f32,
    out_gif: &Path,
) -> Result<()> {
    let lat = x0_tokens
        .reshape(&[f_lat, h_lat, w_lat, 128])
        .map_err(e)?;

    let (u8_f, src_w, src_h) = if let Some(rgb) = decode_with_tae(&lat) {
        let (sw, sh) = (rgb.shape()[2], rgb.shape()[1]);
        (rgb, sw, sh)
    } else {
        // Fallback if taeltx2_3_mlx.safetensors is missing
        let xf = lat.as_dtype(Dtype::Float32).map_err(e)?;
        let r = xf.split_at_indices(&[3], 3).map_err(e)?[0].clone();
        let rgb = ops::clip(&r, (-2.5f32, 2.5f32))
            .map_err(e)?
            .multiply(sc(0.2, Dtype::Float32)?)
            .map_err(e)?
            .add(sc(0.5, Dtype::Float32)?)
            .map_err(e)?;
        let u8_fb = ops::clip(&rgb, (0.0f32, 1.0f32))
            .map_err(e)?
            .multiply(sc(255.0, Dtype::Float32)?)
            .map_err(e)?
            .as_dtype(Dtype::Uint8)
            .map_err(e)?
            .contiguous()
            .map_err(e)?;
        u8_fb.eval().map_err(e)?;
        (u8_fb, w_lat, h_lat)
    };

    if let Some(parent) = out_gif.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    // Keep preview GIF sharp & clear (~672px on long side) with diff-optimized palette
    let scale = (672.0 / (src_w.max(src_h) as f32)).min(1.0);
    let out_w = (((src_w as f32) * scale).round() as i32).max(128) & !1;
    let out_h = (((src_h as f32) * scale).round() as i32).max(128) & !1;
    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            &format!("{src_w}x{src_h}"),
            "-pix_fmt",
            "rgb24",
            "-r",
            &format!("{}", (fps / 8.0).max(3.0)),
            "-i",
            "-",
            "-vf",
            &format!("scale={out_w}:{out_h}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=floyd_steinberg"),
            "-loop",
            "0",
            "-f",
            "gif",
        ])
        .arg(out_gif)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(u8_f.as_slice::<u8>());
    }
    let _ = child.wait();
    Ok(())
}
