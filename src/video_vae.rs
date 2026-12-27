//! LTX-2.5 Video VAE Decoder & Encoder (exact parity with ltx_core_mlx/model/video_vae/).
use crate::nnx::{e, sc, silu, sl};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::{fast, ops, Array, Dtype};
use std::path::Path;

fn pixel_norm(x: &Array) -> Result<Array> {
    fast::rms_norm(x, None, 1e-8).map_err(e)
}

struct Conv3dBlock {
    w: Array,
    b: Option<Array>,
    causal: bool,
}

impl Conv3dBlock {
    fn load(w: &Weights, p: &str, causal: bool) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{p}.conv.weight"))?,
            b: w.opt(&format!("{p}.conv.bias")),
            causal,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut x_in = if x.dtype() != self.w.dtype() {
            x.as_dtype(self.w.dtype()).map_err(e)?
        } else {
            x.clone()
        };
        let tk = self.w.shape()[1];
        if tk > 1 {
            if self.causal {
                // Causal temporal padding: replicate first frame (tk - 1) times at front
                let first = sl(&x_in, 1, 0, 1)?;
                let mut parts = Vec::with_capacity(tk as usize);
                for _ in 0..(tk - 1) {
                    parts.push(first.clone());
                }
                parts.push(x_in);
                x_in = ops::concatenate(&parts, 1).map_err(e)?;
            } else {
                // Non-causal temporal padding: symmetric replicate padding (front + back)
                let pad = (tk - 1) / 2;
                let d = x_in.shape()[1];
                let first = sl(&x_in, 1, 0, 1)?;
                let last = sl(&x_in, 1, d - 1, d)?;
                let mut parts = Vec::with_capacity((pad * 2 + 1) as usize);
                for _ in 0..pad {
                    parts.push(first.clone());
                }
                parts.push(x_in);
                for _ in 0..pad {
                    parts.push(last.clone());
                }
                x_in = ops::concatenate(&parts, 1).map_err(e)?;
            }
        }
        // Temporal pad already applied (0); spatial pad = (1, 1) zero padding.
        let y = ops::conv3d(&x_in, &self.w, (1, 1, 1), (0, 1, 1), (1, 1, 1), 1).map_err(e)?;
        match &self.b {
            Some(b) => y.add(b).map_err(e),
            None => Ok(y),
        }
    }
}

struct ResBlock3d {
    conv1: Conv3dBlock,
    conv2: Conv3dBlock,
}

impl ResBlock3d {
    fn load(w: &Weights, p: &str, causal: bool) -> Result<Self> {
        Ok(Self {
            conv1: Conv3dBlock::load(w, &format!("{p}.conv1"), causal)?,
            conv2: Conv3dBlock::load(w, &format!("{p}.conv2"), causal)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv1.forward(&silu(&pixel_norm(x)?)?)?;
        let h = self.conv2.forward(&silu(&pixel_norm(&h)?)?)?;
        h.add(x).map_err(e)
    }
}

/// Depth-to-space 3D for `DepthToSpaceUpsample`: `(c, p1=t, p2=h, p3=w)`.
fn pixel_shuffle_3d(x: &Array, ft: i32, fh: i32, fw: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, d, h, w, c_tot) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let c = c_tot / (ft * fh * fw);
    x.reshape(&[b, d, h, w, c, ft, fh, fw])
        .map_err(e)?
        .transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])
        .map_err(e)?
        .reshape(&[b, d * ft, h * fh, w * fw, c])
        .map_err(e)
}

/// Final spatial unpatchify: channel order `(c, r_W, q_H)` (width before height!).
fn unpatchify_spatial(x: &Array, ps: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, f, h, w, c_tot) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let c = c_tot / (ps * ps);
    // (B, F, H, W, C, r_W, q_H) -> (B, F, H, q_H, W, r_W, C)
    x.reshape(&[b, f, h, w, c, ps, ps])
        .map_err(e)?
        .transpose_axes(&[0, 1, 2, 6, 3, 5, 4])
        .map_err(e)?
        .reshape(&[b, f, h * ps, w * ps, c])
        .map_err(e)
}

/// Initial spatial patchify for encoder: `(B, F, H, W, C) -> (B, F, H/ps, W/ps, C*ps*ps)` with `(c, r_W, q_H)`.
fn patchify_spatial(x: &Array, ps: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, f, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    // (B, F, H/ps, q_H, W/ps, r_W, C) -> (B, F, H/ps, W/ps, C, r_W, q_H)
    x.reshape(&[b, f, h / ps, ps, w / ps, ps, c])
        .map_err(e)?
        .transpose_axes(&[0, 1, 2, 4, 6, 5, 3])
        .map_err(e)?
        .reshape(&[b, f, h / ps, w / ps, c * ps * ps])
        .map_err(e)
}

/// Space-to-depth 3D for `SpaceToDepthDownsample`: `(c, p1=t, p2=h, p3=w)`.
fn space_to_depth_3d(x: &Array, ft: i32, fh: i32, fw: i32) -> Result<Array> {
    let sh = x.shape();
    let (b, d, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    x.reshape(&[b, d / ft, ft, h / fh, fh, w / fw, fw, c])
        .map_err(e)?
        .transpose_axes(&[0, 1, 3, 5, 7, 2, 4, 6])
        .map_err(e)?
        .reshape(&[b, d / ft, h / fh, w / fw, c * ft * fh * fw])
        .map_err(e)
}

enum UpBlock {
    Res(Vec<ResBlock3d>),
    Upsample {
        conv: Conv3dBlock,
        ft: i32,
        fh: i32,
        fw: i32,
    },
}

pub struct VideoDecoder {
    conv_in: Conv3dBlock,
    up_blocks: Vec<UpBlock>,
    conv_out: Conv3dBlock,
    pub mean: Array,
    pub std: Array,
}

impl VideoDecoder {
    pub fn load(path: &Path) -> Result<Self> {
        let w = Weights::load_file(path)?;
        let p = "vae_decoder_conv";
        let causal = false; // LTX-2.5 decoder uses non-causal symmetric replicate temporal padding
        let load_stage = |idx: usize, count: usize| -> Result<UpBlock> {
            let mut v = Vec::with_capacity(count);
            for r in 0..count {
                v.push(ResBlock3d::load(&w, &format!("{p}.up_blocks.{idx}.res_blocks.{r}"), causal)?);
            }
            Ok(UpBlock::Res(v))
        };
        let load_up = |idx: usize, ft: i32, fh: i32, fw: i32| -> Result<UpBlock> {
            Ok(UpBlock::Upsample {
                conv: Conv3dBlock::load(&w, &format!("{p}.up_blocks.{idx}.conv"), causal)?,
                ft,
                fh,
                fw,
            })
        };
        let up_blocks = vec![
            load_stage(0, 2)?,
            load_up(1, 2, 2, 2)?,
            load_stage(2, 2)?,
            load_up(3, 2, 2, 2)?,
            load_stage(4, 4)?,
            load_up(5, 2, 1, 1)?,
            load_stage(6, 6)?,
            load_up(7, 1, 2, 2)?,
            load_stage(8, 4)?,
        ];
        Ok(Self {
            conv_in: Conv3dBlock::load(&w, &format!("{p}.conv_in"), causal)?,
            up_blocks,
            conv_out: Conv3dBlock::load(&w, &format!("{p}.conv_out"), causal)?,
            mean: w.get(&format!("{p}.per_channel_statistics.mean"))?.reshape(&[1, 1, 1, 1, -1]).map_err(e)?,
            std: w.get(&format!("{p}.per_channel_statistics.std"))?.reshape(&[1, 1, 1, 1, -1]).map_err(e)?,
        })
    }

    /// Decode a latent chunk `(1, F_lat, H_lat, W_lat, 128)` (normalized) -> `(F_px, H_px, W_px, 3)` Float32 RGB in `[0, 255]`.
    fn decode_chunk_f32(&self, z_bdhwc: &Array) -> Result<Array> {
        let mut h = z_bdhwc
            .multiply(&self.std.as_dtype(z_bdhwc.dtype()).map_err(e)?)
            .map_err(e)?
            .add(&self.mean.as_dtype(z_bdhwc.dtype()).map_err(e)?)
            .map_err(e)?;
        h = self.conv_in.forward(&h)?;
        for blk in &self.up_blocks {
            match blk {
                UpBlock::Res(res) => {
                    for r in res {
                        h = r.forward(&h)?;
                    }
                }
                UpBlock::Upsample { conv, ft, fh, fw } => {
                    // Exact match to video_vae.py: conv -> pixel_shuffle_3d -> remove frame 0 if ft > 1 (NO residual skip!)
                    h = pixel_shuffle_3d(&conv.forward(&h)?, *ft, *fh, *fw)?;
                    if *ft > 1 {
                        let d = h.shape()[1];
                        h = sl(&h, 1, 1, d)?;
                    }
                }
            }
            h.eval().map_err(e)?;
        }
        h = self.conv_out.forward(&silu(&pixel_norm(&h)?)?)?; // (1, F_px, H/4, W/4, 48)
        let rgb = unpatchify_spatial(&h, 4)?; // (1, F_px, H_px, W_px, 3)
        let sh = rgb.shape();
        let rgb = rgb.reshape(&[sh[1], sh[2], sh[3], 3]).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
        let rgb = ops::clip(&rgb, (-1.0f32, 1.0f32)).map_err(e)?;
        let rgb255 = rgb
            .add(sc(1.0, Dtype::Float32)?)
            .map_err(e)?
            .multiply(sc(127.5, Dtype::Float32)?)
            .map_err(e)?
            .contiguous()
            .map_err(e)?;
        rgb255.eval().map_err(e)?;
        Ok(rgb255)
    }

    /// Decode a latent chunk `(1, F_lat, H_lat, W_lat, 128)` -> `(F_px, H_px, W_px, 3)` Uint8 RGB.
    pub fn decode_chunk_u8(&self, z_bdhwc: &Array) -> Result<Array> {
        let f = self.decode_chunk_f32(z_bdhwc)?;
        let u = f.as_dtype(Dtype::Uint8).map_err(e)?.contiguous().map_err(e)?;
        u.eval().map_err(e)?;
        Ok(u)
    }

    /// Spatio-temporal tiled streaming decode; peak GPU VRAM scales with `LTX_VAE_TILE` and `LTX_VAE_CHUNK`.
    /// Logs `[vae] clip c/C · tile t/T (s.ss)` for WebUI live progress bar & ETA.
    pub fn decode_streaming_u8(&self, z_bdhwc: &Array, chunk_lat_frames: i32) -> Result<Vec<Array>> {
        let sh = z_bdhwc.shape();
        let (f_tot, h_lat, w_lat) = (sh[1], sh[2], sh[3]);
        let t0 = std::time::Instant::now();

        // Temporal ranges with 2-latent-frame overlap (9 px frames):
        // skip the 1st origin frame of chunk k>0 and smoothly crossfade the remaining 8 overlapping frames
        // to completely eliminate the 16-frame hard-cut flicker in Conv VAE!
        let step = chunk_lat_frames.max(3);
        let mut t_ranges: Vec<(i32, i32)> = Vec::new();
        let mut s = 0;
        while s < f_tot {
            let e_idx = (s + step).min(f_tot);
            t_ranges.push((s, e_idx));
            if e_idx >= f_tot {
                break;
            }
            s = (e_idx - 2).max(s + 1);
        }

        // Spatial tiles: default 24x24 latents (= 768x768 px, override via LTX_VAE_TILE) with 2-latent (= 64px) overlap
        let tile_lat: i32 = std::env::var("LTX_VAE_TILE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(24)
            .clamp(8, 64);
        let ov_lat = 2;
        let make_1d = |tot: i32| -> Vec<(i32, i32)> {
            if tot <= tile_lat {
                return vec![(0, tot)];
            }
            let stride = (tile_lat - ov_lat).max(1);
            let mut v = Vec::new();
            let mut p = 0;
            while p < tot {
                let end = (p + tile_lat).min(tot);
                let start = (end - tile_lat).max(0);
                v.push((start, end));
                if end >= tot {
                    break;
                }
                p += stride;
            }
            v
        };
        let y_tiles = make_1d(h_lat);
        let x_tiles = make_1d(w_lat);
        let n_spatial = y_tiles.len() * x_tiles.len();
        let n_chunks = t_ranges.len();
        let total_tiles = n_chunks * n_spatial;
        let mut tile_done = 0usize;

        let out_h = (h_lat * 32) as usize;
        let out_w = (w_lat * 32) as usize;
        let ov_px = (ov_lat * 32) as usize; // 64 px linear feathering
        let frame_bytes = out_h * out_w * 3;

        let mut out: Vec<Array> = Vec::with_capacity(n_chunks);
        let mut prev_tail: Option<Vec<u8>> = None;
        let mut prev_end_px: usize = 0;

        for (c_idx, (rs, re)) in t_ranges.into_iter().enumerate() {
            let sub_t = sl(z_bdhwc, 1, rs, re)?;
            let f_px_full = ((re - rs - 1) * 8 + 1) as usize;
            let chunk_start_px = (rs * 8) as usize;
            let chunk_end_px = chunk_start_px + f_px_full;

            let mut u8_buf = if n_spatial == 1 {
                let u8_ch = self.decode_chunk_u8(&sub_t)?;
                tile_done += 1;
                println!(
                    "[vae] clip {}/{n_chunks} · tile {tile_done}/{total_tiles} ({:.1}s)",
                    c_idx + 1,
                    t0.elapsed().as_secs_f64()
                );
                let v = u8_ch.as_slice::<u8>().to_vec();
                drop(u8_ch);
                let _ = mlx_rs::memory::clear_cache();
                v
            } else {
                // Spatially tiled decode with linear overlap blending on CPU (zero extra Metal VRAM!)
                let mut acc = vec![0.0f32; f_px_full * out_h * out_w * 3];
                let mut wgt = vec![0.0f32; f_px_full * out_h * out_w];

                for &(ys, ye) in &y_tiles {
                    let sub_y = sl(&sub_t, 2, ys, ye)?;
                    let y0 = (ys * 32) as usize;
                    let th = ((ye - ys) * 32) as usize;
                    let has_top = ys > 0;
                    let has_bot = ye < h_lat;

                    for &(xs, xe) in &x_tiles {
                        let tile_lat_arr = sl(&sub_y, 3, xs, xe)?;
                        let x0 = (xs * 32) as usize;
                        let tw = ((xe - xs) * 32) as usize;
                        let has_left = xs > 0;
                        let has_right = xe < w_lat;

                        let rgb_f = self.decode_chunk_f32(&tile_lat_arr)?;
                        let raw = rgb_f.as_slice::<f32>();

                        for f in 0..f_px_full {
                            for dy in 0..th {
                                let wy = if has_top && dy < ov_px {
                                    (dy as f32 + 0.5) / (ov_px as f32)
                                } else if has_bot && dy >= th - ov_px {
                                    ((th - dy) as f32 - 0.5) / (ov_px as f32)
                                } else {
                                    1.0f32
                                };
                                let gy = y0 + dy;
                                for dx in 0..tw {
                                    let wx = if has_left && dx < ov_px {
                                        (dx as f32 + 0.5) / (ov_px as f32)
                                    } else if has_right && dx >= tw - ov_px {
                                        ((tw - dx) as f32 - 0.5) / (ov_px as f32)
                                    } else {
                                        1.0f32
                                    };
                                    let w = (wy * wx).max(1e-4);
                                    let gx = x0 + dx;
                                    let dst_px = (f * out_h + gy) * out_w + gx;
                                    let src_px = ((f * th + dy) * tw + dx) * 3;
                                    wgt[dst_px] += w;
                                    let dst_c = dst_px * 3;
                                    acc[dst_c] += raw[src_px] * w;
                                    acc[dst_c + 1] += raw[src_px + 1] * w;
                                    acc[dst_c + 2] += raw[src_px + 2] * w;
                                }
                            }
                        }
                        drop(rgb_f);
                        let _ = mlx_rs::memory::clear_cache();
                        tile_done += 1;
                        println!(
                            "[vae] clip {}/{n_chunks} · tile {tile_done}/{total_tiles} ({:.1}s)",
                            c_idx + 1,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }

                let mut v = vec![0u8; f_px_full * frame_bytes];
                for p in 0..(f_px_full * out_h * out_w) {
                    let inv = 1.0 / wgt[p].max(1e-6);
                    let c = p * 3;
                    v[c] = (acc[c] * inv).clamp(0.0, 255.0) as u8;
                    v[c + 1] = (acc[c + 1] * inv).clamp(0.0, 255.0) as u8;
                    v[c + 2] = (acc[c + 2] * inv).clamp(0.0, 255.0) as u8;
                }
                v
            };

            // Crossfade overlapping frames with previous chunk's tail (skipping df=0 origin frame!)
            let mut emit_start = 0usize;
            if let Some(pt) = prev_tail.take() {
                let ov_frames = prev_end_px.saturating_sub(chunk_start_px).min(f_px_full);
                let pt_frames = pt.len() / frame_bytes;
                if ov_frames > 1 && pt_frames >= ov_frames {
                    let blend_n = ov_frames - 1;
                    let mut blended = Vec::with_capacity(ov_frames * frame_bytes);
                    blended.extend_from_slice(&pt[0..frame_bytes]);
                    for k in 0..blend_n {
                        let df = k + 1;
                        let alpha = (k as f32 + 1.0) / (blend_n as f32 + 1.0);
                        let oma = 1.0 - alpha;
                        let off = df * frame_bytes;
                        for b in 0..frame_bytes {
                            let val = (pt[off + b] as f32) * oma + (u8_buf[off + b] as f32) * alpha;
                            blended.push(val.clamp(0.0, 255.0) as u8);
                        }
                    }
                    out.push(Array::from_slice(
                        &blended,
                        &[ov_frames as i32, out_h as i32, out_w as i32, 3],
                    ));
                    emit_start = ov_frames;
                } else if ov_frames > 0 && pt_frames >= ov_frames {
                    out.push(Array::from_slice(
                        &pt[0..(ov_frames * frame_bytes)],
                        &[ov_frames as i32, out_h as i32, out_w as i32, 3],
                    ));
                    emit_start = ov_frames;
                }
            }

            let hold_back = if c_idx + 1 < n_chunks {
                let next_start_px = ((re - 2).max(rs + 1) * 8) as usize;
                chunk_end_px.saturating_sub(next_start_px).min(f_px_full.saturating_sub(emit_start))
            } else {
                0
            };
            let emit_end = f_px_full - hold_back;
            if emit_end > emit_start {
                let n_emit = emit_end - emit_start;
                let slice = &u8_buf[(emit_start * frame_bytes)..(emit_end * frame_bytes)];
                out.push(Array::from_slice(slice, &[n_emit as i32, out_h as i32, out_w as i32, 3]));
            }
            if hold_back > 0 {
                prev_tail = Some(u8_buf.split_off(emit_end * frame_bytes));
                prev_end_px = chunk_end_px;
            }
        }
        Ok(out)
    }
}

enum DownBlock {
    Res(Vec<ResBlock3d>),
    Downsample {
        conv: Conv3dBlock,
        ft: i32,
        fh: i32,
        fw: i32,
        group_size: i32,
    },
}

pub struct VideoEncoder {
    conv_in: Conv3dBlock,
    down_blocks: Vec<DownBlock>,
    conv_out: Conv3dBlock,
    pub mean: Array,
    pub std: Array,
}

impl VideoEncoder {
    pub fn load(path: &Path) -> Result<Self> {
        let w = Weights::load_file(path)?;
        let p = "vae_encoder_conv";
        let causal = true; // Encoder always uses causal convolutions
        let load_stage = |idx: usize, count: usize| -> Result<DownBlock> {
            let mut v = Vec::with_capacity(count);
            for r in 0..count {
                v.push(ResBlock3d::load(&w, &format!("{p}.down_blocks.{idx}.res_blocks.{r}"), causal)?);
            }
            Ok(DownBlock::Res(v))
        };
        let load_down = |idx: usize, in_c: i32, out_c: i32, ft: i32, fh: i32, fw: i32| -> Result<DownBlock> {
            Ok(DownBlock::Downsample {
                conv: Conv3dBlock::load(&w, &format!("{p}.down_blocks.{idx}.conv"), causal)?,
                ft,
                fh,
                fw,
                group_size: (in_c * ft * fh * fw) / out_c,
            })
        };
        let down_blocks = vec![
            load_stage(0, 4)?,
            load_down(1, 128, 256, 1, 2, 2)?,
            load_stage(2, 6)?,
            load_down(3, 256, 512, 2, 1, 1)?,
            load_stage(4, 4)?,
            load_down(5, 512, 1024, 2, 2, 2)?,
            load_stage(6, 2)?,
            load_down(7, 1024, 1024, 2, 2, 2)?,
            load_stage(8, 2)?,
        ];
        Ok(Self {
            conv_in: Conv3dBlock::load(&w, &format!("{p}.conv_in"), causal)?,
            down_blocks,
            conv_out: Conv3dBlock::load(&w, &format!("{p}.conv_out"), causal)?,
            mean: w
                .get(&format!("{p}.per_channel_statistics._mean_of_means"))?
                .reshape(&[1, 1, 1, 1, -1])
                .map_err(e)?,
            std: w
                .get(&format!("{p}.per_channel_statistics._std_of_means"))?
                .reshape(&[1, 1, 1, 1, -1])
                .map_err(e)?,
        })
    }

    /// Encode `(1, F, H, W, 3)` Float32 in `[-1, 1]` -> normalized `(1, F_lat, H/32, W/32, 128)`.
    pub fn encode_normalized(&self, x_bdhwc: &Array) -> Result<Array> {
        let mut h = patchify_spatial(x_bdhwc, 4)?;
        h = self.conv_in.forward(&h)?;
        for blk in &self.down_blocks {
            match blk {
                DownBlock::Res(res) => {
                    for r in res {
                        h = r.forward(&h)?;
                    }
                }
                DownBlock::Downsample {
                    conv,
                    ft,
                    fh,
                    fw,
                    group_size,
                } => {
                    // Prepend first frame for causal temporal downsampling (ft == 2)
                    let x_in = if *ft == 2 {
                        let first = sl(&h, 1, 0, 1)?;
                        ops::concatenate(&[first, h], 1).map_err(e)?
                    } else {
                        h
                    };
                    // Skip branch: space_to_depth -> reshape(..., C_out, group_size) -> mean(axis=-1)
                    let mut skip = space_to_depth_3d(&x_in, *ft, *fh, *fw)?;
                    if *group_size > 1 {
                        let sh = skip.shape();
                        let c_out = sh[4] / *group_size;
                        skip = skip
                            .reshape(&[sh[0], sh[1], sh[2], sh[3], c_out, *group_size])
                            .map_err(e)?
                            .mean_axis(-1, false)
                            .map_err(e)?;
                    }
                    // Conv branch: conv -> space_to_depth
                    let y = space_to_depth_3d(&conv.forward(&x_in)?, *ft, *fh, *fw)?;
                    h = y.add(&skip).map_err(e)?;
                }
            }
            h.eval().map_err(e)?;
        }
        let raw = self.conv_out.forward(&silu(&pixel_norm(&h)?)?)?; // (1, F_lat, H_lat, W_lat, 129)
        let mean_z = sl(&raw, 4, 0, 128)?;
        let norm_z = mean_z
            .subtract(&self.mean.as_dtype(mean_z.dtype()).map_err(e)?)
            .map_err(e)?
            .divide(&self.std.as_dtype(mean_z.dtype()).map_err(e)?)
            .map_err(e)?;
        norm_z.eval().map_err(e)?;
        Ok(norm_z)
    }
}

/// Load only the tiny 128-float `(mean_of_means, std_of_means)` from `vae_encoder_conv.safetensors`
/// without loading the 608 MB encoder weights into RAM!
pub fn load_encoder_norm_stats(path: &Path) -> Result<(Array, Array)> {
    let w = Weights::load_file(path)?;
    let mean = w
        .get("vae_encoder_conv.per_channel_statistics._mean_of_means")?
        .reshape(&[1, 1, 1, 1, -1])
        .map_err(e)?;
    let std = w
        .get("vae_encoder_conv.per_channel_statistics._std_of_means")?
        .reshape(&[1, 1, 1, 1, -1])
        .map_err(e)?;
    mlx_rs::transforms::eval([&mean, &std]).map_err(e)?;
    Ok((mean, std))
}
