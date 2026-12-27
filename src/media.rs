//! Raw RGB24 streaming pipe to ffmpeg for zero-temp-file MP4 encoding.
use anyhow::{anyhow, bail, Result};
use mlx_rs::Array;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(body);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Fast lossless uncompressed RGB24 PNG encoder (zero external deps).
pub fn encode_png_uncompressed(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let row_bytes = (w as usize) * 3;
    if rgb.len() != row_bytes * (h as usize) {
        bail!(
            "encode_png_uncompressed: got {} bytes, expected {}",
            rgb.len(),
            row_bytes * (h as usize)
        );
    }
    let raw_len = (row_bytes + 1) * (h as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(h as usize) {
        raw.push(0u8); // filter type 0 (None)
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }
    let adler = adler32(&raw);
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let last = if pos + len == raw.len() { 1u8 } else { 0u8 };
        zlib.push(last);
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Write `(F_i, H, W, 3)` u8 frame chunks as lossless uncompressed PNGs (`frame_00000.png`...) into `out_dir`.
pub fn write_png_dir_from_u8_chunks(
    chunks: &[Array],
    width: i32,
    height: i32,
    out_dir: &Path,
) -> Result<usize> {
    std::fs::create_dir_all(out_dir)?;
    let w = width as u32;
    let h = height as u32;
    let frame_bytes = (w as usize) * (h as usize) * 3;
    let mut all_frames: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut idx = 0usize;
    for ch in chunks {
        let c = ch.contiguous().map_err(|e| anyhow!("contiguous: {e:?}"))?;
        c.eval().map_err(|e| anyhow!("eval: {e:?}"))?;
        let n_f = c.shape()[0] as usize;
        let bytes = c.as_slice::<u8>();
        for i in 0..n_f {
            let slice = &bytes[i * frame_bytes..(i + 1) * frame_bytes];
            all_frames.push((idx, slice.to_vec()));
            idx += 1;
        }
    }
    let total = all_frames.len();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
        .max(1);
    let chunk_size = total.div_ceil(n_threads).max(1);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for batch in all_frames.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (fi, rgb) in batch {
                    let png = encode_png_uncompressed(rgb, w, h)?;
                    std::fs::write(out_dir.join(format!("frame_{fi:05}.png")), &png)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow!("png writer thread panicked"))??;
        }
        Ok(())
    })?;
    Ok(total)
}

/// Write `(N_samples, 2)` Float32 stereo waveform in `[-1, 1]` to a 16-bit PCM WAV file.
/// When `peak_db` is `Some(db)` (e.g. `-1.0`), peak-normalizes the waveform to `10^(db/20)` (gain capped at +26 dB).
pub fn write_wav_stereo_i16(
    wav_f32: &Array,
    sample_rate: u32,
    out_path: &Path,
    peak_db: Option<f32>,
) -> Result<()> {
    let c = wav_f32.contiguous().map_err(|e| anyhow!("contiguous: {e:?}"))?;
    c.eval().map_err(|e| anyhow!("eval: {e:?}"))?;
    let samples = c.as_slice::<f32>();
    let gain = if let Some(db) = peak_db {
        let max_abs = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        if max_abs > 1e-4 {
            let target = 10.0f32.powf(db / 20.0).clamp(0.05, 0.999);
            (target / max_abs).min(20.0)
        } else {
            1.0
        }
    } else {
        1.0
    };
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * (num_channels as u32) * (bits_per_sample as u32 / 8);
    let block_align = num_channels * (bits_per_sample / 8);

    let mut f = std::fs::File::create(out_path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&num_channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&bits_per_sample.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = ((s * gain).clamp(-1.0, 1.0) * 32767.0).round() as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&pcm)?;
    Ok(())
}

/// Load any image (PNG/JPG/WebP/HEIC) resized with Lanczos to `(width, height)` as Float32 `(1, 1, H, W, 3)` in `[-1, 1]`.
pub fn load_image_b1hwc(path: &Path, width: i32, height: i32) -> Result<Array> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
        ])
        .arg(path)
        .args([
            "-vf",
            &format!("scale={width}:{height}:flags=lanczos"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-frames:v",
            "1",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| anyhow!("ffmpeg load image {}: {e}", path.display()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("ffmpeg failed loading {}: {err}", path.display());
    }
    let expected = (width as usize) * (height as usize) * 3;
    if out.stdout.len() < expected {
        bail!("short image buffer: got {}, expected {expected}", out.stdout.len());
    }
    let floats: Vec<f32> = out.stdout[..expected]
        .iter()
        .map(|&b| (b as f32) / 127.5 - 1.0)
        .collect();
    Ok(Array::from_slice(&floats, &[1, 1, height, width, 3]))
}

pub fn write_mp4_from_u8_chunks(
    chunks: &[Array],
    width: i32,
    height: i32,
    fps: f32,
    out_path: &Path,
    audio_wav: Option<&Path>,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        &format!("{width}x{height}"),
        "-pix_fmt",
        "rgb24",
        "-r",
        &format!("{fps}"),
        "-i",
        "-",
    ]);
    if let Some(wav) = audio_wav {
        cmd.arg("-i").arg(wav).args(["-c:a", "aac", "-b:a", "192k"]);
    }
    cmd.args([
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
    ])
    .arg(out_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| anyhow!("spawn ffmpeg: {e}"))?;
    {
        let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("no ffmpeg stdin"))?;
        for ch in chunks {
            let c = ch.contiguous().map_err(|e| anyhow!("contiguous: {e:?}"))?;
            c.eval().map_err(|e| anyhow!("eval: {e:?}"))?;
            let bytes: &[u8] = c.as_slice::<u8>();
            stdin.write_all(bytes)?;
        }
        stdin.flush()?;
    }
    let status = child.wait()?;
    if !status.success() {
        bail!("ffmpeg exited with status {status}");
    }
    Ok(())
}
