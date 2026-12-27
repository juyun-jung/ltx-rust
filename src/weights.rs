//! Safetensors weight store with lazy loading, prefix-based block indexing, and OS page-cache prefetch.
use anyhow::{anyhow, bail, Context, Result};
use mlx_rs::Array;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub struct Weights {
    pub map: HashMap<String, Array>,
}

impl Weights {
    pub fn load_file(path: &Path) -> Result<Self> {
        let map = Array::load_safetensors(path)
            .map_err(|e| anyhow!("load {}: {e:?}", path.display()))?;
        Ok(Self { map })
    }

    pub fn get(&self, key: &str) -> Result<Array> {
        self.map
            .get(key)
            .cloned()
            .with_context(|| format!("missing tensor `{key}`"))
    }

    pub fn opt(&self, key: &str) -> Option<Array> {
        self.map.get(key).cloned()
    }

    /// Take all tensors starting with `prefix`, removing them from the store to release refs immediately.
    pub fn take_prefix(&mut self, prefix: &str) -> Weights {
        let mut sub = HashMap::new();
        let keys: Vec<String> = self
            .map
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(v) = self.map.remove(&k) {
                sub.insert(k, v);
            }
        }
        Weights { map: sub }
    }
}

/// Header-only: key -> (absolute byte start, absolute byte end) of the tensor data in `path`.
pub fn read_offsets(path: &Path) -> Result<BTreeMap<String, (u64, u64)>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    let mut out = BTreeMap::new();
    for (k, t) in v.as_object().ok_or_else(|| anyhow!("bad safetensors header"))? {
        if k == "__metadata__" {
            continue;
        }
        let o = t["data_offsets"]
            .as_array()
            .ok_or_else(|| anyhow!("{k}: no data_offsets"))?;
        if o.len() < 2 {
            bail!("{k}: data_offsets has {} elements", o.len());
        }
        let (a, b) = (
            o[0].as_u64().ok_or_else(|| anyhow!("{k}: bad start offset"))?,
            o[1].as_u64().ok_or_else(|| anyhow!("{k}: bad end offset"))?,
        );
        if b < a {
            bail!("{k}: data_offsets end ({b}) < start ({a})");
        }
        out.insert(k.clone(), (8 + n + a, 8 + n + b));
    }
    Ok(out)
}

/// Per-block byte ranges for OS page-cache prefetching (works for DiT blocks AND Gemma layers!).
pub struct BlockIndex {
    pub path: PathBuf,
    pub prefix: String,
    pub ranges: Vec<Vec<(PathBuf, u64, u64)>>,
}

impl BlockIndex {
    pub fn build(path: &Path, prefix: &str, num_layers: usize) -> Result<Self> {
        let mut ranges = vec![Vec::new(); num_layers];
        for (k, (a, b)) in read_offsets(path)? {
            let Some(rest) = k.strip_prefix(prefix) else {
                continue;
            };
            let Some((idx_str, _)) = rest.split_once('.') else {
                continue;
            };
            let Ok(i) = idx_str.parse::<usize>() else {
                continue;
            };
            if i < num_layers {
                ranges[i].push((path.to_path_buf(), a, b));
            }
        }
        for (i, r) in ranges.iter().enumerate() {
            if r.is_empty() {
                bail!(
                    "block `{prefix}{i}.*` not found in {}",
                    path.display()
                );
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            prefix: prefix.to_string(),
            ranges,
        })
    }
}

/// Warm the OS page cache for the given byte ranges on a background thread (zero GIL, overlaps with Metal GPU).
pub fn prefetch_ranges(ranges: Vec<(PathBuf, u64, u64)>) -> std::thread::JoinHandle<u64> {
    std::thread::spawn(move || {
        use std::io::{Read, Seek, SeekFrom};
        let mut by_file: BTreeMap<PathBuf, Vec<(u64, u64)>> = BTreeMap::new();
        for (p, a, b) in ranges {
            if b > a {
                by_file.entry(p).or_default().push((a, b));
            }
        }
        let mut buf = vec![0u8; 8 << 20];
        let mut total = 0u64;
        for (p, mut spans) in by_file {
            let Ok(mut f) = std::fs::File::open(&p) else {
                continue;
            };
            spans.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
            for (a, b) in spans {
                if let Some(last) = merged.last_mut() {
                    if a <= last.1 {
                        last.1 = last.1.max(b);
                        continue;
                    }
                }
                merged.push((a, b));
            }
            for (a, b) in merged {
                if f.seek(SeekFrom::Start(a)).is_err() {
                    continue;
                }
                let mut left = b - a;
                while left > 0 {
                    let n = left.min(buf.len() as u64) as usize;
                    match f.read(&mut buf[..n]) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => {
                            left -= k as u64;
                            total += k as u64;
                        }
                    }
                }
            }
        }
        total
    })
}
