
// Adapted from dgrauet/ltx-2-mlx (MIT License, Copyright (c) 2025 dgrauet)
// Sol-Attn block-sum kernel based on NVlabs/Sana (Apache-2.0)

  const uint H = ip[0], N = ip[1], nb = ip[2];
  const uint gid = thread_position_in_grid.x;
  const uint d = gid % BD;
  const uint c = (gid / BD) % nb;
  const uint bh = gid / (BD * nb);
  const uint b = bh / H, h = bh % H;
  const uint t0 = c * 64;
  const uint blen = (bl[c] < 0) ? 0u : uint(bl[c]);
  const uint t1 = min(t0 + min(blen, 64u), N);
  float sq = 0.0f, sk = 0.0f, sv = 0.0f;
  for (uint t = t0; t < t1; t++) {
    sq += float(q[b * q_strides[0] + h * q_strides[1] + t * q_strides[2] + d]);
    sk += float(k[b * k_strides[0] + h * k_strides[1] + t * k_strides[2] + d]);
    sv += float(v[b * v_strides[0] + h * v_strides[1] + t * v_strides[2] + d]);
  }
  qs[gid] = sq; ks[gid] = sk; vs[gid] = sv;
