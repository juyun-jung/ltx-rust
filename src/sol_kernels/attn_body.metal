
// Adapted from dgrauet/ltx-2-mlx (MIT License, Copyright (c) 2025 dgrauet)
// Based on Apple MLX steel/attn/kernels/steel_attention.h (MIT License, Copyright Apple Inc.)
// Sol-Attn block-sparse routing algorithm: NVlabs/Sana (Apache-2.0)

  constexpr short pad = 16 / sizeof(T);
  constexpr short m0 = (BK + pad) * BD;
  constexpr short m1 = BK * (BD + pad);
  threadgroup T Q_smem[BQ * (BD + pad)];
  threadgroup T KV_smem[m0 > m1 ? m0 : m1];
  sol_attention_impl<T, BQ, BK, BD, WM>(
      q, k, v, kc, vc, cb, route, bl, out,
      q_strides[0], q_strides[1], q_strides[2], k_strides[0], k_strides[1], k_strides[2],
      v_strides[0], v_strides[1], v_strides[2],
      ip[0], ip[1], ip[2], sc[0], Q_smem, KV_smem,
      thread_index_in_simdgroup, simdgroup_index_in_threadgroup, threadgroup_position_in_grid);
