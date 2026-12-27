
// Adapted from dgrauet/ltx-2-mlx (MIT License, Copyright (c) 2025 dgrauet)
// Flash-attention loop based on Apple MLX steel/attn/kernels/steel_attention.h (MIT License, Copyright Apple Inc.)
// Sol-Attn block-sparse routing algorithm: NVlabs/Sana (Apache-2.0)

template <bool CENT, typename T, int BK, int BD, int LDQ_tgp, int LDK_tgp, int LDV_tgp,
          typename KBlockLoader, typename VBlockLoader, typename RP, typename CBP, typename QT, typename KT, typename ST,
          typename VT, typename OT>
METAL_FUNC void sol_tile(
    const device T* kp, const device T* vp, int kld, int vld, int rem, int c_first, int nb,
    RP R, CBP CB, float scale, threadgroup T* Qs, threadgroup T* KVs,
    short Qs_offset, short Ks_offset, short Vs_offset, short sn, uint simd_group_id, uint simd_lane_id,
    thread QT& Qtile, thread KT& Ktile, thread ST& Stile, thread VT& Vtile, thread OT& Otile,
    thread float* max_score, thread float* sum_score) {
  constexpr short kFragSize = 8;
  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;
  using MMAFrag_acc_t = BaseMMAFrag<float, kFragSize, kFragSize>;
  constexpr short kRowsPT = ST::kRowsPerThread;
  constexpr float neg_inf = Limits<float>::finite_min;
  KBlockLoader loader_k(kp, kld, KVs, simd_group_id, simd_lane_id);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rem < BK) { loader_k.load_safe(short2(BD, rem)); } else { loader_k.load_unsafe(); }
  Stile.clear();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_UNROLL
  for (short dd = 0; dd < TD; dd++) {
    simdgroup_barrier(mem_flags::mem_none);
    Qtile.template load<T, 1, 1, LDQ_tgp, 1>(&Qs[Qs_offset + dd * kFragSize]);
    Ktile.template load<T, 1, 1, LDK_tgp, 1>(&KVs[Ks_offset + dd * kFragSize * LDK_tgp]);
    simdgroup_barrier(mem_flags::mem_none);
    tile_matmad(Stile, Qtile, Ktile, Stile);
  }
  STEEL_PRAGMA_UNROLL
  for (short ii = 0; ii < ST::kElemsPerTile; ii++) { Stile.elems()[ii] *= scale; }
  if (CENT) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TK; j++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_acc_t::kElemCols; jj++) {
        const int c = c_first + sn + j * kFragSize + jj;
        if (c >= nb || R[c]) { Stile.frag_at(0, j)[jj] = neg_inf; } else { Stile.frag_at(0, j)[jj] += CB[c]; }
      }
    }
  } else if (rem < BK) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TK; j++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < MMAFrag_acc_t::kElemCols; jj++) {
        if (sn + j * kFragSize + jj >= rem) { Stile.frag_at(0, j)[jj] = neg_inf; }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  VBlockLoader loader_v(vp, vld, KVs, simd_group_id, simd_lane_id);
  if (rem < BK) { loader_v.load_safe(short2(BD, rem)); } else { loader_v.load_unsafe(); }

  float new_max[kRowsPT];
  float factor[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) { new_max[i] = max_score[i]; }
  Stile.template row_reduce<MaxOp>(new_max);
  Stile.template row_bin_op<ExpSubOp>(new_max);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) { factor[i] = fast::exp2(max_score[i] - new_max[i]); max_score[i] = new_max[i]; }
  float sum_score_tmp[kRowsPT] = {0};
  Stile.template row_reduce<SumOp>(sum_score_tmp);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) { sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i]; }
  Otile.template row_bin_op<MulOp>(factor);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TD; id++) {
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      simdgroup_barrier(mem_flags::mem_none);
      Vtile.template load<T, 1, 1, LDV_tgp, 1>(&KVs[Vs_offset + ik * kFragSize * LDV_tgp + id * kFragSize]);
      simdgroup_barrier(mem_flags::mem_none);
      MMAFrag_acc_t::mma(Otile.frag_at(0, id), Stile.frag_at(0, ik), Vtile.frag_at(0, 0), Otile.frag_at(0, id));
    }
  }
}

// CBP / RP / BLP: MLX passes inputs with fewer than 8 elements in the constant address space, the others in device memory.
template <typename T, int BQ, int BK, int BD, int WM, typename CBP, typename RP, typename BLP>
METAL_FUNC void sol_attention_impl(
    const device T* Q, const device T* K, const device T* V, const device T* KC, const device T* VC,
    CBP CB, RP R, BLP BL, device T* O,
    const int64_t qs_b, const int64_t qs_h, const int64_t qs_t, const int64_t ks_b, const int64_t ks_h,
    const int64_t ks_t, const int64_t vs_b, const int64_t vs_h, const int64_t vs_t,
    const int H, const int N, const int nb, const float softmax_scale,
    threadgroup T* Qs, threadgroup T* KVs, uint simd_lane_id, uint simd_group_id, uint3 tid) {
  constexpr short kFragSize = 8;
  constexpr short pad = 16 / sizeof(T);
  constexpr short LDQ_tgp = BD + pad;
  constexpr short LDK_tgp = BK + pad;
  constexpr short LDV_tgp = BD + pad;
  constexpr int TGP = WM * 32;
  using QBlockLoader = BlockLoaderT<T, BQ, BD, LDQ_tgp, 1, 1, TGP>;
  using KBlockLoader = BlockLoaderT<T, BK, BD, 1, LDK_tgp, 0, TGP>;
  using VBlockLoader = BlockLoaderT<T, BK, BD, LDV_tgp, 1, 0, TGP>;
  using MMAFrag_acc_t = BaseMMAFrag<float, kFragSize, kFragSize>;
  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;
  static_assert(BQ == WM * kFragSize, "one simdgroup matrix row per simdgroup");

  const int q0 = int(tid.x) * BQ;
  const int h = int(tid.y);
  const int b = int(tid.z);
  const ulong bh = ulong(b) * H + h;
  Q += b * qs_b + h * qs_h + q0 * qs_t;
  K += b * ks_b + h * ks_h;
  V += b * vs_b + h * vs_h;
  KC += bh * nb * BD;
  VC += bh * nb * BD;
  R += (bh * nb + q0 / 64) * nb;
  O += ((ulong(b) * N + q0) * H + h) * BD;
  const int q_rem = N - q0;

  QBlockLoader loader_q(Q, int(qs_t), Qs, simd_group_id, simd_lane_id);
  const float scale = softmax_scale * M_LOG2E_F;

  MMATile<float, 1, 1, MMAFrag_acc_t> Qtile;
  MMATile<float, 1, TK, MMAFrag_acc_t> Ktile;
  MMATile<float, 1, TK, MMAFrag_acc_t> Stile;
  MMATile<float, 1, 1, MMAFrag_acc_t> Vtile;
  MMATile<float, 1, TD, MMAFrag_acc_t> Otile;
  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short tm = kFragSize * simd_group_id;
  const short Qs_offset = (tm + sm) * LDQ_tgp + sn;
  const short Ks_offset = sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + sn;

  if (q_rem < BQ) { loader_q.load_safe(short2(BD, q_rem)); } else { loader_q.load_unsafe(); }

  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  float max_score[kRowsPT];
  float sum_score[kRowsPT] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) { max_score[i] = Limits<float>::finite_min; }

#define SOL_TILE(CENT, KP, VP, KLD, VLD, REM, CF) \
  sol_tile<CENT, T, BK, BD, LDQ_tgp, LDK_tgp, LDV_tgp, KBlockLoader, VBlockLoader>( \
      KP, VP, KLD, VLD, REM, CF, nb, R, CB, scale, Qs, KVs, Qs_offset, Ks_offset, Vs_offset, sn, \
      simd_group_id, simd_lane_id, Qtile, Ktile, Stile, Vtile, Otile, max_score, sum_score)
  // Routed blocks, exact. Full blocks pass a literal BK (unchecked loads, as the dense kernel); token offsets fit in
  // int. The loop over the 4 tiles of a block is not unrolled: that measured 5x slower (code size). The diagonal block
  // is always routed, so every row has a real maximum before the centroid tiles come in.
  const int kst = int(ks_t), vst = int(vs_t);
  for (int kb = 0; kb < nb; kb++) {
    if (!R[kb]) { continue; }
    const int k0 = kb * 64;
    const int blen = BL[kb];
    if (blen >= 64) {
      _Pragma("clang loop unroll(disable)")
      for (int t = 0; t < 64; t += BK) {
        SOL_TILE(false, K + ulong(k0 + t) * ulong(ks_t), V + ulong(k0 + t) * ulong(vs_t), kst, vst, BK, 0);
      }
    } else {
      for (int t = 0; t < blen; t += BK) {
        SOL_TILE(false, K + ulong(k0 + t) * ulong(ks_t), V + ulong(k0 + t) * ulong(vs_t), kst, vst, blen - t, 0);
      }
    }
  }
  // Skipped blocks, as centroid keys; a centroid tile whose blocks are all routed is skipped.
  for (int c0 = 0; c0 < nb; c0 += BK) {
    bool any = false;
    for (int c = c0; c < min(c0 + BK, nb); c++) { any = any || !R[c]; }
    if (!any) { continue; }
    SOL_TILE(true, KC + c0 * BD, VC + c0 * BD, BD, BD, nb - c0, c0);
  }
#undef SOL_TILE

  Otile.template row_bin_op<DivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);
  O += (tm + sm) * H * BD + sn;
  if (q_rem < BQ) {
    const short2 dims = short2(BD - sn, q_rem - (tm + sm));
    if (dims.x <= 0 || dims.y <= 0) { return; }
    Otile.template store_safe<T, 1, 1>(O, H * BD, dims);
  } else {
    Otile.template store<T, 1, 1>(O, H * BD);
  }
}
