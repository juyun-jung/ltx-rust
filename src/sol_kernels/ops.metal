
// Adapted from dgrauet/ltx-2-mlx (MIT License, Copyright (c) 2025 dgrauet)
// Based on Apple MLX steel/attn/kernels/steel_attention.h (MIT License, Copyright Apple Inc.)
// Sol-Attn algorithm: NVlabs/Sana (Apache-2.0)

struct MaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct SumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct MulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct ExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
struct DivOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x / y; } };
