Warning: truncated output (original token count: 52977)
Total output lines: 4699

#pragma once

#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

inline constexpr int k_h = 2304;
inline constexpr int k_i = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_topk = 8;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

template <int kH, int kI, int kExperts>
struct MoeDims {
    static constexpr int k_h = kH;
    static constexpr int k_i = kI;
    static constexpr int k_experts = kExperts;
    static constexpr int k_up_warps = kH / 128;
    static constexpr int k_down_groups = kI / 128;
    static constexpr int k_down_warps = k_down_groups * k_down_par;
    static constexpr int k_split_warps = k_down_groups;
    static constexpr int k_down_tiles = kH / k_tile;
};

// On sm_90+ PDL, memory-clobber loads keep dependent reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_ro_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int load_ro_i32(const int* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_ro_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_rw_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t q5k_hi_bit(uint32_t vh, int sub) {
    return ((sub <= 4) ? (vh << (4 - sub)) : (vh >> (sub - 4))) & 0x10101010u;
}

__device__ __forceinline__ uint32_t q6_sub32_u32(uint32_t u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t q6k_hi2_bits(uint32_t qh, int q_idx) {
    return ((q_idx <= 2) ? (qh << (4 - 2 * q_idx)) : (qh >> 2)) & 0x30303030u;
}

constexpr bool is_kquant_fast_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
           fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k;
}

template <ExpertFormat k_fmt>
inline constexpr bool k_q8_needs_sum =
    (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k);

__device__ __forceinline__ void decode_kquant_dm_scales(uint4 hdr, int g, float& d0, float& d1,
                                                        float& mn0, float& mn1) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
    if (g < 2) {
        const int sh = 16 * g;
        sc0 = (hdr.y >> sh) & 63u;
        sc1 = (hdr.y >> (sh + 8)) & 63u;
        m0 = (hdr.z >> sh) & 63u;
        m1 = (hdr.z >> (sh + 8)) & 63u;
    } else {
        const int sh = 16 * (g - 2);
        sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
        sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
        m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
        m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
    }
    d0 = dm.x * static_cast<float>(sc0);
    d1 = dm.x * static_cast<float>(sc1);
    mn0 = dm.y * static_cast<float>(m0);
    mn1 = dm.y * static_cast<float>(m1);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

#if SEPPIA_HAS_BLACKWELL_CVT
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
}
#endif

struct Nvfp4Lut {
    uint32_t l0;
    uint32_t l1;
    uint32_t h0;
    uint32_t h1;
};

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2(0.0f, 0.5f * a);
    const uint32_t w1 = pack_bf16x2(a, b);
    const uint32_t w2 = pack_bf16x2(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2(4.0f * a, 4.0f * b);
    return Nvfp4Lut{prmt(w0, w1, 0x6420), prmt(w2, w3, 0x6420),
                    prmt(w0, w1, 0x7531), prmt(w2, w3, 0x7531)};
}

// Masking to 0x77777777 prevents prmt sign-extension; sign nibbles XOR bit 15 of BF16 high bytes.
__device__ __forceinline__ void lut_word(uint32_t w, const Nvfp4Lut& t, uint32_t* o) {
    const uint32_t sel = w & 0x77777777u;
    const uint32_t lo03 = prmt(t.l0, t.l1, sel);
    const uint32_t lo47 = prmt(t.l0, t.l1, sel >> 16);
    uint32_t hi03 = prmt(t.h0, t.h1, sel);
    uint32_t hi47 = prmt(t.h0, t.h1, sel >> 16);
    const uint32_t x03 = prmt(w, 0u, 0x1100);
    const uint32_t x47 = prmt(w, 0u, 0x3322);
    hi03 ^= ((x03 << 4) & 0x00800080u) | (x03 & 0x80008000u);
    hi47 ^= ((x47 << 4) & 0x00800080u) | (x47 & 0x80008000u);
    o[0] = prmt(lo03, hi03, 0x5140);
    o[1] = prmt(lo03, hi03, 0x7362);
    o[2] = prmt(lo47, hi47, 0x5140);
    o[3] = prmt(lo47, hi47, 0x7362);
}

template <int k_fmt>
struct FastChunk;

template <>
struct FastChunk<0> {
    uint4 q;
    uint16_t s;
};

template <>
struct FastChunk<1> {
    uint4 q0;
    uint4 q1;
    uint8_t s;
};

template <int k_fmt>
struct FastLayout {
    __host__ __device__ static constexpr int code_bytes(int k) { return k_fmt == 0 ? k / 2 : k; }
    __host__ __device__ static constexpr int scale_bytes(int k) { return k_fmt == 0 ? k / 16 : k / 32; }
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ FastChunk<k_fmt> load_fast_chunk(const uint8_t* codes,
                                                            const uint8_t* scales, int c,
                                                            uint64_t pol) {
    FastChunk<k_fmt> ch;
    if constexpr (k_fmt == 0) {
        ch.q = l2::ld_stream_256b<E>(codes + 16 * c, pol);
        ch.s = l2::ld_u16_hinted<E>(scales + 2 * c, pol);
    } else {
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = l2::ld_u8_hinted<E>(scales + c, pol);
    }
    return ch;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(s ? (static_cast<uint32_t>(s) << 23) : 0x00400000u);
}

__device__ __forceinline__ __nv_bfloat162 mxfp8_scale_bf16x2(uint8_t s) {
    return __bfloat162bfloat162(__ushort_as_bfloat16(
        s ? static_cast<uint16_t>(static_cast<uint32_t>(s) << 7) : static_cast<uint16_t>(0x0040u)));
}

template <bool k_apply_factor = true>
__device__ __forceinline__ void decode_fast_chunk(const FastChunk<0>& ch, float factor,
                                                  uint32_t (&o)[16]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    const uint32_t s2 = fp8x::e4m3x2_to_f16x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
    const __half2 slo = __low2half2(sc);
    const __half2 shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            if constexpr (k_apply_factor) {
                o[4 * w + b] = pack_bf16x2(v.x * factor, v.y * factor);
            } else {
                o[4 * w + b] = pack_bf16x2(v.x, v.y);
            }
        }
    }
#else
    const float f = k_apply_factor ? factor : 1.0f;
    const float2 sf = fp8x::e4m3x2_to_f32x2(ch.s);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, f);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, f);
    lut_word(ch.q.x, tlo, o);
    lut_word(ch.q.y, tlo, o + 4);
    lut_word(ch.q.z, thi, o + 8);
    lut_word(ch.q.w, thi, o + 12);
#endif
}

__device__ __forceinline__ uint32_t mxfp8_pair_bf16x2(uint32_t u32, uint32_t sel,
                                                      __nv_bfloat162 sc2) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    const uint32_t b = fp8x::e4m3x2_to_bf16x2((sel == 0x4140u) ? (u32 & 0xFFFFu) : (u32 >> 16));
    const __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    const uint32_t t = prmt(u32, 0u, sel);
    const uint32_t b = ((t << 4) & 0x07F007F0u) | ((t << 8) & 0x80008000u);
    const __nv_bfloat162 up =
        __bfloat162bfloat162(__ushort_as_bfloat16(static_cast<uint16_t>(247u << 7)));
    const __nv_bfloat162 v =
        __hmul2(__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), up), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<1>& ch, float,
                                                  uint32_t (&o)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    const __nv_bfloat162 sc2 = mxfp8_scale_bf16x2(ch.s);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o[2 * w + 0] = mxfp8_pair_bf16x2(words[w], 0x4140u, sc2);
        o[2 * w + 1] = mxfp8_pair_bf16x2(words[w], 0x4342u, sc2);
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk(const uint16_t* xptr, uint32_t (&x)[16]) {
    const auto* xp = reinterpret_cast<const uint8_t*>(xptr);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 q = k_dep ? pdl_load_dep_u4(xp + 16 * v) : load_ro_u4(xp + 16 * v);
        x[4 * v + 0] = q.x;
        x[4 * v + 1] = q.y;
        x[4 * v + 2] = q.z;
        x[4 * v + 3] = q.w;
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk_or_zero(const uint16_t* xrow, int c, uint32_t (&x)[16]) {
    if (xrow != nullptr) {
        load_x_chunk<k_dep>(xrow + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_chunks(const FastChunk<k_fmt>& r0,
                                                const FastChunk<k_fmt>& r1, float factor,
                                                const uint32_t (&x)[16], float (&d)[4]) {
    if constexpr (k_fmt == 0) {
#if SEPPIA_HAS_BLACKWELL_CVT
        uint32_t a[16];
        uint32_t b[16];
        decode_fast_chunk<false>(r0, 1.0f, a);
        decode_fast_chunk<false>(r1, 1.0f, b);
        float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
            mma_m16n8k16_bf16(ld, am, x[2 * i], x[2 * i + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = fmaf(ld[i], factor, d[i]);
#else
        const float2 sf0 = fp8x::e4m3x2_to_f32x2(r0.s);
        const float2 sf1 = fp8x::e4m3x2_to_f32x2(r1.s);
        auto step_word = [&](uint32_t w0, uint32_t w1, const Nvfp4Lut& t0, const Nvfp4Lut& t1,
                             int xbase) {
            uint32_t a[4];
            uint32_t b[4];
            lut_word(w0, t0, a);
            lut_word(w1, t1, b);
            const uint32_t am0[4] = {a[0], b[0], a[1], b[1]};
            mma_m16n8k16_bf16(d, am0, x[xbase + 0], x[xbase + 1]);
            const uint32_t am1[4] = {a[2], b[2], a[3], b[3]};
            mma_m16n8k16_bf16(d, am1, x[xbase + 2], x[xbase + 3]);
        };
        const Nvfp4Lut t0_lo = make_nvfp4_lut(sf0.x, factor);
        const Nvfp4Lut t1_lo = make_nvfp4_lut(sf1.x, factor);
        step_word(r0.q.x, r1.q.x, t0_lo, t1_lo, 0);
        step_word(r0.q.y, r1.q.y, t0_lo, t1_lo, 4);
        const Nvfp4Lut t0_hi = make_nvfp4_lut(sf0.y, factor);
        const Nvfp4Lut t1_hi = make_nvfp4_lut(sf1.y, factor);
        step_word(r0.q.z, r1.q.z, t0_hi, t1_hi, 8);
        step_word(r0.q.w, r1.q.w, t0_hi, t1_hi, 12);
#endif
    } else {
        const uint32_t w0[8] = {r0.q0.x, r0.q0.y, r0.q0.z, r0.q0.w,
                                r0.q1.x, r0.q1.y, r0.q1.z, r0.q1.w};
        const uint32_t w1[8] = {r1.q0.x, r1.q0.y, r1.q0.z, r1.q0.w,
                                r1.q1.x, r1.q1.y, r1.q1.z, r1.q1.w};
        const __nv_bfloat162 sc0 = mxfp8_scale_bf16x2(r0.s);
        const __nv_bfloat162 sc1 = mxfp8_scale_bf16x2(r1.s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {
                mxfp8_pair_bf16x2(w0[i], 0x4140u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4140u, sc1),
                mxfp8_pair_bf16x2(w0[i], 0x4342u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4342u, sc1),
            };
            mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
        }
    }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

template <bool k_softcap = true>
__device__ __forceinline__ float swiglu_act(float gate_f32, float up_f32) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    const float sig = 1.0f / (1.0f + expf(-gate));
    if constexpr (k_softcap) {
        return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
    } else {
        return __fmul_rn(__fmul_rn(gate, sig), up);
    }
}

__host__ __device__ constexpr int expert_block_qk(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::nvfp4:  return 16;
        case ExpertFormat::mxfp8:  return 32;
        case ExpertFormat::bf16:   return 1;
        case ExpertFormat::fp8:    return 1;
        case ExpertFormat::int8:   return 1;
        case ExpertFormat::q4_0:   return 32;
        case ExpertFormat::q5_0:   return 32;
        case ExpertFormat::q8_0:   return 32;
        case ExpertFormat::q4_k:   return 256;
        case ExpertFormat::q5_k:   return 256;
        case ExpertFormat::q6_k:   return 256;
        case ExpertFormat::iq4_nl: return 32;
        case ExpertFormat::iq4_xs: return 256;
        case ExpertFormat::mxfp4:  return 32;
        case ExpertFormat::exl3:   return 128;
        case ExpertFormat::iq1_s:
        case ExpertFormat::iq1_m:
        case ExpertFormat::iq2_xxs:
        case ExpertFormat::iq2_xs:
        case ExpertFormat::iq2_s:
        case ExpertFormat::iq3_xxs:
        case ExpertFormat::iq3_s:  return 256;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case ExpertFormat::nvfp4:  return c / 2;
        case ExpertFormat::mxfp8:  return c;
        case ExpertFormat::bf16:   return c * 2;
        case ExpertFormat::fp8:    return c;
        case ExpertFormat::int8:   return c;
        case ExpertFormat::q4_0:   return (c / 32) * sizeof(BlockQ4_0);
        case ExpertFormat::q5_0:   return (c / 32) * sizeof(BlockQ5_0);
        case ExpertFormat::q8_0:   return (c / 32) * sizeof(BlockQ8_0);
        case ExpertFormat::q4_k:   return (c / 256) * sizeof(BlockQ4_K);
        case ExpertFormat::q5_k:   return (c / 256) * sizeof(BlockQ5_K);
        case ExpertFormat::q6_k:   return (c / 256) * sizeof(BlockQ6_K);
        case ExpertFormat::iq4_nl: return (c / 32) * sizeof(BlockIQ4_NL);
        case ExpertFormat::iq4_xs: return (c / 256) * sizeof(BlockIQ4_XS);
        case ExpertFormat::mxfp4:  return (c / 32) * sizeof(BlockMXFP4);
        case ExpertFormat::exl3:   return 0;
        case ExpertFormat::iq1_s:   return (c / 256) * 50;
        case ExpertFormat::iq1_m:   return (c / 256) * 56;
        case ExpertFormat::iq2_xxs: return (c / 256) * 66;
        case ExpertFormat::iq2_xs:  return (c / 256) * 74;
        case ExpertFormat::iq2_s:   return (c / 256) * 82;
        case ExpertFormat::iq3_xxs: return (c / 256) * 98;
        case ExpertFormat::iq3_s:   return (c / 256) * 110;
    }
    return 0;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_row_chunk32(const uint8_t* row_data, const void* scales,
                                                   const float* factors, int expert_idx,
                                                   std::size_t global_row, int k_cols, int chunk32,
                                                   uint32_t (&out_bf16x2)[16]) {
    if constexpr (k_fmt == ExpertFormat::nvfp4) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 16);
        FastChunk<0> ch;
        ch.q = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 16);
        ch.s = load_u16_unaligned(sc_row + static_cast<std::size_t>(chunk32) * 2);
        decode_fast_chunk(ch, factors[expert_idx], out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::mxfp8) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 32);
        FastChunk<1> ch;
        ch.q0 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        ch.q1 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32 + 16);
        ch.s = sc_row[chunk32];
        decode_fast_chunk(ch, 1.0f, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::bf16) {
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 q = src[i];
            out_bf16x2[4 * i + 0] = q.x;
            out_bf16x2[4 * i + 1] = q.y;
            out_bf16x2[4 * i + 2] = q.z;
            out_bf16x2[4 * i + 3] = q.w;
        }
    } else if constexpr (k_fmt == ExpertFormat::fp8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        const uint4 q0 = src[0];
        const uint4 q1 = src[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
            out_bf16x2[2 * w + 0] = pack_bf16x2(lo.x * sc, lo.y * sc);
            out_bf16x2[2 * w + 1] = pack_bf16x2(hi.x * sc, hi.y * sc);
        }
    } else if constexpr (k_fmt == ExpertFormat::int8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const int8_t*>(row_data + static_cast<std::size_t>(chunk32) * 32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(static_cast<float>(src[2 * i]) * sc,
                                        static_cast<float>(src[2 * i + 1]) * sc);
        }
    } else {
        float vals[32];
        auto dq32 = [&](auto tag) {
            using B = decltype(tag);
            dequant_block(load_block_unaligned<B>(row_data, static_cast<std::size_t>(chunk32)), vals);
        };
        if constexpr (k_fmt == ExpertFormat::q4_0) dq32(BlockQ4_0{});
        else if constexpr (k_fmt == ExpertFormat::q5_0) dq32(BlockQ5_0{});
        else if constexpr (k_fmt == ExpertFormat::q8_0) dq32(BlockQ8_0{});
        else if constexpr (k_fmt == ExpertFormat::iq4_nl) dq32(BlockIQ4_NL{});
        else if constexpr (k_fmt == ExpertFormat::mxfp4) dq32(BlockMXFP4{});
        else if constexpr (k_fmt == ExpertFormat::q4_k ||
                           k_fmt == ExpertFormat::q5_k) {
            constexpr bool k_q5 = (k_fmt == ExpertFormat::q5_k);
            const int sb = chunk32 >> 3, sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) *
                                                (k_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
            uint8_t sc = 0, m = 0;
            decode_k4_scale_min(sub, blk + 4, sc, m);
            const float d_sub = quant_f16_to_f32(load_u16_unaligned(blk)) * static_cast<float>(sc);
            const float m_sub = quant_f16_to_f32(load_u16_unaligned(blk + 2)) * static_cast<float>(m);
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + (k_q5 ? 48 : 16) + (sub >> 1) * 32;
            const bool hi_nib = (sub & 1) != 0;
            const uint8_t u_mask = static_cast<uint8_t>(1u << sub);
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int lo = hi_nib ? static_cast<int>(ql[l] >> 4) : static_cast<int>(ql[l] & 0x0Fu);
                const int hi = (k_q5 && (qh[l] & u_mask)) ? 16 : 0;
                vals[l] = d_sub * static_cast<float>(lo + hi) - m_sub;
            }
        } else if constexpr (k_fmt == ExpertFormat::q6_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
            const int half = sub >> 2;
            const int q_idx = sub & 3;
            const uint8_t* ql = blk + half * 64 + ((q_idx & 1) ? 32 : 0);
            const uint8_t* qh = blk + 128 + half * 32;
            const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + half * 8 + q_idx * 2;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk + 208));
            const bool hi_nib = q_idx >= 2;
            const int qh_shift = q_idx * 2;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t lo4 = hi_nib ? static_cast<uint8_t>(ql[l] >> 4)
                                           : static_cast<uint8_t>(ql[l] & 0x0Fu);
                const uint8_t hi2 = static_cast<uint8_t>((qh[l] >> qh_shift) & 3u);
                const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                vals[l] = d * static_cast<float>(sc_base[is]) * static_cast<float>(q);
            }
        } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            const int sb = chunk32 >> 3;
            const int ib = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint16_t scales_h = load_u16_unaligned(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = blk + 8 + ib * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                vals[j] = dl * static_cast<float>(iq4nl_value(q[j] & 0x0Fu));
                vals[j + 16] = dl * static_cast<float>(iq4nl_value(q[j] >> 4));
            }
        // IQ block layouts follow ggml; decoder implementation adapted from timoncool/seppia.
        } else if constexpr (k_fmt == ExpertFormat::iq2_xxs) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 66;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t* q = blk + 2 + ib * 8;
            const uint32_t grid_idx = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                                      (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            const uint32_t aux = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                                 (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq2xxs_grid[(grid_idx >> (8 * l)) & 0xFFu];
                const uint8_t signs = iq::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = db * static_cast<float>((g >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = (signs & (1u << j)) ? -v : v;
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq2_xs) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 74;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t sc = blk[2 + 64 + ib];
            const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = load_u16_unaligned(blk + 2 + (4 * ib + l) * 2);
                const uint64_t g = iq::iq2xs_grid[qv & 511u];
                const uint8_t signs = iq::ksigns_iq2xs[qv >> 9];
                const float dl = l < 2 ? db0 : db1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = dl * static_cast<float>((g >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = (signs & (1u << j)) ? -v : v;
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq2_s) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 82;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t* qs = blk + 2 + 4 * ib;
            const uint8_t* signs = blk + 2 + 32 + 4 * ib;
            const uint32_t qh = blk[2 + 64 + ib];
            const uint8_t sc = blk[2 + 64 + 8 + ib];
            const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300u)];
                const float dl = l < 2 ? db0 : db1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = dl * static_cast<float>((g >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = (signs[l] & (1u << j)) ? -v : v;
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq3_xxs) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 98;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t* qs = blk + 2 + 8 * ib;
            const uint8_t* ss = blk + 2 + 64 + 4 * ib;
            const uint32_t aux = static_cast<uint32_t>(ss[0]) | (static_cast<uint32_t>(ss[1]) << 8) |
                                 (static_cast<uint32_t>(ss[2]) << 16) | (static_cast<uint32_t>(ss[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = iq::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint32_t g1 = iq::iq3xxs_grid[qs[2 * l + 0]];
                const uint32_t g2 = iq::iq3xxs_grid[qs[2 * l + 1]];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v1 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float v2 = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = (signs & (1u << j)) ? -v1 : v1;
                    vals[8 * l + j + 4] = (signs & (1u << (j + 4))) ? -v2 : v2;
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq3_s) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 110;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t* qs = blk + 2 + 8 * ib;
            const uint32_t qh = blk[2 + 64 + ib];
            const uint8_t* signs = blk + 2 + 64 + 8 + 4 * ib;
            const uint8_t sc = blk[2 + 64 + 8 + 32 + (ib >> 1)];
            const float db = d * static_cast<float>(1 + 2 * ((ib & 1) ? (sc >> 4) : (sc & 0x0Fu)));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq::iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = iq::iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v1 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float v2 = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = (signs[l] & (1u << j)) ? -v1 : v1;
                    vals[8 * l + j + 4] = (signs[l] & (1u << (j + 4))) ? -v2 : v2;
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq1_s) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 50;
            const int ib = chunk32 & 7;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint8_t* qs = blk + 2 + 4 * ib;
            const uint32_t qh = load_u16_unaligned(blk + 2 + 32 + 2 * ib);
            const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7u) << 8)];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto gv = static_cast<int8_t>((g >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = dl * (static_cast<float>(gv) + delta);
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq1_m) {
            const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32 >> 3) * 56;
            const int ib = chunk32 & 7;
            const uint8_t* qs = blk + 4 * ib;
            const uint8_t* qh = blk + 32 + 2 * ib;
            const uint8_t* scb = blk + 48;
            uint32_t sc[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) sc[k] = load_u16_unaligned(scb + 2 * k);
            const auto d_bits = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                      ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = quant_f16_to_f32(d_bits);
            const uint32_t s = sc[ib >> 1] >> (6 * (ib & 1));
            const float dl1 = d * static_cast<float>(2 * (s & 7u) + 1);
            const float dl2 = d * static_cast<float>(2 * ((s >> 3) & 7u) + 1);
            const uint32_t idx[4] = {
                qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u),
                qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u),
                qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u),
                qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u)};
            const float delta[4] = {(qh[0] & 0x08u) ? -0.125f : 0.125f,
                                    (qh[0] & 0x80u) ? -0.125f : 0.125f,
                                    (qh[1] & 0x08u) ? -0.125f : 0.125f,
                                    (qh[1] & 0x80u) ? -0.125f : 0.125f};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq1s_grid[idx[l]];
                const float dl = l < 2 ? dl1 : dl2;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto gv = static_cast<int8_t>((g >> (8 * j)) & 0xFFu);
                    vals[8 * l + j] = dl * (static_cast<float>(gv) + delta[l]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(vals[2 * i], vals[2 * i + 1]);
        }
    }
}

__device__ __forceinline__ float conv4_residual(float4 cw, float v3, float v2, float v1, float v0) {
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
    float acc = __fmul_rn(cw.x, v3);
    acc = __fadd_rn(acc, __fmul_rn(cw.y, v2));
    acc = __fadd_rn(acc, __fmul_rn(cw.z, v1));
    acc = __fadd_rn(acc, __fmul_rn(cw.w, v0));
    return __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
}

template <bool k_split, int kI = k_i>
__device__ __forceinline__ void up_row_pair(int e, int tile, int g, std::size_t& row0,
                                            std::size_t& row1) {
    constexpr int k_r = 2 * kI;
    row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                   : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
    row1 = k_split ? (row0 + kI) : (row0 + 8);
}

template <bool k_loop, class Fn>
__device__ __forceinline__ void for_each_unique_slot(const int32_t* __restrict__ idx, int nslots,
                                                     int lo, int hi, Fn&& fn) {
    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
        }
    }
}

template <int kI = k_i>
__device__ __forceinline__ const uint16_t* xrow_for_mask(
    const uint16_t* act, uint64_t mask, int g, int m) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    return kmask != 0u
               ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI)
               : nullptr;
}

template <bool k_dep = false, int kI = k_i>
__device__ __forceinline__ void load_act_chunk_or_zero(const uint16_t* act, uint64_t mask, int g,
                                                       int m, int c, uint32_t (&x)[16]) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    if (kmask != 0u) {
        load_x_chunk<k_dep>(
            act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_warps, bool k_split, int kI = k_i, bool k_softcap = true>
__device__ __forceinline__ void store_up_tile(int warp, int lane, int g, int t, int tile, int m,
                                              uint64_t mask, const float (&d)[4],
                                              float (&red)[k_warps][32][4],
                                              float (&tile_out)[k_tile][k_max_m + 1],
                                              uint16_t* __restrict__ out,
                                              const float2* __restrict__ delta_gu = nullptr) {
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_warps; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
    tile_out[g][2 * t] = s[0];
    tile_out[g][2 * t + 1] = s[1];
    tile_out[g + 8][2 * t] = s[2];
    tile_out[g + 8][2 * t + 1] = s[3];
    __syncwarp();
    for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
        const int p = idx2 & 7;
        const int n = idx2 >> 3;
        uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
        if (kmask != 0u) {
            const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
            const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
            if (delta_gu == nullptr) {
                const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
                }
            } else {
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    const std::size_t oi =
                        (static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p;
                    const float2 dg = delta_gu[oi];
                    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate + dg.x, up + dg.y));
                }
            }
        }
    }
}

__device__ __forceinline__ float dot_bf16x2_16(const uint32_t (&a)[16],
                                               const uint32_t (&b)[16]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc = fmaf(bf16_lo_to_f32(a[i]), bf16_lo_to_f32(b[i]), acc);
        acc = fmaf(bf16_hi_to_f32(a[i]), bf16_hi_to_f32(b[i]), acc);
    }
    return acc;
}

__device__ __forceinline__ void decode_tree_ancestors(uint8_t mask, int mm, int& i1, int& i2,
                                                      int& i3) {
    uint32_t anc = static_cast<uint32_t>(mask) & ((1u << mm) - 1u);
    i1 = 2;
    i2 = 1;
    i3 = 0;
    if (anc != 0u) {
        const int p1 = 31 - __clz(anc);
        i1 = 3 + p1;
        anc ^= (1u << p1);
        if (anc != 0u) {
            const int p2 = 31 - __clz(anc);
            i2 = 3 + p2;
            anc ^= (1u << p2);
            i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
        } else {
            i2 = 2;
            i3 = 1;
        }
    }
}

template <int TileCols = k_tile, bool Tree = false, int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][TileCols],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist,
                                                    const uint8_t* __restrict__ tree_mask = nullptr,
                                                    int hidden_rt = kH) {
    const int hidden = kH > 0 ? kH : hidden_rt;
    const int col = static_cast<int>(threadIdx.x);
    if (col >= TileCols) return;
    const int ch = tile * TileCols + col;
    if constexpr (kH == 0) {
        if (ch >= hidden) return;
    }
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * hidden + ch] = sbuf[mm][col];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    if constexpr (Tree) {
        auto load_e = [&](int idx) -> float {
            return idx < 3 ? pdl_load_dep_f32(conv_state + static_cast<std::size_t>(idx) * hidden + ch)
                           : sbuf[idx - 3][col];
        };
#pragma unroll 1
        for (int mm = 0; mm < m; ++mm) {
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            decode_tree_ancestors(__ldg(tree_mask + mm), mm, i1, i2, i3);
            const float v0 = sbuf[mm][col];
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + hidden + ch);
    ext[2] = pdl_load_dep_f32(conv_state + static_cast<std::size_t>(2) * hidden + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][col] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) {
                conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = ext[mm + 3];
            }
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[static_cast<std::size_t>(j) * hidden + ch] = v;
    }
}

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

__device__ __forceinline__ void compact_unique_with_slot_map_warp0(
    const int32_t* __restrict__ idx, int nslots, int (&uexp)[k_topk * k_max_m],
    unsigned long long (&umask)[k_topk * k_max_m], uint8_t (&slot_u)[k_topk * k_max_m],
    int& nuniq) {
    const int lane = threadIdx.x & 31;
    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
    int u = 0;
    for (; remaining != 0ULL; ++u) {
        const int s = __ffsll(static_cast<long long>(remaining)) - 1;
        const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
        const uint64_t mask = slot_mask(e, lo, hi);
        remaining &= ~mask;
        if (lane == 0) {
            uexp[u] = e;
            umask[u] = mask;
        }
        if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
        if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
    }
    if (lane == 0) nuniq = u;
}

template <int k_groups = k_down_groups, int k_warps = k_down_warps>
__device__ __forceinline__ void reduce_down_par_tile(int warp, int lane, int g, int t, int base,
                                                     int u_count, const float (&d)[4],
                                                     float (&part)[k_warps][32][4],
                                                     float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
        const int pp = threadIdx.x >> 5;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_groups; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[pp * k_groups + j][lane][v];
        }
        float (&y)[k_tile][k_max_m] = ybuf[base + pp];
        y[g][2 * t] = round_bf16(s[0]);
        y[g][2 * t + 1] = round_bf16(s[1]);
        y[g + 8][2 * t] = round_bf16(s[2]);
        y[g + 8][2 * t + 1] = round_bf16(s[3]);
    }
    __syncthreads();
}

__device__ __forceinline__ void combine_ybuf_to_sbuf(
    int m, const float* __restrict__ wts, const uint8_t (&slot_u)[k_topk * k_max_m],
    const float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m], float (&sbuf)[k_max_m][k_tile]) {
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
}

template <int k_swarps = k_split_warps>
__device__ __forceinline__ void store_down_split_tile(int warp, int lane, int g, int t, int tile,
                                                      int slot, int m, const float (&d)[4],
                                                      float (&part)[k_swarps][32][4],
                                                      uint16_t* __restrict__ down_y) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_swarps; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
        }
        if (2 * t < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
        }
        if (2 * t + 1 < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
        }
    }
    __syncthreads();
}

template <bool Tree = false, int kH = k_h, int kExperts = k_experts>
__device__ __forceinline__ void finish_down_split(
    int tile, int m, int warp, int lane, int lo, int hi, const float* __restrict__ wts,
    const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
    float* __restrict__ conv_hist, const uint16_t* __restrict__ down_y,
    uint32_t* __restrict__ arrived, int (&first)[k_topk * k_max_m + kExperts],
    float (&sbuf)[k_max_m][k_tile], bool& last, const uint8_t* __restrict__ tree_mask = nullptr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < kExperts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[kExperts + lane] = first[lo];
        if (hi >= 0) first[kExperts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y =
                __ldcg(&down_y[down_y_offset(tile, first[kExperts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < kExperts / 4; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void load_wts_and_compact_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq, uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
    if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo);
}

template <int k_fmt>
struct FastWeights {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    float factor;
};

template <int k_fmt>
__device__ __forceinline__ void mma_fast_weights(const FastWeights<k_fmt>& fw,
                                                 const uint16_t* xrow, int c, float (&d)[4]) {
    uint32_t x[16];
    load_x_chunk_or_zero(xrow, c, x);
    mma_fast_chunks<k_fmt>(fw.r0, fw.r1, fw.factor, x, d);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, g == 0 ? x : nullptr, c, d);
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < D::k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            const std::size_t oi = static_cast<std::size_t>(u) * kI + tile * 8 + lane;
            if (delta_gu != nullptr) {
                const float2 dg = delta_gu[oi];
                gate += dg.x;
                up += dg.y;
            }
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        const bool on = g < m && (((umask[u] >> (8 * g)) & 0xFFu) != 0);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, umask[u], d,
                                                             red, tile_out, out, delta_gu);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
       …22977 tokens truncated…) {
        for (int ti = 0; ti < nt; ++ti) {
            const float dg = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wg, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) s_gate[warp][ti] = dg;
        }
    };
    auto eval_up_store = [&](const Sb256Raw4L<k_fmt>& wu, int col) {
        for (int ti = 0; ti < nt; ++ti) {
            const float du = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wu, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) {
                const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][ti], du));
                const int mi = tok_id[ti];
                uint32_t km = static_cast<uint32_t>(tok_km[ti]);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    eval_gate(r0);
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    eval_up_store(r1, col0);
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    eval_gate(r2);
    pdl_trigger();
    eval_up_store(r3, col0 + 1);
}
struct alignas(16) Q8Block {
    int32_t qs[8];
    float d;
    int32_t sum;
    int32_t pad[2];
};
static_assert(sizeof(Q8Block) == 48 && alignof(Q8Block) == 16);

template <int kCols, bool kNeedSum>
__global__ void __launch_bounds__(64, 8)
quantize_q8_1_global_kernel(const uint16_t* __restrict__ src, int rows, Q8Block* __restrict__ dst) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    for (int b = grp; b < k_blocks; b += 16) {
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        Q8Block* blk = dst + static_cast<std::size_t>(r) * k_blocks + b;
        blk->qs[2 * t + 0] = q0;
        blk->qs[2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) blk->sum = sq;
        }
        if (t == 0) blk->d = d;
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt>
struct Sb256Raw8L;

template <>
struct Sb256Raw8L<ExpertFormat::q4_k> {
    uint4 hdr;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q0;
    uint2 q1;
};

template <>
struct Sb256Raw8L<ExpertFormat::q5_k> {
    uint4 hdr_qh;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::q6_k> {
    uint32_t ql[4];
    uint32_t qh[2];
    uint32_t sc_d;
};

template <ExpertFormat k_fmt>
struct Sb256Dec8L;

template <>
struct Sb256Dec8L<ExpertFormat::q4_k> {
    uint4 ql;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::iq4_xs> {
    int32_t w0[4];
    int32_t w1[4];
    float dl0;
    float dl1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q5_k> {
    int32_t w0[4];
    int32_t w1[4];
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q6_k> {
    int32_t w[8];
    uint32_t sc0;
    uint32_t sc1;
    float d;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw8L<k_fmt> load_sb256_raw_8l(const uint8_t* row_ptr, int sb,
                                                               int l8, uint64_t pol) {
    Sb256Raw8L<k_fmt> raw{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int l16 = (sb << 3) | l8;
        raw.ql = l2::ld_stream_256b<E>(row_ptr + 16 * l16, pol);
        if (l16 < 2) raw.hdr = l2::ld_stream_256b<E>(row_ptr + 256 + 16 * l16, pol);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (l8 == 0) raw.hdr = l2::ld_stream_u2<E>(blk, pol);
        raw.q0 = l2::ld_stream_u2<E>(blk + 8 + 8 * l8, pol);
        raw.q1 = l2::ld_stream_u2<E>(blk + 72 + 8 * l8, pol);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        raw.ql = l2::ld_stream_256b<E>(blk + 48 + 16 * l8, pol);
        if (l8 < 3) raw.hdr_qh = l2::ld_stream_256b<E>(blk + 16 * l8, pol);
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
        raw.ql[0] = l2::ld_stream_u32<E>(p32 + 0 + l8, pol);
        raw.ql[1] = l2::ld_stream_u32<E>(p32 + 8 + l8, pol);
        raw.ql[2] = l2::ld_stream_u32<E>(p32 + 16 + l8, pol);
        raw.ql[3] = l2::ld_stream_u32<E>(p32 + 24 + l8, pol);
        raw.qh[0] = l2::ld_stream_u32<E>(p32 + 32 + l8, pol);
        raw.qh[1] = l2::ld_stream_u32<E>(p32 + 40 + l8, pol);
        if (l8 < 4) {
            raw.sc_d = l2::ld_stream_u32<E>(p32 + 48 + l8, pol);
        } else if (l8 == 4) {
            raw.sc_d = odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                           : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol));
        }
    }
    return raw;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ Sb256Dec8L<k_fmt> decode_sb256_8l(const Sb256Raw8L<k_fmt>& raw, int l8,
                                                             int sb_base, uint32_t hmask) {
    Sb256Dec8L<k_fmt> dec{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int hw_base = sb_base & ~15;
        const int sb = (sb_base >> 3) & 1;
        const int hdr_src = hw_base + (sb == 0 ? 0 : 9);
        uint4 hdr;
        hdr.x = __shfl_sync(hmask, raw.ql.x, hdr_src);
        hdr.y = __shfl_sync(hmask, raw.ql.y, hdr_src);
        hdr.z = __shfl_sync(hmask, raw.ql.z, hdr_src);
        hdr.w = __shfl_sync(hmask, raw.ql.w, hdr_src);
        const int ql_src = (sb == 0) ? (hw_base + 1 + l8)
                                     : (l8 < 6 ? (hw_base + 10 + l8) : (hw_base + l8 - 6));
        const uint4 q_a = make_uint4(__shfl_sync(hmask, raw.ql.x, ql_src),
                                     __shfl_sync(hmask, raw.ql.y, ql_src),
                                     __shfl_sync(hmask, raw.ql.z, ql_src),
                                     __shfl_sync(hmask, raw.ql.w, ql_src));
        const uint4 q_b = make_uint4(__shfl_sync(hmask, raw.hdr.x, ql_src),
                                     __shfl_sync(hmask, raw.hdr.y, ql_src),
                                     __shfl_sync(hmask, raw.hdr.z, ql_src),
                                     __shfl_sync(hmask, raw.hdr.w, ql_src));
        const bool from_tail = (sb == 1 && l8 >= 6);
        dec.ql = from_tail ? q_b : q_a;
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        uint2 hdr = raw.hdr;
        hdr.x = __shfl_sync(hmask, hdr.x, sb_base);
        hdr.y = __shfl_sync(hmask, hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t sh = hdr.x >> 16;
        const int ib0 = l8 >> 1;
        const int ib1 = ib0 + 4;
        const int ls0 = static_cast<int>(((hdr.y >> (4 * ib0)) & 0x0Fu) |
                                         (((sh >> (2 * ib0)) & 3u) << 4));
        const int ls1 = static_cast<int>(((hdr.y >> (4 * ib1)) & 0x0Fu) |
                                         (((sh >> (2 * ib1)) & 3u) << 4));
        dec.dl0 = d * static_cast<float>(ls0 - 32);
        dec.dl1 = d * static_cast<float>(ls1 - 32);
        dec.w0[0] = iq4nl_decode4_nibbles(raw.q0.x & 0x0F0F0F0Fu);
        dec.w0[1] = iq4nl_decode4_nibbles(raw.q0.y & 0x0F0F0F0Fu);
        dec.w0[2] = iq4nl_decode4_nibbles((raw.q0.x >> 4) & 0x0F0F0F0Fu);
        dec.w0[3] = iq4nl_decode4_nibbles((raw.q0.y >> 4) & 0x0F0F0F0Fu);
        dec.w1[0] = iq4nl_decode4_nibbles(raw.q1.x & 0x0F0F0F0Fu);
        dec.w1[1] = iq4nl_decode4_nibbles(raw.q1.y & 0x0F0F0F0Fu);
        dec.w1[2] = iq4nl_decode4_nibbles((raw.q1.x >> 4) & 0x0F0F0F0Fu);
        dec.w1[3] = iq4nl_decode4_nibbles((raw.q1.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint4 hdr = make_uint4(__shfl_sync(hmask, raw.hdr_qh.x, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.y, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.z, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.w, sb_base));
        const int qh_src = sb_base + 1 + (l8 & 1);
        const uint32_t qh[4] = {__shfl_sync(hmask, raw.hdr_qh.x, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.y, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.z, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.w, qh_src)};
        const uint32_t ql[4] = {raw.ql.x, raw.ql.y, raw.ql.z, raw.ql.w};
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dec.w0[j] = static_cast<int32_t>((ql[j] & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g));
            dec.w1[j] =
                static_cast<int32_t>(((ql[j] >> 4) & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g + 1));
        }
    } else {
        const bool odd = ((sb_base >> 3) & 1) != 0;
        uint32_t u[6] = {raw.ql[0], raw.ql[1], raw.ql[2], raw.ql[3], raw.qh[0], raw.qh[1]};
        const uint32_t sc0_l0 = __shfl_sync(hmask, raw.sc_d, sb_base);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const uint32_t next_l = __shfl_down_sync(hmask, u[k], 1);
            const uint32_t next_0 = (k < 5) ? __shfl_sync(hmask, u[k + 1], sb_base) : sc0_l0;
            u[k] = odd ? prmt(u[k], (l8 == 7) ? next_0 : next_l, 0x5432u) : u[k];
        }
        const uint32_t sc_next = __shfl_down_sync(hmask, raw.sc_d, 1);
        const uint32_t sc_a = odd ? prmt(raw.sc_d, sc_next, 0x5432u) : raw.sc_d;
        const uint32_t d_w = __shfl_sync(hmask, raw.sc_d, sb_base + 4);
        dec.d = quant_f16_to_f32(static_cast<uint16_t>(odd ? (d_w >> 16) : (d_w & 0xFFFFu)));
        const uint32_t sw0 = __shfl_sync(hmask, sc_a, sb_base + 0);
        const uint32_t sw1 = __shfl_sync(hmask, sc_a, sb_base + 1);
        const uint32_t sw2 = __shfl_sync(hmask, sc_a, sb_base + 2);
        const uint32_t sw3 = __shfl_sync(hmask, sc_a, sb_base + 3);
        const uint32_t sel = (l8 < 4) ? 0x6420u : 0x7531u;
        dec.sc0 = prmt(sw0, sw1, sel);
        dec.sc1 = prmt(sw2, sw3, sel);
        dec.w[0] = static_cast<int32_t>(q6_sub32_u32((u[0] & 0x0F0F0F0Fu) | ((u[4] << 4) & 0x30303030u)));
        dec.w[1] = static_cast<int32_t>(q6_sub32_u32((u[1] & 0x0F0F0F0Fu) | ((u[4] << 2) & 0x30303030u)));
        dec.w[2] = static_cast<int32_t>(q6_sub32_u32(((u[0] >> 4) & 0x0F0F0F0Fu) | (u[4] & 0x30303030u)));
        dec.w[3] = static_cast<int32_t>(q6_sub32_u32(((u[1] >> 4) & 0x0F0F0F0Fu) | ((u[4] >> 2) & 0x30303030u)));
        dec.w[4] = static_cast<int32_t>(q6_sub32_u32((u[2] & 0x0F0F0F0Fu) | ((u[5] << 4) & 0x30303030u)));
        dec.w[5] = static_cast<int32_t>(q6_sub32_u32((u[3] & 0x0F0F0F0Fu) | ((u[5] << 2) & 0x30303030u)));
        dec.w[6] = static_cast<int32_t>(q6_sub32_u32(((u[2] >> 4) & 0x0F0F0F0Fu) | (u[5] & 0x30303030u)));
        dec.w[7] = static_cast<int32_t>(q6_sub32_u32(((u[3] >> 4) & 0x0F0F0F0Fu) | ((u[5] >> 2) & 0x30303030u)));
    }
    return dec;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_8l_smem(
    const Sb256Dec8L<k_fmt>& dec, int sb, int l8, const int32_t (&x_qs)[kBlocks][8],
    const float (&x_d)[kBlocks], const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][woff + j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        int s0 = __dp4a(dec.w0[0], x_qs[b0][h + 0], 0);
        s0 = __dp4a(dec.w0[1], x_qs[b0][h + 1], s0);
        s0 = __dp4a(dec.w0[2], x_qs[b0][h + 4], s0);
        s0 = __dp4a(dec.w0[3], x_qs[b0][h + 5], s0);
        int s1 = __dp4a(dec.w1[0], x_qs[b1][h + 0], 0);
        s1 = __dp4a(dec.w1[1], x_qs[b1][h + 1], s1);
        s1 = __dp4a(dec.w1[2], x_qs[b1][h + 4], s1);
        s1 = __dp4a(dec.w1[3], x_qs[b1][h + 5], s1);
        return fmaf(dec.dl0 * x_d[b0], static_cast<float>(s0),
                    (dec.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], x_qs[b0][woff + j], s0);
            s1 = __dp4a(dec.w1[j], x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        (void)x_sum;
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int b = sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], x_qs[b][l8], 0);
            acc = fmaf(dec.d * x_d[b], static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_sb256_8l_global(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                     const Q8Block* __restrict__ qrow) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), static_cast<int32_t>(xv0[j]), s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu),
                        static_cast<int32_t>(xv1[j]), s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0a = load_ro_u4(qb0->qs + 0);
        const uint4 x0b = load_ro_u4(qb0->qs + 4);
        const uint4 x1a = load_ro_u4(qb1->qs + 0);
        const uint4 x1b = load_ro_u4(qb1->qs + 4);
        int s0 = __dp4a(dec.w0[0], static_cast<int32_t>(h == 0 ? x0a.x : x0a.z), 0);
        s0 = __dp4a(dec.w0[1], static_cast<int32_t>(h == 0 ? x0a.y : x0a.w), s0);
        s0 = __dp4a(dec.w0[2], static_cast<int32_t>(h == 0 ? x0b.x : x0b.z), s0);
        s0 = __dp4a(dec.w0[3], static_cast<int32_t>(h == 0 ? x0b.y : x0b.w), s0);
        int s1 = __dp4a(dec.w1[0], static_cast<int32_t>(h == 0 ? x1a.x : x1a.z), 0);
        s1 = __dp4a(dec.w1[1], static_cast<int32_t>(h == 0 ? x1a.y : x1a.w), s1);
        s1 = __dp4a(dec.w1[2], static_cast<int32_t>(h == 0 ? x1b.x : x1b.z), s1);
        s1 = __dp4a(dec.w1[3], static_cast<int32_t>(h == 0 ? x1b.y : x1b.w), s1);
        return fmaf(dec.dl0 * load_ro_f32(&qb0->d), static_cast<float>(s0),
                    (dec.dl1 * load_ro_f32(&qb1->d)) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const int32_t xv0[4] = {static_cast<int32_t>(x0.x), static_cast<int32_t>(x0.y),
                                static_cast<int32_t>(x0.z), static_cast<int32_t>(x0.w)};
        const int32_t xv1[4] = {static_cast<int32_t>(x1.x), static_cast<int32_t>(x1.y),
                                static_cast<int32_t>(x1.z), static_cast<int32_t>(x1.w)};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], xv0[j], s0);
            s1 = __dp4a(dec.w1[j], xv1[j], s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const Q8Block* qb = qrow + sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], load_ro_i32(qb->qs + l8), 0);
            acc = fmaf(dec.d * load_ro_f32(&qb->d), static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

__device__ __forceinline__ float dot_q4k_8l_bf16(const Sb256Dec8L<ExpertFormat::q4_k>& dec,
                                                 int sb, int l8, const uint16_t* __restrict__ act_row) {
    const int g = l8 >> 1;
    const int h = l8 & 1;
    const int col0 = sb * 256 + g * 64 + h * 16;
    const int col1 = col0 + 32;
    const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
    const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
    __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
    auto accum_pair = [&](uint32_t qword, uint32_t ax0, uint32_t ax1, uint32_t bx0, uint32_t bx1) {
        const uint32_t lo = qword & 0x0F0F0F0Fu;
        const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
        const uint32_t wl0_u = prmt(lo, 0x00000043u, 0x4140u);
        const uint32_t wl1_u = prmt(lo, 0x00000043u, 0x4342u);
        const uint32_t wh0_u = prmt(hi, 0x00000043u, 0x4140u);
        const uint32_t wh1_u = prmt(hi, 0x00000043u, 0x4342u);
        const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
        const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
        const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
        const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
        sx0 = __hadd2(sx0, __hadd2(a0, a1));
        s0 = __hfma2(wl0, a0, s0);
        s0 = __hfma2(wl1, a1, s0);
        sx1 = __hadd2(sx1, __hadd2(b0, b1));
        s1 = __hfma2(wh0, b0, s1);
        s1 = __hfma2(wh1, b1, s1);
    };
    {
        const uint4 x0a = load_ro_u4(act_row + col0);
        const uint4 x1a = load_ro_u4(act_row + col1);
        accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y);
        accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w);
    }
    {
        const uint4 x0b = load_ro_u4(act_row + col0 + 8);
        const uint4 x1b = load_ro_u4(act_row + col1 + 8);
        accum_pair(qv[2], x0b.x, x0b.y, x1b.x, x1b.y);
        accum_pair(qv[3], x0b.z, x0b.w, x1b.z, x1b.w);
    }
    const float2 fs0 = __bfloat1622float2(s0);
    const float2 fs1 = __bfloat1622float2(s1);
    const float2 fx0 = __bfloat1622float2(sx0);
    const float2 fx1 = __bfloat1622float2(sx1);
    return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
           fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(64, 16)
moe_down_q4k_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 2;
    constexpr std::size_t k_rb = expert_row_bytes(ExpertFormat::q4_k, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int row_i = static_cast<int>(blockIdx.x) * k_rows + warp;
    const std::size_t row_off = static_cast<std::size_t>(row_i);
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    Sb256Raw8L<ExpertFormat::q4_k> nxt = load_slot(hw);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Raw8L<ExpertFormat::q4_k> cur = nxt;
        if (step + 1 < 4) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<ExpertFormat::q4_k>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_kquant_8l_bf16(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                    const uint16_t* __restrict__ act_row) {
    if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int col0 = sb * 256 + g * 64 + h * 16;
        const int col1 = col0 + 32;
        const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
        __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
        auto accum_pair = [&](uint32_t w0, uint32_t w1, uint32_t ax0, uint32_t ax1, uint32_t bx0,
                              uint32_t bx1) {
            const uint32_t wl0_u = prmt(w0, 0x00000043u, 0x4140u);
            const uint32_t wl1_u = prmt(w0, 0x00000043u, 0x4342u);
            const uint32_t wh0_u = prmt(w1, 0x00000043u, 0x4140u);
            const uint32_t wh1_u = prmt(w1, 0x00000043u, 0x4342u);
            const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
            const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
            const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
            const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
            const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
            const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
            sx0 = __hadd2(sx0, __hadd2(a0, a1));
            s0 = __hfma2(wl0, a0, s0);
            s0 = __hfma2(wl1, a1, s0);
            sx1 = __hadd2(sx1, __hadd2(b0, b1));
            s1 = __hfma2(wh0, b0, s1);
            s1 = __hfma2(wh1, b1, s1);
        };
        {
            const uint4 x0a = load_ro_u4(act_row + col0);
            const uint4 x1a = load_ro_u4(act_row + col1);
            accum_pair(static_cast<uint32_t>(dec.w0[0]), static_cast<uint32_t>(dec.w1[0]), x0a.x,
                       x0a.y, x1a.x, x1a.y);
            accum_pair(static_cast<uint32_t>(dec.w0[1]), static_cast<uint32_t>(dec.w1[1]), x0a.z,
                       x0a.w, x1a.z, x1a.w);
        }
        {
            const uint4 x0b = load_ro_u4(act_row + col0 + 8);
            const uint4 x1b = load_ro_u4(act_row + col1 + 8);
            accum_pair(static_cast<uint32_t>(dec.w0[2]), static_cast<uint32_t>(dec.w1[2]), x0b.x,
                       x0b.y, x1b.x, x1b.y);
            accum_pair(static_cast<uint32_t>(dec.w0[3]), static_cast<uint32_t>(dec.w1[3]), x0b.z,
                       x0b.w, x1b.z, x1b.w);
        }
        const float2 fs0 = __bfloat1622float2(s0);
        const float2 fs1 = __bfloat1622float2(s1);
        const float2 fx0 = __bfloat1622float2(sx0);
        const float2 fx1 = __bfloat1622float2(sx1);
        return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
               fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
    } else {
        const __nv_bfloat162 k160 = __float2bfloat162_rn(160.0f);
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const uint2 x = __ldg(reinterpret_cast<const uint2*>(act_row + sb * 256 + sub * 32 +
                                                                 l8 * 4));
            const uint32_t u_raw = (static_cast<uint32_t>(dec.w[sub]) ^ 0x80808080u) - 0x60606060u;
            const uint32_t w0_u = prmt(u_raw, 0x00000043u, 0x4140u);
            const uint32_t w1_u = prmt(u_raw, 0x00000043u, 0x4342u);
            const __nv_bfloat162 w0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w0_u), k160);
            const __nv_bfloat162 w1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w1_u), k160);
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
            const float2 f = __bfloat1622float2(__hfma2(w1, x1, __hmul2(w0, x0)));
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const float sc =
                static_cast<float>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            acc = fmaf(dec.d * sc, f.x + f.y, acc);
        }
        return acc;
    }
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(64, 12)
moe_down_kquant_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 2;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int row_i = static_cast<int>(blockIdx.x) * k_rows + warp;
    const std::size_t row_off = static_cast<std::size_t>(row_i);
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    Sb256Raw8L<k_fmt> nxt = load_slot(hw);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (step + 1 < 4) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot =
            dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_down_q4k_multi_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 int m, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist,
                                 const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(ExpertFormat::q4_k, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    Sb256Raw8L<ExpertFormat::q4_k> nxt{};
    if (hw < u_count) nxt = load_u(hw);

#pragma unroll 1
    for (int u = hw; u < u_count; u += 2) {
        const Sb256Raw8L<ExpertFormat::q4_k> cur = nxt;
        if (u + 2 < u_count) nxt = load_u(u + 2);
        const auto dec = decode_sb256_8l<ExpertFormat::q4_k>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(sl) * kI);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
            if (lane == 0 && mi < m) {
                out[static_cast<std::size_t>(mi) * kH + row_off] = round_bf16(acc[mi]);
            }
        }
        return;
    }
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0 && mi < m) sbuf[mi][warp] = round_bf16(acc[mi]);
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_q8_m1_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_topk, k_blocks> q_sum;
    __shared__ float s_wts[k_topk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t pol = l2::policy<E>();

    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    Sb256Raw8L<k_fmt> pref[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        pref[step] = load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    }

    pdl_wait();
    if (tid < k_topk) {
        s_wts[tid] = load_ro_f32(wts + tid);
    }
    quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(pref[step], l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(
            dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(s_wts[slot], round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_multi_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_in_blk = warp & 3;
    const int wgrp = warp >> 2;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + r_in_blk;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int u0 = wgrp * 2 + hw;
    Sb256Raw8L<k_fmt> nxt{};
    if (u0 < u_count) nxt = load_u(u0);

#pragma unroll 1
    for (int u = u0; u < u_count; u += 4) {
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (u + 4 < u_count) nxt = load_u(u + 4);
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_8l_global<k_fmt>(
                    dec, sb, l8, q_act + static_cast<std::size_t>(sl) * k_blocks);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0) wred[wgrp][mi][r_in_blk] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (threadIdx.x < k_rows * m) {
            const int r = static_cast<int>(threadIdx.x) & 3;
            const int mi = static_cast<int>(threadIdx.x) >> 2;
            out[static_cast<std::size_t>(mi) * kH + static_cast<std::size_t>(tile) * k_rows + r] =
                round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
        }
        return;
    }
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & 3;
        const int mi = static_cast<int>(threadIdx.x) >> 2;
        sbuf[mi][r] = round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 1)
moe_down_q8_multi_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_max_slots][k_blocks][8];
    __shared__ float q_d[k_max_slots][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_slots, k_blocks> q_sum;
    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float pbuf[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_grp = warp & 1;
    const int p = warp >> 1;
    const int r_in_w = lane >> 3;
    const int sb = (lane >> 2) & 1;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int b0 = sb * 8 + 2 * g;
    const int b1 = b0 + 1;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, q_qs, q_d, q_sum);
    __syncthreads();

    const int u_count = nuniq;
    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

#pragma unroll 1
    for (int u = p; u < u_count; u += 2) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row = static_cast<std::size_t>(e) * kH +
                                static_cast<std::size_t>(tile) * k_rows + r_grp * 4 + r_in_w;
        const Sb256Lane<k_fmt> wl = load_sb256_lane<k_fmt, E>(w + row * k_rb, sb, g, sb_base, pol);
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(
                    wl, b0, b1, q_qs[sl], q_d[sl], q_sum.v[k_need_sum ? sl : 0]);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    if ((lane & 7) == 0) {
        const int r = r_grp * 4 + r_in_w;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) pbuf[p][mi][r] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & (k_rows - 1);
        const int mi = static_cast<int>(threadIdx.x) >> 3;
        sbuf[mi][r] = round_bf16(__fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_softcap>
inline void launch_up_fast_impl(const uint16_t* x, int m, const int32_t* idx, const Expert& expert,
                                uint16_t* out, const LaunchPolicy& policy, bool split,
                                bool evict_first, bool enable_pdl, cudaStream_t stream,
                                const float2* delta_gu) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int gy =
        m == 1 ? k_topk
               : std::min(m * k_topk, k_fmt == 0 ? (policy.sms >= 100 ? 48 : 24) : 16);
    const dim3 grid(2 * kI / k_tile, gy);
    dispatch_bool(split, [&](auto split_c) {
        dispatch_evict(evict_first, [&](auto evict_c) {
            if constexpr (kH == 2304 && kI == 1152 && kExperts == 128) {
                if (m == 1 && !std::decay_t<decltype(split_c)>::value) {
                    const int grid_x = pick_persistent_grid(k_topk * kI, k_topk, sms, 4);
                    if constexpr (k_fmt == 0) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_m1_stream_nvfp4_interleaved_kernel<
                                2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, wf, out,
                            delta_gu));
                    } else {
                        CUDA_CHECK(pdl_launch(
                            moe_up_m1_stream_mxfp8_interleaved_kernel<
                                2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, out,
                            delta_gu));
                    }
                    return;
                }
                if constexpr (k_fmt == 1 && !std::decay_t<decltype(split_c)>::value) {
                    if (m > 1 && m <= 6) {
                        const int grid_x = sms * 8;
                        CUDA_CHECK(pdl_launch(
                            moe_up_multi_stream_mxfp8_interleaved_kernel<
                                2304, 1152, 128, k_softcap,
                                std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, m, out,
                            delta_gu));
                        return;
                    }
                }
                if constexpr (k_fmt == 0) {
                    if (m > 1) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_compact_w9_kernel<2304, 1152, 128, 0,
                                                     std::decay_t<decltype(split_c)>::value,
                                                     k_softcap,
                                                     std::decay_t<decltype(evict_c)>::value>,
                            grid, dim3(D::k_split_warps * 32), 0, stream, enable_pdl, x, idx, w, ws,
                            wf, m, out, delta_gu));
                        return;
                    }
                }
            }
            dispatch_bool(m == 1, [&](auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(m1_c)>::value, k_softcap,
                                          std::decay_t<decltype(evict_c)>::value>,
                    grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                    out, delta_gu));
            });
        });
    });
}

template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
inline void launch_down_fast_impl(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                                  const Expert& expert, const float* conv_w, float* conv_state,
                                  float* out, float* conv_hist, const uint8_t* tree_mask,
                                  const Workspace& ws, const LaunchPolicy& policy, bool evict_first,
                                  bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool use_pipe = (policy.sms > 0 && policy.sms < 100) || (policy.cc >= 100);
                dispatch_bool(use_pipe, [&](auto pipe_c) {
                    dispatch_bool(has_high_tail(kH, 4, policy.sms), [&](auto split_c) {
                        constexpr int k_rows = std::decay_t<decltype(split_c)>::value ? 2 : 4;
                        CUDA_CHECK(pdl_launch(
                            moe_down_m1_stream_nvfp4_kernel<kH, kI, k_rows,
                                                            std::decay_t<decltype(evict_c)>::value,
                                                            std::decay_t<decltype(pipe_c)>::value>,
                            dim3(kH / k_rows), dim3(k_rows == 4 ? 128 : 64), 0, stream, enable_pdl,
                            act, idx, wts, w, sc, wf, conv_w, conv_state, out, conv_hist));
                    });
                });
            } else if constexpr (kI == 1152) {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1) {
            if (m <= 2) {
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_stream_mxfp8_kernel<2304, 1152, 128,
                                                       std::decay_t<decltype(evict_c)>::value,
                                                       Tree>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, m, conv_w,
                    conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
            const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
            CUDA_CHECK(pdl_launch(
                moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                         std::decay_t<decltype(streamk_c)>::value,
                                         std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc, wf,
                m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
        };

        if (policy.sms > 0) {
            const bool want_streamk = (policy.sms >= 100) || (m >= 5);
            if (want_streamk) {
                const int grid_n = std::max(D::k_down_tiles + 1, 2 * policy.sms);
                const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                const std::size_t need_scratch_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) *
                    static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                    static_cast<std::size_t>(k_tile) * sizeof(float);
                const std::size_t need_counter_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                if (ws.scratch != nullptr && ws.counters != nullptr &&
                    ws.scratch_bytes >= need_scratch_bytes &&
                    ws.counter_bytes >= need_counter_bytes) {
                    launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                              ws.counters, max_sharers);
                    return;
                }
            }
            if constexpr (k_fmt == 0) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0,
                                                   std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            } else {
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
            }
            return;
        }
        CUDA_CHECK(pdl_launch(
            moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(evict_c)>::value, Tree>,
            dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
            wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
    });
}

#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream,
             const float2* delta_gu = nullptr);

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, bool evict_first, bool enable_pdl, const Shape& shape,
               cudaStream_t stream);
#endif

}  // namespace seppia::kernels::moe::detail
