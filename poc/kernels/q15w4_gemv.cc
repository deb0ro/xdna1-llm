// GEMV-tile kernels of the W4A8 Qwen2.5-1.5B engine (designs/q15w4_engine.py).
//
// Projections: int4 weights (8-row blocks x 1536 columns, BF16 scale per row
// and 128-column group) times int8 activations quantized on the tile per
// 128-column group, on the native int8 x int4 MAC (see w4a8_gemv.cc); FP32
// scaling with two-part BF16 products (q_fast.h). RMSNorm and the residual
// stream keep the FP32-emulated arithmetic of q15_gemv.cc. SiLU is FP32 to
// ~1e-5 through q_fast.h (-DW4_SILU_LUT: the BF16 tanh lookup table, whose
// absolute error of ~3e-3 in the sigmoid hurts Qwen2.5-3B).
#ifdef W4_SILU_LUT
#include <lut_based_ops.h>
#include <lut_based_ops.cpp>
#endif

#include "q15_common.h"
#include "q_fast.h"

static constexpr int W4_K = Q_HIDDEN;      // columns per weight block
static constexpr int W4_G = 128;
static constexpr int W4_NG = W4_K / W4_G;  // 12 groups per block
static constexpr int W4_BROWS = 8;         // rows per weight block

using w4_mmul = aie::mmul<4, 16, 8, int8, int4, acc32>;

// Activation precision. Default: int8 per 128-group (max/127). W4_A16: 15-bit
// values q = 256 h + l (h in [-64, 64], l in [-128, 127]) with h and l as rows
// 0 and 1 of the int8 x int4 MAC's A matrix (rows 1-3 were unused), so the
// dot is 256 C[0] + C[1] for the same MAC count; per 16 values the buffer
// holds h[16] then l[16] (W4_XB bytes per value).
#ifdef W4_A16
static constexpr int W4_XB = 2;
static constexpr float W4_QMAX = 16383.0f;
#else
static constexpr int W4_XB = 1;
static constexpr float W4_QMAX = 127.0f;
#endif

static __attribute__((noinline)) void g_copy(const bfloat16 *__restrict src,
                                             bfloat16 *__restrict dst, int n) {
  int i = 0;
#pragma clang loop unroll(disable)
  for (; i + 32 <= n; i += 32)
    aie::store_v(dst + i, aie::load_v<32>(src + i));
  if (i < n)  // n: a multiple of 16
    aie::store_v(dst + i, aie::load_v<16>(src + i));
}

// x -> int8 per 128-value group (round to nearest even, saturating) and the
// group's FP32 scale max|x|/127, stored as two BF16 parts (hi at
// sxp[g*8..g*8+8), mid at sxp[(groups+g)*8..]), each repeated for the 8 rows
// of a weight block so that w4_dot8 loads two groups' scales as one vector.
static __attribute__((noinline)) void w4_quant(const bfloat16 *__restrict x,
                                               int8 *__restrict xq, bfloat16 *__restrict sxp,
                                               int groups, int layout_groups) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
#pragma clang loop unroll(disable)
  for (int g = 0; g < groups; ++g) {
    const bfloat16 *xg = x + g * W4_G;
    aie::vector<bfloat16, 32> m = aie::abs(aie::load_v<32>(xg));
#pragma clang loop unroll(disable)
    for (int i = 32; i < W4_G; i += 32)
      m = aie::max(m, aie::abs(aie::load_v<32>(xg + i)));
    float mx = static_cast<float>(aie::reduce_max(m));
    if (!(mx > 0.0f))
      mx = 1.0f;
#ifdef Q_NO_SOFT_DIV
    // 127 / mx on the vector unit: a scalar division would link the 1.2 KB
    // soft-float divider (3B with the FP32 SiLU does not fit otherwise).
    const emu_f32 inv = emu_mul_ff(emu_reciprocal(emu_splat(mx)), emu_splat(W4_QMAX));
    const f_split s = f_split2(emu_splat(mx * (1.0f / W4_QMAX)));
#else
    const emu_f32 inv = emu_splat(W4_QMAX / mx);
    const f_split s = f_split2(emu_splat(mx / W4_QMAX));
#endif
    aie::store_v(sxp + g * W4_BROWS, s.hi.template extract<8>(0));
    aie::store_v(sxp + (layout_groups + g) * W4_BROWS, s.mid.template extract<8>(0));
#pragma clang loop unroll(disable)
    for (int i = 0; i < W4_G; i += 16) {
      const aie::vector<int32, 16> v = aie::to_fixed<int32>(emu_mul_fb(inv, aie::load_v<16>(xg + i)), 0);
#ifdef W4_A16
      const aie::vector<int32, 16> h =
          aie::downshift(aie::add(v, aie::broadcast<int32, 16>(128)), 8);
      aie::accum<acc32, 16> qh, ql;
      qh.from_vector(h, 0);
      ql.from_vector(aie::sub(v, aie::upshift(h, 8)), 0);
      aie::store_v(xq + (g * W4_G + i) * 2, qh.template to_vector<int8>(0));
      aie::store_v(xq + (g * W4_G + i) * 2 + 16, ql.template to_vector<int8>(0));
#else
      aie::accum<acc32, 16> q;
      q.from_vector(v, 0);
      aie::store_v(xq + g * W4_G + i, q.template to_vector<int8>(0));
#endif
    }
  }
}

// int32 dots of the 8 rows of one 128-column group (row 0 of the 4x8 MAC
// result; the token is row 0 of A).
static inline aie::vector<int32, 8> w4_group(const int8 *__restrict wq,
                                             const int8 *__restrict xg) {
  aie::vector<int8, 64> a = aie::zeros<int8, 64>();
  a.insert(0, aie::load_v<16 * W4_XB>(xg));
  w4_mmul acc;
  acc.mul(a, aie::load_v<64>(wq).template cast_to<int4>());
#ifndef W4_MAC_REPEAT  // profiling: repeat the MACs to measure the compute headroom
#define W4_MAC_REPEAT 1
#endif
#pragma clang loop unroll(disable)
  for (int r = 0; r < W4_MAC_REPEAT; ++r)
#pragma clang loop unroll(disable)
  for (int c = (r ? 0 : 1); c < W4_G / 16; ++c) {
    a.insert(0, aie::load_v<16 * W4_XB>(xg + c * 16 * W4_XB));
    acc.mac(a, aie::load_v<64>(wq + c * 64).template cast_to<int4>());
  }
#ifdef W4_A16
  const aie::vector<int32, 32> r = acc.template to_vector<int32>();
  return aie::add(aie::upshift(r.template extract<8>(0), 8), r.template extract<8>(1));
#else
  return acc.template to_vector<int32>().template extract<8>(0);
#endif
}

// FP32 results of one 8-row block of `groups` (even) 128-column groups, in
// lanes 0-7; the block's BF16 scales [group][row] follow its groups * 512
// bytes of int4 weights. Two groups are scaled per 16-lane vector: dot * sx
// and then * the weight scale, each as a two-part BF16 product (relative
// error ~2^-16) accumulated in FP32.
static __attribute__((noinline)) emu_f32 w4_dot8(const int8 *__restrict block,
                                                 const int8 *__restrict xq,
                                                 const bfloat16 *__restrict sx_hi,
                                                 const bfloat16 *__restrict sx_mid, int groups) {
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + groups * (W4_BROWS * W4_G / 2));
  aie::accum<accfloat, 16> total = aie::zeros<accfloat, 16>();
#ifdef W4_NOGEMV  // profiling: stream the weights, skip the arithmetic
  return total.template to_vector<float>();
#endif
#pragma clang loop unroll(disable)
  for (int g = 0; g < groups; g += 2) {
    const int8 *wq = block + g * (W4_BROWS * W4_G / 2);
    const aie::vector<int32, 8> d0 = w4_group(wq, xq + g * W4_G * W4_XB);
    const aie::vector<int32, 8> d1 = w4_group(wq + W4_BROWS * W4_G / 2, xq + (g + 1) * W4_G * W4_XB);
    const f_split d = f_split2(aie::to_float(aie::concat(d0, d1), 0));
    const emu_bf16 sh = aie::load_v<16>(sx_hi + g * W4_BROWS);
    aie::accum<accfloat, 16> u = aie::mul(d.hi, sh);
    u = aie::mac(u, d.hi, aie::load_v<16>(sx_mid + g * W4_BROWS));
    u = aie::mac(u, d.mid, sh);
    const f_split us = f_split2(u.template to_vector<float>());
    const emu_bf16 w = aie::load_v<16>(sw + g * W4_BROWS);
    total = aie::mac(total, us.hi, w);
    total = aie::mac(total, us.mid, w);
  }
  const emu_f32 t = total.template to_vector<float>();
  const aie::vector<float, 8> rows = aie::add(t.template extract<8>(0), t.template extract<8>(1));
  return aie::concat(rows, rows);
}

extern "C" {

void g_load_hidden(const bfloat16 *__restrict broadcast, bfloat16 *__restrict hidden) {
  g_copy(broadcast, hidden, Q_HIDDEN);
}

void g_norm_params(const bfloat16 *__restrict hidden, const bfloat16 *__restrict params,
                   bfloat16 *__restrict output) {
  q_rmsnorm(hidden, params, output);
}

void g_norm_local(const bfloat16 *__restrict hidden, const bfloat16 *__restrict gamma,
                  bfloat16 *__restrict output) {
  q_rmsnorm(hidden, gamma, output);
}

void g_save_gamma(const bfloat16 *__restrict params, bfloat16 *__restrict gamma_post) {
  g_copy(params + Q_HIDDEN, gamma_post, Q_HIDDEN);
}

void g_save_bias(const bfloat16 *__restrict params, float *__restrict bias_f32) {
  g_copy(params, reinterpret_cast<bfloat16 *>(bias_f32), 2 * Q_QKV_ROWS);
}

static constexpr int W4_VG = Q_VECTOR_PAD / W4_G;  // groups of the quantized MLP activation
static constexpr int W4_VG_REAL = Q_VECTOR / W4_G;  // of which carry the broadcast

// Quantize the tile's hidden-size activation, or the MLP broadcast. The scale
// buffers hold 16 BF16 per group (see w4_quant).
void w4_quant_h(const bfloat16 *__restrict x, int8 *__restrict xq, float *__restrict sx) {
  w4_quant(x, xq, reinterpret_cast<bfloat16 *>(sx), W4_NG, W4_NG);
}

void w4_quant_v(const bfloat16 *__restrict x, int8 *__restrict xq, float *__restrict sx) {
  bfloat16 *s = reinterpret_cast<bfloat16 *>(sx);
  w4_quant(x, xq, s, W4_VG_REAL, W4_VG);
  // padding groups (down-projection chunk tail): zero values and scales
#pragma clang loop unroll(disable)
  for (int i = W4_VG_REAL * W4_G * W4_XB; i < W4_VG * W4_G * W4_XB; i += 64)
    aie::store_v(xq + i, aie::zeros<int8, 64>());
#pragma clang loop unroll(disable)
  for (int g = W4_VG_REAL; g < W4_VG; ++g) {
    aie::store_v(s + g * W4_BROWS, aie::zeros<bfloat16, 8>());
    aie::store_v(s + (W4_VG + g) * W4_BROWS, aie::zeros<bfloat16, 8>());
  }
}

static inline emu_f32 w4_dot_h(const int8 *block, const int8 *xq, const float *sx) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx);
  return w4_dot8(block, xq, s, s + W4_NG * W4_BROWS, W4_NG);
}

// 8 projection rows -> BF16 at out[offset..offset+8).
void w4_rows(const int8 *__restrict block, const int8 *__restrict xq,
             const float *__restrict sx, bfloat16 *__restrict out, int32_t offset) {
  const aie::vector<bfloat16, 16> r = emu_round(w4_dot_h(block, xq, sx));
  aie::store_v(out + offset, r.template extract<8>(0));
}

void w4_rows_group(const int8 *__restrict block, const int8 *__restrict xq,
                   const float *__restrict sx, bfloat16 *__restrict out, int32_t offset) {
  const aie::vector<bfloat16, 16> r = emu_round(w4_dot_h(block, xq, sx));
  aie::store_v(out + offset, r.template extract<8>(0));
}

// Down projection: 8 rows x one 1536-column third of an MLP half's quantized
// activation, accumulated in FP32 into rows[offset..offset+8).
#ifndef W4_DOWN16
void w4_down(const int8 *__restrict block, const int8 *__restrict xq,
             const float *__restrict sx, float *__restrict rows, int32_t offset,
             int32_t chunk, int32_t accumulate) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx) + chunk * W4_NG * W4_BROWS;
  const emu_f32 part = w4_dot8(block, xq + chunk * W4_K * W4_XB, s, s + W4_VG * W4_BROWS, W4_NG);
  aie::vector<float, 8> prev = aie::zeros<float, 8>();
  if (accumulate)  // every contribution but the first (half 0, chunk 0)
    prev = aie::load_v<8>(rows + offset);
  aie::store_v(rows + offset, aie::add(prev, part.template extract<8>(0)));
}
#else
// Qwen2.5-3B: a down block is two 8-row x (K/2)-column sub-blocks (rows
// offset..+8 and offset+8..+16), for a 3072-slot MLP part in three chunks.
void w4_down(const int8 *__restrict block, const int8 *__restrict xq,
             const float *__restrict sx, float *__restrict rows, int32_t offset,
             int32_t chunk, int32_t accumulate) {
  constexpr int half_groups = W4_NG / 2;
  constexpr int sub_bytes = W4_BROWS * W4_K / 4 + W4_BROWS * half_groups * 2;
  const int8 *x = xq + chunk * (W4_K / 2) * W4_XB;
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx) + chunk * half_groups * W4_BROWS;
  const bfloat16 *m = s + W4_VG * W4_BROWS;
  const emu_f32 lo = w4_dot8(block, x, s, m, half_groups);
  const emu_f32 hi = w4_dot8(block + sub_bytes, x, s, m, half_groups);
  aie::vector<float, 16> part = lo;
  part.insert(1, hi.template extract<8>(0));
  aie::vector<float, 16> prev = aie::zeros<float, 16>();
  if (accumulate)  // every contribution but the first (part 0, chunk 0)
    prev = aie::load_v<16>(rows + offset);
  aie::store_v(rows + offset, aie::add(prev, part));
}
#endif

void g_add_bias(bfloat16 *__restrict slice, const float *__restrict bias_f32) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_QKV_ROWS; i += 16) {
    const emu_f32 sum =
        aie::add(emu_widen(aie::load_v<16>(slice + i)), aie::load_v<16>(bias_f32 + i));
    aie::store_v(slice + i, emu_round(sum));
  }
}

void g_residual(bfloat16 *__restrict hidden, const bfloat16 *__restrict broadcast,
                bfloat16 *__restrict scratch) {
  int at = 0;
#pragma clang loop unroll(disable)
  for (int tile = 0; tile < Q_TILES; ++tile) {
    const int n = Q_OUT_LIST[tile];
    g_copy(broadcast + tile * Q_SLICE, scratch + at, n);
    at += n;
  }
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 16)
    aie::store_v(hidden + i, q_add_round(aie::load_v<16>(hidden + i),
                                         aie::load_v<16>(scratch + i)));
}

#ifndef W4_SILU_LUT
// SiLU(gate) * up for 16 values: sigmoid(g) = 1/(1+exp(-g)) with q_fast.h's
// exp and reciprocal (relative error ~1e-5, far below the BF16 output).
void g_silu16(const bfloat16 *__restrict gate, const bfloat16 *__restrict up,
              bfloat16 *__restrict output, int32_t offset) {
  const emu_bf16 g = aie::load_v<16>(gate);
  const emu_f32 sig = f_reciprocal(aie::add(f_exp_neg(g), emu_splat(1.0f)));
  const emu_f32 silu = f_mul_fb(sig, g);
  aie::store_v(output + offset, emu_round(f_mul_fb(silu, aie::load_v<16>(up))));
}
#else
// SiLU(gate) * up for 16 values with the BF16 tanh table:
// sigmoid(g) = (tanh(g/2) + 1) / 2.
void g_silu16(const bfloat16 *__restrict gate, const bfloat16 *__restrict up,
              bfloat16 *__restrict output, int32_t offset) {
  const auto half = aie::broadcast<bfloat16, 16>(0.5f);
  const auto one = aie::broadcast<bfloat16, 16>(1.0f);
  const aie::vector<bfloat16, 16> g = aie::load_v<16>(gate);
  const aie::vector<bfloat16, 16> t = getTanhBf16(aie::mul(g, half).template to_vector<bfloat16>());
  const aie::vector<bfloat16, 16> sig = aie::mul(aie::add(t, one), half).template to_vector<bfloat16>();
  const aie::vector<bfloat16, 16> silu = aie::mul(g, sig).template to_vector<bfloat16>();
  aie::store_v(output + offset,
               aie::mul(silu, aie::load_v<16>(up)).template to_vector<bfloat16>());
}
#endif

void g_zero_tail(bfloat16 *__restrict slice, int32_t start, int32_t end) {
#pragma clang loop unroll(disable)
  for (int i = start; i < end; i += 16)
    aie::store_v(slice + i, aie::zeros<bfloat16, 16>());
}

void g_down_emit(const float *__restrict rows, bfloat16 *__restrict slice) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_OUT_ROWS; i += 16)
    aie::store_v(slice + i, emu_round(aie::load_v<16>(rows + i)));
}

#if QCFG_TILES > 6
// The seventh tile's result slice has a different size (and so MLIR type):
// the same kernels under separate symbols for it.
void w4_rows_b(const int8 *__restrict block, const int8 *__restrict xq,
               const float *__restrict sx, bfloat16 *__restrict out, int32_t offset) {
  w4_rows(block, xq, sx, out, offset);
}
void g_add_bias_b(bfloat16 *__restrict slice, const float *__restrict bias_f32) {
  g_add_bias(slice, bias_f32);
}
void g_silu16_b(const bfloat16 *__restrict gate, const bfloat16 *__restrict up,
                bfloat16 *__restrict output, int32_t offset) {
  g_silu16(gate, up, output, offset);
}
void g_zero_tail_b(bfloat16 *__restrict slice, int32_t start, int32_t end) {
  g_zero_tail(slice, start, end);
}
void g_down_emit_b(const float *__restrict rows, bfloat16 *__restrict slice) {
  g_down_emit(rows, slice);
}
#endif

} // extern "C"
