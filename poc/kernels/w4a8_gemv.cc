// W4A8 GEMV kernels for XDNA1 (AIE2): int4 weights with per-group BF16
// scales, int8 activations quantized on the tile per group, int32 products on
// the native int8 x int4 MAC (mac_4x16_16x8, shown bit-exact on Phoenix by
// jdominick05/ignite-xdna), FP32 (emulated) scaling and summation.
//
// A weight block holds W4_ROWS = 16 rows x W4_K columns:
//   int4 part  [group g][chunk c of 16 columns][half h: rows 8h..8h+7] -> one
//              16x8 B tile (K-major: element (k, n) at k * 8 + n), 64 bytes
//   scales     BF16 [group g][16 rows]
// The activation (a single token) is row 0 of the 4x16 A operand; rows 1-3 are
// zero, so a MAC does 128 useful products -- plenty, the stream is the limit.
#include "fp32_emulation.h"

#ifndef W4_K
#define W4_K 1536
#endif
#ifndef W4_G
#define W4_G 128
#endif
static constexpr int W4_ROWS = 16;
static constexpr int W4_NG = W4_K / W4_G;
static constexpr int W4_CH = W4_G / 16;
static constexpr int W4_QBYTES = W4_ROWS * W4_K / 2;

using w4_mmul = aie::mmul<4, 16, 8, int8, int4, acc32>;

extern "C" {

// x (BF16) -> xq (int8, round to nearest even, saturating) and one FP32 scale
// per group: s = max|x| / 127, q = x * (127 / max|x|).
void w4_quant_x(const bfloat16 *__restrict x, int8 *__restrict xq, float *__restrict sx) {
#ifdef W4_DEBUG_NOQUANT
  for (int i = 0; i < W4_K; i += 32)
    aie::store_v(xq + i, aie::zeros<int8, 32>());
  for (int g = 0; g < W4_NG; ++g)
    sx[g] = 1.0f;
  return;
#endif
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  for (int g = 0; g < W4_NG; ++g) {
    const bfloat16 *xg = x + g * W4_G;
    aie::vector<bfloat16, 32> m = aie::abs(aie::load_v<32>(xg));
#pragma clang loop unroll(disable)
    for (int i = 32; i < W4_G; i += 32)
      m = aie::max(m, aie::abs(aie::load_v<32>(xg + i)));
    float mx = static_cast<float>(aie::reduce_max(m));
    if (!(mx > 0.0f))
      mx = 1.0f;
    const emu_f32 inv = emu_splat(127.0f / mx);
    sx[g] = mx / 127.0f;
#pragma clang loop unroll(disable)
    for (int i = 0; i < W4_G; i += 16) {
      const emu_f32 p = emu_mul_fb(inv, aie::load_v<16>(xg + i));
      aie::accum<acc32, 16> q;
      q.from_vector(aie::to_fixed<int32>(p, 0), 0);
      aie::store_v(xq + g * W4_G + i, q.template to_vector<int8>(0));
    }
  }
}

// 16 output rows of one block: y[offset + r] = bf16(sum_g s_x[g] s_w[r,g] dot_g(r)).
void w4_gemv16(const int8 *__restrict block, const int8 *__restrict xq,
               const float *__restrict sx, bfloat16 *__restrict y, int32_t offset) {
#ifdef W4_DEBUG_NOGEMV
  aie::store_v(y + offset, aie::zeros<bfloat16, 16>());
  return;
#endif
  const int8 *wq = block;
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + W4_QBYTES);
  emu_f32 total = aie::zeros<float, 16>();
  for (int g = 0; g < W4_NG; ++g) {
    const int8 *xg = xq + g * W4_G;
    aie::vector<int8, 64> a = aie::zeros<int8, 64>();
    a.insert(0, aie::load_v<16>(xg));
    w4_mmul lo, hi;
    lo.mul(a, aie::load_v<64>(wq).template cast_to<int4>());
    hi.mul(a, aie::load_v<64>(wq + 64).template cast_to<int4>());
    wq += 128;
#pragma clang loop unroll(disable)
    for (int c = 1; c < W4_CH; ++c) {
      a.insert(0, aie::load_v<16>(xg + c * 16));
      lo.mac(a, aie::load_v<64>(wq).template cast_to<int4>());
      hi.mac(a, aie::load_v<64>(wq + 64).template cast_to<int4>());
      wq += 128;
    }
    // Row 0 of each 4x8 result: the 8 rows' int32 group dot products.
    const aie::vector<int32, 16> dots = aie::concat(
        lo.template to_vector<int32>().template extract<8>(0),
        hi.template to_vector<int32>().template extract<8>(0));
    const emu_f32 scale = emu_mul_fb(emu_splat(sx[g]), aie::load_v<16>(sw + g * W4_ROWS));
    total = aie::add(total, emu_mul_ff(aie::to_float(dots, 0), scale));
  }
  aie::store_v(y + offset, emu_round(total));
}

} // extern "C"
