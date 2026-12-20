// Cheap FP32 arithmetic for results that end up in BF16 or int8.
//
// fp32_emulation.h carries full FP32 precision with three-part splits and
// integer rounding; where a result only needs ~16 bits (W4A8 scaling, SiLU
// before BF16/int8), two BF16 parts from the native FP32 -> BF16 conversion
// (any rounding mode: the remainder is exact) are enough and several times
// cheaper.
#pragma once

#include "fp32_emulation.h"

struct f_split {
  emu_bf16 hi, mid;
};

static inline emu_bf16 f_bf16(emu_f32 v) {
  aie::accum<accfloat, 16> a;
  a.from_vector(v);
  return a.template to_vector<bfloat16>();
}

// v = hi + mid + O(2^-16 |v|).
static __attribute__((always_inline)) inline f_split f_split2(emu_f32 v) {
  f_split s;
  s.hi = f_bf16(v);
  s.mid = f_bf16(aie::sub(v, emu_widen(s.hi)));
  return s;
}

// a * b for an FP32 a and a BF16 b.
static __attribute__((always_inline)) inline emu_f32 f_mul_fb(emu_f32 a, emu_bf16 b) {
  const f_split s = f_split2(a);
  aie::accum<accfloat, 16> t = aie::mul(s.hi, b);
  t = aie::mac(t, s.mid, b);
  return t.template to_vector<float>();
}

// a * b for two FP32 values (relative error ~2^-16).
static __attribute__((always_inline)) inline emu_f32 f_mul_ff(emu_f32 a, emu_f32 b) {
  const f_split x = f_split2(a);
  const f_split y = f_split2(b);
  aie::accum<accfloat, 16> t = aie::mul(x.hi, y.hi);
  t = aie::mac(t, x.hi, y.mid);
  t = aie::mac(t, x.mid, y.hi);
  return t.template to_vector<float>();
}

// exp(-g) for BF16 g, -g clamped to [-80, 80]: -g * log2(e) exactly in FP32
// (g is BF16, log2(e) in three BF16 parts), 2^f for the fraction by a
// degree-6 polynomial, 2^k through the exponent bits. Relative error ~1e-5.
static __attribute__((noinline)) emu_f32 f_exp_neg(emu_bf16 g) {
  const emu_bf16 x = f_bf16(aie::max(aie::min(aie::neg(emu_widen(g)), emu_splat(80.0f)),
                                     emu_splat(-80.0f)));
  aie::accum<accfloat, 16> t = aie::mul(x, aie::broadcast<bfloat16, 16>(1.4453125f));
  t = aie::mac(t, x, aie::broadcast<bfloat16, 16>(-0.00262451171875f));
  t = aie::mac(t, x, aie::broadcast<bfloat16, 16>(7.063150405883789e-06f));
  const emu_f32 tf = t.template to_vector<float>();
  const aie::vector<int32, 16> k = aie::to_fixed<int32>(tf, 0);
  const emu_f32 f = aie::sub(tf, aie::to_float(k, 0));
  // 2^f = sum (f ln2)^n / n!, Horner from n = 6.
  static const float c[6] = {1.5403530393381606e-04f, 1.3333558146428443e-03f,
                             9.6181291076284772e-03f, 5.5504108664821580e-02f,
                             2.4022650695910072e-01f, 6.9314718055994531e-01f};
  const f_split fs = f_split2(f);
  emu_f32 p = emu_splat(1.5252733804059841e-05f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 6; ++i) {
    const f_split ps = f_split2(p);
    aie::accum<accfloat, 16> a = aie::mul(ps.hi, fs.hi);
    a = aie::mac(a, ps.hi, fs.mid);
    a = aie::mac(a, ps.mid, fs.hi);
    p = aie::add(a.template to_vector<float>(), emu_splat(c[i]));
  }
  // p * f + 1, then scale by 2^k.
  const f_split ps = f_split2(p);
  aie::accum<accfloat, 16> a = aie::mul(ps.hi, fs.hi);
  a = aie::mac(a, ps.hi, fs.mid);
  a = aie::mac(a, ps.mid, fs.hi);
  p = aie::add(a.template to_vector<float>(), emu_splat(1.0f));
  return aie::vector_cast<float>(aie::add(aie::vector_cast<int32>(p), aie::upshift(k, 23)));
}

// exp(x) for FP32 x, clamped to [-80, 80]: k = round(x / ln2), r = x - k ln2
// in the accumulator (k is a small integer, ln2 in three BF16 parts, so each
// product is exact), e^r by a degree-6 polynomial (|r| <= 0.35), 2^k through
// the exponent bits. Relative error ~1e-6.
static __attribute__((noinline)) emu_f32 f_exp(emu_f32 x) {
  x = aie::max(aie::min(x, emu_splat(80.0f)), emu_splat(-80.0f));
  const aie::accum<accfloat, 16> t =
      aie::mul(f_bf16(x), aie::broadcast<bfloat16, 16>(1.4453125f));  // ~x log2(e)
  const aie::vector<int32, 16> k = aie::to_fixed<int32>(t.template to_vector<float>(), 0);
  const emu_bf16 kb = f_bf16(aie::to_float(k, 0));                       // exact
  aie::accum<accfloat, 16> ra;
  ra.from_vector(x);
  ra = aie::mac(ra, kb, aie::broadcast<bfloat16, 16>(-0.69140625f));
  ra = aie::mac(ra, kb, aie::broadcast<bfloat16, 16>(-0.001739501953125f));
  ra = aie::mac(ra, kb, aie::broadcast<bfloat16, 16>(-1.430511474609375e-06f));
  const f_split rs = f_split2(ra.template to_vector<float>());
  static const float c[6] = {8.3333333333333333e-03f, 4.1666666666666667e-02f,
                             1.6666666666666667e-01f, 0.5f, 1.0f, 1.0f};
  emu_f32 p = emu_splat(1.3888888888888889e-03f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 6; ++i) {
    const f_split ps = f_split2(p);
    aie::accum<accfloat, 16> a = aie::mul(ps.hi, rs.hi);
    a = aie::mac(a, ps.hi, rs.mid);
    a = aie::mac(a, ps.mid, rs.hi);
    p = aie::add(a.template to_vector<float>(), emu_splat(c[i]));
  }
  return aie::vector_cast<float>(aie::add(aie::vector_cast<int32>(p), aie::upshift(k, 23)));
}

// 1 / d for positive normal d: bit-level guess and three Newton steps.
static __attribute__((noinline)) emu_f32 f_reciprocal(emu_f32 d) {
  emu_f32 y = aie::vector_cast<float>(
      aie::sub(aie::broadcast<int32, 16>(0x7ef311c7), aie::vector_cast<int32>(d)));
#pragma clang loop unroll(disable)
  for (int step = 0; step < 3; ++step)
    y = f_mul_ff(y, aie::sub(emu_splat(2.0f), f_mul_ff(d, y)));
  return y;
}
