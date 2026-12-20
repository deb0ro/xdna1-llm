// Probe kernels for probe_prefill.py: the W4A16 GEMV block (8 rows x 2048
// columns, qmoe_gemv.cc) for PF_TOKENS tokens at once. With 15-bit activations
// a token takes rows 0-1 (h, l) of the int8 x int4 MAC's 4-row A matrix, so a
// second token fills rows 2-3 of the same MAC; the per-token FP32 scaling
// stays per token.
#include "q15_common.h"
#include "q_fast.h"

#ifndef PF_TOKENS
#define PF_TOKENS 1
#endif
static constexpr int K = 2048, G = 128, NG = K / G, BROWS = 8;
using mmul_t = aie::mmul<4, 16, 8, int8, int4, acc32>;

// dots of the block's 8 rows for tokens a and b (b == a: one token) over one group
static inline void pf_group(const int8 *__restrict wq, const int8 *__restrict xa,
                            const int8 *__restrict xb, aie::vector<int32, 8> &da,
                            aie::vector<int32, 8> &db) {
  aie::vector<int8, 64> a;
  a.insert(0, aie::load_v<32>(xa));
  a.insert(1, aie::load_v<32>(xb));
  mmul_t acc;
  acc.mul(a, aie::load_v<64>(wq).template cast_to<int4>());
#pragma clang loop unroll(disable)
  for (int c = 1; c < G / 16; ++c) {
    a.insert(0, aie::load_v<32>(xa + c * 32));
    a.insert(1, aie::load_v<32>(xb + c * 32));
    acc.mac(a, aie::load_v<64>(wq + c * 64).template cast_to<int4>());
  }
  const aie::vector<int32, 32> r = acc.template to_vector<int32>();
  da = aie::add(aie::upshift(r.template extract<8>(0), 8), r.template extract<8>(1));
  db = aie::add(aie::upshift(r.template extract<8>(2), 8), r.template extract<8>(3));
}

// FP32 scaling of two groups' dots (as w4_dot8) into total
static inline void pf_scale(aie::accum<accfloat, 16> &total, aie::vector<int32, 8> d0,
                            aie::vector<int32, 8> d1, const bfloat16 *sx_hi,
                            const bfloat16 *sx_mid, const bfloat16 *sw) {
  const f_split d = f_split2(aie::to_float(aie::concat(d0, d1), 0));
  const emu_bf16 sh = aie::load_v<16>(sx_hi);
  aie::accum<accfloat, 16> u = aie::mul(d.hi, sh);
  u = aie::mac(u, d.hi, aie::load_v<16>(sx_mid));
  u = aie::mac(u, d.mid, sh);
  const f_split us = f_split2(u.template to_vector<float>());
  const emu_bf16 w = aie::load_v<16>(sw);
  total = aie::mac(total, us.hi, w);
  total = aie::mac(total, us.mid, w);
}

extern "C" {

// PF_TOKENS tokens: xq [tokens][K * 2] (15-bit h/l per 16 values), sx
// [tokens][2 * NG * 8] BF16 scales, out [tokens][8] FP32 (accumulated).
void pf_block(const int8 *__restrict block, const int8 *__restrict xq,
              const bfloat16 *__restrict sx, float *__restrict out) {
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + NG * (BROWS * G / 2));
#if PF_TOKENS == 0  // DMA only
  return;
#endif
#pragma clang loop unroll(disable)
  for (int p = 0; p < (PF_TOKENS + 1) / 2; ++p) {
    const int ta = 2 * p, tb = (2 * p + 1 < PF_TOKENS) ? 2 * p + 1 : 2 * p;
    const int8 *xa = xq + ta * K * 2, *xb = xq + tb * K * 2;
    const bfloat16 *sa = sx + ta * 2 * NG * 8, *sb = sx + tb * 2 * NG * 8;
    aie::accum<accfloat, 16> tot_a = aie::zeros<accfloat, 16>(), tot_b = aie::zeros<accfloat, 16>();
#pragma clang loop unroll(disable)
    for (int g = 0; g < NG; g += 2) {
      const int8 *wq = block + g * (BROWS * G / 2);
      aie::vector<int32, 8> a0, b0, a1, b1;
      pf_group(wq, xa + g * G * 2, xb + g * G * 2, a0, b0);
      pf_group(wq + BROWS * G / 2, xa + (g + 1) * G * 2, xb + (g + 1) * G * 2, a1, b1);
      pf_scale(tot_a, a0, a1, sa + g * 8, sa + (NG + g) * 8, sw + g * 8);
      if (tb != ta)
        pf_scale(tot_b, b0, b1, sb + g * 8, sb + (NG + g) * 8, sw + g * 8);
    }
    const aie::vector<float, 16> ra = tot_a.template to_vector<float>();
    aie::store_v(out + ta * 8, aie::add(aie::load_v<8>(out + ta * 8),
                                        aie::add(ra.template extract<8>(0), ra.template extract<8>(1))));
    if (tb != ta) {
      const aie::vector<float, 16> rb = tot_b.template to_vector<float>();
      aie::store_v(out + tb * 8, aie::add(aie::load_v<8>(out + tb * 8),
                                          aie::add(rb.template extract<8>(0), rb.template extract<8>(1))));
    }
  }
}

} // extern "C"
