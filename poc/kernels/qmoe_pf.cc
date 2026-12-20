// GEMV-tile kernels of the Qwen3-30B-A3B prefill (designs/qmoe_pf_engine.py).
//
// Up to PF_T = 8 tokens per weight pass: with 15-bit activations a token takes
// rows 0-1 (h, l) of the int8 x int4 MAC's 4-row A matrix, so two tokens share
// every MAC (probe_prefill.py: 3.5x less compute per token at 8 tokens). The
// host quantizes the activations (the kernel format of qmoe_gemv.cc: per 16
// values h[16] then l[16], per 128-group an FP32 scale as two BF16 parts
// repeated 8 times) and streams them to the tile in activation blocks ahead of
// the weights; results go straight back to DDR.
#include "q15_common.h"
#include "q_fast.h"

static constexpr int PF_T = 8;                    // tokens per pass
#ifndef PF_SLOTS
#define PF_SLOTS 12                               // expert slots per tile and dispatch
#endif
static constexpr int K = 2048, G = 128, NG = K / G, BROWS = 8;
static constexpr int XQ = K * 2;                  // 15-bit activation bytes of a token (4096)
static constexpr int SX = 2 * NG * 8;             // its scale parts, BF16 (256 = 512 bytes)
static constexpr int ROWS_OUT = 64;               // result rows per output object
using mmul_t = aie::mmul<4, 16, 8, int8, int4, acc32>;

// dots of 8 rows for tokens a and b over one 128-column group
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

// FP32 scaling of two groups' dots of one token (as w4_dot8) into total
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

static inline aie::vector<float, 8> pf_rows8(aie::accum<accfloat, 16> t) {
  const aie::vector<float, 16> r = t.template to_vector<float>();
  return aie::add(r.template extract<8>(0), r.template extract<8>(1));
}

// 8 rows x K 2048 for n tokens: FP32 results into rows[token][ROWS_OUT] at row
// offset `row`. A token's activations are `halves` K-halves of 2048 (o_proj:
// K 4096 = two blocks per 8 rows); `half` selects this block's half, and the
// second half adds to the first's results.
static __attribute__((noinline)) void pf_block(const int8 *__restrict block,
                                               const int8 *__restrict xq,
                                               const bfloat16 *__restrict sx, float *__restrict rows,
                                               int n, int row, int half, int halves) {
  const int accumulate = half;
  xq += half * XQ;
  sx += half * SX;
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + NG * (BROWS * G / 2));
#pragma clang loop unroll(disable)
  for (int p = 0; p < n; p += 2) {
    const int ta = p, tb = (p + 1 < n) ? p + 1 : p;
    const int8 *xa = xq + ta * halves * XQ, *xb = xq + tb * halves * XQ;
    const bfloat16 *sa = sx + ta * halves * SX, *sb = sx + tb * halves * SX;
    aie::accum<accfloat, 16> tot_a = aie::zeros<accfloat, 16>(), tot_b = aie::zeros<accfloat, 16>();
#pragma clang loop unroll(disable)
    for (int g = 0; g < NG; g += 2) {
      const int8 *wq = block + g * (BROWS * G / 2);
      aie::vector<int32, 8> a0, b0, a1, b1;
      pf_group(wq, xa + g * G * 2, xb + g * G * 2, a0, b0);
      pf_group(wq + BROWS * G / 2, xa + (g + 1) * G * 2, xb + (g + 1) * G * 2, a1, b1);
      pf_scale(tot_a, a0, a1, sa + g * 8, sa + (NG + g) * 8, sw + g * 8);
      pf_scale(tot_b, b0, b1, sb + g * 8, sb + (NG + g) * 8, sw + g * 8);
    }
    float *oa = rows + ta * ROWS_OUT + row, *ob = rows + tb * ROWS_OUT + row;
    const aie::vector<float, 8> ra = pf_rows8(tot_a), rb = pf_rows8(tot_b);
    aie::store_v(oa, accumulate ? aie::add(aie::load_v<8>(oa), ra) : ra);
    if (tb != ta)
      aie::store_v(ob, accumulate ? aie::add(aie::load_v<8>(ob), rb) : rb);
  }
}

extern "C" {

// Activation block of one token's K-half: 2048 BF16 values, quantized here
// (qmoe_gemv.cc's w4_quant with W4_A16) into slot (t, half) of the tile's
// activation buffers: xq 4096 bytes, sx hi parts at g*8, mid parts at (16+g)*8.
void pf_load_act(const int8 *__restrict blk, int8 *__restrict xq, bfloat16 *__restrict sx,
                 int32_t t, int32_t half, int32_t halves) {
  const int slot = t * halves + half;
  const bfloat16 *x = reinterpret_cast<const bfloat16 *>(blk);
  int8 *q = xq + slot * XQ;
  bfloat16 *s = sx + slot * SX;
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
#pragma clang loop unroll(disable)
  for (int g = 0; g < NG; ++g) {
    const bfloat16 *xg = x + g * G;
    aie::vector<bfloat16, 32> m = aie::abs(aie::load_v<32>(xg));
#pragma clang loop unroll(disable)
    for (int i = 32; i < G; i += 32)
      m = aie::max(m, aie::abs(aie::load_v<32>(xg + i)));
    float mx = static_cast<float>(aie::reduce_max(m));
    if (!(mx > 0.0f))
      mx = 1.0f;
    const emu_f32 inv = emu_mul_ff(emu_reciprocal(emu_splat(mx)), emu_splat(16383.0f));
    const f_split sp = f_split2(emu_splat(mx * (1.0f / 16383.0f)));
    aie::store_v(s + g * 8, sp.hi.template extract<8>(0));
    aie::store_v(s + (NG + g) * 8, sp.mid.template extract<8>(0));
#pragma clang loop unroll(disable)
    for (int i = 0; i < G; i += 16) {
      const aie::vector<int32, 16> v = aie::to_fixed<int32>(emu_mul_fb(inv, aie::load_v<16>(xg + i)), 0);
      const aie::vector<int32, 16> h = aie::downshift(aie::add(v, aie::broadcast<int32, 16>(128)), 8);
      aie::accum<acc32, 16> qh, ql;
      qh.from_vector(h, 0);
      ql.from_vector(aie::sub(v, aie::upshift(h, 8)), 0);
      aie::store_v(q + (g * G + i) * 2, qh.template to_vector<int8>(0));
      aie::store_v(q + (g * G + i) * 2 + 16, ql.template to_vector<int8>(0));
    }
  }
}

// dense projection block (8 rows, one K-half) for n tokens into the FP32 rows
void pf_dense(const int8 *__restrict block, const int8 *__restrict xq,
              const bfloat16 *__restrict sx, float *__restrict rows, int32_t n, int32_t row,
              int32_t half, int32_t halves) {
  pf_block(block, xq, sx, rows, n, row, half, halves);
}

// staging rows [PF_T][128] FP32 -> output object [PF_T][128] BF16
void pf_emit(const float *__restrict rows, bfloat16 *__restrict out) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < PF_T * ROWS_OUT; i += 16)
    aie::store_v(out + i, emu_round(aie::load_v<16>(rows + i)));
}

} // extern "C"

// -- experts --------------------------------------------------------------------------
// A tile runs PF_SLOTS slots per dispatch; slot s is one expert and up to
// PF_TE = 4 of its tokens. The control block (first of the tile's stream)
// holds per slot 16 int32: [0] tokens, [1] 1 to run the expert (0: unused
// slot), [2] dummy blocks to drop (the unused slot's minimal weight stream),
// and at [8..12) the tokens' routing weights (FP32 bits). The expert streams in
// its stored order (per group: 32 gate/up blocks, then 16 down blocks); each
// group's down contributions add up in an FP32 accumulator [4][2048] on the
// tile, emitted once per slot as 16 objects [4 tokens][128 rows] BF16.
static constexpr int PF_TE = 4;
static constexpr int CTL = 16;
static constexpr int XA = G * 2;                  // one 128-group, 15-bit: 256 bytes
static constexpr int SXA = 16;                    // its scale parts (hi 8, mid 8) BF16

// as qmoe_gemv.cc's w4_quant for one 128-value group
static __attribute__((noinline)) void pf_quant_group(const bfloat16 *__restrict x,
                                                     int8 *__restrict xq, bfloat16 *__restrict sxp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  aie::vector<bfloat16, 32> m = aie::abs(aie::load_v<32>(x));
#pragma clang loop unroll(disable)
  for (int i = 32; i < G; i += 32)
    m = aie::max(m, aie::abs(aie::load_v<32>(x + i)));
  float mx = static_cast<float>(aie::reduce_max(m));
  if (!(mx > 0.0f))
    mx = 1.0f;
  const emu_f32 inv = emu_mul_ff(emu_reciprocal(emu_splat(mx)), emu_splat(16383.0f));
  const f_split s = f_split2(emu_splat(mx * (1.0f / 16383.0f)));
  aie::store_v(sxp, s.hi.template extract<8>(0));
  aie::store_v(sxp + 8, s.mid.template extract<8>(0));
#pragma clang loop unroll(disable)
  for (int i = 0; i < G; i += 16) {
    const aie::vector<int32, 16> v = aie::to_fixed<int32>(emu_mul_fb(inv, aie::load_v<16>(x + i)), 0);
    const aie::vector<int32, 16> h = aie::downshift(aie::add(v, aie::broadcast<int32, 16>(128)), 8);
    aie::accum<acc32, 16> qh, ql;
    qh.from_vector(h, 0);
    ql.from_vector(aie::sub(v, aie::upshift(h, 8)), 0);
    aie::store_v(xq + i * 2, qh.template to_vector<int8>(0));
    aie::store_v(xq + i * 2 + 16, ql.template to_vector<int8>(0));
  }
}

extern "C" {

// slot s's control words into cur[0..16) (loop bounds at constant indices)
void pf_slot(const int32_t *__restrict ctl, int32_t *__restrict cur, int32_t s) {
  aie::store_v(cur, aie::load_v<16>(ctl + s * CTL));
}

void pf_ctl(const int8 *__restrict blk, int32_t *__restrict ctl) {
  const int32_t *c = reinterpret_cast<const int32_t *>(blk);
#pragma clang loop unroll(disable)
  for (int i = 0; i < PF_SLOTS * CTL; i += 16)
    aie::store_v(ctl + i, aie::load_v<16>(c + i));
}

// gate (rows 0-15) or up (rows 16-31) block of 8 rows for the slot's tokens
void pf_gu(const int8 *__restrict block, const int8 *__restrict xq, const bfloat16 *__restrict sx,
           float *__restrict stage, const int32_t *__restrict ctl, int32_t s, int32_t row) {
  pf_block(block, xq, sx, stage, ctl[s * CTL], row, 0, 1);
}

// SiLU(gate) * up of 16 intermediate values per token into act[t][it*16..]
void pf_silu(const float *__restrict stage, bfloat16 *__restrict act, const int32_t *__restrict ctl,
             int32_t s, int32_t it) {
  const int n = ctl[s * CTL];
  for (int t = 0; t < n; ++t) {
    const emu_bf16 g = emu_round(aie::load_v<16>(stage + t * ROWS_OUT));
    const emu_bf16 u = emu_round(aie::load_v<16>(stage + t * ROWS_OUT + 16));
    const emu_f32 sig = f_reciprocal(aie::add(f_exp_neg(g), emu_splat(1.0f)));
    aie::store_v(act + t * G + it * 16, emu_round(f_mul_fb(f_mul_fb(sig, g), u)));
  }
}

// the tokens' 128 group activations times their routing weights, quantized per token
void pf_route_quant(bfloat16 *__restrict act, const int32_t *__restrict ctl, int8 *__restrict xqa,
                    bfloat16 *__restrict sxa, int32_t s) {
  const int n = ctl[s * CTL];
  const float *wts = reinterpret_cast<const float *>(ctl + s * CTL + 8);
  for (int t = 0; t < n; ++t) {
    const emu_f32 w = emu_splat(wts[t]);
    bfloat16 *a = act + t * G;
#pragma clang loop unroll(disable)
    for (int i = 0; i < G; i += 16)
      aie::store_v(a + i, emu_round(f_mul_fb(w, aie::load_v<16>(a + i))));
    pf_quant_group(a, xqa + t * XA, sxa + t * SXA);
  }
}

void pf_zero_acc(float *__restrict acc) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < PF_TE * 2048; i += 16)
    aie::store_v(acc + i, aie::zeros<float, 16>());
}

// down block d of the current group: 16 sub-blocks of 8 output rows x K 128
// (int4 data first, then the scales, as qmoe_layout.down_blocks_of), added to
// acc[token][d*128 ..]
void pf_down(const int8 *__restrict block, const int8 *__restrict xqa,
             const bfloat16 *__restrict sxa, float *__restrict acc, const int32_t *__restrict ctl,
             int32_t s, int32_t d) {
  const int n = ctl[s * CTL];
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + 8192);
#pragma clang loop unroll(disable)
  for (int p = 0; p < n; p += 2) {
    const int ta = p, tb = (p + 1 < n) ? p + 1 : p;
    const int8 *xa = xqa + ta * XA, *xb = xqa + tb * XA;
    const bfloat16 *sa = sxa + ta * SXA, *sb = sxa + tb * SXA;
    const emu_bf16 ah = aie::concat(aie::load_v<8>(sa), aie::load_v<8>(sa));
    const emu_bf16 am = aie::concat(aie::load_v<8>(sa + 8), aie::load_v<8>(sa + 8));
    const emu_bf16 bh = aie::concat(aie::load_v<8>(sb), aie::load_v<8>(sb));
    const emu_bf16 bm = aie::concat(aie::load_v<8>(sb + 8), aie::load_v<8>(sb + 8));
#pragma clang loop unroll(disable)
    for (int k = 0; k < 16; k += 2) {
      aie::vector<int32, 8> a0, b0, a1, b1;
      pf_group(block + k * 512, xa, xb, a0, b0);
      pf_group(block + (k + 1) * 512, xa, xb, a1, b1);
      const emu_bf16 w = aie::load_v<16>(sw + k * 8);
      for (int which = 0; which < 2; ++which) {
        if (which == 1 && tb == ta)
          break;
        const f_split dd = f_split2(aie::to_float(which ? aie::concat(b0, b1) : aie::concat(a0, a1), 0));
        const emu_bf16 sh = which ? bh : ah, sm = which ? bm : am;
        aie::accum<accfloat, 16> u = aie::mul(dd.hi, sh);
        u = aie::mac(u, dd.hi, sm);
        u = aie::mac(u, dd.mid, sh);
        const f_split us = f_split2(u.template to_vector<float>());
        aie::accum<accfloat, 16> r = aie::mul(us.hi, w);
        r = aie::mac(r, us.mid, w);
        float *o = acc + (which ? tb : ta) * 2048 + d * 128 + k * 8;
        aie::store_v(o, aie::add(aie::load_v<16>(o), r.template to_vector<float>()));
      }
    }
  }
}

// rows d*128 .. +128 of the accumulator -> output object [4 tokens][128] BF16
void pf_emit_acc(const float *__restrict acc, bfloat16 *__restrict out, int32_t d) {
#pragma clang loop unroll(disable)
  for (int t = 0; t < PF_TE; ++t)
#pragma clang loop unroll(disable)
    for (int i = 0; i < 128; i += 16)
      aie::store_v(out + t * 128 + i, emu_round(aie::load_v<16>(acc + t * 2048 + d * 128 + i)));
}

} // extern "C"
