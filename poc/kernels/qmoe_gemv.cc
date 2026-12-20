// GEMV-tile kernels of the Qwen3-30B-A3B MoE engine (designs/qmoe_engine.py).
//
// One dispatch per layer: the experts of layer L-1, then the attention of
// layer L. W4A8 arithmetic of q15w4_gemv.cc (int4 GPTQ weights, 15-bit
// activations with -DW4_A16, FP32 scaling), whose helpers are repeated here
// so that the dense engines' kernel sources stay as they are.
//
// Experts: a tile takes whole 128-row groups of the eight picked experts. Per
// group, the gate/up rows (as the dense engines' MLP groups: per 16 rows two
// 8-row gate blocks and two up blocks) give 128 activations; they are scaled
// by the expert's routing weight, quantized as one group and multiplied by
// the group's 128 down-projection columns for all 2048 outputs (16 blocks of
// 16 sub-blocks, 8 rows x K 128 each), accumulated in an FP32 partial sum.
// The hub adds up the seven tiles' partial sums.
#include "q15_common.h"
#include "q_fast.h"

static constexpr int W4_K = Q_HIDDEN;      // 2048 columns per weight block
static constexpr int W4_G = 128;
static constexpr int W4_NG = W4_K / W4_G;  // 16 groups per block
static constexpr int W4_BROWS = 8;
static constexpr int M_ATT = 2 * Q_HIDDEN;  // o_proj input: 32 heads x 128
static constexpr int M_ATT_G = M_ATT / W4_G;

using w4_mmul = aie::mmul<4, 16, 8, int8, int4, acc32>;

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
  if (i < n)
    aie::store_v(dst + i, aie::load_v<16>(src + i));
}

// As q15w4_gemv.cc: per 128-group int8 (or 15-bit h/l) values and the FP32
// scale as two BF16 parts, 8 copies each (hi at g*8, mid at (layout+g)*8).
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
    const emu_f32 inv = emu_mul_ff(emu_reciprocal(emu_splat(mx)), emu_splat(W4_QMAX));
    const f_split s = f_split2(emu_splat(mx * (1.0f / W4_QMAX)));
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

static inline aie::vector<int32, 8> w4_group(const int8 *__restrict wq,
                                             const int8 *__restrict xg) {
  aie::vector<int8, 64> a = aie::zeros<int8, 64>();
  a.insert(0, aie::load_v<16 * W4_XB>(xg));
  w4_mmul acc;
  acc.mul(a, aie::load_v<64>(wq).template cast_to<int4>());
#pragma clang loop unroll(disable)
  for (int c = 1; c < W4_G / 16; ++c) {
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

// FP32 results of one 8-row block over `groups` (even) 128-column groups.
static __attribute__((noinline)) emu_f32 w4_dot8(const int8 *__restrict block,
                                                 const int8 *__restrict xq,
                                                 const bfloat16 *__restrict sx_hi,
                                                 const bfloat16 *__restrict sx_mid, int groups) {
  const bfloat16 *sw = reinterpret_cast<const bfloat16 *>(block + groups * (W4_BROWS * W4_G / 2));
  aie::accum<accfloat, 16> total = aie::zeros<accfloat, 16>();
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

// RMSNorm over n values (q_rmsnorm with the length and 1/n as arguments:
// the hidden state and the query / key heads share one copy of the code).
static __attribute__((noinline)) void m_rmsnorm(const bfloat16 *__restrict input,
                                                const bfloat16 *__restrict gamma,
                                                bfloat16 *__restrict output, int n, float inv_n) {
  aie::accum<accfloat, 32> squares = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i += 32) {
    const auto x = aie::load_v<32>(input + i);
    squares = aie::mac(squares, x, x);
  }
  const float mean = q_reduce(squares) * inv_n;
  const emu_f32 inv = emu_splat(q_rsqrt(mean + 1e-6f));
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i += 16) {
    const emu_f32 scaled = emu_mul_fb(inv, aie::load_v<16>(input + i));
    const emu_f32 result = emu_mul_fb(scaled, aie::load_v<16>(gamma + i));
    aie::store_v(output + i, emu_round(result));
  }
}

extern "C" {

// First broadcast of a dispatch: the hidden state, 48 FP32 routing weights,
// then the layer's q_norm and k_norm gammas (128 BF16 each).
void m_load(const bfloat16 *__restrict broadcast, bfloat16 *__restrict hidden,
            float *__restrict routes, bfloat16 *__restrict qk_gamma) {
  g_copy(broadcast, hidden, Q_HIDDEN);
  g_copy(broadcast + Q_HIDDEN, reinterpret_cast<bfloat16 *>(routes), 96);
  g_copy(broadcast + Q_HIDDEN + 96, qk_gamma, 2 * Q_HEAD_DIM);
}

// qk-norm of the tile's qkv slice: RMSNorm over each head's 128 values with
// the q gamma for the nq query heads in slots 0.., the k gamma for the nk key
// heads in slots ks..
void m_qknorm(bfloat16 *__restrict slice, const bfloat16 *__restrict qk_gamma,
              int32_t nq, int32_t ks, int32_t nk) {
  for (int h = 0; h < nq; ++h)
    m_rmsnorm(slice + h * Q_HEAD_DIM, qk_gamma, slice + h * Q_HEAD_DIM, Q_HEAD_DIM, 1.0f / 128.0f);
  for (int h = ks; h < ks + nk; ++h)
    m_rmsnorm(slice + h * Q_HEAD_DIM, qk_gamma + Q_HEAD_DIM, slice + h * Q_HEAD_DIM, Q_HEAD_DIM,
              1.0f / 128.0f);
}

// Params block: [input gamma of layer L | post-attention gamma of layer L-1].
void m_save_params(const bfloat16 *__restrict params, bfloat16 *__restrict gamma_in,
                   bfloat16 *__restrict gamma_post) {
  g_copy(params, gamma_in, Q_HIDDEN);
  g_copy(params + Q_HIDDEN, gamma_post, Q_HIDDEN);
}

void m_norm(const bfloat16 *__restrict hidden, const bfloat16 *__restrict gamma,
            bfloat16 *__restrict output) {
  m_rmsnorm(hidden, gamma, output, Q_HIDDEN, 1.0f / static_cast<float>(Q_HIDDEN));
}

// The hidden-size activation (16 groups) / the attended heads (32 groups);
// one xq/sx buffer pair sized for the latter.
void m_quant_h(const bfloat16 *__restrict x, int8 *__restrict xq, float *__restrict sx) {
  w4_quant(x, xq, reinterpret_cast<bfloat16 *>(sx), W4_NG, W4_NG);
}

void m_quant_att(const bfloat16 *__restrict att, int8 *__restrict xq, float *__restrict sx) {
  w4_quant(att, xq, reinterpret_cast<bfloat16 *>(sx), M_ATT_G, M_ATT_G);
}

// qkv: 8 rows -> BF16 at slice[offset..).
void m_rows(const int8 *__restrict block, const int8 *__restrict xq, const float *__restrict sx,
            bfloat16 *__restrict slice, int32_t offset) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx);
  const aie::vector<bfloat16, 16> r = emu_round(w4_dot8(block, xq, s, s + W4_NG * W4_BROWS, W4_NG));
  aie::store_v(slice + offset, r.template extract<8>(0));
}

// o_proj, K = 4096 in two halves (one block each): half 0 keeps the FP32 dot
// in rows[offset..), half 1 adds its own and writes BF16 to slice[offset..).
void m_orows(const int8 *__restrict block, const int8 *__restrict xq, const float *__restrict sx,
             float *__restrict rows, bfloat16 *__restrict slice, int32_t offset, int32_t half) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx) + half * W4_NG * W4_BROWS;
  const emu_f32 r = w4_dot8(block, xq + half * W4_K * W4_XB, s, s + M_ATT_G * W4_BROWS, W4_NG);
  if (half == 0) {
    aie::store_v(rows + offset, r.template extract<8>(0));
  } else {
    const aie::vector<float, 8> sum = aie::add(aie::load_v<8>(rows + offset), r.template extract<8>(0));
    aie::store_v(slice + offset, emu_round(aie::concat(sum, sum)).template extract<8>(0));
  }
}

// gate or up: 8 rows -> BF16 at out[offset..) (16-value staging buffer).
void m_rows16(const int8 *__restrict block, const int8 *__restrict xq, const float *__restrict sx,
              bfloat16 *__restrict out, int32_t offset) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx);
  const aie::vector<bfloat16, 16> r = emu_round(w4_dot8(block, xq, s, s + W4_NG * W4_BROWS, W4_NG));
  aie::store_v(out + offset, r.template extract<8>(0));
}

// SiLU(gate) * up for 16 values into the group's activation at offset.
void m_silu(const bfloat16 *__restrict gate, const bfloat16 *__restrict up,
            bfloat16 *__restrict act, int32_t offset) {
  const emu_bf16 g = aie::load_v<16>(gate);
  const emu_f32 sig = f_reciprocal(aie::add(f_exp_neg(g), emu_splat(1.0f)));
  const emu_f32 silu = f_mul_fb(sig, g);
  aie::store_v(act + offset, emu_round(f_mul_fb(silu, aie::load_v<16>(up))));
}

// The group's 128 activations times its expert's routing weight (routes[group],
// FP32), rounded to BF16, then quantized as one group.
void m_route_quant(bfloat16 *__restrict act, const float *__restrict routes,
                   int8 *__restrict xq, float *__restrict sx, int32_t group) {
  const emu_f32 w = emu_splat(routes[group]);
#pragma clang loop unroll(disable)
  for (int i = 0; i < W4_G; i += 16)
    aie::store_v(act + i, emu_round(f_mul_fb(w, aie::load_v<16>(act + i))));
  w4_quant(act, xq, reinterpret_cast<bfloat16 *>(sx), 1, 1);
}

void m_zero_partial(float *__restrict partial) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 16)
    aie::store_v(partial + i, aie::zeros<float, 16>());
}

// Down projection of one group: a block holds 16 sub-blocks of 8 output rows x
// the group's 128 columns -- first their int4 data (512 bytes each, so every
// sub-block stays 32-byte aligned for the matrix unit), then their BF16 row
// scales (16 bytes each); rows rowbase..rowbase+128 of the partial sum grow by
// their dots.
void m_down128(const int8 *__restrict block, const int8 *__restrict xq,
               const float *__restrict sx, float *__restrict partial, int32_t rowbase) {
  const bfloat16 *s = reinterpret_cast<const bfloat16 *>(sx);
  const emu_bf16 sh = aie::concat(aie::load_v<8>(s), aie::load_v<8>(s));
  const emu_bf16 sm = aie::concat(aie::load_v<8>(s + W4_BROWS), aie::load_v<8>(s + W4_BROWS));
#pragma clang loop unroll(disable)
  for (int p = 0; p < 8; ++p) {
    const int8 *b0 = block + 2 * p * 512;
    const int8 *b1 = b0 + 512;
    const f_split d = f_split2(aie::to_float(aie::concat(w4_group(b0, xq), w4_group(b1, xq)), 0));
    aie::accum<accfloat, 16> u = aie::mul(d.hi, sh);
    u = aie::mac(u, d.hi, sm);
    u = aie::mac(u, d.mid, sh);
    const f_split us = f_split2(u.template to_vector<float>());
    const emu_bf16 w = aie::load_v<16>(reinterpret_cast<const bfloat16 *>(block + 8192 + 2 * p * 16));
    aie::accum<accfloat, 16> t = aie::mul(us.hi, w);
    t = aie::mac(t, us.mid, w);
    aie::store_v(partial + rowbase + p * 16,
                 aie::add(aie::load_v<16>(partial + rowbase + p * 16), t.template to_vector<float>()));
  }
}

// Quarter r of the partial sum (512 rows) as BF16 at the start of the slice.
void m_emit_partial(const float *__restrict partial, bfloat16 *__restrict slice, int32_t r) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 512; i += 16)
    aie::store_v(slice + i, emu_round(aie::load_v<16>(partial + r * 512 + i)));
}

// hidden += the MoE output (the hub's broadcast, 2048 values).
void m_add_moe(bfloat16 *__restrict hidden, const bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 16)
    aie::store_v(hidden + i, q_add_round(aie::load_v<16>(hidden + i), aie::load_v<16>(broadcast + i)));
}

// hidden += o rows (tile t's rows at slice t of the broadcast).
void m_residual(bfloat16 *__restrict hidden, const bfloat16 *__restrict broadcast,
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
    aie::store_v(hidden + i, q_add_round(aie::load_v<16>(hidden + i), aie::load_v<16>(scratch + i)));
}

void m_zero_tail(bfloat16 *__restrict slice, int32_t start, int32_t end) {
#pragma clang loop unroll(disable)
  for (int i = start; i < end; i += 16)
    aie::store_v(slice + i, aie::zeros<bfloat16, 16>());
}

void m_copy_hidden(const bfloat16 *__restrict hidden, bfloat16 *__restrict out) {
  g_copy(hidden, out, Q_HIDDEN);
}

} // extern "C"
