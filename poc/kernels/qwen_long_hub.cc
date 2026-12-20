// Hub-tile kernels of the long-context Qwen2.5 0.5B engine
// (designs/qwen_engine_long.py).
//
// The K/V cache streams in from DDR in 64-position chunks, so the context is
// no longer bounded by the hub tile's memory. Per KV head (seven query heads)
// the hub runs two passes, keeping the FP32-emulated arithmetic of the
// original q_attention (qwen_engine_hub_bf16.cc):
//
//   begin    RoPE the new key and the seven queries (FP32 cos/sin as three
//            BF16 parts), score each query against the new key
//   pass 1   K chunks, stored transposed (Kt[64 dims][64 positions]): FP32
//            scores of 16 positions per vector MAC
//   softmax  FP32 max, exp(0.125 * (s - max)) written in place of the scores,
//            and 1/sum per head
//   pass 2   V chunks (V[64 positions][64 dims]): p = e * (1/sum) split into
//            hi/mid/lo BF16 parts, accumulated in FP32
//   end      add the current position's value, round to BF16
//
// The position is a raw uint16 at lut[Q_HEADER_POSITION] (BF16 is exact only
// up to 256).
#include "qwen_engine_common.h"

#ifndef QL_MAX_CONTEXT
#define QL_MAX_CONTEXT 512
#endif
static constexpr int QL_CHUNK = 64;
static constexpr int QL_SC = QL_MAX_CONTEXT + 16;   // score stride per query head
static constexpr int QL_CUR = 7 * QL_SC;            // 7 current-position scores
static constexpr int QL_INV = QL_CUR + 8;           // 7 reciprocal sums

static inline int ql_position(const bfloat16 *lut) {
  return reinterpret_cast<const uint16_t *>(lut)[Q_HEADER_POSITION];
}

static inline int ql_valid(int position, int chunk) {
  const int n = position - chunk * QL_CHUNK;
  return n < 0 ? 0 : (n > QL_CHUNK ? QL_CHUNK : n);
}

// RoPE with FP32 cos/sin carried as three BF16 parts (as in q_rope64).
static __attribute__((noinline)) void ql_rope64(const bfloat16 *__restrict row,
                                                const bfloat16 *__restrict lut,
                                                bfloat16 *__restrict out) {
  for (int i = 0; i < 32; i += 16) {
    const emu_bf16 first = aie::load_v<16>(row + i);
    const emu_bf16 second = aie::load_v<16>(row + 32 + i);
    emu_acc a = aie::mul(first, aie::load_v<16>(lut + 64 + i));
    a = aie::mac(a, first, aie::load_v<16>(lut + 32 + i));
    a = aie::mac(a, first, aie::load_v<16>(lut + i));
    emu_acc s = aie::mul(second, aie::load_v<16>(lut + Q_HEADER_SIN + 64 + i));
    s = aie::mac(s, second, aie::load_v<16>(lut + Q_HEADER_SIN + 32 + i));
    s = aie::mac(s, second, aie::load_v<16>(lut + Q_HEADER_SIN + i));
    aie::store_v(out + i, emu_round(aie::sub(a.template to_vector<float>(),
                                             s.template to_vector<float>())));
    emu_acc b = aie::mul(second, aie::load_v<16>(lut + 64 + i));
    b = aie::mac(b, second, aie::load_v<16>(lut + 32 + i));
    b = aie::mac(b, second, aie::load_v<16>(lut + i));
    emu_acc c = aie::mul(first, aie::load_v<16>(lut + Q_HEADER_SIN + 64 + i));
    c = aie::mac(c, first, aie::load_v<16>(lut + Q_HEADER_SIN + 32 + i));
    c = aie::mac(c, first, aie::load_v<16>(lut + Q_HEADER_SIN + i));
    aie::store_v(out + 32 + i, emu_round(aie::add(b.template to_vector<float>(),
                                                  c.template to_vector<float>())));
  }
}

// qkv row r of the layer lives at slot (r / 192) * 896 + r % 192.
static inline const bfloat16 *ql_head(const bfloat16 *joined, int head) {
  const int row = head * 64;
  return joined + (row / Q_QKV_ROWS) * Q_SLICE + row % Q_QKV_ROWS;
}

static inline float ql_dot64(const bfloat16 *__restrict a,
                             const bfloat16 *__restrict b) {
  aie::accum<accfloat, 32> total = aie::zeros<accfloat, 32>();
  total = aie::mac(total, aie::load_v<32>(a), aie::load_v<32>(b));
  total = aie::mac(total, aie::load_v<32>(a + 32), aie::load_v<32>(b + 32));
  return q_reduce(total);
}

extern "C" {

// First cache object: [LUT (cos 3x32 | sin 3x32 | position u16) | hidden].
void ql_hub_init(const bfloat16 *__restrict header, bfloat16 *__restrict lut,
                 bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_LUT; i += 32)
    aie::store_v(lut + i, aie::load_v<32>(header + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 32)
    aie::store_v(broadcast + i, aie::load_v<32>(header + Q_HEADER_HIDDEN + i));
}

void ql_copy_vector(const bfloat16 *__restrict input,
                    bfloat16 *__restrict output) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_VECTOR; i += 32)
    aie::store_v(output + i, aie::load_v<32>(input + i));
}

void ql_attn_begin(const bfloat16 *__restrict joined,
                   const bfloat16 *__restrict lut, bfloat16 *__restrict q,
                   float *__restrict scores, float *__restrict acc,
                   bfloat16 *__restrict kv_new, int32_t kv_head) {
  bfloat16 *new_key = kv_new + kv_head * 128;
  bfloat16 *new_value = new_key + 64;
  ql_rope64(ql_head(joined, 14 + kv_head), lut, new_key);
  const bfloat16 *value_row = ql_head(joined, 16 + kv_head);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 64; i += 32)
    aie::store_v(new_value + i, aie::load_v<32>(value_row + i));
  for (int h = 0; h < 7; ++h) {
    bfloat16 *qh = q + h * 64;
    ql_rope64(ql_head(joined, kv_head * 7 + h), lut, qh);
    scores[QL_CUR + h] = ql_dot64(qh, new_key);
  }
  const emu_f32 zero = aie::zeros<float, 16>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < 7 * 64; i += 16)
    aie::store_v(acc + i, zero);
}

// Pass 1: FP32 scores of the seven queries against one transposed key chunk.
// All 64 columns are written; those at or past `position` are never read
// (the softmax re-writes the current position's slot).
void ql_attn_scores(const bfloat16 *__restrict kt,
                    const bfloat16 *__restrict lut,
                    const bfloat16 *__restrict q, float *__restrict scores,
                    int32_t chunk) {
  if (ql_valid(ql_position(lut), chunk) == 0)
    return;
  for (int h = 0; h < 7; ++h) {
    const bfloat16 *qh = q + h * 64;
    float *out = scores + h * QL_SC + chunk * QL_CHUNK;
    emu_acc a0 = aie::zeros<accfloat, 16>();
    emu_acc a1 = aie::zeros<accfloat, 16>();
    emu_acc a2 = aie::zeros<accfloat, 16>();
    emu_acc a3 = aie::zeros<accfloat, 16>();
    for (int d = 0; d < 64; ++d) {
      const emu_bf16 qd = aie::broadcast<bfloat16, 16>(qh[d]);
      const bfloat16 *row = kt + d * QL_CHUNK;
      a0 = aie::mac(a0, aie::load_v<16>(row), qd);
      a1 = aie::mac(a1, aie::load_v<16>(row + 16), qd);
      a2 = aie::mac(a2, aie::load_v<16>(row + 32), qd);
      a3 = aie::mac(a3, aie::load_v<16>(row + 48), qd);
    }
    aie::store_v(out, a0.template to_vector<float>());
    aie::store_v(out + 16, a1.template to_vector<float>());
    aie::store_v(out + 32, a2.template to_vector<float>());
    aie::store_v(out + 48, a3.template to_vector<float>());
  }
}

// Softmax numerators in place of the scores, and 1/sum per head. Same FP32
// arithmetic as q_attention: exp(s * 0.125 - max * 0.125).
void ql_attn_softmax(const bfloat16 *__restrict lut, float *__restrict scores) {
  const int position = ql_position(lut);
  const int count = position + 1;
  const int vectors = (count + 15) / 16;
  for (int h = 0; h < 7; ++h) {
    float *score = scores + h * QL_SC;
    score[position] = scores[QL_CUR + h];
    for (int i = count; i < vectors * 16; ++i)
      score[i] = score[0];
    emu_f32 peak = aie::load_v<16>(score);
    for (int v = 1; v < vectors; ++v)
      peak = aie::max(peak, aie::load_v<16>(score + v * 16));
    const float maximum = aie::reduce_max(peak) * 0.125f;
    for (int v = 0; v < vectors; ++v) {
      const emu_f32 scaled = emu_mul_fb(aie::load_v<16>(score + v * 16),
                                        aie::broadcast<bfloat16, 16>(0.125f));
      aie::store_v(score + v * 16, emu_exp(aie::sub(scaled, emu_splat(maximum))));
    }
    for (int i = count; i < vectors * 16; ++i)
      score[i] = 0.0f;
    emu_f32 total = aie::zeros<float, 16>();
    for (int v = 0; v < vectors; ++v)
      total = aie::add(total, aie::load_v<16>(score + v * 16));
    const emu_f32 inv = emu_reciprocal(emu_splat(aie::reduce_add(total)));
    scores[QL_INV + h] = inv[0];
  }
}

// Pass 2: accumulate p * V of one chunk (p split into hi/mid/lo BF16 parts).
void ql_attn_values(const bfloat16 *__restrict v,
                    const bfloat16 *__restrict lut,
                    const float *__restrict scores, float *__restrict acc,
                    int32_t chunk) {
  const int n = ql_valid(ql_position(lut), chunk);
  if (n == 0)
    return;
  alignas(32) bfloat16 p_hi[16];
  alignas(32) bfloat16 p_mid[16];
  alignas(32) bfloat16 p_lo[16];
  for (int h = 0; h < 7; ++h) {
    const float *e = scores + h * QL_SC + chunk * QL_CHUNK;
    const emu_f32 inv = emu_splat(scores[QL_INV + h]);
    float *o = acc + h * 64;
    emu_acc r0, r1, r2, r3;
    r0.from_vector(aie::load_v<16>(o));
    r1.from_vector(aie::load_v<16>(o + 16));
    r2.from_vector(aie::load_v<16>(o + 32));
    r3.from_vector(aie::load_v<16>(o + 48));
    for (int b = 0; b < n; b += 16) {
      const emu_split parts = emu_split3(emu_mul_ff(aie::load_v<16>(e + b), inv));
      aie::store_v(p_hi, parts.hi);
      aie::store_v(p_mid, parts.mid);
      aie::store_v(p_lo, parts.lo);
      const int m = n - b < 16 ? n - b : 16;
      for (int t = 0; t < m; ++t) {
        const bfloat16 *row = v + (b + t) * 64;
        const emu_bf16 lo = aie::broadcast<bfloat16, 16>(p_lo[t]);
        const emu_bf16 mid = aie::broadcast<bfloat16, 16>(p_mid[t]);
        const emu_bf16 hi = aie::broadcast<bfloat16, 16>(p_hi[t]);
        const emu_bf16 v0 = aie::load_v<16>(row);
        const emu_bf16 v1 = aie::load_v<16>(row + 16);
        const emu_bf16 v2 = aie::load_v<16>(row + 32);
        const emu_bf16 v3 = aie::load_v<16>(row + 48);
        r0 = aie::mac(aie::mac(aie::mac(r0, v0, lo), v0, mid), v0, hi);
        r1 = aie::mac(aie::mac(aie::mac(r1, v1, lo), v1, mid), v1, hi);
        r2 = aie::mac(aie::mac(aie::mac(r2, v2, lo), v2, mid), v2, hi);
        r3 = aie::mac(aie::mac(aie::mac(r3, v3, lo), v3, mid), v3, hi);
      }
    }
    aie::store_v(o, r0.template to_vector<float>());
    aie::store_v(o + 16, r1.template to_vector<float>());
    aie::store_v(o + 32, r2.template to_vector<float>());
    aie::store_v(o + 48, r3.template to_vector<float>());
  }
}

// Add the current position's value and write the seven attended heads.
void ql_attn_end(const bfloat16 *__restrict kv_new,
                 const bfloat16 *__restrict lut,
                 const float *__restrict scores, const float *__restrict acc,
                 bfloat16 *__restrict broadcast, int32_t kv_head) {
  const int position = ql_position(lut);
  const int base = position & ~15;
  const int lane = position & 15;
  const bfloat16 *new_value = kv_new + kv_head * 128 + 64;
  alignas(32) bfloat16 p_hi[16];
  alignas(32) bfloat16 p_mid[16];
  alignas(32) bfloat16 p_lo[16];
  for (int h = 0; h < 7; ++h) {
    const emu_split parts = emu_split3(emu_mul_ff(
        aie::load_v<16>(scores + h * QL_SC + base), emu_splat(scores[QL_INV + h])));
    aie::store_v(p_hi, parts.hi);
    aie::store_v(p_mid, parts.mid);
    aie::store_v(p_lo, parts.lo);
    const emu_bf16 lo = aie::broadcast<bfloat16, 16>(p_lo[lane]);
    const emu_bf16 mid = aie::broadcast<bfloat16, 16>(p_mid[lane]);
    const emu_bf16 hi = aie::broadcast<bfloat16, 16>(p_hi[lane]);
#pragma clang loop unroll(disable)
    for (int dim = 0; dim < 64; dim += 16) {
      emu_acc result;
      result.from_vector(aie::load_v<16>(acc + h * 64 + dim));
      const emu_bf16 value = aie::load_v<16>(new_value + dim);
      result = aie::mac(aie::mac(aie::mac(result, value, lo), value, mid), value, hi);
      aie::store_v(broadcast + (kv_head * 7 + h) * 64 + dim,
                   emu_round(result.template to_vector<float>()));
    }
  }
}

} // extern "C"
