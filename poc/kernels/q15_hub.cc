// Hub-tile kernels of the Qwen2.5-1.5B decoder engine (designs/q15_engine.py).
//
// Same two-pass chunked attention as qwen_long_hub.cc (FP32-emulated scores,
// softmax and weighted sum), for Qwen2.5-1.5B's heads: head_dim 128, six
// query heads per KV head. A cache chunk holds 32 positions of one head
// (Kt[128 dims][32 positions] or V[32 positions][128 dims], 8 KB).
//
// qkv layout in the joined vector: tiles 0-3 hold query heads 3t..3t+2 at
// slots t*768 + j*128, tile 4 the two key heads, tile 5 the two value heads.
#include "q15_common.h"

#ifndef QH_MAX_CONTEXT
#define QH_MAX_CONTEXT 512
#endif
static constexpr int QH_CHUNK = 32;
static constexpr int QH_HPK = Q_HPK;                // query heads per KV head
static constexpr int QH_SC = QH_MAX_CONTEXT + 16;   // score stride per query head
static constexpr int QH_CUR = QH_HPK * QH_SC;       // current-position scores
static constexpr int QH_INV = QH_CUR + 8;           // reciprocal sums
static constexpr float QH_SCALE = 0.08838834764831845f;  // 1/sqrt(128)

static inline int qh_position(const bfloat16 *lut) {
  return reinterpret_cast<const uint16_t *>(lut)[Q_HEADER_POSITION];
}

static inline int qh_valid(int position, int chunk) {
  const int n = position - chunk * QH_CHUNK;
  return n < 0 ? 0 : (n > QH_CHUNK ? QH_CHUNK : n);
}

static inline const bfloat16 *qh_query(const bfloat16 *joined, int head) {
  return joined + (head / Q_HEADS_PER_TILE) * Q_SLICE + (head % Q_HEADS_PER_TILE) * Q_HEAD_DIM;
}

// RoPE over 64 pairs with FP32 cos/sin carried as three BF16 parts.
static __attribute__((noinline)) void qh_rope128(const bfloat16 *__restrict row,
                                                 const bfloat16 *__restrict lut,
                                                 bfloat16 *__restrict out) {
  for (int i = 0; i < 64; i += 16) {
    const emu_bf16 first = aie::load_v<16>(row + i);
    const emu_bf16 second = aie::load_v<16>(row + 64 + i);
    emu_acc a = aie::mul(first, aie::load_v<16>(lut + 128 + i));
    a = aie::mac(a, first, aie::load_v<16>(lut + 64 + i));
    a = aie::mac(a, first, aie::load_v<16>(lut + i));
    emu_acc s = aie::mul(second, aie::load_v<16>(lut + Q_HEADER_SIN + 128 + i));
    s = aie::mac(s, second, aie::load_v<16>(lut + Q_HEADER_SIN + 64 + i));
    s = aie::mac(s, second, aie::load_v<16>(lut + Q_HEADER_SIN + i));
    aie::store_v(out + i, emu_round(aie::sub(a.template to_vector<float>(),
                                             s.template to_vector<float>())));
    emu_acc b = aie::mul(second, aie::load_v<16>(lut + 128 + i));
    b = aie::mac(b, second, aie::load_v<16>(lut + 64 + i));
    b = aie::mac(b, second, aie::load_v<16>(lut + i));
    emu_acc c = aie::mul(first, aie::load_v<16>(lut + Q_HEADER_SIN + 128 + i));
    c = aie::mac(c, first, aie::load_v<16>(lut + Q_HEADER_SIN + 64 + i));
    c = aie::mac(c, first, aie::load_v<16>(lut + Q_HEADER_SIN + i));
    aie::store_v(out + 64 + i, emu_round(aie::add(b.template to_vector<float>(),
                                                  c.template to_vector<float>())));
  }
}

static inline float qh_dot128(const bfloat16 *__restrict a, const bfloat16 *__restrict b) {
  aie::accum<accfloat, 32> total = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HEAD_DIM; i += 32)
    total = aie::mac(total, aie::load_v<32>(a + i), aie::load_v<32>(b + i));
  return q_reduce(total);
}

extern "C" {

void h_init(const bfloat16 *__restrict header, bfloat16 *__restrict lut,
            bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_LUT; i += 32)
    aie::store_v(lut + i, aie::load_v<32>(header + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 32)
    aie::store_v(broadcast + i, aie::load_v<32>(header + Q_HEADER_HIDDEN + i));
}

void h_copy_vector(const bfloat16 *__restrict input, bfloat16 *__restrict output) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_VECTOR; i += 32)
    aie::store_v(output + i, aie::load_v<32>(input + i));
}

void h_attn_begin(const bfloat16 *__restrict joined, const bfloat16 *__restrict lut,
                  bfloat16 *__restrict q, float *__restrict scores, float *__restrict acc,
                  bfloat16 *__restrict kv_new, int32_t kv_head) {
  bfloat16 *new_key = kv_new + kv_head * 2 * Q_HEAD_DIM;
  bfloat16 *new_value = new_key + Q_HEAD_DIM;
  qh_rope128(joined + 4 * Q_SLICE + kv_head * Q_HEAD_DIM, lut, new_key);
  const bfloat16 *value_row = joined + 5 * Q_SLICE + kv_head * Q_HEAD_DIM;
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HEAD_DIM; i += 32)
    aie::store_v(new_value + i, aie::load_v<32>(value_row + i));
  for (int h = 0; h < QH_HPK; ++h) {
    bfloat16 *qh = q + h * Q_HEAD_DIM;
    qh_rope128(qh_query(joined, kv_head * QH_HPK + h), lut, qh);
    scores[QH_CUR + h] = qh_dot128(qh, new_key);
  }
  const emu_f32 zero = aie::zeros<float, 16>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < QH_HPK * Q_HEAD_DIM; i += 16)
    aie::store_v(acc + i, zero);
}

// Pass 1: FP32 scores of the six queries against one transposed key chunk
// (all 32 columns; those at or past `position` are never read).
void h_attn_scores(const bfloat16 *__restrict kt, const bfloat16 *__restrict lut,
                   const bfloat16 *__restrict q, float *__restrict scores, int32_t chunk) {
  if (qh_valid(qh_position(lut), chunk) == 0)
    return;
#pragma clang loop unroll(disable)
  for (int h = 0; h < QH_HPK; ++h) {
    const bfloat16 *qh = q + h * Q_HEAD_DIM;
    float *out = scores + h * QH_SC + chunk * QH_CHUNK;
    emu_acc a0 = aie::zeros<accfloat, 16>();
    emu_acc a1 = aie::zeros<accfloat, 16>();
#pragma clang loop unroll(disable)
    for (int d = 0; d < Q_HEAD_DIM; ++d) {
      const emu_bf16 qd = aie::broadcast<bfloat16, 16>(qh[d]);
      const bfloat16 *row = kt + d * QH_CHUNK;
      a0 = aie::mac(a0, aie::load_v<16>(row), qd);
      a1 = aie::mac(a1, aie::load_v<16>(row + 16), qd);
    }
    aie::store_v(out, a0.template to_vector<float>());
    aie::store_v(out + 16, a1.template to_vector<float>());
  }
}

// Softmax numerators exp(scale * (s - max)) in place of the scores, 1/sum per head.
void h_attn_softmax(const bfloat16 *__restrict lut, float *__restrict scores) {
  const int position = qh_position(lut);
  const int count = position + 1;
  const int vectors = (count + 15) / 16;
#pragma clang loop unroll(disable)
  for (int h = 0; h < QH_HPK; ++h) {
    float *score = scores + h * QH_SC;
    score[position] = scores[QH_CUR + h];
    for (int i = count; i < vectors * 16; ++i)
      score[i] = score[0];
    emu_f32 peak = aie::load_v<16>(score);
    for (int v = 1; v < vectors; ++v)
      peak = aie::max(peak, aie::load_v<16>(score + v * 16));
    const emu_f32 scale = emu_splat(QH_SCALE);
    const emu_f32 maximum = emu_mul_ff(emu_splat(aie::reduce_max(peak)), scale);
    for (int v = 0; v < vectors; ++v) {
      const emu_f32 scaled = emu_mul_ff(aie::load_v<16>(score + v * 16), scale);
      aie::store_v(score + v * 16, emu_exp(aie::sub(scaled, maximum)));
    }
    for (int i = count; i < vectors * 16; ++i)
      score[i] = 0.0f;
    emu_f32 total = aie::zeros<float, 16>();
    for (int v = 0; v < vectors; ++v)
      total = aie::add(total, aie::load_v<16>(score + v * 16));
    const emu_f32 inv = emu_reciprocal(emu_splat(aie::reduce_add(total)));
    scores[QH_INV + h] = inv[0];
  }
}

// Pass 2: accumulate p * V of one chunk, p split into hi/mid/lo BF16 parts;
// the 128 output dims are done in two halves of four accumulators.
void h_attn_values(const bfloat16 *__restrict v, const bfloat16 *__restrict lut,
                   const float *__restrict scores, float *__restrict acc, int32_t chunk) {
  const int n = qh_valid(qh_position(lut), chunk);
  if (n == 0)
    return;
  alignas(32) bfloat16 p_hi[32];
  alignas(32) bfloat16 p_mid[32];
  alignas(32) bfloat16 p_lo[32];
  for (int h = 0; h < QH_HPK; ++h) {
    const float *e = scores + h * QH_SC + chunk * QH_CHUNK;
    const emu_f32 inv = emu_splat(scores[QH_INV + h]);
    for (int b = 0; b < n; b += 16) {
      const emu_split parts = emu_split3(emu_mul_ff(aie::load_v<16>(e + b), inv));
      aie::store_v(p_hi + b, parts.hi);
      aie::store_v(p_mid + b, parts.mid);
      aie::store_v(p_lo + b, parts.lo);
    }
    for (int half = 0; half < 2; ++half) {
      float *o = acc + h * Q_HEAD_DIM + half * 64;
      emu_acc r0, r1, r2, r3;
      r0.from_vector(aie::load_v<16>(o));
      r1.from_vector(aie::load_v<16>(o + 16));
      r2.from_vector(aie::load_v<16>(o + 32));
      r3.from_vector(aie::load_v<16>(o + 48));
      for (int t = 0; t < n; ++t) {
        const bfloat16 *row = v + t * Q_HEAD_DIM + half * 64;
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
      aie::store_v(o, r0.template to_vector<float>());
      aie::store_v(o + 16, r1.template to_vector<float>());
      aie::store_v(o + 32, r2.template to_vector<float>());
      aie::store_v(o + 48, r3.template to_vector<float>());
    }
  }
}

// Add the current position's value and write the six attended heads.
void h_attn_end(const bfloat16 *__restrict kv_new, const bfloat16 *__restrict lut,
                const float *__restrict scores, const float *__restrict acc,
                bfloat16 *__restrict broadcast, int32_t kv_head) {
  const int position = qh_position(lut);
  const int base = position & ~15;
  const int lane = position & 15;
  const bfloat16 *new_value = kv_new + kv_head * 2 * Q_HEAD_DIM + Q_HEAD_DIM;
  alignas(32) bfloat16 p_hi[16];
  alignas(32) bfloat16 p_mid[16];
  alignas(32) bfloat16 p_lo[16];
  for (int h = 0; h < QH_HPK; ++h) {
    const emu_split parts = emu_split3(emu_mul_ff(
        aie::load_v<16>(scores + h * QH_SC + base), emu_splat(scores[QH_INV + h])));
    aie::store_v(p_hi, parts.hi);
    aie::store_v(p_mid, parts.mid);
    aie::store_v(p_lo, parts.lo);
    const emu_bf16 lo = aie::broadcast<bfloat16, 16>(p_lo[lane]);
    const emu_bf16 mid = aie::broadcast<bfloat16, 16>(p_mid[lane]);
    const emu_bf16 hi = aie::broadcast<bfloat16, 16>(p_hi[lane]);
#pragma clang loop unroll(disable)
    for (int dim = 0; dim < Q_HEAD_DIM; dim += 16) {
      emu_acc result;
      result.from_vector(aie::load_v<16>(acc + h * Q_HEAD_DIM + dim));
      const emu_bf16 value = aie::load_v<16>(new_value + dim);
      result = aie::mac(aie::mac(aie::mac(result, value, lo), value, mid), value, hi);
      aie::store_v(broadcast + (kv_head * QH_HPK + h) * Q_HEAD_DIM + dim,
                   emu_round(result.template to_vector<float>()));
    }
  }
}

} // extern "C"
