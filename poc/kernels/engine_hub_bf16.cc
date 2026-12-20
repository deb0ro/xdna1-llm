// Hub-tile kernels for the long-context SmolLM decoder engine.
//
// The K/V cache is streamed from DDR in 64-position chunks, so the context is
// no longer bounded by the hub tile's 64 KB data memory. For each KV head
// (three query heads) the hub runs two passes over the cache:
//
//   pass 1  K chunks (stored transposed, Kt[64 dims][64 positions]): scores
//           for 16 positions per vector MAC, kept for every position
//   softmax over all positions at once (same arithmetic as the 64-token
//           engine: FP32 max, BF16 LUT exp, one normalization)
//   pass 2  V chunks (V[64 positions][64 dims]): weighted sum in FP32
//
// The current position's key/value never come from the cache: they are taken
// from this token's qkv (after RoPE) and emitted in kv_new for the host to
// append. The position is carried as a raw uint16 in lut[64].
//
// Fixed-length copies are fully unrolled (see engine_bf16.cc for why).

#include <aie_api/aie.hpp>
#include <lut_based_ops.h>
#include <lut_based_ops.cpp>
#include <stdint.h>

static constexpr int HUB_QKV_ROWS = 160;
static constexpr int HUB_SLICE = 256;
static constexpr int HUB_HIDDEN = 576;
static constexpr int HUB_LUT = 128;       // header: [LUT | pad] then hidden
static constexpr int HUB_CHUNK = 64;      // positions per cache chunk
#ifndef HUB_MAX_CONTEXT
#define HUB_MAX_CONTEXT 1024
#endif
static constexpr int HUB_SC = HUB_MAX_CONTEXT + 16;  // score stride per head

static inline int32_t hub_position(const bfloat16 *lut) {
  return reinterpret_cast<const uint16_t *>(lut)[64];
}

static inline void hub_gather_head(const bfloat16 *__restrict joined,
                                   int first_row, bfloat16 *__restrict dst) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < 64; i += 16) {
    const int row = first_row + i;
    const int slot = (row / HUB_QKV_ROWS) * HUB_SLICE + row % HUB_QKV_ROWS;
    aie::store_v(dst + i, aie::load_v<16>(joined + slot));
  }
}

static inline void hub_rope64(bfloat16 *__restrict row,
                              const bfloat16 *__restrict lut) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < 32; i += 16) {
    const auto first = aie::load_v<16>(row + i);
    const auto second = aie::load_v<16>(row + 32 + i);
    const auto cosine = aie::load_v<16>(lut + i);
    const auto sine = aie::load_v<16>(lut + 32 + i);
    const aie::vector<bfloat16, 16> first_out =
        aie::sub(aie::mul(first, cosine), aie::mul(second, sine));
    const aie::vector<bfloat16, 16> second_out =
        aie::add(aie::mul(first, sine), aie::mul(second, cosine));
    aie::store_v(row + i, first_out);
    aie::store_v(row + 32 + i, second_out);
  }
}

static inline float hub_dot64(const bfloat16 *__restrict lhs,
                              const bfloat16 *__restrict rhs) {
  aie::accum<accfloat, 32> total = aie::zeros<accfloat, 32>();
  #pragma clang loop unroll(full)
  for (int dim = 0; dim < 64; dim += 32)
    total = aie::add(total, aie::mul(aie::load_v<32>(lhs + dim),
                                     aie::load_v<32>(rhs + dim)));
  return aie::reduce_add<float>(total);
}

// Same softmax as eng_softmax_weights in engine_bf16.cc.
static inline void hub_softmax(float *__restrict score, int count,
                               bfloat16 *__restrict weights) {
  const int vectors = (count + 15) / 16;
  for (int i = count; i < vectors * 16; ++i)
    score[i] = score[0];
  aie::vector<float, 16> peak = aie::load_v<16>(score);
  for (int v = 1; v < vectors; ++v)
    peak = aie::max(peak, aie::load_v<16>(score + v * 16));
  const aie::vector<float, 16> maximum =
      aie::broadcast<float, 16>(aie::reduce_max(peak));
  const aie::vector<bfloat16, 16> eighth = aie::broadcast<bfloat16, 16>(0.125f);
  for (int v = 0; v < vectors; ++v) {
    aie::accum<accfloat, 16> diff;
    diff.from_vector(aie::sub(aie::load_v<16>(score + v * 16), maximum));
    const aie::vector<bfloat16, 16> scaled =
        aie::mul(diff.template to_vector<bfloat16>(), eighth)
            .template to_vector<bfloat16>();
    const aie::accum<accfloat, 16> e = getExpBf16(scaled);
    aie::store_v(weights + v * 16, e.template to_vector<bfloat16>());
  }
  for (int i = count; i < vectors * 16; ++i)
    weights[i] = static_cast<bfloat16>(0.0f);
  aie::accum<accfloat, 16> total = aie::zeros<accfloat, 16>();
  for (int v = 0; v < vectors; ++v)
    total = aie::add(total, aie::load_v<16>(weights + v * 16));
  const float sum = aie::reduce_add(total.template to_vector<float>());
  const aie::vector<bfloat16, 16> inv =
      aie::broadcast<bfloat16, 16>(getInvBf16(sum));
  for (int v = 0; v < vectors; ++v)
    aie::store_v(weights + v * 16,
                 aie::mul(aie::load_v<16>(weights + v * 16), inv)
                     .template to_vector<bfloat16>());
}

// Valid cached positions in chunk c (those strictly before `position`).
static inline int hub_valid(int32_t position, int32_t chunk) {
  int n = position - chunk * HUB_CHUNK;
  return n < 0 ? 0 : (n > HUB_CHUNK ? HUB_CHUNK : n);
}

extern "C" {

// First header object: [LUT (cos 32 | sin 32 | position u16) | pad | hidden].
void hub_init(const bfloat16 *__restrict header, bfloat16 *__restrict lut,
              bfloat16 *__restrict broadcast) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < HUB_LUT; i += 16)
    aie::store_v(lut + i, aie::load_v<16>(header + i));
  #pragma clang loop unroll(full)
  for (int i = 0; i < HUB_HIDDEN; i += 16)
    aie::store_v(broadcast + i, aie::load_v<16>(header + HUB_LUT + i));
}

void hub_copy1536(const bfloat16 *__restrict input,
                  bfloat16 *__restrict output) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < 1536; i += 32)
    aie::store_v(output + i, aie::load_v<32>(input + i));
}

// Gather + RoPE the new key, gather the new value (into kv_new), gather + RoPE
// the three queries, store each query's score against the new key in the
// per-head "current" slot, and clear the FP32 output accumulators.
void hub_attn_begin(const bfloat16 *__restrict joined,
                    const bfloat16 *__restrict lut, bfloat16 *__restrict q,
                    float *__restrict scores, float *__restrict acc,
                    bfloat16 *__restrict kv_new, int32_t kv_head) {
  bfloat16 *new_key = kv_new + kv_head * 128;
  bfloat16 *new_value = new_key + 64;
  hub_gather_head(joined, 576 + kv_head * 64, new_key);
  hub_rope64(new_key, lut);
  hub_gather_head(joined, 768 + kv_head * 64, new_value);
  for (int h = 0; h < 3; ++h) {
    bfloat16 *qh = q + h * 64;
    hub_gather_head(joined, (kv_head * 3 + h) * 64, qh);
    hub_rope64(qh, lut);
    scores[3 * HUB_SC + h] = hub_dot64(qh, new_key);
  }
  const aie::vector<float, 16> zero = aie::zeros<float, 16>();
  #pragma clang loop unroll(full)
  for (int i = 0; i < 3 * 64; i += 16)
    aie::store_v(acc + i, zero);
}

// Pass 1: scores of the three queries against one transposed key chunk.
// All 64 columns are computed (four accumulators share each broadcast query
// element); columns at or past `position` hold stale values that the softmax
// never reads, and the current position's slot is rewritten there.
void hub_attn_scores(const bfloat16 *__restrict kt,
                     const bfloat16 *__restrict lut,
                     const bfloat16 *__restrict q, float *__restrict scores,
                     int32_t chunk) {
  if (hub_valid(hub_position(lut), chunk) == 0)
    return;
  for (int h = 0; h < 3; ++h) {
    const bfloat16 *qh = q + h * 64;
    float *out = scores + h * HUB_SC + chunk * HUB_CHUNK;
    aie::accum<accfloat, 16> a0 = aie::zeros<accfloat, 16>();
    aie::accum<accfloat, 16> a1 = aie::zeros<accfloat, 16>();
    aie::accum<accfloat, 16> a2 = aie::zeros<accfloat, 16>();
    aie::accum<accfloat, 16> a3 = aie::zeros<accfloat, 16>();
    for (int d = 0; d < 64; ++d) {
      const auto qd = aie::broadcast<bfloat16, 16>(qh[d]);
      const bfloat16 *row = kt + d * HUB_CHUNK;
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

// Softmax over positions 0..position (the current one from its own slot).
void hub_attn_softmax(const bfloat16 *__restrict lut, float *__restrict scores,
                      bfloat16 *__restrict weights) {
  const int32_t position = hub_position(lut);
  for (int h = 0; h < 3; ++h) {
    float *s = scores + h * HUB_SC;
    s[position] = scores[3 * HUB_SC + h];
    hub_softmax(s, position + 1, weights + h * HUB_SC);
  }
}

// Pass 2: accumulate weighted values of one chunk into the FP32 outputs;
// four accumulators (one per 16 dims) share each broadcast weight.
void hub_attn_values(const bfloat16 *__restrict v,
                     const bfloat16 *__restrict lut,
                     const bfloat16 *__restrict weights, float *__restrict acc,
                     int32_t chunk) {
  const int n = hub_valid(hub_position(lut), chunk);
  if (n == 0)
    return;
  for (int h = 0; h < 3; ++h) {
    const bfloat16 *w = weights + h * HUB_SC + chunk * HUB_CHUNK;
    float *o = acc + h * 64;
    aie::accum<accfloat, 16> r0, r1, r2, r3;
    r0.from_vector(aie::load_v<16>(o));
    r1.from_vector(aie::load_v<16>(o + 16));
    r2.from_vector(aie::load_v<16>(o + 32));
    r3.from_vector(aie::load_v<16>(o + 48));
    for (int t = 0; t < n; ++t) {
      const auto wt = aie::broadcast<bfloat16, 16>(w[t]);
      const bfloat16 *row = v + t * 64;
      r0 = aie::mac(r0, aie::load_v<16>(row), wt);
      r1 = aie::mac(r1, aie::load_v<16>(row + 16), wt);
      r2 = aie::mac(r2, aie::load_v<16>(row + 32), wt);
      r3 = aie::mac(r3, aie::load_v<16>(row + 48), wt);
    }
    aie::store_v(o, r0.template to_vector<float>());
    aie::store_v(o + 16, r1.template to_vector<float>());
    aie::store_v(o + 32, r2.template to_vector<float>());
    aie::store_v(o + 48, r3.template to_vector<float>());
  }
}

// Add the current position's value and write the three attended heads.
void hub_attn_end(const bfloat16 *__restrict kv_new,
                  const bfloat16 *__restrict lut,
                  const bfloat16 *__restrict weights,
                  const float *__restrict acc, bfloat16 *__restrict broadcast,
                  int32_t kv_head) {
  const int32_t position = hub_position(lut);
  const bfloat16 *new_value = kv_new + kv_head * 128 + 64;
  for (int h = 0; h < 3; ++h) {
    const auto wcur =
        aie::broadcast<bfloat16, 16>(weights[h * HUB_SC + position]);
    #pragma clang loop unroll(full)
    for (int dim = 0; dim < 64; dim += 16) {
      aie::accum<accfloat, 16> result;
      result.from_vector(aie::load_v<16>(acc + h * 64 + dim));
      result = aie::mac(result, aie::load_v<16>(new_value + dim), wcur);
      aie::store_v(broadcast + (kv_head * 3 + h) * 64 + dim,
                   result.template to_vector<bfloat16>());
    }
  }
}

} // extern "C"
