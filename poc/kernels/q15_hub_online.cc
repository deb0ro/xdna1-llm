// Hub-tile kernels of the W4A8 Qwen2.5 engines (designs/q15w4_engine.py,
// q3w4_engine.py): single-pass attention with an online softmax, on the
// BF16 matrix unit.
//
// q15_hub.cc keeps every score of the context (two passes: scores, then
// softmax and values), which caps the context at 512 in 64 KB. Here the cache
// streams K and V chunk by chunk (K0, V0, K1, V1, ..., 32 positions x 128 dims
// each, 8 KB) and each query head keeps a running maximum m, sum l and
// unnormalized output acc:
//
//   m' = max(m, max_t s_t),  a = exp(m - m'),  p_t = exp(s_t - m')
//   l' = a l + sum_t p_t,    acc' = a acc + sum_t p_t v_t
//
// with s the scaled scores; the output is acc / l. The current position is
// folded in first (m = its score, l = 1, acc = its value), so the state is
// never empty.
//
// Scores and values are matrix products of the (up to) eight query heads of a
// KV head, on aie::mmul<8, 8, 4> (BF16 in, FP32 accumulation):
//   S[8 heads][32 t]    = Q[8][128] x Kt[128][32]
//   acc[8 heads][128 d] += P[8][32] x V[32][128]   (P = p in two BF16 parts)
// The host stores the cache chunks in the matrix unit's tile order (npu_engine
// Qwen15Engine): a K chunk as 16 x 8 tiles of Kt[8 dims][4 positions], a V
// chunk as 4 x 32 tiles of V[8 positions][4 dims]. Q, P and acc live in the
// corresponding A / C tile orders on the hub.
#include "q15_common.h"
#include "q_fast.h"

static constexpr int QH_CHUNK = 32;
static constexpr int QH_HPK = Q_HPK;  // query heads per KV head (<= 8)
static constexpr int QH_ROWS = 8;     // matrix rows (heads, zero-padded)
static constexpr float QH_SCALE = 0.08838834764831845f;  // 1/sqrt(128)
// State buffer (floats): m[16] | l[16] | scores/weights as 8 C tiles [8 h][4 t]
// | P tiles (BF16): hi[4][8 h][8 t], mid[4][8 h][8 t].
static constexpr int QH_M = 0;
static constexpr int QH_L = 16;
static constexpr int QH_S = 32;
static constexpr int QH_P = QH_S + QH_ROWS * QH_CHUNK;  // in floats
// Query buffer (BF16): rows [8][128], then A tiles [16 d-blocks][8 h][8 d].
static constexpr int QH_QT = QH_ROWS * Q_HEAD_DIM;

using qh_mmul = aie::mmul<8, 8, 4, bfloat16, bfloat16>;

static_assert(QH_HPK <= QH_ROWS, "at most eight query heads per KV head");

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

// A 32-lane C-tile vector holding per-head values: lane h*4 + j = v[h].
static inline void qh_rows(const float *v, float *out32) {
  for (int h = 0; h < QH_ROWS; ++h)
    for (int j = 0; j < 4; ++j)
      out32[h * 4 + j] = v[h];
}

// One C tile (32 FP32 values at x) times per-lane factors f[32], two-part
// products. Float arithmetic stays on 16-lane vectors: 32-lane float
// subtractions gave wrong low halves (llvm-aie 21.0.0.2026072001).
static __attribute__((always_inline)) inline aie::vector<float, 32>
qh_mul32(const float *x, const float *f) {
  return aie::concat(f_mul_ff(aie::load_v<16>(x), aie::load_v<16>(f)),
                     f_mul_ff(aie::load_v<16>(x + 16), aie::load_v<16>(f + 16)));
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

// Two hubs (designs/q3h2_engine.py), one per KV head. Hub B works on a copy of
// the header (lut only), gets its cache as [K chunk | V chunk] objects, and
// hands hub A its attended heads (slots 1024..2047 of a 2048-slot object) and
// then tile 6's slices (slots 0..639) over shared memory.
void h_init_lut(const bfloat16 *__restrict header, bfloat16 *__restrict lut) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_LUT; i += 32)
    aie::store_v(lut + i, aie::load_v<32>(header + i));
}

void h_attn_keys(const bfloat16 *__restrict kt, const bfloat16 *__restrict lut,
                 const bfloat16 *__restrict q, float *__restrict st, int32_t chunk);
void h_attn_values(const bfloat16 *__restrict v, const bfloat16 *__restrict lut,
                   float *__restrict st, float *__restrict acc, int32_t chunk);

void h_attn_kv(const bfloat16 *__restrict pair, const bfloat16 *__restrict lut,
               const bfloat16 *__restrict q, float *__restrict st, float *__restrict acc,
               int32_t chunk) {
  h_attn_keys(pair, lut, q, st, chunk);
  h_attn_values(pair + 32 * Q_HEAD_DIM, lut, st, acc, chunk);
}

void h_merge_half(const bfloat16 *__restrict from_b, bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = Q_HPK * Q_HEAD_DIM; i < 2 * Q_HPK * Q_HEAD_DIM; i += 32)
    aie::store_v(broadcast + i, aie::load_v<32>(from_b + i));
}

void h_attn_end(const bfloat16 *__restrict lut, const float *__restrict st,
                const float *__restrict acc, bfloat16 *__restrict broadcast, int32_t kv_head);

// hub B's h_attn_end into its 2048-slot object for hub A (a separate symbol:
// the MLIR function type differs)
void h_attn_end_b(const bfloat16 *__restrict lut, const float *__restrict st,
                  const float *__restrict acc, bfloat16 *__restrict out, int32_t kv_head) {
  h_attn_end(lut, st, acc, out, kv_head);
}

#if QCFG_TILES > 6
void h_copy_vector2b(const bfloat16 *__restrict six, const bfloat16 *__restrict from_b,
                     bfloat16 *__restrict output) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 6 * Q_SLICE; i += 32)
    aie::store_v(output + i, aie::load_v<32>(six + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_VECTOR - 6 * Q_SLICE; i += 32)
    aie::store_v(output + 6 * Q_SLICE + i, aie::load_v<32>(from_b + i));
}

void h_fwd_seventh(const bfloat16 *__restrict seventh, bfloat16 *__restrict to_a) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_VECTOR - 6 * Q_SLICE; i += 32)
    aie::store_v(to_a + i, aie::load_v<32>(seventh + i));
}

// Seven GEMV tiles: tiles 0-5 arrive joined (six slices), tile 6's slice over
// shared memory; forward both as one broadcast vector.
void h_copy_vector2(const bfloat16 *__restrict six, const bfloat16 *__restrict seventh,
                    bfloat16 *__restrict output) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 6 * Q_SLICE; i += 32)
    aie::store_v(output + i, aie::load_v<32>(six + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_VECTOR - 6 * Q_SLICE; i += 32)
    aie::store_v(output + 6 * Q_SLICE + i, aie::load_v<32>(seventh + i));
}
#endif

// Cache chunks this token streams: max(1, ceil(position / 32)), capped at
// max_chunks (the dynamic-window engines read ctl[0] as the chunk loop bound;
// the host patches the cache DMA to the same count).
void h_chunk_count(const bfloat16 *__restrict lut, int32_t *__restrict ctl, int32_t max_chunks) {
  int n = (qh_position(lut) + QH_CHUNK - 1) / QH_CHUNK;
  n = n < 1 ? 1 : (n > max_chunks ? max_chunks : n);
  ctl[0] = n;
}

// RoPE the new key and the queries (rows and A tiles), emit the new K/V, and
// start every head's state with the current position: m = its scaled score,
// l = 1, acc = v.
void h_attn_begin(const bfloat16 *__restrict joined, const bfloat16 *__restrict lut,
                  bfloat16 *__restrict q, float *__restrict st, float *__restrict acc,
                  bfloat16 *__restrict kv_new, int32_t kv_head) {
  bfloat16 *new_key = kv_new + kv_head * 2 * Q_HEAD_DIM;
  bfloat16 *new_value = new_key + Q_HEAD_DIM;
  qh_rope128(joined + 4 * Q_SLICE + kv_head * Q_HEAD_DIM, lut, new_key);
  const bfloat16 *value_row = joined + 5 * Q_SLICE + kv_head * Q_HEAD_DIM;
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HEAD_DIM; i += 32)
    aie::store_v(new_value + i, aie::load_v<32>(value_row + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2 * QH_ROWS * Q_HEAD_DIM; i += 32)
    aie::store_v(q + i, aie::zeros<bfloat16, 32>());
  alignas(64) float raw[16];
  aie::store_v(raw, aie::zeros<float, 16>());
  for (int h = 0; h < QH_HPK; ++h) {
    bfloat16 *qh = q + h * Q_HEAD_DIM;
    qh_rope128(qh_query(joined, kv_head * QH_HPK + h), lut, qh);
    raw[h] = qh_dot128(qh, new_key);
#pragma clang loop unroll(disable)
    for (int db = 0; db < Q_HEAD_DIM / 8; ++db)
      aie::store_v(q + QH_QT + db * 64 + h * 8, aie::load_v<8>(qh + db * 8));
  }
  aie::store_v(st + QH_M, f_mul_ff(aie::load_v<16>(raw), emu_splat(QH_SCALE)));
  aie::store_v(st + QH_L, emu_splat(1.0f));
  alignas(64) float v16[16];
  alignas(64) float tile[32];
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HEAD_DIM; i += 16) {
    aie::store_v(v16, emu_widen(aie::load_v<16>(value_row + i)));
#pragma clang loop unroll(disable)
    for (int j = 0; j < 4; ++j) {  // C tile nb = i/4 + j: every row = v[nb*4 .. nb*4+4)
      for (int e = 0; e < 32; ++e)
        tile[e] = v16[j * 4 + e % 4];
      aie::store_v(acc + (i / 4 + j) * 32, aie::load_v<32>(tile));
    }
  }
}

// Scaled scores of the queries against one key chunk (8 C tiles [8 h][4 t]);
// positions at or past the valid count get -1e30 (never the maximum).
void h_attn_keys(const bfloat16 *__restrict kt, const bfloat16 *__restrict lut,
                 const bfloat16 *__restrict q, float *__restrict st, int32_t chunk) {
  const int n = qh_valid(qh_position(lut), chunk);
  if (n == 0)
    return;
  const bfloat16 *qt = q + QH_QT;
  const emu_f32 scale = emu_splat(QH_SCALE);
#pragma clang loop unroll(disable)
  for (int tb = 0; tb < QH_CHUNK / 4; ++tb) {
    qh_mmul c;
    c.mul(aie::load_v<64>(qt), aie::load_v<32>(kt + tb * 32));
#pragma clang loop unroll(disable)
    for (int db = 1; db < Q_HEAD_DIM / 8; ++db)
      c.mac(aie::load_v<64>(qt + db * 64), aie::load_v<32>(kt + (db * 8 + tb) * 32));
    float *out = st + QH_S + tb * 32;
    aie::store_v(out, c.template to_vector<float>());
    aie::store_v(out, f_mul_ff(aie::load_v<16>(out), scale));
    aie::store_v(out + 16, f_mul_ff(aie::load_v<16>(out + 16), scale));
  }
  for (int t = n; t < QH_CHUNK; ++t)
    for (int h = 0; h < QH_ROWS; ++h)
      st[QH_S + (t / 4) * 32 + h * 4 + t % 4] = -1e30f;
}

// Online-softmax update of every head with one value chunk.
void h_attn_values(const bfloat16 *__restrict v, const bfloat16 *__restrict lut,
                   float *__restrict st, float *__restrict acc, int32_t chunk) {
  const int n = qh_valid(qh_position(lut), chunk);
  if (n == 0)
    return;
  float *s = st + QH_S;
  // New maxima and the rescale factors a = exp(m - m') of all heads at once.
  emu_f32 mx_lo = aie::load_v<16>(s), mx_hi = aie::load_v<16>(s + 16);
#pragma clang loop unroll(disable)
  for (int tb = 1; tb < QH_CHUNK / 4; ++tb) {
    mx_lo = aie::max(mx_lo, aie::load_v<16>(s + tb * 32));
    mx_hi = aie::max(mx_hi, aie::load_v<16>(s + tb * 32 + 16));
  }
  alignas(64) float lanes[32];
  aie::store_v(lanes, mx_lo);
  aie::store_v(lanes + 16, mx_hi);
  alignas(64) float peak[16];
  aie::store_v(peak, aie::load_v<16>(st + QH_M));
  for (int h = 0; h < QH_ROWS; ++h)
    for (int j = 0; j < 4; ++j)
      if (lanes[h * 4 + j] > peak[h])
        peak[h] = lanes[h * 4 + j];
  alignas(64) float scale[16];
  aie::store_v(scale, f_exp(aie::sub(aie::load_v<16>(st + QH_M), aie::load_v<16>(peak))));
  aie::store_v(st + QH_M, aie::load_v<16>(peak));
  // p = exp(s - m') in place of the scores (zero past the valid count).
  alignas(64) float mrow[32];
  qh_rows(peak, mrow);
  const emu_f32 m_lo = aie::load_v<16>(mrow), m_hi = aie::load_v<16>(mrow + 16);
#pragma clang loop unroll(disable)
  for (int tb = 0; tb < QH_CHUNK / 4; ++tb) {
    emu_f32 e_lo = aie::zeros<float, 16>(), e_hi = aie::zeros<float, 16>();
    if (tb * 4 < n) {
      e_lo = f_exp(aie::sub(aie::load_v<16>(s + tb * 32), m_lo));
      e_hi = f_exp(aie::sub(aie::load_v<16>(s + tb * 32 + 16), m_hi));
    }
    aie::store_v(s + tb * 32, e_lo);
    aie::store_v(s + tb * 32 + 16, e_hi);
  }
  for (int t = n; t < QH_CHUNK; ++t)
    for (int h = 0; h < QH_ROWS; ++h)
      s[(t / 4) * 32 + h * 4 + t % 4] = 0.0f;
  emu_f32 sum_lo = aie::zeros<float, 16>(), sum_hi = aie::zeros<float, 16>();
#pragma clang loop unroll(disable)
  for (int tb = 0; tb < QH_CHUNK / 4; ++tb) {
    sum_lo = aie::add(sum_lo, aie::load_v<16>(s + tb * 32));
    sum_hi = aie::add(sum_hi, aie::load_v<16>(s + tb * 32 + 16));
  }
  // l' = a l + sum p
  aie::store_v(lanes, sum_lo);
  aie::store_v(lanes + 16, sum_hi);
  alignas(64) float lsum[16];
  aie::store_v(lsum, aie::zeros<float, 16>());
  for (int h = 0; h < QH_ROWS; ++h)
    lsum[h] = (lanes[h * 4] + lanes[h * 4 + 1]) + (lanes[h * 4 + 2] + lanes[h * 4 + 3]);
  aie::store_v(st + QH_L, aie::add(f_mul_ff(aie::load_v<16>(st + QH_L), aie::load_v<16>(scale)),
                                   aie::load_v<16>(lsum)));
  // P A tiles [8 h][8 t] in two BF16 parts: rows of C tiles 2k and 2k+1.
  bfloat16 *p_hi = reinterpret_cast<bfloat16 *>(st + QH_P);
  bfloat16 *p_mid = p_hi + 4 * 64;
  const int tiles = (n + 7) / 8;
  for (int k = 0; k < tiles; ++k) {
    const float *e0 = s + 2 * k * 32;
    const float *e1 = e0 + 32;
    const f_split a0 = f_split2(aie::load_v<16>(e0));
    const f_split a1 = f_split2(aie::load_v<16>(e0 + 16));
    const f_split b0 = f_split2(aie::load_v<16>(e1));
    const f_split b1 = f_split2(aie::load_v<16>(e1 + 16));
    const auto hi = aie::interleave_zip(aie::concat(a0.hi, a1.hi), aie::concat(b0.hi, b1.hi), 4);
    const auto mid = aie::interleave_zip(aie::concat(a0.mid, a1.mid), aie::concat(b0.mid, b1.mid), 4);
    aie::store_v(p_hi + k * 64, hi.first);
    aie::store_v(p_hi + k * 64 + 32, hi.second);
    aie::store_v(p_mid + k * 64, mid.first);
    aie::store_v(p_mid + k * 64 + 32, mid.second);
  }
  // acc' = a acc + P V (the rescale only when some maximum moved).
  bool rescale = false;
  for (int h = 0; h < QH_ROWS; ++h)
    rescale |= scale[h] != 1.0f;
  alignas(64) float arow[32];
  qh_rows(scale, arow);
#pragma clang loop unroll(disable)
  for (int nb = 0; nb < Q_HEAD_DIM / 4; ++nb) {
    aie::vector<float, 32> prev = aie::load_v<32>(acc + nb * 32);
    if (rescale)
      prev = qh_mul32(acc + nb * 32, arow);
    qh_mmul c(prev);
#pragma clang loop unroll(disable)
    for (int k = 0; k < tiles; ++k) {
      const aie::vector<bfloat16, 32> b = aie::load_v<32>(v + (k * 32 + nb) * 32);
      c.mac(aie::load_v<64>(p_hi + k * 64), b);
      c.mac(aie::load_v<64>(p_mid + k * 64), b);
    }
    aie::store_v(acc + nb * 32, c.template to_vector<float>());
  }
}

// Normalize (acc / l) and write the attended heads of this KV head.
void h_attn_end(const bfloat16 *__restrict lut, const float *__restrict st,
                const float *__restrict acc, bfloat16 *__restrict broadcast, int32_t kv_head) {
  alignas(64) float inv[16];
  aie::store_v(inv, f_reciprocal(aie::load_v<16>(st + QH_L)));
  alignas(64) float irow[32];
  qh_rows(inv, irow);
  bfloat16 *out = broadcast + kv_head * QH_HPK * Q_HEAD_DIM;
#pragma clang loop unroll(disable)
  for (int nb = 0; nb < Q_HEAD_DIM / 4; nb += 2) {
    const aie::vector<float, 32> o0 = qh_mul32(acc + nb * 32, irow);
    const aie::vector<float, 32> o1 = qh_mul32(acc + (nb + 1) * 32, irow);
    const aie::vector<bfloat16, 32> b0 =
        aie::concat(emu_round(o0.template extract<16>(0)), emu_round(o0.template extract<16>(1)));
    const aie::vector<bfloat16, 32> b1 =
        aie::concat(emu_round(o1.template extract<16>(0)), emu_round(o1.template extract<16>(1)));
    // rows h of the two tiles, side by side: dims nb*4 .. nb*4+8 of head h
    const auto z = aie::interleave_zip(b0, b1, 4);
    const aie::vector<bfloat16, 64> rows = aie::concat(z.first, z.second);
    for (int h = 0; h < QH_HPK; ++h)
      aie::store_v(out + h * Q_HEAD_DIM + nb * 4, rows.template extract<8>(h));
  }
}

#ifdef QH_TEST
// test_hub.py: raw state (544 floats) and the first 992 accumulator floats.
void h_dump(const float *__restrict st, const float *__restrict acc, bfloat16 *__restrict out) {
  float *o = reinterpret_cast<float *>(out);
  for (int i = 0; i < 544; ++i)
    o[i] = st[i];
  for (int i = 0; i < 992; ++i)
    o[544 + i] = acc[i];
}
#endif

} // extern "C"
