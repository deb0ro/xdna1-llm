// Hub-tile kernels of the Qwen3-30B-A3B MoE engine (designs/qmoe_engine.py):
// the online-softmax attention of q15_hub_online.cc (included) plus
//
//  - two KV heads per hub, one after the other (hub A: KV heads 0-1 with query
//    heads 0-15, hub B: KV heads 2-3 with query heads 16-31);
//  - the sum of the seven GEMV tiles' partial expert outputs.
//
// qkv slices (768 slots): tiles 0-4 query heads 6t..6t+5, tile 5 query heads
// 30-31, key heads 0-1, value heads 0-1, tile 6 (to hub B only) key heads 2-3,
// value heads 2-3.
#include "q15_hub_online.cc"

static constexpr int QM_PARTIAL = 512;   // partial-sum rows per round

// h_attn_begin with the key / value rows given explicitly and the query heads
// qhead0..qhead0+8 (qk-norm is already applied, on the GEMV tiles).
static __attribute__((noinline)) void qm_begin(const bfloat16 *__restrict joined,
                                               const bfloat16 *__restrict key_row,
                                               const bfloat16 *__restrict value_row,
                                               const bfloat16 *__restrict lut,
                                               bfloat16 *__restrict q, float *__restrict st,
                                               float *__restrict acc, bfloat16 *__restrict kv_new,
                                               int qhead0) {
  bfloat16 *new_key = kv_new;
  bfloat16 *new_value = kv_new + Q_HEAD_DIM;
  qh_rope128(key_row, lut, new_key);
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
    qh_rope128(qh_query(joined, qhead0 + h), lut, qh);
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
    for (int j = 0; j < 4; ++j) {
      for (int e = 0; e < 32; ++e)
        tile[e] = v16[j * 4 + e % 4];
      aie::store_v(acc + (i / 4 + j) * 32, aie::load_v<32>(tile));
    }
  }
}

extern "C" {

// Hub A: LUT, then the first broadcast [hidden | 48 FP32 routing weights |
// q_norm and k_norm gammas].
void hm_init(const bfloat16 *__restrict header, bfloat16 *__restrict lut,
             bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_LUT; i += 32)
    aie::store_v(lut + i, aie::load_v<32>(header + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN + 96 + 2 * Q_HEAD_DIM; i += 32)
    aie::store_v(broadcast + i, aie::load_v<32>(header + Q_HEADER_HIDDEN + i));
}

void hm_init_lut(const bfloat16 *__restrict header, bfloat16 *__restrict lut) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_LUT; i += 32)
    aie::store_v(lut + i, aie::load_v<32>(header + i));
}

// Hub A, KV head kv (0-1): key/value rows in tile 5's slice (slots 2-5).
void hm_begin_a(const bfloat16 *__restrict joined, const bfloat16 *__restrict lut,
                bfloat16 *__restrict q, float *__restrict st, float *__restrict acc,
                bfloat16 *__restrict kv_new, int32_t kv) {
  const bfloat16 *t5 = joined + 5 * Q_SLICE;
  qm_begin(joined, t5 + (2 + kv) * Q_HEAD_DIM, t5 + (4 + kv) * Q_HEAD_DIM, lut, q, st, acc,
           kv_new + kv * 2 * Q_HEAD_DIM, kv * QH_HPK);
}

// Hub B, its KV head kv (global 2 + kv): key/value rows in tile 6's slice.
void hm_begin_b(const bfloat16 *__restrict joined, const bfloat16 *__restrict seventh,
                const bfloat16 *__restrict lut, bfloat16 *__restrict q, float *__restrict st,
                float *__restrict acc, bfloat16 *__restrict kv_new, int32_t kv) {
  qm_begin(joined, seventh + kv * Q_HEAD_DIM, seventh + (2 + kv) * Q_HEAD_DIM, lut, q, st, acc,
           kv_new + kv * 2 * Q_HEAD_DIM, (2 + kv) * QH_HPK);
}

// Hub A: hub B's attended heads 16-31 into broadcast[2048..4096).
void hm_merge(const bfloat16 *__restrict from_b, bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2 * QH_HPK * Q_HEAD_DIM; i += 32)
    aie::store_v(broadcast + 2 * QH_HPK * Q_HEAD_DIM + i, aie::load_v<32>(from_b + i));
}

// Round r of the expert reduction: rows r*512.. of the MoE output = the sum
// of the six joined slices' and tile 6's (from hub B) first 512 values.
void hm_sum(const bfloat16 *__restrict six, const bfloat16 *__restrict from_b,
            bfloat16 *__restrict staging, int32_t r) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < QM_PARTIAL; i += 16) {
    emu_f32 s = emu_widen(aie::load_v<16>(from_b + i));
    for (int t = 0; t < 6; ++t)
      s = aie::add(s, emu_widen(aie::load_v<16>(six + t * Q_SLICE + i)));
    aie::store_v(staging + r * QM_PARTIAL + i, emu_round(s));
  }
}

void hm_moe_out(const bfloat16 *__restrict staging, bfloat16 *__restrict broadcast) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 32)
    aie::store_v(broadcast + i, aie::load_v<32>(staging + i));
}

} // extern "C"
