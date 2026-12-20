// Shared definitions of the Qwen2.5-1.5B decoder engine (designs/q15_engine.py).
//
// Same arithmetic as the Qwen2.5-0.5B engine (qwen_engine_common.h, from
// hawkpoint-npu-llm): FP32 accumulation, BF16 round-to-nearest-even at the
// reference's rounding points, FP32 RMSNorm/RoPE/softmax/SiLU through the
// vector-unit emulation in fp32_emulation.h. The 1.5B shapes need smaller
// pieces to fit a 64 KB tile: two weight rows per block (6 KB), a 768-slot
// result slice per tile and round, and the MLP computed in two halves.
#pragma once

#include "fp32_emulation.h"

// Model shape: Qwen2.5-1.5B by default; the W4A8 Qwen2.5-3B engine
// (designs/q3w4_engine.py) compiles the same sources with -DQCFG_* flags.
#ifndef QCFG_HIDDEN
#define QCFG_HIDDEN 1536
#define QCFG_SLICE 768
#define QCFG_HEADS_PER_TILE 3
#endif

static constexpr int Q_HIDDEN = QCFG_HIDDEN;
static constexpr int Q_SLICE = QCFG_SLICE;   // result slots per tile and round
// GEMV tiles and the joined / broadcast vector: six Q_SLICE slices by default;
// the seven-tile 3B engine (designs/q3w7_engine.py) adds a larger seventh slice
// and pads the quantized MLP activation to whole down-projection chunks.
#ifndef QCFG_TILES
#define QCFG_TILES 6
#endif
#ifndef QCFG_VECTOR
#define QCFG_VECTOR (6 * QCFG_SLICE)
#endif
#ifndef QCFG_VECTOR_PAD
#define QCFG_VECTOR_PAD QCFG_VECTOR
#endif
static constexpr int Q_TILES = QCFG_TILES;
static constexpr int Q_VECTOR = QCFG_VECTOR;
static constexpr int Q_VECTOR_PAD = QCFG_VECTOR_PAD;
static constexpr int Q_ROWS = 2;              // projection rows per weight block
static constexpr int Q_HEADS_PER_TILE = QCFG_HEADS_PER_TILE;  // query heads on tiles 0-3
static constexpr int Q_HEAD_DIM = 128;
static constexpr int Q_QKV_ROWS = Q_HEADS_PER_TILE * Q_HEAD_DIM;  // max qkv rows per tile
// o_proj / down_proj rows of each GEMV tile (multiples of 16); Q_OUT_ROWS is
// the largest.
#ifndef QCFG_OUT_LIST
#define QCFG_OUT_LIST 256, 256, 256, 256, 256, 256
#endif
static constexpr int Q_OUT_LIST[Q_TILES] = {QCFG_OUT_LIST};
static constexpr int q_max_out() {
  int m = 0;
  for (int t = 0; t < Q_TILES; ++t)
    m = Q_OUT_LIST[t] > m ? Q_OUT_LIST[t] : m;
  return m;
}
static constexpr int Q_OUT_ROWS = q_max_out();
#ifdef QCFG_HPK  // query heads per KV head (the MoE engine: 8, six heads per tile)
static constexpr int Q_HPK = QCFG_HPK;
#else
static constexpr int Q_HPK = 4 * Q_HEADS_PER_TILE / 2;  // query heads per KV head
#endif
// Header (first cache object): RoPE cos then sin, each as three BF16 parts of
// 64 values (hi, mid, lo); the position as a raw uint16; the token embedding.
static constexpr int Q_HEADER_SIN = 192;
static constexpr int Q_HEADER_POSITION = 384;
#ifdef QCFG_MOE  // then hidden, 48 FP32 routing weights, q_norm / k_norm gammas
static constexpr int Q_HEADER_HIDDEN = 512;
static constexpr int Q_HEADER_ROUTES = 512 + QCFG_HIDDEN;
static constexpr int Q_HEADER_QKGAMMA = 512 + QCFG_HIDDEN + 96;
static constexpr int Q_LUT = 512;
#else
static constexpr int Q_HEADER_HIDDEN = 512;
static constexpr int Q_LUT = 512;
#endif

static inline bfloat16 q_round(float value) {
  union {
    float f;
    uint32_t u;
  } input = {value};
  const uint32_t lsb = (input.u >> 16) & 1u;
  union {
    uint16_t u;
    bfloat16 b;
  } output = {static_cast<uint16_t>((input.u + 0x7fffu + lsb) >> 16)};
  return output.b;
}

static inline float q_rsqrt(float value) {
  const float half = 0.5f * value;
  union {
    float f;
    uint32_t i;
  } bits = {value};
  bits.i = 0x5f3759dfu - (bits.i >> 1);
  float estimate = bits.f;
  estimate *= 1.5f - half * estimate * estimate;
  estimate *= 1.5f - half * estimate * estimate;
  estimate *= 1.5f - half * estimate * estimate;
  return estimate;
}

static inline float q_reduce(aie::accum<accfloat, 32> total) {
  return aie::reduce_add(total.template to_vector<float>());
}

// RMSNorm as in the reference: FP32 mean of squares, inv = 1/sqrt(mean+eps),
// out = bf16((x * inv) * gamma) with FP32 rounding after each product.
static __attribute__((noinline)) void q_rmsnorm(const bfloat16 *__restrict input,
                                                const bfloat16 *__restrict gamma,
                                                bfloat16 *__restrict output) {
  aie::accum<accfloat, 32> squares = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 32) {
    const auto x = aie::load_v<32>(input + i);
    squares = aie::mac(squares, x, x);
  }
#ifdef Q_NO_SOFT_DIV
  const float mean = q_reduce(squares) * (1.0f / static_cast<float>(Q_HIDDEN));
#else
  const float mean = q_reduce(squares) / static_cast<float>(Q_HIDDEN);
#endif
  const emu_f32 inv = emu_splat(q_rsqrt(mean + 1e-6f));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 16) {
    const emu_f32 scaled = emu_mul_fb(inv, aie::load_v<16>(input + i));
    const emu_f32 result = emu_mul_fb(scaled, aie::load_v<16>(gamma + i));
    aie::store_v(output + i, emu_round(result));
  }
}

// FP32 dot products of two K=1536 weight rows with the activation, each
// rounded to BF16 once.
static __attribute__((noinline)) void q_gemv2(const bfloat16 *__restrict weights,
                                              const bfloat16 *__restrict activation,
                                              bfloat16 *__restrict output, int32_t offset) {
  for (int row = 0; row < Q_ROWS; ++row) {
    aie::accum<accfloat, 32> total = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
    for (int col = 0; col < Q_HIDDEN; col += 32)
      total = aie::mac(total, aie::load_v<32>(weights + row * Q_HIDDEN + col),
                       aie::load_v<32>(activation + col));
    output[offset + row] = q_round(q_reduce(total));
  }
}

static inline emu_bf16 q_add_round(emu_bf16 a, emu_bf16 b) {
  return emu_round(aie::add(emu_widen(a), emu_widen(b)));
}
