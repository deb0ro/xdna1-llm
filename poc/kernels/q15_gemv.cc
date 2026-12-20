// GEMV-tile kernels of the Qwen2.5-1.5B decoder engine (designs/q15_engine.py).
// The hub's kernels live in q15_hub.cc (16 KB of program memory per core).
#include "q15_common.h"

// One out-of-line copy loop shared by the copy kernels: the GEMV tile's
// program sits right at the 16 KB program-memory limit.
static __attribute__((noinline)) void g_copy(const bfloat16 *__restrict src,
                                             bfloat16 *__restrict dst, int n) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i += 32)
    aie::store_v(dst + i, aie::load_v<32>(src + i));
}

extern "C" {

// First 1536 values of a broadcast vector (initial hidden state, attended heads).
void g_load_hidden(const bfloat16 *__restrict broadcast, bfloat16 *__restrict hidden) {
  g_copy(broadcast, hidden, Q_HIDDEN);
}

// RMSNorm with the gamma at the start of a parameter block.
void g_norm_params(const bfloat16 *__restrict hidden, const bfloat16 *__restrict params,
                   bfloat16 *__restrict output) {
  q_rmsnorm(hidden, params, output);
}

void g_norm_local(const bfloat16 *__restrict hidden, const bfloat16 *__restrict gamma,
                  bfloat16 *__restrict output) {
  q_rmsnorm(hidden, gamma, output);
}

// Parameter block 0 is [input gamma | post-attention gamma]; keep the latter.
void g_save_gamma(const bfloat16 *__restrict params, bfloat16 *__restrict gamma_post) {
  g_copy(params + Q_HIDDEN, gamma_post, Q_HIDDEN);
}

// Parameter block 1 carries this tile's FP32 qkv bias (as BF16 bit pairs).
void g_save_bias(const bfloat16 *__restrict params, float *__restrict bias_f32) {
  g_copy(params, reinterpret_cast<bfloat16 *>(bias_f32), 2 * Q_QKV_ROWS);
}

void g_gemv(const bfloat16 *__restrict weights, const bfloat16 *__restrict activation,
            bfloat16 *__restrict output, int32_t offset) {
  q_gemv2(weights, activation, output, offset);
}

void g_gemv_group(const bfloat16 *__restrict weights, const bfloat16 *__restrict activation,
                  bfloat16 *__restrict output, int32_t offset) {
  q_gemv2(weights, activation, output, offset);
}

// qkv = bf16(bf16(projection) + bias) over the tile's (up to) 384 rows; tiles
// with 256 rows carry a zero bias in the rest.
void g_add_bias(bfloat16 *__restrict slice, const float *__restrict bias_f32) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_QKV_ROWS; i += 16) {
    const emu_f32 sum =
        aie::add(emu_widen(aie::load_v<16>(slice + i)), aie::load_v<16>(bias_f32 + i));
    aie::store_v(slice + i, emu_round(sum));
  }
}

// hidden = bf16(hidden + projection): every tile produced 256 consecutive
// rows at slot tile * 768, so the gather is a plain aligned vector copy.
void g_residual(bfloat16 *__restrict hidden, const bfloat16 *__restrict broadcast,
                bfloat16 *__restrict scratch) {
#pragma clang loop unroll(disable)
  for (int tile = 0; tile < 6; ++tile)
#pragma clang loop unroll(disable)
    for (int i = 0; i < Q_OUT_ROWS; i += 32)
      aie::store_v(scratch + tile * Q_OUT_ROWS + i,
                   aie::load_v<32>(broadcast + tile * Q_SLICE + i));
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_HIDDEN; i += 16)
    aie::store_v(hidden + i, q_add_round(aie::load_v<16>(hidden + i),
                                         aie::load_v<16>(scratch + i)));
}

// SiLU(gate) * up for 16 values: bf16((gate / (1 + exp(-gate))) * up).
void g_silu16(const bfloat16 *__restrict gate, const bfloat16 *__restrict up,
              bfloat16 *__restrict output, int32_t offset) {
  const emu_f32 g = emu_widen(aie::load_v<16>(gate));
  const emu_f32 e = emu_exp(aie::sub(aie::zeros<float, 16>(), g));
  const emu_f32 denominator = aie::add(emu_splat(1.0f), e);
  const emu_f32 silu = emu_mul_ff(g, emu_reciprocal(denominator));
  aie::store_v(output + offset, emu_round(emu_mul_fb(silu, aie::load_v<16>(up))));
}

// Zero an MLP slice past the tile's rows (stale memory could hold NaN/Inf
// patterns, and the down projection multiplies those slots by zero weights).
void g_zero_tail(bfloat16 *__restrict slice, int32_t start) {
#pragma clang loop unroll(disable)
  for (int i = start; i < Q_SLICE; i += 16)
    aie::store_v(slice + i, aie::zeros<bfloat16, 16>());
}

// Down projection, one MLP half: a block is 4 rows x one 768-column chunk of
// the half's activation; partial sums (4 rows x 32 FP32 lanes) persist over
// the six chunks. The second half starts each row's accumulator from the
// first half's total (lane 0), so no scalar (soft-float) add is needed.
void g_down_block(const bfloat16 *__restrict weights, const bfloat16 *__restrict mlp,
                  float *__restrict partial, int32_t chunk, const float *__restrict rows,
                  int32_t offset, int32_t half) {
  const bfloat16 *activation = mlp + chunk * Q_SLICE;
  for (int row = 0; row < 4; ++row) {
    aie::accum<accfloat, 32> total;
    if (chunk == 0) {
      aie::vector<float, 32> start = aie::zeros<float, 32>();
      if (half)
        start[0] = rows[offset + row];
      total.from_vector(start);
    } else {
      total.from_vector(aie::load_v<32>(partial + row * 32));
    }
#pragma clang loop unroll(disable)
    for (int col = 0; col < Q_SLICE; col += 32)
      total = aie::mac(total, aie::load_v<32>(weights + row * Q_SLICE + col),
                       aie::load_v<32>(activation + col));
    aie::store_v(partial + row * 32, total.template to_vector<float>());
  }
}

// The four rows' totals (after half 0: that half's sums; after half 1: the
// full down projection) into this tile's 256 FP32 down rows.
void g_down_half(const float *__restrict partial, float *__restrict rows, int32_t offset) {
  for (int row = 0; row < 4; ++row)
    rows[offset + row] = aie::reduce_add(aie::load_v<32>(partial + row * 32));
}

// Round the 256 FP32 down rows to BF16 into the result slice.
void g_down_emit(const float *__restrict rows, bfloat16 *__restrict slice) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < Q_OUT_ROWS; i += 16)
    aie::store_v(slice + i, emu_round(aie::load_v<16>(rows + i)));
}

} // extern "C"
