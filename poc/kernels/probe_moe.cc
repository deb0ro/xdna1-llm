// Probe kernel for probe_moe.py: running sum of each block's first int32 word.
#include <stdint.h>
extern "C" void probe_first_word(int8_t *w, int32_t *out, int32_t j) {
  if (j == 0) out[0] = 0;
  out[0] += *(int32_t *)w;
}
