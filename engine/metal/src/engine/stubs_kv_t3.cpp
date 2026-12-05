// metal/src/engine/stubs_kv_t3.cpp - the TURBO3 KV entry points (include/strata/kernels/kv_t3.hpp,
// src/kernels/cuda/kv_t3.cu).  The shared host files (src/core/layer.cpp, src/core/verify.cpp,
// src/prefill/prefill.cpp) call them behind the runtime kv_t3 flag, but the codec is CUDA / HIP only:
// the Metal engine never enables TURBO3 KV, so none of these is reached.  They exist so the shared
// host files link, in the style of tools/gen_stubs.py's output; each stops the engine with its name,
// like stubs.cpp, if it is ever reached.
//   kv_append_t3_step    one (already rotated) cell at a decode step, into the paged TURBO3 pool
//   kv_append_t3_steps   the batched form for speculative verify
//   kv_append_t3         the prompt path's batch append
//   kv_gather_t3_step    gather cells named by ids into FP16 scratch

#include <cstdint>

#include "strata/kernels/kv_t3.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {
void kv_append_t3_step(uint8_t* p0, uint8_t* p1, const int32_t* p2, const int32_t* p3, const float* p4,
                       const float* p5, const QsaShapes& p6, void* p7, const KvHostPools* p8) {
    strata::metal_engine::missing("strata::kernels::kv_append_t3_step");
}
void kv_append_t3_steps(uint8_t* p0, uint8_t* p1, const int32_t* p2, const int32_t* p3, int p4, int p5,
                        const float* p6, const float* p7, const QsaShapes& p8, void* p9,
                        const KvHostPools* p10) {
    strata::metal_engine::missing("strata::kernels::kv_append_t3_steps");
}
void kv_append_t3(uint8_t* p0, uint8_t* p1, const int32_t* p2, int64_t p3, int64_t p4, const float* p5,
                  const float* p6, const QsaShapes& p7, void* p8, const KvHostPools* p9,
                  const KvHostPools* p10) {
    strata::metal_engine::missing("strata::kernels::kv_append_t3");
}
void kv_gather_t3_step(const uint8_t* p0, const uint8_t* p1, const int32_t* p2, const int32_t* p3,
                       const int32_t* p4, int64_t p5, const QsaShapes& p6, uint16_t* p7, uint16_t* p8,
                       void* p9) {
    strata::metal_engine::missing("strata::kernels::kv_gather_t3_step");
}
}  // namespace strata::kernels
