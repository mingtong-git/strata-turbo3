// include/strata/kernels/kv_t3.hpp - TURBO3 KV storage with Walsh-Hadamard rotation (`--kv turbo3`).
//
// The third compressed KV format, after INT8 (kv_q8.hpp) and rotated Q4_0 (kv_q4.hpp). K and V are rotated by
// the same orthonormal 256-point Hadamard matrix Q4_0 uses (fwht256_cuda; the state's kv_rot, set for this
// format exactly as for Q4_0), then every block of 128 rotated values is stored as one block_t3_0 (50 bytes):
// an fp16 corrected norm, 32 bytes of 2-bit index parts and 16 bytes of index sign bits.
//
// The codec is the TurboQuant scalar quantizer of the llama.cpp fork (ggml-turbo-quant.c, itself a port of
// TheTom/llama-cpp-turboquant; the block layout mirrors the fork's block_turbo3_0 in ggml-common.h): for a
// block x with n = ||x||2 and u = x / n, each u_j maps to the nearest of the 8 Lloyd-Max centroids below
// (optimal for a unit Gaussian coordinate, which is what a coordinate of a random unit vector is); the stored
// norm is n / ||c||2 with c the chosen centroid vector, so dequantization y = c * stored_norm restores the
// block's energy. Element j's 3-bit index packs as the fork packs it: low 2 bits in qs[j / 4] at shift
// 2 * (j % 4), high bit in signs[j / 8] at bit (j % 8).
//
// 100 bytes per 256-value head row, 400 bytes per cell at 2 KV heads - against INT8's 1,584 B/cell and
// Q4_0's 576 B/cell. The point of the format: at 400 B/cell the full 131,072-cell context is ~600 MiB of KV,
// so every cell can stay resident in VRAM and the pinned-RAM streaming path retires (measured in
// strata_tq_stage12_20261204.md). There is no mean-centering sidecar (the fork's KMEAN tables): rotation-only
// is the design under test, gated by kv_t3_parity and the needle/quality checks.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int QK_T3 = 128;   ///< values per turbo3 block

#pragma pack(push, 1)
struct block_t3_0 {
    uint16_t d;         ///< corrected norm (fp16 bits): ||x||2 / ||centroid vector||2
    uint8_t qs[32];     ///< low 2 bits of each element's 3-bit centroid index, 4 elements per byte
    uint8_t signs[16];  ///< high bit of each element's index, 8 elements per byte
};
#pragma pack(pop)

static_assert(sizeof(block_t3_0) == 50, "block_t3_0 must stay 50 bytes (ggml block_turbo3_0)");

/// The 3-bit Lloyd-Max centroids for a unit Gaussian (the fork's TURBO3_CENTROIDS in ggml-turbo-quant.c).
inline constexpr float kT3Centroids[8] = {-0.190207f, -0.118786f, -0.066822f, -0.021663f,
                                          0.021663f,  0.066822f,  0.118786f,  0.190207f};
/// Decision midpoints between neighbouring centroids (the fork's TURBO3_MIDPOINTS).
inline constexpr float kT3Midpoints[7] = {-0.1544965f, -0.0928040f, -0.0442425f, 0.0f,
                                          0.0442425f,  0.0928040f,  0.1544965f};

/// Bytes one head row of `head_dim` values takes in TURBO3: (head_dim / 128) blocks of 50 bytes.
inline uint64_t kv_t3_bytes_per_head(int head_dim) { return (uint64_t) (head_dim / QK_T3) * sizeof(block_t3_0); }

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_t3_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_t3_bytes_per_head((int) s.head_dim) * 2;
}

/// The centroid index of one normalized value (host/reference form; the CUDA twin is in kv_t3.cu).
inline int t3_quantize_index(float u) {
    int idx = 0;
    while (idx < 7 && u > kT3Midpoints[idx]) ++idx;
    return idx;
}

/// Append the (already rotated) cell at step[kStepPos]. With a host copy (KV streaming) it is written there
/// too, and to VRAM only if its block is resident.
void kv_append_t3_step(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host = nullptr);

void kv_append_t3_steps(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host = nullptr);

/// The prompt path: T consecutive (rotated) cells from pos0, K/V [T, n_head_kv, 256]; also into `stage`
/// (identity layout, the one-layer staging pool of a streamed session) when given.
void kv_append_t3(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, int64_t pos0, int64_t T,
                  const float* K, const float* V, const QsaShapes& s, void* stream,
                  const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (still rotated).
void kv_gather_t3_step(const uint8_t* k_t3, const uint8_t* v_t3, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
