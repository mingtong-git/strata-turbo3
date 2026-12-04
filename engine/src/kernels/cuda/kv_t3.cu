// src/kernels/cuda/kv_t3.cu - see include/strata/kernels/kv_t3.hpp.
//
// The quantizer/dequantizer pair for the TURBO3 KV format. One warp owns one 128-value block: lane l holds
// elements 4l..4l+3, two warp reductions give ||x||2 and ||c||2 (c = the chosen centroid vector), and the
// packing is the llama.cpp fork's block_turbo3_0 layout byte for byte (see the header). The caller rotates
// rows before appending and rotates queries / un-rotates outputs, exactly as for Q4_0 - nothing here knows
// about the rotation.
#include "strata/kernels/kv_t3.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata kv_t3: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float t3_centroid(int idx) {   // branchless twin of t3_centroid_dev
    const int m = (idx & 4) ? (idx & 3) : (3 - (idx & 3));
    const float mag = m == 0 ? 0.021663f : m == 1 ? 0.066822f : m == 2 ? 0.118786f : 0.190207f;
    return (idx & 4) ? mag : -mag;
}

__device__ __forceinline__ int t3_index(float u) {
    int idx = 0;
    idx += (u > -0.1544965f) ? 1 : 0;
    idx += (u > -0.0928040f) ? 1 : 0;
    idx += (u > -0.0442425f) ? 1 : 0;
    idx += (u > 0.0f) ? 1 : 0;
    idx += (u > 0.0442425f) ? 1 : 0;
    idx += (u > 0.0928040f) ? 1 : 0;
    idx += (u > 0.1544965f) ? 1 : 0;
    return idx;
}

// Quantize lane l's 4 values (elements 4l..4l+3 of the block) and store the block. All 32 lanes of the warp
// must call with their own x4 of the SAME block: the two norms are warp-wide.
__device__ __forceinline__ void t3_store(uint8_t* pool, long long row, int b, int lane, const float* x4,
                                         int bytes_per_head) {
    float ss = x4[0] * x4[0] + x4[1] * x4[1] + x4[2] * x4[2] + x4[3] * x4[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float n = sqrtf(ss);
    const float inv = n > 0.0f ? 1.0f / n : 0.0f;
    int idx[4];
    float cs = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        idx[m] = t3_index(x4[m] * inv);
        const float c = t3_centroid(idx[m]);
        cs += c * c;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
    const float cn = sqrtf(cs);
    const float dn = (n > 0.0f && cn > 0.0f) ? n / cn : 0.0f;
    block_t3_0* blk = reinterpret_cast<block_t3_0*>(pool + row * bytes_per_head) + b;
    // f16_from_f32, NOT __float2half/__half_as_ushort: on this toolchain (CUDA 12.9, sm_60) the intrinsic
    // pair silently stores wrong bits (the low byte comes out as trunc(value)) - the same failure f16_bits.hpp
    // documents from upstream's round 193, and the reason that header exists.
    if (lane == 0) blk->d = f16_from_f32(dn);
    blk->qs[lane] = (uint8_t) ((idx[0] & 3) | ((idx[1] & 3) << 2) | ((idx[2] & 3) << 4) | ((idx[3] & 3) << 6));
    const int hb = (idx[0] >> 2) | ((idx[1] >> 2) << 1) | ((idx[2] >> 2) << 2) | ((idx[3] >> 2) << 3);
    const int hb_next = __shfl_sync(0xffffffffu, hb, lane + 1 < 32 ? lane + 1 : 31);
    if ((lane & 1) == 0) blk->signs[lane / 2] = (uint8_t) (hb | (hb_next << 4));
}

__device__ __forceinline__ float t3_dequant(const block_t3_0* blk, float d, int j) {
    const int idx = ((blk->qs[j / 4] >> (2 * (j % 4))) & 3) | (((blk->signs[j / 8] >> (j % 8)) & 1) << 2);
    return t3_centroid(idx) * d;
}

// One block = one 128-value block of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void kv_append_t3_kernel(uint8_t* __restrict__ k_t3, uint8_t* __restrict__ v_t3,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes, const float* __restrict__ kcur,
                                    const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size,
                                    KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* src = (is_v ? vcur : kcur) + step_off + h * head_dim + b * QK_T3 + 4 * lane;
    const float x4[4] = {src[0], src[1], src[2], src[3]};
    const int bytes_per_head = (head_dim / QK_T3) * (int) sizeof(block_t3_0);
    const long long page = (long long) table[pos / page_size];
    const long long slot = (pos % page_size);
    if (page >= 0)
        t3_store(is_v ? v_t3 : k_t3, (page * kv_heads + h) * page_size + slot, b, lane, x4, bytes_per_head);
    if ((is_v ? host.v_t3 : host.k_t3) != nullptr)
        t3_store(is_v ? host.v_t3 : host.k_t3, ((pos / page_size) * kv_heads + h) * page_size + slot, b, lane, x4,
                 bytes_per_head);
}

// The prompt path: grid (T, kv_heads, blocks), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_t3_batch_kernel(uint8_t* __restrict__ k_t3, uint8_t* __restrict__ v_t3,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                          int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, lane = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float* src = (is_v ? V : K) + t * (kv_heads * head_dim) + h * head_dim + b * QK_T3 + 4 * lane;
    const float x4[4] = {src[0], src[1], src[2], src[3]};
    const int bytes_per_head = (head_dim / QK_T3) * (int) sizeof(block_t3_0);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0)
        t3_store(is_v ? v_t3 : k_t3, (page * kv_heads + h) * page_size + (pos % page_size), b, lane, x4,
                 bytes_per_head);
    if ((is_v ? host.v_t3 : host.k_t3) != nullptr)
        t3_store(is_v ? host.v_t3 : host.k_t3, row_id, b, lane, x4, bytes_per_head);
    if ((is_v ? stage.v_t3 : stage.k_t3) != nullptr)
        t3_store(is_v ? stage.v_t3 : stage.k_t3, row_id, b, lane, x4, bytes_per_head);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths): one work item per
// (cell, KV head, 128-block); 32 lanes x 4 elements cover the block.
__global__ void kv_gather_t3_kernel(const uint8_t* __restrict__ k_t3, const uint8_t* __restrict__ v_t3,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK_T3;                        // 2
    const int bytes_per_head = blocks_per_head * (int) sizeof(block_t3_0);   // 100
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_t3_0* k_blk = reinterpret_cast<const block_t3_0*>(k_t3 + row * bytes_per_head) + b;
    const block_t3_0* v_blk = reinterpret_cast<const block_t3_0*>(v_t3 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const long long dst_base = ((id * kv_heads + h) * head_dim) + b * QK_T3;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int j = 4 * t + m;
        k_scratch[dst_base + j] = f16_from_f32(t3_dequant(k_blk, kd, j));
        v_scratch[dst_base + j] = f16_from_f32(t3_dequant(v_blk, vd, j));
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}  // namespace

void kv_append_t3_steps(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_t3");
    const int planes = (v_t3 == nullptr || (v_t3 == k_t3 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK_T3), (unsigned) (n_steps * planes));
    kv_append_t3_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_t3, v_t3, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_t3 launch");
}

void kv_append_t3_step(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_t3_steps(k_t3, v_t3, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_t3(uint8_t* k_t3, uint8_t* v_t3, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host,
                  const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_t3");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK_T3));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_t3_batch_kernel<<<grid, 32, 0, cs>>>(k_t3, v_t3, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_t3 batch launch");
}

void kv_gather_t3_step(const uint8_t* k_t3, const uint8_t* v_t3, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK_T3);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_t3_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_t3, v_t3, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_t3 launch");
}

}  // namespace strata::kernels
