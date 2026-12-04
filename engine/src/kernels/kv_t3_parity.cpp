// src/kernels/kv_t3_parity.cpp - Parity test for TURBO3 KV cache with orthonormal Walsh-Hadamard rotation.
// Validates:
// 1. TURBO3 quantization and packing (128 values per block, 50 bytes) bitwise vs a host reference that
//    reproduces the kernel's warp reduction order (lane partials, then the xor butterfly).
// 2. kv_append_t3_step and kv_gather_t3_step through a paged pool against the host reference.
// 3. kv_append_t3 (the prompt path's batch append) against the same host reference.
// The codec is the llama.cpp fork's TurboQuant (ggml-turbo-quant.c): 3-bit Lloyd-Max centroids, the norm
// stored corrected by the centroid vector's own norm (see kv_t3.hpp).

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_t3.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// Exact CPU reference for Fast Walsh-Hadamard Transform (D = 256), as in kv_q4_parity.cpp.
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    const float scale = 1.0f / 16.0f;
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

// Host reference for TURBO3 quantization of 128 elements (1 block), reproducing kv_t3.cu's arithmetic:
// lane l sums elements 4l..4l+3 in order, then the xor butterfly (16, 8, 4, 2, 1) sums the lane partials;
// u = x * (1 / n); the stored norm is n / ||c||2 in fp16.
void quantize_block_t3_host(const float* x, k::block_t3_0& blk) {
    float ss[32], cs[32];
    int idx[128];
    for (int l = 0; l < 32; ++l) {
        ss[l] = x[4 * l] * x[4 * l] + x[4 * l + 1] * x[4 * l + 1] + x[4 * l + 2] * x[4 * l + 2] +
                x[4 * l + 3] * x[4 * l + 3];
    }
    for (int o = 16; o > 0; o >>= 1)
        for (int l = 0; l < 32; ++l) ss[l] += ss[l ^ o];
    const float n = std::sqrt(ss[0]);
    const float inv = n > 0.0f ? 1.0f / n : 0.0f;
    for (int j = 0; j < 128; ++j) idx[j] = k::t3_quantize_index(x[j] * inv);
    for (int l = 0; l < 32; ++l) {
        cs[l] = 0.0f;
        for (int m = 0; m < 4; ++m) {
            const float c = k::kT3Centroids[idx[4 * l + m]];
            cs[l] += c * c;
        }
    }
    for (int o = 16; o > 0; o >>= 1)
        for (int l = 0; l < 32; ++l) cs[l] += cs[l ^ o];
    const float cn = std::sqrt(cs[0]);
    const float dn = (n > 0.0f && cn > 0.0f) ? n / cn : 0.0f;
    blk.d = k::f16_from_f32(dn);
    for (int l = 0; l < 32; ++l) {
        blk.qs[l] = (uint8_t) ((idx[4 * l] & 3) | ((idx[4 * l + 1] & 3) << 2) | ((idx[4 * l + 2] & 3) << 4) |
                               ((idx[4 * l + 3] & 3) << 6));
    }
    for (int b = 0; b < 16; ++b) {
        int byte = 0;
        for (int m = 0; m < 8; ++m) byte |= (idx[8 * b + m] >> 2) << m;
        blk.signs[b] = (uint8_t) byte;
    }
}

float dequant_block_t3_host(const k::block_t3_0& blk, int j) {
    const int idx = ((blk.qs[j / 4] >> (2 * (j % 4))) & 3) | (((blk.signs[j / 8] >> (j % 8)) & 1) << 2);
    return k::kT3Centroids[idx] * k::f32_from_f16(blk.d);
}

}  // namespace

int main() {
    std::printf("=== Running kv_t3_parity test ===\n");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv;  // 2
    const int D = (int) s.head_dim;   // 256
    const int P = (int) s.page_size;  // 64
    const int pages = 8;
    const int cells = pages * P;
    const int blocks_per_head = D / k::QK_T3;                            // 2
    const int bytes_per_head = blocks_per_head * (int) sizeof(k::block_t3_0);  // 100

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 3 + 5) % pages;  // permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy table");

    const size_t pool_bytes = (size_t) pages * H * P * bytes_per_head;
    uint8_t* d_k_t3 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v_t3 = dalloc<uint8_t>(pool_bytes);
    float* d_kcur = dalloc<float>(H * D);
    float* d_vcur = dalloc<float>(H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    std::vector<std::vector<float>> host_k(cells), host_v(cells);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);

    const int n_fill = cells - 25;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        for (auto& x : kv) x = nd(rng) * 2.0f;
        for (auto& x : vv) x = nd(rng) * 2.0f;
        for (int h = 0; h < H; ++h) {
            fwht256_host_reference(kv.data() + h * D);
            fwht256_host_reference(vv.data() + h * D);
        }
        host_k[pos] = kv;
        host_v[pos] = vv;

        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");
        ck(cudaMemcpy(d_kcur, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy k");
        ck(cudaMemcpy(d_vcur, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy v");
        k::kv_append_t3_step(d_k_t3, d_v_t3, d_table, d_step, d_kcur, d_vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "kv_append_t3_step");
    }

    // ---------------------------------------------------------------
    // Test 1: pool blocks bitwise vs the host quantizer
    // ---------------------------------------------------------------
    std::printf("[1/3] Verifying TURBO3 append blocks bitwise against host quantizer...\n");
    std::vector<uint8_t> h_k_t3(pool_bytes), h_v_t3(pool_bytes);
    ck(cudaMemcpy(h_k_t3.data(), d_k_t3, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h k_t3");
    ck(cudaMemcpy(h_v_t3.data(), d_v_t3, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h v_t3");

    long bad_blocks = 0;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long page = (long long) table[pos / P];
                const long long row = (page * H + h) * P + (pos % P);
                const uint8_t* pool_ptr = (is_v ? h_v_t3.data() : h_k_t3.data()) + row * bytes_per_head;
                const float* raw_vec = (is_v ? host_v[pos].data() : host_k[pos].data()) + h * D;
                for (int b = 0; b < blocks_per_head; ++b) {
                    k::block_t3_0 host_blk;
                    quantize_block_t3_host(raw_vec + b * k::QK_T3, host_blk);
                    const k::block_t3_0* gpu_blk = reinterpret_cast<const k::block_t3_0*>(pool_ptr) + b;
                    if (std::memcmp(&host_blk, gpu_blk, sizeof(k::block_t3_0)) != 0) {
                        if (bad_blocks == 0) {
                            std::printf("MISMATCH at n=%d, pos=%d, is_v=%d, h=%d, b=%d\n", n, pos, is_v, h, b);
                            std::printf("  host d = 0x%04x (%f), gpu d = 0x%04x (%f)\n", host_blk.d,
                                        k::f32_from_f16(host_blk.d), gpu_blk->d, k::f32_from_f16(gpu_blk->d));
                        }
                        ++bad_blocks;
                    }
                }
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL: %ld TURBO3 blocks differ from host quantizer\n", bad_blocks);
        ++g_fail;
    } else {
        std::printf("  -> All TURBO3 pool blocks bitwise equal to host quantizer (OK)\n");
    }

    // ---------------------------------------------------------------
    // Test 2: gather vs host dequantization of the same blocks
    // ---------------------------------------------------------------
    std::printf("[2/3] Verifying TURBO3 gather unpacking and dequantization...\n");
    const int max_ids = 128;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t* d_k_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t* d_v_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);
    std::vector<int32_t> ids(max_ids);
    for (int i = 0; i < max_ids; ++i) ids[i] = positions[rng() % n_fill];
    ck(cudaMemcpy(d_ids, ids.data(), max_ids * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy ids");
    int32_t hstep[k::kStepCount] = {0, 0, 0, max_ids};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");
    k::kv_gather_t3_step(d_k_t3, d_v_t3, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_t3_step");
    std::vector<uint16_t> h_k_scratch((size_t) max_ids * H * D), h_v_scratch((size_t) max_ids * H * D);
    ck(cudaMemcpy(h_k_scratch.data(), d_k_scratch, h_k_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
       "memcpy d2h k_scratch");
    ck(cudaMemcpy(h_v_scratch.data(), d_v_scratch, h_v_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
       "memcpy d2h v_scratch");

    long bad_elems = 0;
    double worst_quant_err = 0.0;
    double worst_host_err = 0.0;
    for (int i = 0; i < max_ids; ++i) {
        const int cell = ids[i];
        const long long page = (long long) table[cell / P];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long row = (page * H + h) * P + (cell % P);
                const uint8_t* pool_ptr = (is_v ? h_v_t3.data() : h_k_t3.data()) + row * bytes_per_head;
                const uint16_t* gathered = (is_v ? h_v_scratch.data() : h_k_scratch.data()) + (i * H + h) * D;
                const float* orig = (is_v ? host_v[cell].data() : host_k[cell].data()) + h * D;
                for (int b = 0; b < blocks_per_head; ++b) {
                    const k::block_t3_0* blk = reinterpret_cast<const k::block_t3_0*>(pool_ptr) + b;
                    for (int j = 0; j < k::QK_T3; ++j) {
                        const float expect = dequant_block_t3_host(*blk, j);
                        const float got = k::f32_from_f16(gathered[b * k::QK_T3 + j]);
                        // The scratch is FP16 by design: the GPU dequantizes in fp32 and rounds into the
                        // scratch, so the host expectation must go through the same representation before
                        // a bitwise comparison means anything.
                        if (k::f32_from_f16(k::f16_from_f32(expect)) != got) ++bad_elems;
                        const double err = std::fabs((double) got - (double) orig[b * k::QK_T3 + j]);
                        if (err > worst_quant_err) worst_quant_err = err;
                        const double herr = std::fabs((double) expect - (double) orig[b * k::QK_T3 + j]);
                        if (herr > worst_host_err) worst_host_err = herr;
                    }
                }
            }
        }
    }
    if (bad_elems > 0) {
        std::fprintf(stderr, "FAIL: %ld gathered elements differ from host dequantization\n", bad_elems);
        ++g_fail;
    } else {
        std::printf("  -> Gather output bitwise equal to host dequantization (OK)\n");
    }
    std::printf("  -> Max reconstruction error after 3-bit quant + dequant: %.4f (host dequant of same blocks: %.4f)\n",
                worst_quant_err, worst_host_err);

    // ---------------------------------------------------------------
    // Test 3: the batch append (prompt path) vs the host quantizer
    // ---------------------------------------------------------------
    std::printf("[3/3] Verifying TURBO3 batch append against host quantizer...\n");
    const int T = 37;
    const int p0 = 100;
    std::vector<float> bk((size_t) T * H * D), bv((size_t) T * H * D);
    for (auto& x : bk) x = nd(rng) * 2.0f;
    for (auto& x : bv) x = nd(rng) * 2.0f;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            fwht256_host_reference(bk.data() + ((size_t) t * H + h) * D);
            fwht256_host_reference(bv.data() + ((size_t) t * H + h) * D);
        }
    float* d_bk = dalloc<float>(bk.size());
    float* d_bv = dalloc<float>(bv.size());
    ck(cudaMemcpy(d_bk, bk.data(), bk.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy bk");
    ck(cudaMemcpy(d_bv, bv.data(), bv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy bv");
    uint8_t* d_k2 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v2 = dalloc<uint8_t>(pool_bytes);
    k::kv_append_t3(d_k2, d_v2, d_table, p0, T, d_bk, d_bv, s, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_t3");
    std::vector<uint8_t> h_k2(pool_bytes), h_v2(pool_bytes);
    ck(cudaMemcpy(h_k2.data(), d_k2, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h k2");
    ck(cudaMemcpy(h_v2.data(), d_v2, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h v2");
    long bad_batch = 0;
    for (int t = 0; t < T; ++t) {
        const int pos = p0 + t;
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long page = (long long) table[pos / P];
                const long long row = (page * H + h) * P + (pos % P);
                const uint8_t* pool_ptr = (is_v ? h_v2.data() : h_k2.data()) + row * bytes_per_head;
                const float* raw_vec = (is_v ? bv.data() : bk.data()) + ((size_t) t * H + h) * D;
                for (int b = 0; b < blocks_per_head; ++b) {
                    k::block_t3_0 host_blk;
                    quantize_block_t3_host(raw_vec + b * k::QK_T3, host_blk);
                    const k::block_t3_0* gpu_blk = reinterpret_cast<const k::block_t3_0*>(pool_ptr) + b;
                    if (std::memcmp(&host_blk, gpu_blk, sizeof(k::block_t3_0)) != 0) ++bad_batch;
                }
            }
        }
    }
    if (bad_batch > 0) {
        std::fprintf(stderr, "FAIL: %ld batch-appended TURBO3 blocks differ from host quantizer\n", bad_batch);
        ++g_fail;
    } else {
        std::printf("  -> All batch-appended TURBO3 blocks bitwise equal to host quantizer (OK)\n");
    }

    cudaFree(d_table);
    cudaFree(d_k_t3);
    cudaFree(d_v_t3);
    cudaFree(d_kcur);
    cudaFree(d_vcur);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_k_scratch);
    cudaFree(d_v_scratch);
    cudaFree(d_bk);
    cudaFree(d_bv);
    cudaFree(d_k2);
    cudaFree(d_v2);

    if (g_fail == 0) {
        std::printf("=== kv_t3_parity: ALL TESTS PASSED SUCCESSFULLY! ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== kv_t3_parity: FAILED (%d failures) ===\n", g_fail);
    return 1;
}
