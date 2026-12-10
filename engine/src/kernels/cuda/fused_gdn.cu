// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

__device__ __forceinline__ void store_cs_f32(float* p, float v) {
#if defined(__CUDA_ARCH__)
    __stcs(p, v);
#else
    *p = v;
#endif
}

// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.
// COMPILED_HV: when h_v matches kCompiledGeometry.ssm_v_heads (32 on q4_lite, 48 on flash_next), row_stride is a
// compile-time constant so base + r * row_stride folds into immediate offsets instead of 32 live 64-bit pointers.
template <bool SILU, int COMPILED_HV = 0>
__global__ void __launch_bounds__(S * RG, COMPILED_HV > 0 ? 2 : 1) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                                  const float* __restrict__ k, const float* __restrict__ v,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  const float* __restrict__ z,
                                                                  const float* __restrict__ gamma, float eps,
                                                                  float* __restrict__ y, int h_k, int h_v_arg) {
    __shared__ float sk[S], sq[S];
    __shared__ float s_g, s_beta;
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int h_v = COMPILED_HV > 0 ? COMPILED_HV : h_v_arg;
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    // Split sk/sq loads across rg=0/1 and hoist per-head exp(gate) + beta to a single lane in rg=2,
    // eliminating 511 redundant MUFU expf evaluations and redundant scalar global loads.
    if (rg == 0) {
        sk[col] = k[qh * S + col];
    } else if (rg == 1) {
        sq[col] = q[qh * S + col];
    } else if (rg == 2 && col == 0) {
        s_g = __expf(gate[head]);
        s_beta = beta[head];
    }
    float s[RPG];
    const size_t row_stride = (size_t) h_v * S;
    float* p = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < RPG; ++r) { s[r] = *p; p += row_stride; }
    __syncthreads();
    const float g = s_g;
    const float b = s_beta;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();
    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * b;
    float o = 0.0f;
    p = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        store_cs_f32(p, s[r]);
        p += row_stride;
    }
    red_o[rg][col] = o;
    __syncthreads();
#if defined(__CUDA_ARCH__)
    // Only row group 0 (warps 0..3, 128 contiguous threads) reduces red_o and writes y;
    // warps 4..15 exit early and rg=0 syncs with a 128-thread named barrier (cutting full-CTA barriers 4 -> 3).
    if (rg != 0) return;
    const float oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
    float sq_part = oc * oc;
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[head * S + col];
    if constexpr (SILU) y[head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
    else y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
#else
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[head * S + col];
        if constexpr (SILU) y[head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        else y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
#endif
}

// Multi-token verify-with-rollback GDN recurrence:
//  - Hoists per-head exp(gate) + beta to a single thread into double-buffered SMEM (s_g[2], s_beta[2]).
//  - Double-buffers sk/sq/s_g/s_beta and separates red_kv / red_o so each token needs only 3 barriers total
//    (2 full-CTA __syncthreads() + 1 128-thread bar.sync for rg=0 on CUDA, overlapping rg=1..3 token t+1 work).
//  - Emits intermediate rollback snapshots and final state via st.global.cs (__stcs) so rollback buffers never
//    evict hot weights/states from L2, and skips the final-token (t == T - 1) rollback snapshot when write_final_state
//    is true (since final state is written directly to `state`).
template <bool SILU, int COMPILED_HV = 0>
__global__ void __launch_bounds__(S * RG, COMPILED_HV > 0 ? 2 : 1) gdn_verify_rollback_kernel(
    float* __restrict__ state, float* __restrict__ rollback_states, size_t rollback_stride,
    const float* __restrict__ hbuf, int C, const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y,
    int h_k, int h_v_arg, int T, bool write_final_state) {
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float s_g[2], s_beta[2];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    if (T <= 0) return;
    const int h_v = COMPILED_HV > 0 ? COMPILED_HV : h_v_arg;
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const float gam = (rg == 0) ? gamma[col] : 0.0f;

    if (rg == 0) {
        sk[0][col] = hbuf[qk + qh * S + col];
    } else if (rg == 1) {
        sq[0][col] = hbuf[qh * S + col];
    } else if (rg == 2 && col == 0) {
        s_g[0] = __expf(gate[head]);
        s_beta[0] = beta[head];
    }

    float s[RPG];
    const size_t row_stride = (size_t) h_v * S;
    const size_t lane_off = ((size_t) (rg * RPG) * h_v + head) * S + col;
    float* p_state = state + lane_off;
#pragma unroll
    for (int r = 0; r < RPG; ++r) { s[r] = *p_state; p_state += row_stride; }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const float* ht = hbuf + (size_t) t * C;
        if (t + 1 < T) {
            const float* ht_next = ht + C;
            if (rg == 0) {
                sk[nxt][col] = ht_next[qk + qh * S + col];
            } else if (rg == 1) {
                sq[nxt][col] = ht_next[qh * S + col];
            } else if (rg == 2 && col == 0) {
                s_g[nxt] = __expf(gate[(size_t) (t + 1) * h_v + head]);
                s_beta[nxt] = beta[(size_t) (t + 1) * h_v + head];
            }
        }
        const float g = s_g[cur];
        const float b = s_beta[cur];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();  // Barrier 1/3: red_kv ready; red_o from t-1 finished

        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * b;
        float o = 0.0f;
        const bool save_snap = (rollback_states != nullptr) && !(write_final_state && t == T - 1);
        float* snap_p = save_snap ? (rollback_states + (size_t) t * rollback_stride + lane_off) : nullptr;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
            if (save_snap) {
                store_cs_f32(snap_p, s[r]);
                snap_p += row_stride;
            }
        }
        red_o[rg][col] = o;
        __syncthreads();  // Barrier 2/3: red_o ready; sk[cur]/sq[cur]/red_kv finished

#if defined(__CUDA_ARCH__)
        if (rg == 0) {
            const float oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            float sq_part = oc * oc;
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            asm volatile("bar.sync 1, 128;" ::: "memory");  // Barrier 3/3 (rg=0 only)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            if constexpr (SILU) {
                y[(size_t) t * value_dim + head * S + col] = oc * scale * gam * (zz / (1.0f + __expf(-zz)));
            } else {
                y[(size_t) t * value_dim + head * S + col] = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            }
        }
#else
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();  // Barrier 3/3
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            if constexpr (SILU) {
                y[(size_t) t * value_dim + head * S + col] = oc * scale * gam * (zz / (1.0f + __expf(-zz)));
            } else {
                y[(size_t) t * value_dim + head * S + col] = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            }
        }
#endif
    }

    if (write_final_state) {
        p_state = state + lane_off;
#pragma unroll
        for (int r = 0; r < RPG; ++r) { store_cs_f32(p_state, s[r]); p_state += row_stride; }
    }
}

__global__ void __launch_bounds__(S) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps) {
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[c] = y;
}

// 2 warps (64 threads) per block: for h_v=32 (2*h_v=64 rows), launches 32 blocks instead of 8 so all 30 SMs of
// GA106 (and 32/36 SMs on RTX 5060 Ti) read w_alpha/w_beta concurrently with identical warp-level reduction order.
__global__ void __launch_bounds__(64) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}

}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    gdn_ab_kernel<<<(unsigned) ((2 * h_v + 1) / 2), 64, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                     beta, n_embd, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    constexpr int kCompiledHv = (int) strata::core::kCompiledGeometry.ssm_v_heads;
    if (h_v == kCompiledHv) {
        gdn_step_norm_kernel<SILU, kCompiledHv><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        gdn_step_norm_kernel<SILU, 0><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

namespace {
template <bool SILU>
void verify_rollback(float* state, float* rollback_states, size_t rollback_stride, const float* hbuf, int C,
                     const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y,
                     int h_k, int h_v, int T, bool write_final_state, void* stream) {
    if (!state || !hbuf || !gate || !beta || !z || !gamma || !y || C < (2 * h_k + h_v) * S ||
        h_k <= 0 || h_v <= 0 || h_v % h_k || T < 0) {
        std::fprintf(stderr, "fused_gdn_verify_rollback: invalid arguments\n");
        std::exit(1);
    }
    if (T == 0) return;
    constexpr int kCompiledHv = (int) strata::core::kCompiledGeometry.ssm_v_heads;
    if (h_v == kCompiledHv) {
        gdn_verify_rollback_kernel<SILU, kCompiledHv><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
            state, rollback_states, rollback_stride, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
            write_final_state);
    } else {
        gdn_verify_rollback_kernel<SILU, 0><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
            state, rollback_states, rollback_stride, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
            write_final_state);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_verify_rollback: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_verify_rollback(float* state, float* rollback_states, size_t rollback_stride, const float* hbuf, int C,
                               const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                               float* y, int h_k, int h_v, int T, bool write_final_state, void* stream) {
    verify_rollback<false>(state, rollback_states, rollback_stride, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                           write_final_state, stream);
}

void fused_gdn_verify_rollback_silu(float* state, float* rollback_states, size_t rollback_stride, const float* hbuf,
                                    int C, const float* gate, const float* beta, const float* z, const float* gamma,
                                    float eps, float* y, int h_k, int h_v, int T, bool write_final_state,
                                    void* stream) {
    verify_rollback<true>(state, rollback_states, rollback_stride, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                          write_final_state, stream);
}

}  // namespace strata::kernels
