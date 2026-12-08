// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body(m, ids, steps, n_q, cap, page_size);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const int rn = cg.runs[g].n;
    const uint8_t* rsrc0 = cg.runs[g].src[0];
    const uint8_t* rsrc1 = cg.runs[g].src[1];
    const uint8_t* rsrc2 = cg.runs[g].src[2];
    const uint8_t* rsrc3 = cg.runs[g].src[3];
    uint8_t* rdst0 = cg.runs[g].dst[0];
    uint8_t* rdst1 = cg.runs[g].dst[1];
    uint8_t* rdst2 = cg.runs[g].dst[2];
    uint8_t* rdst3 = cg.runs[g].dst[3];
    const int rlen0 = cg.runs[g].len[0];
    const int rlen1 = cg.runs[g].len[1];
    const int rlen2 = cg.runs[g].len[2];
    const int rlen3 = cg.runs[g].len[3];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        auto copy_one = [&](const uint8_t* sp, uint8_t* dp, int len) {
            const uint4* src = reinterpret_cast<const uint4*>(sp + b * len);
            uint4* dst = reinterpret_cast<uint4*>(dp + sl * len);
            for (int i = threadIdx.x; i < len / 16; i += blockDim.x) dst[i] = src[i];
        };
        if (rn > 0) copy_one(rsrc0, rdst0, rlen0);
        if (rn > 1) copy_one(rsrc1, rdst1, rlen1);
        if (rn > 2) copy_one(rsrc2, rdst2, rlen2);
        if (rn > 3) copy_one(rsrc3, rdst3, rlen3);
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

// ================= MFlashKV IMPLEMENTATION =================
namespace {

constexpr int kMFlashSubBatch = 128;
constexpr int kMFlashGatherThreads = 128;   // 4 warps/CTA -> 1 warp per token

// Coalesced 128-bit uint4 copy of one token `src_tok` (host identity layout) to `dst_slot` (VRAM gather layout).
// One warp (32 lanes) copies both K and V across all `kv_heads` in 1 coalesced wave (Q4_0) or 1-2 waves.
template <int FMT>
__device__ __forceinline__ void mflash_copy_token_warp(const KvHostPools& host, const KvHostPools& dst,
                                                       int src_tok, int dst_slot, int kv_heads, int head_dim,
                                                       int page_size, int lane) {
    const unsigned up = (unsigned) page_size;
    const long long sp = (long long) ((unsigned) src_tok / up), sr = (long long) ((unsigned) src_tok % up);
    const long long dp = (long long) ((unsigned) dst_slot / up), dr = (long long) ((unsigned) dst_slot % up);
    if constexpr (FMT == kKvQ4) {
        const int row_u4 = (head_dim / QK4_0) * (int) sizeof(block_q4_0) / 16;   // 144 / 16 = 9
        if (kv_heads == 2 && row_u4 <= 16) {
            if (lane < 2 * row_u4) {
                const int h = lane >= row_u4 ? 1 : 0;
                const int u = lane >= row_u4 ? (lane - row_u4) : lane;
                const long long srow = (sp * 2 + h) * page_size + sr;
                const long long drow = (dp * 2 + h) * page_size + dr;
                reinterpret_cast<uint4*>(dst.k_q4)[drow * row_u4 + u] =
                    reinterpret_cast<const uint4*>(host.k_q4)[srow * row_u4 + u];
                reinterpret_cast<uint4*>(dst.v_q4)[drow * row_u4 + u] =
                    reinterpret_cast<const uint4*>(host.v_q4)[srow * row_u4 + u];
            }
        } else {
            for (int h = 0; h < kv_heads; ++h) {
                const long long srow = (sp * kv_heads + h) * page_size + sr;
                const long long drow = (dp * kv_heads + h) * page_size + dr;
                const uint4* sk = reinterpret_cast<const uint4*>(host.k_q4) + srow * row_u4;
                const uint4* sv = reinterpret_cast<const uint4*>(host.v_q4) + srow * row_u4;
                uint4* dk = reinterpret_cast<uint4*>(dst.k_q4) + drow * row_u4;
                uint4* dv = reinterpret_cast<uint4*>(dst.v_q4) + drow * row_u4;
                if (lane < row_u4) {
                    dk[lane] = sk[lane];
                    dv[lane] = sv[lane];
                }
            }
        }
    } else if constexpr (FMT == kKvHybrid) {
        const int k_u4 = head_dim / 16;                                          // 256 / 16 = 16
        const int v_u4 = (head_dim / QK4_0) * (int) sizeof(block_q4_0) / 16;     // 9
        const int sc_u16 = head_dim / KV_Q8_GROUP;                               // 4 (8 B = uint2)
        for (int h = 0; h < kv_heads; ++h) {
            const long long srow = (sp * kv_heads + h) * page_size + sr;
            const long long drow = (dp * kv_heads + h) * page_size + dr;
            if (lane < k_u4) {
                reinterpret_cast<uint4*>(dst.k_q)[drow * k_u4 + lane] =
                    reinterpret_cast<const uint4*>(host.k_q)[srow * k_u4 + lane];
            }
            if (lane < v_u4) {
                reinterpret_cast<uint4*>(dst.v_q4)[drow * v_u4 + lane] =
                    reinterpret_cast<const uint4*>(host.v_q4)[srow * v_u4 + lane];
            }
            if (lane == 0 && sc_u16 == 4) {
                reinterpret_cast<uint2*>(dst.k_scale)[drow] = reinterpret_cast<const uint2*>(host.k_scale)[srow];
            } else if (lane < sc_u16 && sc_u16 != 4) {
                dst.k_scale[drow * sc_u16 + lane] = host.k_scale[srow * sc_u16 + lane];
            }
        }
    } else if constexpr (FMT == kKvInt8) {
        const int c_u4 = head_dim / 16;                                          // 16
        const int sc_u16 = head_dim / KV_Q8_GROUP;                               // 4
        for (int h = 0; h < kv_heads; ++h) {
            const long long srow = (sp * kv_heads + h) * page_size + sr;
            const long long drow = (dp * kv_heads + h) * page_size + dr;
            if (lane < c_u4) {
                reinterpret_cast<uint4*>(dst.k_q)[drow * c_u4 + lane] =
                    reinterpret_cast<const uint4*>(host.k_q)[srow * c_u4 + lane];
                reinterpret_cast<uint4*>(dst.v_q)[drow * c_u4 + lane] =
                    reinterpret_cast<const uint4*>(host.v_q)[srow * c_u4 + lane];
            }
            if (lane == 0 && sc_u16 == 4) {
                reinterpret_cast<uint2*>(dst.k_scale)[drow] = reinterpret_cast<const uint2*>(host.k_scale)[srow];
                reinterpret_cast<uint2*>(dst.v_scale)[drow] = reinterpret_cast<const uint2*>(host.v_scale)[srow];
            } else if (lane < sc_u16 && sc_u16 != 4) {
                dst.k_scale[drow * sc_u16 + lane] = host.k_scale[srow * sc_u16 + lane];
                dst.v_scale[drow * sc_u16 + lane] = host.v_scale[srow * sc_u16 + lane];
            }
        }
    } else {   // kKvF16
        const int f_u4 = (head_dim * 2) / 16;                                    // 32
        const uint4* __restrict__ hk4 = reinterpret_cast<const uint4*>(host.k_pool);
        const uint4* __restrict__ hv4 = reinterpret_cast<const uint4*>(host.v_pool);
        uint4* __restrict__ dk4 = reinterpret_cast<uint4*>(dst.k_pool);
        uint4* __restrict__ dv4 = reinterpret_cast<uint4*>(dst.v_pool);
#pragma unroll 1
        for (int h = 0; h < kv_heads; ++h) {
            const long long sbase = ((sp * kv_heads + h) * page_size + sr) * f_u4;
            const long long dbase = ((dp * kv_heads + h) * page_size + dr) * f_u4;
#pragma unroll 1
            for (int i = lane; i < f_u4; i += 32) {
                dk4[dbase + i] = hk4[sbase + i];
                dv4[dbase + i] = hv4[sbase + i];
            }
        }
    }
}

template <int FMT>
__global__ void __launch_bounds__(kMFlashGatherThreads) mflash_gather_step_kernel(
    KvHostPools host, KvHostPools dst, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int kv_heads, int head_dim, int page_size) {
    const int width = __ldg(step + kStepWidth);
    const int warp_id = (int) blockIdx.x * (kMFlashGatherThreads / 32) + (threadIdx.x >> 5);
    const int n_warps = (int) gridDim.x * (kMFlashGatherThreads / 32);
    const int lane = threadIdx.x & 31;
    for (int j = warp_id; j < width; j += n_warps) {
        const int src_tok = ids[j];
        mflash_copy_token_warp<FMT>(host, dst, src_tok, j, kv_heads, head_dim, page_size, lane);
    }
}

template <int FMT>
__global__ void __launch_bounds__(kMFlashGatherThreads) mflash_gather_slice_kernel(
    KvHostPools host, KvHostPools dst, const int32_t* __restrict__ union_toks, int tile_n, int kv_heads,
    int head_dim, int page_size) {
    const int warp_id = (int) blockIdx.x * (kMFlashGatherThreads / 32) + (threadIdx.x >> 5);
    const int n_warps = (int) gridDim.x * (kMFlashGatherThreads / 32);
    const int lane = threadIdx.x & 31;
    for (int j = warp_id; j < tile_n; j += n_warps) {
        const int src_tok = union_toks[j];
        mflash_copy_token_warp<FMT>(host, dst, src_tok, j, kv_heads, head_dim, page_size, lane);
    }
}

__global__ void __launch_bounds__(256) mflash_mark_bitmap_kernel(const int32_t* __restrict__ sel_ids,
                                                                 const int32_t* __restrict__ steps, int cap,
                                                                 int max_tok, uint32_t* __restrict__ bitmap) {
    const int q = (int) blockIdx.x;
    const int width = steps[(long long) q * kStepCount + kStepWidth];
    const int32_t* row = sel_ids + (long long) q * cap;
    for (int j = threadIdx.x; j < width; j += 256) {
        const int tok = row[j];
        if (tok >= 0 && tok < max_tok) atomicOr(&bitmap[tok >> 5], 1u << (tok & 31));
    }
}

// Single-CTA 512-thread prefix-sum & compaction of bitmap[0..n_words-1] into word_prefix and union_toks.
__global__ void __launch_bounds__(512) mflash_build_union_kernel(const uint32_t* __restrict__ bitmap, int n_words,
                                                                 int32_t* __restrict__ word_prefix,
                                                                 int32_t* __restrict__ union_toks,
                                                                 int32_t* __restrict__ union_count) {
    __shared__ int s_warp[16];
    __shared__ int s_running;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_running = 0;
    __syncthreads();
    for (int w0 = 0; w0 < n_words; w0 += 512) {
        const int wi = w0 + t;
        uint32_t word = (wi < n_words) ? bitmap[wi] : 0u;
        const int cnt = __popc(word);
        int x = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) s_warp[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int w = lane < 16 ? s_warp[lane] : 0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, w, o);
                if (lane >= o) w += y;
            }
            if (lane < 16) s_warp[lane] = w;
        }
        __syncthreads();
        const int base = s_running;
        const int excl = base + (warp > 0 ? s_warp[warp - 1] : 0) + x - cnt;
        if (wi < n_words) {
            word_prefix[wi] = excl;
            int out_p = excl;
            while (word != 0u) {
                const int bit = __ffs((int) word) - 1;
                word &= (word - 1u);
                union_toks[out_p++] = (wi << 5) + bit;
            }
        }
        __syncthreads();
        if (t == 0) s_running = base + s_warp[15];
        __syncthreads();
    }
    if (t == 0) *union_count = s_running;
}

template <int FMT, bool FP8>
__device__ __forceinline__ void mflash_load_kv_8(const QsaAttnPools& p, long long row, int lane, float k_out[8],
                                                 float v_out[8]) {
    if constexpr (FMT == kKvQ4) {
        const block_q4_0* kb = reinterpret_cast<const block_q4_0*>(p.k_q4 + row * 144ll);
        const block_q4_0* vb = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * 144ll);
        const int j = lane < 16 ? lane : (lane - 16);
        const bool hi = lane >= 16;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float kd = f32_from_f16(kb[b].d);
            const float vd = f32_from_f16(vb[b].d);
            const uint8_t kbyte = kb[b].qs[j];
            const uint8_t vbyte = vb[b].qs[j];
            const int kq = hi ? ((kbyte >> 4) - 8) : ((kbyte & 0x0F) - 8);
            const int vq = hi ? ((vbyte >> 4) - 8) : ((vbyte & 0x0F) - 8);
            k_out[b] = (float) kq * kd;
            v_out[b] = (float) vq * vd;
        }
    } else if constexpr (FMT == kKvHybrid) {
        const int8_t* kq = p.k_q + row * 256ll;
        const uint16_t* ks = p.k_scale + row * 4ll;
        const block_q4_0* vb = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * 144ll);
        const int j = lane < 16 ? lane : (lane - 16);
        const bool hi = lane >= 16;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float ksc = __half2float(__ushort_as_half(ks[b >> 1]));
            k_out[b] = (float) kq[b * 32 + lane] * ksc;
            const float vd = f32_from_f16(vb[b].d);
            const uint8_t vbyte = vb[b].qs[j];
            const int vq = hi ? ((vbyte >> 4) - 8) : ((vbyte & 0x0F) - 8);
            v_out[b] = (float) vq * vd;
        }
    } else if constexpr (FMT == kKvInt8) {
        const int8_t* kq = p.k_q + row * 256ll;
        const int8_t* vq = p.v_q + row * 256ll;
        const uint16_t* ks = p.k_scale + row * 4ll;
        const uint16_t* vs = p.v_scale + row * 4ll;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float ksc = __half2float(__ushort_as_half(ks[b >> 1]));
            const float vsc = __half2float(__ushort_as_half(vs[b >> 1]));
            if constexpr (FP8) {
#if defined(STRATA_KV_FP8)
                k_out[b] = kv_fp8_to_f32((uint8_t) kq[b * 32 + lane]) * ksc;
                v_out[b] = kv_fp8_to_f32((uint8_t) vq[b * 32 + lane]) * vsc;
#else
                k_out[b] = (float) kq[b * 32 + lane] * ksc;
                v_out[b] = (float) vq[b * 32 + lane] * vsc;
#endif
            } else {
                k_out[b] = (float) kq[b * 32 + lane] * ksc;
                v_out[b] = (float) vq[b * 32 + lane] * vsc;
            }
        }
    } else {   // kKvF16
        const uint16_t* kp = p.k_pool + row * 256ll;
        const uint16_t* vp = p.v_pool + row * 256ll;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            k_out[b] = __half2float(__ushort_as_half(kp[b * 32 + lane]));
            v_out[b] = __half2float(__ushort_as_half(vp[b * 32 + lane]));
        }
    }
}

// Deduplicated Union-Tiled Online-Softmax Attention (head_dim = 256, GQA-8 SMEM-staged).
// Grid: (kv_heads * ceil(G / 8), cur_B), Block: 256 threads (8 warps = up to 8 Q heads sharing 1 KV head).
// Each 8-token step collaboratively loads + dequants K & V once into bank-conflict-free FP32 SMEM (16 KB),
// cutting KV global/L2 reads and Q4_0 dequants by 8x while preserving exact FP32 online-softmax accumulation.
template <int FMT, bool FP8>
__global__ void __launch_bounds__(256, 2) mflash_tiled_attn_kernel(
    const float* __restrict__ q_all, QsaAttnPools gather, const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ steps, const uint32_t* __restrict__ bitmap, const int32_t* __restrict__ word_prefix,
    const int32_t* __restrict__ union_toks, int cap, int n_head, int kv_heads, int page_size, int u0, int tile_n,
    bool first_tile, bool last_tile, float* __restrict__ tile_m, float* __restrict__ tile_l,
    float* __restrict__ attn_out) {
    __shared__ float sK[8][256];
    __shared__ float sV[8][256];
    __shared__ int s_jlo, s_jhi;

    const int G = n_head / kv_heads;
    const int g_blocks = (G + 7) >> 3;
    const int kvh = (int) blockIdx.x / g_blocks;
    const int g0 = ((int) blockIdx.x % g_blocks) * 8;
    const int qi = (int) blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = kvh * G + g0 + warp;
    const bool q_active = (g0 + warp) < G;
    const int width = steps[(long long) qi * kStepCount + kStepWidth];
    const int32_t* q_ids = sel_ids + (long long) qi * cap;

    if (tid == 0) {
        const int tok_lo = union_toks[u0];
        const int tok_hi = union_toks[u0 + tile_n - 1];
        // Binary search ascending q_ids[0..width-1] for the contiguous slice [j_lo, j_hi) in [tok_lo, tok_hi].
        int lo = 0, hi = width;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (q_ids[mid] < tok_lo) lo = mid + 1;
            else hi = mid;
        }
        s_jlo = lo;
        lo = s_jlo;
        hi = width;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (q_ids[mid] <= tok_hi) lo = mid + 1;
            else hi = mid;
        }
        s_jhi = lo;
    }
    __syncthreads();

    const int j_lo = s_jlo;
    const int j_hi = s_jhi;
    const long long qh_slot = (long long) qi * n_head + qh;
    float* out_row = attn_out + qh_slot * 256ll;

    if (j_lo >= j_hi) {
        if (q_active) {
            if (first_tile) {
#pragma unroll
                for (int b = 0; b < 8; ++b) out_row[b * 32 + lane] = 0.0f;
                if (!last_tile && lane == 0) {
                    tile_m[qh_slot] = -FLT_MAX;
                    tile_l[qh_slot] = 0.0f;
                }
            } else if (last_tile) {
                const float l_prev = tile_l[qh_slot];
                const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
#pragma unroll
                for (int b = 0; b < 8; ++b) out_row[b * 32 + lane] *= inv_l;
            }
        }
        return;
    }

    float q_reg[8];
    if (q_active) {
        const float* q_row = q_all + qh_slot * 256ll;
#pragma unroll
        for (int b = 0; b < 8; ++b) q_reg[b] = q_row[b * 32 + lane] * 0.0625f;   // 1 / sqrt(256)
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_w[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned up = (unsigned) page_size;

    for (int jb = j_lo; jb < j_hi; jb += 8) {
        const int bn = (j_hi - jb) < 8 ? (j_hi - jb) : 8;
        if (warp < bn) {
            const int tok = q_ids[jb + warp];
            const int w_idx = tok >> 5;
            const uint32_t mask = (1u << (tok & 31)) - 1u;
            const unsigned local_slot = (unsigned) ((word_prefix[w_idx] + __popc(bitmap[w_idx] & mask)) - u0);
            const long long pg = (long long) (local_slot / up);
            const long long off = (long long) (local_slot % up);
            const long long row = (pg * kv_heads + kvh) * page_size + off;
            float kv_k[8], kv_v[8];
            mflash_load_kv_8<FMT, FP8>(gather, row, lane, kv_k, kv_v);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                sK[warp][b * 32 + lane] = kv_k[b];
                sV[warp][b * 32 + lane] = kv_v[b];
            }
        }
        __syncthreads();

        if (q_active) {
            for (int kk = 0; kk < bn; ++kk) {
                float dot = 0.0f;
#pragma unroll
                for (int b = 0; b < 8; ++b) dot = fmaf(q_reg[b], sK[kk][b * 32 + lane], dot);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float m_new = fmaxf(m_w, dot);
                const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
                const float p = __expf(dot - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;
#pragma unroll
                for (int b = 0; b < 8; ++b) o_w[b] = fmaf(p, sV[kk][b * 32 + lane], o_w[b] * alpha);
            }
        }
        __syncthreads();
    }

    if (q_active) {
        const float m_prev = first_tile ? -FLT_MAX : tile_m[qh_slot];
        const float l_prev = first_tile ? 0.0f : tile_l[qh_slot];
        const float m_tot = fmaxf(m_prev, m_w);
        const float sc_prev = (!first_tile && l_prev > 0.0f) ? __expf(m_prev - m_tot) : 0.0f;
        const float sc_cur = (l_w > 0.0f) ? __expf(m_w - m_tot) : 0.0f;
        const float l_tot = l_prev * sc_prev + l_w * sc_cur;
        const float inv_l = (last_tile && l_tot > 0.0f) ? (1.0f / l_tot) : 1.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float prev_o = (!first_tile && l_prev > 0.0f) ? out_row[b * 32 + lane] : 0.0f;
            const float o_tot = prev_o * sc_prev + o_w[b] * sc_cur;
            out_row[b * 32 + lane] = last_tile ? (l_tot > 0.0f ? o_tot * inv_l : 0.0f) : o_tot;
        }
        if (!last_tile && lane == 0) {
            tile_m[qh_slot] = m_tot;
            tile_l[qh_slot] = l_tot;
        }
    }
}

struct MFlashDevicePool {
    void* buf = nullptr;
    uint64_t buf_bytes = 0;
    int fmt = -1;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t page_size = 0;
    MFlashGatherView view{};
    int32_t* neg1_table = nullptr;
    int64_t neg1_pages = 0;
    uint64_t neg1_bytes = 0;
};

std::mutex g_mflash_mu;
MFlashDevicePool g_mflash_dev[64];

int current_dev_idx() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    return dev;
}

}  // namespace

MFlashGatherView kv_mflash_gather_view(int fmt, const QsaShapes& s) {
    std::lock_guard<std::mutex> lk(g_mflash_mu);
    const int dev = current_dev_idx();
    MFlashDevicePool& d = g_mflash_dev[dev];
    if (d.buf != nullptr && d.fmt == fmt && d.n_head_kv == s.n_head_kv && d.head_dim == s.head_dim &&
        d.page_size == s.page_size) {
        return d.view;
    }
    if (d.buf != nullptr) {
        (void) cudaFree(d.buf);
        d.buf = nullptr;
        d.buf_bytes = 0;
        d.view = MFlashGatherView{};
    }
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t rows = (uint64_t) kMFlashGatherPages * (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const uint64_t q4_row = kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t sc_row = (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2;
    uint64_t total = 0;
    uint64_t off_k = 0, off_v = 0, off_ks = 0, off_vs = 0, off_it = 0, off_ii = 0;
    if (fmt == kKvHybrid) {
        off_k = total;  total = align256(total + rows * (uint64_t) s.head_dim);
        off_ks = total; total = align256(total + rows * sc_row);
        off_v = total;  total = align256(total + rows * q4_row);
    } else if (fmt == kKvQ4) {
        off_k = total;  total = align256(total + rows * q4_row);
        off_v = total;  total = align256(total + rows * q4_row);
    } else if (fmt == kKvInt8) {
        off_k = total;  total = align256(total + rows * (uint64_t) s.head_dim);
        off_v = total;  total = align256(total + rows * (uint64_t) s.head_dim);
        off_ks = total; total = align256(total + rows * sc_row);
        off_vs = total; total = align256(total + rows * sc_row);
    } else {
        off_k = total;  total = align256(total + rows * (uint64_t) s.head_dim * 2);
        off_v = total;  total = align256(total + rows * (uint64_t) s.head_dim * 2);
    }
    off_it = total; total = align256(total + (uint64_t) kMFlashGatherPages * sizeof(int32_t));
    off_ii = total; total = align256(total + (uint64_t) kMFlashGatherCap * sizeof(int32_t));
    if (cudaMalloc(&d.buf, (size_t) total) != cudaSuccess) {
        std::fprintf(stderr, "kv_mflash_gather_view: cudaMalloc(%llu B) failed\n", (unsigned long long) total);
        std::exit(1);
    }
    (void) cudaMemset(d.buf, 0, (size_t) total);
    uint8_t* base = static_cast<uint8_t*>(d.buf);
    MFlashGatherView v{};
    v.ident_table = reinterpret_cast<int32_t*>(base + off_it);
    int32_t* ids_w = reinterpret_cast<int32_t*>(base + off_ii);
    v.ident_ids = ids_w;
    v.pools.page_table = v.ident_table;
    v.cap_cells = kMFlashGatherCap;
    if (fmt == kKvHybrid) {
        v.as_stage.k_q = reinterpret_cast<int8_t*>(base + off_k);
        v.as_stage.k_scale = reinterpret_cast<uint16_t*>(base + off_ks);
        v.as_stage.v_q4 = base + off_v;
        v.pools.k_q = v.as_stage.k_q;
        v.pools.k_scale = v.as_stage.k_scale;
        v.pools.v_q4 = v.as_stage.v_q4;
    } else if (fmt == kKvQ4) {
        v.as_stage.k_q4 = base + off_k;
        v.as_stage.v_q4 = base + off_v;
        v.pools.k_q4 = v.as_stage.k_q4;
        v.pools.v_q4 = v.as_stage.v_q4;
    } else if (fmt == kKvInt8) {
        v.as_stage.k_q = reinterpret_cast<int8_t*>(base + off_k);
        v.as_stage.v_q = reinterpret_cast<int8_t*>(base + off_v);
        v.as_stage.k_scale = reinterpret_cast<uint16_t*>(base + off_ks);
        v.as_stage.v_scale = reinterpret_cast<uint16_t*>(base + off_vs);
        v.pools.k_q = v.as_stage.k_q;
        v.pools.v_q = v.as_stage.v_q;
        v.pools.k_scale = v.as_stage.k_scale;
        v.pools.v_scale = v.as_stage.v_scale;
    } else {
        v.as_stage.k_pool = reinterpret_cast<uint16_t*>(base + off_k);
        v.as_stage.v_pool = reinterpret_cast<uint16_t*>(base + off_v);
        v.pools.k_pool = v.as_stage.k_pool;
        v.pools.v_pool = v.as_stage.v_pool;
    }
    std::vector<int32_t> ht((size_t) kMFlashGatherPages), hi((size_t) kMFlashGatherCap);
    for (int64_t i = 0; i < kMFlashGatherPages; ++i) ht[(size_t) i] = (int32_t) i;
    for (int64_t i = 0; i < kMFlashGatherCap; ++i) hi[(size_t) i] = (int32_t) i;
    (void) cudaMemcpy(v.ident_table, ht.data(), ht.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    (void) cudaMemcpy(ids_w, hi.data(), hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    v.vram_bytes = total;
    d.buf_bytes = total;
    d.fmt = fmt;
    d.n_head_kv = s.n_head_kv;
    d.head_dim = s.head_dim;
    d.page_size = s.page_size;
    d.view = v;
    return d.view;
}

int32_t* kv_mflash_neg1_table(int64_t n_pages) {
    std::lock_guard<std::mutex> lk(g_mflash_mu);
    const int dev = current_dev_idx();
    MFlashDevicePool& d = g_mflash_dev[dev];
    if (d.neg1_table != nullptr && d.neg1_pages >= n_pages) return d.neg1_table;
    if (d.neg1_table != nullptr) {
        (void) cudaFree(d.neg1_table);
        d.neg1_table = nullptr;
        d.neg1_pages = 0;
        d.neg1_bytes = 0;
    }
    const uint64_t bytes = (uint64_t) std::max<int64_t>(n_pages, 1) * sizeof(int32_t);
    if (cudaMalloc((void**) &d.neg1_table, (size_t) bytes) != cudaSuccess) {
        std::fprintf(stderr, "kv_mflash_neg1_table: cudaMalloc(%llu B) failed\n", (unsigned long long) bytes);
        std::exit(1);
    }
    (void) cudaMemset(d.neg1_table, 0xFF, (size_t) bytes);   // 0xFFFFFFFF == (int32_t) -1
    d.neg1_pages = std::max<int64_t>(n_pages, 1);
    d.neg1_bytes = bytes;
    return d.neg1_table;
}

uint64_t kv_mflash_vram_bytes() {
    std::lock_guard<std::mutex> lk(g_mflash_mu);
    const int dev = current_dev_idx();
    return g_mflash_dev[dev].buf_bytes + g_mflash_dev[dev].neg1_bytes;
}

void kv_mflash_gather_step(const KvHostPools& host, const MFlashGatherView& gather, int fmt,
                           const int32_t* ids, const int32_t* step, const QsaShapes& s, void* stream) {
    // Fixed grid (128 CTAs x 4 warps = 512 warps) -> 100% CUDA-Graph capturable, ~4 tokens/warp at 2051 width.
    const cudaStream_t cs = (cudaStream_t) stream;
    if (fmt == kKvQ4) {
        mflash_gather_step_kernel<kKvQ4><<<128, kMFlashGatherThreads, 0, cs>>>(
            host, gather.as_stage, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    } else if (fmt == kKvHybrid) {
        mflash_gather_step_kernel<kKvHybrid><<<128, kMFlashGatherThreads, 0, cs>>>(
            host, gather.as_stage, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    } else if (fmt == kKvInt8) {
        mflash_gather_step_kernel<kKvInt8><<<128, kMFlashGatherThreads, 0, cs>>>(
            host, gather.as_stage, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    } else {
        mflash_gather_step_kernel<kKvF16><<<128, kMFlashGatherThreads, 0, cs>>>(
            host, gather.as_stage, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    }
    check("mflash gather step");
}

void kv_mflash_dma_to_host(const MFlashGatherView& gather, const KvHostPools& host, int fmt,
                           int64_t page0, int64_t n_pages, const QsaShapes& s, void* stream) {
    if (n_pages <= 0) return;
    const Runs r = runs_of(gather.pools, host, fmt, s);
    for (int a = 0; a < r.n; ++a) {
        if (cudaMemcpyAsync((void*) (r.src[a] + page0 * r.len[a]), r.dst[a], (size_t) (n_pages * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("mflash dma to host");
    }
}

void kv_mflash_dma_from_host(const MFlashGatherView& gather, const KvHostPools& host, int fmt,
                             int64_t n_pages, const QsaShapes& s, void* stream) {
    if (n_pages <= 0) return;
    const Runs r = runs_of(gather.pools, host, fmt, s);
    for (int a = 0; a < r.n; ++a) {
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_pages * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("mflash dma from host");
    }
}

bool MFlashPrefillScratch::ensure(int64_t max_cells, int64_t n_head) {
    if (d_bitmap != nullptr && cap_cells >= max_cells && cap_heads >= n_head) return true;
    release();
    const int64_t words = (std::max<int64_t>(max_cells, 32) + 31) / 32;
    const int64_t max_u = std::min<int64_t>(std::max<int64_t>(max_cells, kMFlashGatherCap),
                                            (int64_t) kMFlashSubBatch * kMFlashGatherCap);
    bool ok = cudaMalloc((void**) &d_bitmap, (size_t) words * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc((void**) &d_word_prefix, (size_t) (words + 1) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &d_union_toks, (size_t) max_u * sizeof(int32_t)) == cudaSuccess &&
              cudaHostAlloc((void**) &h_union_count, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) ==
                  cudaSuccess &&
              cudaHostGetDevicePointer((void**) &d_union_count, h_union_count, 0) == cudaSuccess &&
              cudaMalloc((void**) &d_tile_m, (size_t) (kMFlashSubBatch * n_head) * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &d_tile_l, (size_t) (kMFlashSubBatch * n_head) * sizeof(float)) == cudaSuccess;
    cudaEvent_t ev = nullptr;
    if (ok) ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
    union_ev = ev;
    if (!ok) {
        (void) cudaGetLastError();
        release();
        return false;
    }
    cap_cells = max_cells;
    cap_heads = n_head;
    return true;
}

void MFlashPrefillScratch::release() {
    if (union_ev) { (void) cudaEventDestroy(static_cast<cudaEvent_t>(union_ev)); union_ev = nullptr; }
    if (d_bitmap) { (void) cudaFree(d_bitmap); d_bitmap = nullptr; }
    if (d_word_prefix) { (void) cudaFree(d_word_prefix); d_word_prefix = nullptr; }
    if (d_union_toks) { (void) cudaFree(d_union_toks); d_union_toks = nullptr; }
    if (h_union_count) { (void) cudaFreeHost(h_union_count); h_union_count = nullptr; }
    d_union_count = nullptr;
    if (d_tile_m) { (void) cudaFree(d_tile_m); d_tile_m = nullptr; }
    if (d_tile_l) { (void) cudaFree(d_tile_l); d_tile_l = nullptr; }
    cap_cells = 0;
    cap_heads = 0;
}

bool kv_mflash_prefill_attn(const float* q, const KvHostPools& host, const MFlashGatherView& gather, int fmt,
                            bool fp8, const int32_t* sel_ids, const int32_t* steps, int64_t cap, int64_t T,
                            int64_t p0, const QsaShapes& s, MFlashPrefillScratch& scratch, float* attn_out,
                            void* stream) {
    if (T <= 0) return true;
    if (s.head_dim != 256) {
        std::fprintf(stderr, "kv_mflash_prefill_attn: head_dim must be 256\n");
        return false;
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t n_head = s.n_head;
    const int64_t qw = n_head * s.head_dim;
    const int64_t total_cells = p0 + T;
    if (!scratch.ensure(total_cells, n_head)) {
        std::fprintf(stderr, "kv_mflash_prefill_attn: failed to allocate union scratch\n");
        return false;
    }
    // Host-side cached boundary tokens (read back only 2 int32s per tile via pinned mapped host count + boundary fetch).
    for (int64_t q0 = 0; q0 < T; q0 += kMFlashSubBatch) {
        const int cur_B = (int) std::min<int64_t>(kMFlashSubBatch, T - q0);
        const int max_tok = (int) (p0 + q0 + cur_B);
        const int n_words = (max_tok + 31) / 32;
        (void) cudaMemsetAsync(scratch.d_bitmap, 0, (size_t) n_words * sizeof(uint32_t), cs);
        mflash_mark_bitmap_kernel<<<(unsigned) cur_B, 256, 0, cs>>>(
            sel_ids + q0 * cap, steps + q0 * kStepCount, (int) cap, max_tok, scratch.d_bitmap);
        mflash_build_union_kernel<<<1, 512, 0, cs>>>(
            scratch.d_bitmap, n_words, scratch.d_word_prefix, scratch.d_union_toks, scratch.d_union_count);
        const cudaEvent_t ev = static_cast<cudaEvent_t>(scratch.union_ev);
        (void) cudaEventRecord(ev, cs);
        (void) cudaEventSynchronize(ev);
        const int U = *scratch.h_union_count;
        if (U <= 0) {
            (void) cudaMemsetAsync(attn_out + q0 * qw, 0, (size_t) (cur_B * qw) * sizeof(float), cs);
            continue;
        }
        const int tile_cap = (int) kMFlashGatherCap;
        for (int u0 = 0; u0 < U; u0 += tile_cap) {
            const int tile_n = std::min(tile_cap, U - u0);
            const unsigned gblocks = (unsigned) std::min<int>(128, (tile_n + 3) / 4);
            if (fmt == kKvQ4) {
                mflash_gather_slice_kernel<kKvQ4><<<gblocks, kMFlashGatherThreads, 0, cs>>>(
                    host, gather.as_stage, scratch.d_union_toks + u0, tile_n, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size);
            } else if (fmt == kKvHybrid) {
                mflash_gather_slice_kernel<kKvHybrid><<<gblocks, kMFlashGatherThreads, 0, cs>>>(
                    host, gather.as_stage, scratch.d_union_toks + u0, tile_n, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size);
            } else if (fmt == kKvInt8) {
                mflash_gather_slice_kernel<kKvInt8><<<gblocks, kMFlashGatherThreads, 0, cs>>>(
                    host, gather.as_stage, scratch.d_union_toks + u0, tile_n, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size);
            } else {
                mflash_gather_slice_kernel<kKvF16><<<gblocks, kMFlashGatherThreads, 0, cs>>>(
                    host, gather.as_stage, scratch.d_union_toks + u0, tile_n, (int) s.n_head_kv, (int) s.head_dim,
                    (int) s.page_size);
            }
            const bool first_tile = (u0 == 0);
            const bool last_tile = (u0 + tile_n >= U);
            const int G = (int) (n_head / s.n_head_kv);
            const int g_blocks = (G + 7) / 8;
            const dim3 grid((unsigned) (s.n_head_kv * g_blocks), (unsigned) cur_B);
            const float* q_sub = q + q0 * qw;
            float* out_sub = attn_out + q0 * qw;
            const int32_t* sel_sub = sel_ids + q0 * cap;
            const int32_t* st_sub = steps + q0 * kStepCount;
            if (fmt == kKvQ4) {
                mflash_tiled_attn_kernel<kKvQ4, false><<<grid, 256, 0, cs>>>(
                    q_sub, gather.pools, sel_sub, st_sub, scratch.d_bitmap, scratch.d_word_prefix,
                    scratch.d_union_toks, (int) cap, (int) n_head, (int) s.n_head_kv, (int) s.page_size, u0, tile_n,
                    first_tile, last_tile, scratch.d_tile_m, scratch.d_tile_l, out_sub);
            } else if (fmt == kKvHybrid) {
                mflash_tiled_attn_kernel<kKvHybrid, false><<<grid, 256, 0, cs>>>(
                    q_sub, gather.pools, sel_sub, st_sub, scratch.d_bitmap, scratch.d_word_prefix,
                    scratch.d_union_toks, (int) cap, (int) n_head, (int) s.n_head_kv, (int) s.page_size, u0, tile_n,
                    first_tile, last_tile, scratch.d_tile_m, scratch.d_tile_l, out_sub);
            } else if (fmt == kKvInt8) {
                if (fp8)
                    mflash_tiled_attn_kernel<kKvInt8, true><<<grid, 256, 0, cs>>>(
                        q_sub, gather.pools, sel_sub, st_sub, scratch.d_bitmap, scratch.d_word_prefix,
                        scratch.d_union_toks, (int) cap, (int) n_head, (int) s.n_head_kv, (int) s.page_size, u0, tile_n,
                        first_tile, last_tile, scratch.d_tile_m, scratch.d_tile_l, out_sub);
                else
                    mflash_tiled_attn_kernel<kKvInt8, false><<<grid, 256, 0, cs>>>(
                        q_sub, gather.pools, sel_sub, st_sub, scratch.d_bitmap, scratch.d_word_prefix,
                        scratch.d_union_toks, (int) cap, (int) n_head, (int) s.n_head_kv, (int) s.page_size, u0, tile_n,
                        first_tile, last_tile, scratch.d_tile_m, scratch.d_tile_l, out_sub);
            } else {
                mflash_tiled_attn_kernel<kKvF16, false><<<grid, 256, 0, cs>>>(
                    q_sub, gather.pools, sel_sub, st_sub, scratch.d_bitmap, scratch.d_word_prefix,
                    scratch.d_union_toks, (int) cap, (int) n_head, (int) s.n_head_kv, (int) s.page_size, u0, tile_n,
                    first_tile, last_tile, scratch.d_tile_m, scratch.d_tile_l, out_sub);
            }
        }
    }
    check("mflash prefill attn");
    return true;
}

}  // namespace strata::kernels
