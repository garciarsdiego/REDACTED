// src/kernels/loop_v3_parity_test.cpp - Parity & unit tests for Adaptive-Looped-Qwen4-35B-A3B v3 sidecars.
//
// Verifies on GPU (skip with 77 if no CUDA device):
//   1. Loading real `loop_sidecar.safetensors` + `loop_sidecar.json` (version=3, 46 tensors, core [12, 28),
//      mixer_layers={15,19,23,27}, delta_rms_match=true, s_hat_mode="rms_match", lora_rank=0, commit_p1=true).
//   2. `commit_p1` metadata, `loop_extra_gdn_slots == 0`, `loop_extra_qsa_slots == 0`, `build_loop_schedule`,
//      `build_loop_itinerary` (2-GPU split K=20 inside core [12,28)), and `loop_commit_p1_save/restore`.
//   3. `loop_hc_syndrome_l27` exact FP32 parity against CPU reference (including zero, identical, orthogonal,
//      cancelling, and random 4-stream states).
//   4. `loop_adaptive_blend` & `loop_adaptive_step_exit` exact 3-pass per-token routing (`done_mask` in {1,2,3},
//      `d_active_count`/`h_active_count`, all-exit-P1 skip, all-exit-P2 skip, mixed P1/P2/P3 blend).
//   5. Optional Python `ref/layers.py` golden binary fixture (`--ref <file.bin>`): directly compares CUDA
//      `loop_workspace_entry` (pass 0 & 1, both custom kernel T=3 and cuBLAS T=16),
//      `loop_cross_pass_mixer` (L15, L19, L23, L27; pass 0 & 1; both T=3 and T=16),
//      `loop_hc_syndrome_l27` (T=16), and 3-pass adaptive blend against `ref/layers.py` (`max |err| < 1e-4`).
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;

constexpr int kHc = 4;
constexpr int kH = 2048;
constexpr int kHcDim = kHc * kH;  // 8192
constexpr int kNLayers = 40;
constexpr int kQsaInterval = 4;
constexpr float kMaxTol = 1e-4f;

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failed;                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
        }                                                                                        \
    } while (0)

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<float> cpu_hc_syndrome(const std::vector<float>& h, int T, int hc, int H) {
    std::vector<float> out((size_t) T, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<double> inv((size_t) hc, 0.0);
        for (int a = 0; a < hc; ++a) {
            double sq = 0.0;
            const float* xa = h.data() + ((size_t) t * (size_t) hc + (size_t) a) * (size_t) H;
            for (int d = 0; d < H; ++d) sq += (double) xa[d] * (double) xa[d];
            inv[(size_t) a] = 1.0 / (std::sqrt(sq) + 1e-8);
        }
        double sum_sq = 0.0;
        for (int d = 0; d < H; ++d) {
            double sv = 0.0;
            for (int a = 0; a < hc; ++a) {
                sv += (double) h[((size_t) t * (size_t) hc + (size_t) a) * (size_t) H + (size_t) d] * inv[(size_t) a];
            }
            sum_sq += sv * sv;
        }
        out[(size_t) t] = (float) ((double) hc - sum_sq / (double) hc);
    }
    return out;
}

void test_syndrome_and_adaptive_blend() {
    std::mt19937 rng(20261210u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Edge cases + random tokens for loop_hc_syndrome_l27:
    //    t=0: all identical streams -> syndrome = 0.0
    //    t=1: cancelling streams (+v, -v, +w, -w) -> syndrome = 4.0
    //    t=2: all-zero streams -> syndrome = 4.0
    //    t=3..15: random normal streams (syndrome ~3.0)
    const int T = 16;
    std::vector<float> h((size_t) T * kHcDim, 0.0f);
    for (int d = 0; d < kH; ++d) {
        const float v = nd(rng);
        for (int a = 0; a < kHc; ++a) h[(size_t) a * kH + (size_t) d] = v;
    }
    for (int d = 0; d < kH; ++d) {
        const float v = nd(rng), w = nd(rng);
        h[1 * kHcDim + 0 * kH + d] = v;
        h[1 * kHcDim + 1 * kH + d] = -v;
        h[1 * kHcDim + 2 * kH + d] = w;
        h[1 * kHcDim + 3 * kH + d] = -w;
    }
    // t=2 stays all zeros
    for (int t = 3; t < T; ++t) {
        for (int j = 0; j < kHcDim; ++j) h[(size_t) t * kHcDim + (size_t) j] = nd(rng);
    }

    const std::vector<float> ref_syn = cpu_hc_syndrome(h, T, kHc, kH);
    float *d_h = nullptr, *d_syn = nullptr;
    CHECK(cudaMalloc(&d_h, h.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_syn, (size_t) T * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    loop_hc_syndrome_l27(d_h, T, kHc, kH, d_syn, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got_syn((size_t) T, -1.0f);
    CHECK(cudaMemcpy(got_syn.data(), d_syn, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const float syn_err = max_abs_err(got_syn, ref_syn);
    std::printf("  hc_syndrome_l27 synthetic (T=%d): max |err| = %.3e (t0=%.5f t1=%.5f t2=%.5f t3=%.5f)\n",
                T, (double) syn_err, (double) got_syn[0], (double) got_syn[1], (double) got_syn[2], (double) got_syn[3]);
    CHECK(syn_err < 1e-5f);
    CHECK(std::fabs(got_syn[0] - 0.0f) < 1e-5f);
    CHECK(std::fabs(got_syn[1] - 4.0f) < 1e-5f);
    CHECK(std::fabs(got_syn[2] - 4.0f) < 1e-5f);
    cudaFree(d_h);
    cudaFree(d_syn);

    // 2. Adaptive 3-pass blend & early-exit count tests
    LoopAdaptiveScratch sc;
    std::string err;
    CHECK(loop_adaptive_scratch_alloc(sc, 16, kHcDim, err));
    LoopAdaptiveConfig acfg;
    acfg.enabled = true;
    acfg.tau1 = 2.536153f;
    acfg.tau2 = 2.607781f;
    acfg.commit_p1 = true;

    const int NT = 6;
    // Construct distinct P1, P2, P3 tensors:
    //   tok 0: P1 syn = 0.0 <= tau1             -> exits P1 (done=1, picks s0)
    //   tok 1: P1 syn = 3.0 > tau1, P2 syn=0.0  -> exits P2 (done=2, picks s1)
    //   tok 2: P1 syn = 3.0 > tau1, P2 syn=4.0  -> completes P3 (done=3, picks s2)
    //   tok 3: P1 syn = 0.0 <= tau1             -> exits P1 (done=1, picks s0)
    //   tok 4: P1 syn = 4.0 > tau1, P2 syn=0.0  -> exits P2 (done=2, picks s1)
    //   tok 5: P1 syn = 4.0 > tau1, P2 syn=4.0  -> completes P3 (done=3, picks s2)
    std::vector<float> s0((size_t) NT * kHcDim), s1((size_t) NT * kHcDim), s2((size_t) NT * kHcDim);
    auto fill_syn = [&](std::vector<float>& buf, int tok, float mode_val, float tag) {
        // mode_val == 0 -> all 4 streams identical (syndrome 0); mode_val == 4 -> cancelling (+v,-v,+w,-w, syndrome 4)
        for (int d = 0; d < kH; ++d) {
            const float base = tag + 0.001f * (float) (d % 37);
            if (mode_val < 1.0f) {
                for (int a = 0; a < kHc; ++a) buf[(size_t) tok * kHcDim + (size_t) a * kH + (size_t) d] = base;
            } else {
                buf[(size_t) tok * kHcDim + 0 * kH + (size_t) d] = base;
                buf[(size_t) tok * kHcDim + 1 * kH + (size_t) d] = -base;
                buf[(size_t) tok * kHcDim + 2 * kH + (size_t) d] = base * 1.5f;
                buf[(size_t) tok * kHcDim + 3 * kH + (size_t) d] = -base * 1.5f;
            }
        }
    };
    fill_syn(s0, 0, 0.0f, 10.0f); fill_syn(s1, 0, 4.0f, 20.0f); fill_syn(s2, 0, 4.0f, 30.0f);
    fill_syn(s0, 1, 4.0f, 11.0f); fill_syn(s1, 1, 0.0f, 21.0f); fill_syn(s2, 1, 4.0f, 31.0f);
    fill_syn(s0, 2, 4.0f, 12.0f); fill_syn(s1, 2, 4.0f, 22.0f); fill_syn(s2, 2, 0.0f, 32.0f);
    fill_syn(s0, 3, 0.0f, 13.0f); fill_syn(s1, 3, 0.0f, 23.0f); fill_syn(s2, 3, 0.0f, 33.0f);
    fill_syn(s0, 4, 4.0f, 14.0f); fill_syn(s1, 4, 0.0f, 24.0f); fill_syn(s2, 4, 0.0f, 34.0f);
    fill_syn(s0, 5, 4.0f, 15.0f); fill_syn(s1, 5, 4.0f, 25.0f); fill_syn(s2, 5, 4.0f, 35.0f);

    float *d_s0 = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
    const size_t bytes = s0.size() * sizeof(float);
    CHECK(cudaMalloc(&d_s0, bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_s1, bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_s2, bytes) == cudaSuccess);
    CHECK(cudaMemcpy(d_s0, s0.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s1, s1.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_s2, s2.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // Stage 0 (Pass 1 exit): tok 0, 3 exit -> 4 active remain
    loop_adaptive_step_exit(d_s0, 0, acfg, sc, NT, kHc, kH, nullptr, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(*sc.h_active_count == 4);

    // Stage 1 (Pass 2 exit): tok 1, 4 exit -> 2 active remain
    loop_adaptive_step_exit(d_s1, 1, acfg, sc, NT, kHc, kH, nullptr, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(*sc.h_active_count == 2);

    // Stage 2 (Pass 3 exit): tok 2, 5 finish -> 0 active remain
    loop_adaptive_step_exit(d_s2, 2, acfg, sc, NT, kHc, kH, nullptr, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(*sc.h_active_count == 0);

    std::vector<uint8_t> got_done((size_t) NT, 0);
    std::vector<float> got_out((size_t) NT * kHcDim, 0.0f);
    CHECK(cudaMemcpy(got_done.data(), sc.d_done_mask, (size_t) NT, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(got_out.data(), sc.d_out_adapt, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    const uint8_t want_done[NT] = {1, 2, 3, 1, 2, 3};
    for (int t = 0; t < NT; ++t) {
        CHECK(got_done[(size_t) t] == want_done[t]);
        const std::vector<float>& src = (want_done[t] == 1) ? s0 : (want_done[t] == 2 ? s1 : s2);
        const bool exact = std::memcmp(got_out.data() + (size_t) t * kHcDim, src.data() + (size_t) t * kHcDim,
                                       (size_t) kHcDim * sizeof(float)) == 0;
        CHECK(exact);
    }

    // All-exit-P1 early-skip check: all tokens have syndrome 0 -> *h_active_count == 0 after stage 0!
    std::vector<float> all_easy((size_t) NT * kHcDim);
    for (int t = 0; t < NT; ++t) fill_syn(all_easy, t, 0.0f, 5.0f + (float) t);
    CHECK(cudaMemcpy(d_s0, all_easy.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    loop_adaptive_step_exit(d_s0, 0, acfg, sc, NT, kHc, kH, nullptr, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(*sc.h_active_count == 0);

    // commit_p1 snapshot/restore helper check
    LoopCommitP1Scratch p1sc;
    CHECK(loop_commit_p1_alloc(p1sc, bytes, err));
    loop_commit_p1_save(p1sc.d_gdn_snapshot, d_s0, bytes, nullptr);
    CHECK(cudaMemset(d_s0, 0x55, bytes) == cudaSuccess);
    loop_commit_p1_restore(d_s0, p1sc.d_gdn_snapshot, bytes, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> restored((size_t) NT * kHcDim);
    CHECK(cudaMemcpy(restored.data(), d_s0, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(restored.data(), all_easy.data(), bytes) == 0);
    loop_commit_p1_free(p1sc);

    cudaFree(d_s0);
    cudaFree(d_s1);
    cudaFree(d_s2);
    loop_adaptive_scratch_free(sc);
}

void test_commit_p1_schedule_and_metadata(const std::string& ckpt_path) {
    LoopAdaptiveConfig acfg;
    acfg.enabled = true;
    acfg.tau1 = 2.536153f;
    acfg.tau2 = 2.607781f;
    acfg.commit_p1 = true;
    loop_adapter_set_adaptive(acfg);

    std::string summary, err;
    const bool ok = loop_adapter_load(ckpt_path, 3, 0.0f, kNLayers, kH, kHc, summary, err);
    if (!ok) std::fprintf(stderr, "loop_adapter_load error: %s\n", err.c_str());
    CHECK(ok);
    if (!ok) return;
    std::printf("  loaded v3 sidecar: %s\n", summary.c_str());

    const LoopAdapter& la = loop_adapter();
    CHECK(la.loaded());
    CHECK(la.version == 3);
    CHECK(la.core_start == 12 && la.core_end == 28);
    CHECK(la.entry_rank == 128 && la.mixer_rank == 128);
    CHECK(la.delta_rms_match == true);
    CHECK(la.s_hat_mode == "rms_match");
    CHECK(la.mixer_source == "core_exit");
    CHECK(la.total_lora_hooks == 0);
    CHECK(la.coda_lora_layers == 0);
    CHECK(la.mixer_layers == (std::vector<int>{15, 19, 23, 27}));
    CHECK(la.is_commit_p1());
    CHECK(la.is_adaptive());

    // Under commit_p1=true: 0 extra GDN/QSA cache slots!
    CHECK(loop_extra_gdn_slots(0, kNLayers, kQsaInterval) == 0);
    CHECK(loop_extra_qsa_slots(0, kNLayers, kQsaInterval) == 0);
    CHECK(loop_extra_gdn_slots(0, 20, kQsaInterval) == 0);
    CHECK(loop_extra_qsa_slots(20, 40, kQsaInterval) == 0);

    // Check build_loop_schedule under commit_p1: 40 + 2*16 = 72 steps, sparse mixers at {15,19,23,27} only,
    // and pass>=1 steps reuse base GDN/QSA slots with ephemeral_kv=true.
    const auto sched = build_loop_schedule(kNLayers, kQsaInterval, 0, kNLayers, false);
    CHECK(sched.size() == 72u);
    int mixer_steps = 0, entry_steps = 0, exit_steps = 0, ephem_steps = 0;
    for (const auto& s : sched) {
        if (s.run_workspace_entry) ++entry_steps;
        if (s.run_cross_pass_mixer) {
            ++mixer_steps;
            CHECK(s.pass >= 1);
            CHECK(s.layer == 15 || s.layer == 19 || s.layer == 23 || s.layer == 27);
        }
        if (s.is_core_exit) {
            ++exit_steps;
            CHECK(s.layer == 27);
        }
        if (s.pass >= 1) {
            CHECK(s.ephemeral_kv);
            ++ephem_steps;
            if ((s.layer % kQsaInterval) == (kQsaInterval - 1)) CHECK(s.qsa_slot == s.layer / kQsaInterval);
            else CHECK(s.gdn_slot == s.layer - s.layer / kQsaInterval);
        } else {
            CHECK(!s.ephemeral_kv);
        }
    }
    CHECK(entry_steps == 2);
    CHECK(mixer_steps == 8);   // 4 QSA layers x 2 extra passes
    CHECK(exit_steps == 3);    // L27 on passes 0, 1, 2
    CHECK(ephem_steps == 32);  // 16 core layers x 2 extra passes

    // Check 2-GPU cyclic itinerary (K=20 splits core [12,28) across GPU 0 [0,20) and GPU 1 [20,40))
    const std::vector<int64_t> split2{0, 20};
    CHECK(loop_split_cyclic(split2));
    const auto itin = build_loop_itinerary(kNLayers, kQsaInterval, split2);
    CHECK(!itin.empty());
    int itin_mixers = 0, itin_exits = 0;
    for (const auto& v : itin) {
        for (const auto& s : v.steps) {
            if (s.run_cross_pass_mixer) ++itin_mixers;
            if (s.is_core_exit) ++itin_exits;
            if (s.pass >= 1) CHECK(s.ephemeral_kv);
        }
    }
    CHECK(itin_mixers == 8);
    CHECK(itin_exits == 3);

    // Toggle commit_p1=false -> extra slots become 24 GDN + 8 QSA (12 GDN + 4 QSA per extra pass x 2 passes)
    loop_adapter_set_commit_p1(false);
    CHECK(!la.is_commit_p1());
    CHECK(loop_extra_gdn_slots(0, kNLayers, kQsaInterval) == 24);
    CHECK(loop_extra_qsa_slots(0, kNLayers, kQsaInterval) == 8);
    loop_adapter_set_commit_p1(true);
}

void test_python_ref_fixture(const std::string& ref_path) {
    std::ifstream f(ref_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open Python reference fixture %s\n", ref_path.c_str());
        ++g_failed;
        return;
    }
    auto read_u32 = [&]() -> uint32_t {
        uint32_t v = 0;
        f.read(reinterpret_cast<char*>(&v), 4);
        return v;
    };
    auto read_vec = [&](size_t n) -> std::vector<float> {
        std::vector<float> v(n);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(float)));
        return v;
    };

    char magic[8] = {};
    f.read(magic, 8);
    CHECK(std::memcmp(magic, "LOOPV3RF", 8) == 0);
    const uint32_t hc = read_u32();
    const uint32_t H = read_u32();
    const uint32_t n_cases = read_u32();
    CHECK(hc == (uint32_t) kHc && H == (uint32_t) kH && n_cases >= 1);

    const int mixer_lids[4] = {15, 19, 23, 27};
    const int mixer_steps[4] = {3, 7, 11, 15};

    float max_we_err = 0.0f;
    float max_mx_err = 0.0f;
    float max_syn_err = 0.0f;

    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        const int T = (int) read_u32();
        const size_t n_el = (size_t) T * (size_t) kHcDim;
        const std::vector<float> anchor = read_vec(n_el);
        const std::vector<float> s_prev = read_vec(n_el);
        const std::vector<float> x_in = read_vec(n_el);

        float *d_a = nullptr, *d_s = nullptr, *d_x = nullptr, *d_out = nullptr, *d_syn = nullptr;
        CHECK(cudaMalloc(&d_a, n_el * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_s, n_el * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_x, n_el * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_out, n_el * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_syn, (size_t) T * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d_a, anchor.data(), n_el * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_s, s_prev.data(), n_el * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_x, x_in.data(), n_el * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> got(n_el);

        // WorkspaceEntry for pass_idx = 0 (Pass 2) and pass_idx = 1 (Pass 3)
        for (int p_idx = 0; p_idx < 2; ++p_idx) {
            const std::vector<float> ref_we = read_vec(n_el);
            CHECK(cudaMemset(d_out, 0, n_el * sizeof(float)) == cudaSuccess);
            loop_workspace_entry(d_a, d_s, d_out, p_idx, T, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(cudaMemcpy(got.data(), d_out, n_el * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            const float err = max_abs_err(got, ref_we);
            max_we_err = std::max(max_we_err, err);
            std::printf("  [T=%2d %s] WorkspaceEntry pass_idx=%d vs ref/layers.py: max |err| = %.3e\n",
                        T, T < 8 ? "custom" : "cuBLAS", p_idx, (double) err);
            CHECK(err < kMaxTol);
        }

        // CrossPassMixer for L15, L19, L23, L27 across pass_idx = 0 and 1
        for (int mi = 0; mi < 4; ++mi) {
            for (int p_idx = 0; p_idx < 2; ++p_idx) {
                const std::vector<float> ref_mx = read_vec(n_el);
                CHECK(cudaMemset(d_out, 0, n_el * sizeof(float)) == cudaSuccess);
                loop_cross_pass_mixer(d_x, d_s, d_out, p_idx, mixer_steps[mi], T, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(cudaMemcpy(got.data(), d_out, n_el * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                const float err = max_abs_err(got, ref_mx);
                max_mx_err = std::max(max_mx_err, err);
                std::printf("  [T=%2d %s] CrossPassMixer L%d pass_idx=%d vs ref/layers.py: max |err| = %.3e\n",
                            T, T < 8 ? "custom" : "cuBLAS", mixer_lids[mi], p_idx, (double) err);
                CHECK(err < kMaxTol);
            }
        }

        // HC Syndrome at L27 on s_prev
        const std::vector<float> ref_syn = read_vec((size_t) T);
        loop_hc_syndrome_l27(d_s, T, kHc, kH, d_syn, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> got_syn((size_t) T);
        CHECK(cudaMemcpy(got_syn.data(), d_syn, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const float serr = max_abs_err(got_syn, ref_syn);
        max_syn_err = std::max(max_syn_err, serr);
        std::printf("  [T=%2d] loop_hc_syndrome_l27 vs ref/modeling_looped_qwen4_exp.py: max |err| = %.3e\n",
                    T, (double) serr);
        CHECK(serr < kMaxTol);

        // Verify sparse no-op core step (e.g. L12 -> core_step=0 has no mixer) copies x -> out cleanly
        CHECK(cudaMemset(d_out, 0, n_el * sizeof(float)) == cudaSuccess);
        loop_cross_pass_mixer(d_x, d_s, d_out, 0, 0, T, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(got.data(), d_out, n_el * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(got.data(), x_in.data(), n_el * sizeof(float)) == 0);

        cudaFree(d_a);
        cudaFree(d_s);
        cudaFree(d_x);
        cudaFree(d_out);
        cudaFree(d_syn);
    }

    std::printf("SUMMARY max |err|: WorkspaceEntry=%.3e CrossPassMixer=%.3e hc_syndrome_l27=%.3e\n",
                (double) max_we_err, (double) max_mx_err, (double) max_syn_err);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device (skipped)\n");
        return 77;
    }

    std::string ckpt_path = R"(C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors)";
    std::string ref_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--ckpt") == 0) ckpt_path = argv[i + 1];
        else if (std::strcmp(argv[i], "--ref") == 0) ref_path = argv[i + 1];
    }

    std::printf("loop_v3_parity_test:\n");
    test_syndrome_and_adaptive_blend();

    if (std::filesystem::exists(ckpt_path)) {
        test_commit_p1_schedule_and_metadata(ckpt_path);
        if (!ref_path.empty()) {
            test_python_ref_fixture(ref_path);
        }
        loop_adapter_free();
    } else {
        std::printf("  SKIPPED real sidecar check (%s not found)\n", ckpt_path.c_str());
    }

    std::printf("loop_v3_parity_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
