// src/kernels/ple_q5_dequant_test.cpp - STRATA_PLE_COMPACT Q5_0 + SIMD + chunk-dedup verification.
//
// Verifies:
//   1. GPU `ple_q5_0_dequant` against CPU scalar `strata::dequantize_q5_0` bit for bit:
//      - all 65,536 FP16 scale patterns (subnormals, signed zeros, infinities, NaNs) with random qh/qs;
//      - odd row count (`4096 + 37`) with random bytes;
//      - out-of-table Q5_0 row (`d=+0.0`, `qh=0xFFFFFFFF`, `qs=0`) decoding to exact `+0.0f` (`0x00000000`).
//   2. CPU SIMD `q5_0_dequant_row` vs scalar `strata::dequantize_q5_0` and `iq4nl_dequant_row` vs scalar
//      `strata::dequantize_iq4_nl` bit for bit across all 65,536 FP16 scales.
//   3. `PleTable::gather_raw_compact` (Q5_0 + IQ4_NL) + per-chunk row deduplication (`n_tokens >= 64`)
//      + GPU dequant vs `PleTable::gather_batch` and row-by-row `PleTable::read_row`, bit for bit, on
//      synthetic GGUF tables (including out-of-table row indices).
//
// Exit 77 without a CUDA device.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;

int compare_bits(const std::vector<float>& got, const std::vector<float>& want, const char* what, int64_t rows) {
    if (got.size() != want.size()) {
        std::printf("  %-58s SIZE MISMATCH (%zu vs %zu)\n", what, got.size(), want.size());
        return 1;
    }
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;
        if (a != b) {
            if (first < 0) first = (long long) i;
            ++diff;
        }
    }
    std::printf("  %-58s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) {
        uint32_t a, b;
        std::memcpy(&a, &got[(size_t) first], 4);
        std::memcpy(&b, &want[(size_t) first], 4);
        std::printf("      %lld values differ, first at %lld (got 0x%08x=%g, want 0x%08x=%g)\n",
                    diff, first, a, (double) got[(size_t) first], b, (double) want[(size_t) first]);
    }
    return diff ? 1 : 0;
}

int check_gpu_q5_0(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    const size_t out_bytes = (size_t) rows * (size_t) PLE_HEAD_DIM * sizeof(float);
    if (cudaMalloc((void**) &dout, out_bytes) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        if (dout) cudaFree(dout);
        if (draw) cudaFree(draw);
        return 1;
    }
    cudaMemset(dout, 0xff, out_bytes);
    ple_q5_0_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError()));
        cudaFree(dout);
        cudaFree(draw);
        return 1;
    }
    std::vector<float> got((size_t) rows * (size_t) PLE_HEAD_DIM);
    std::vector<float> want_scalar(got.size());
    std::vector<float> want_simd(got.size());
    cudaMemcpy(got.data(), dout, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(dout);
    cudaFree(draw);

    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* row_ptr = raw.data() + (size_t) r * (size_t) PLE_ROW_BYTES_Q5_0;
        float* dst_sc = want_scalar.data() + (size_t) r * (size_t) PLE_HEAD_DIM;
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            strata::dequantize_q5_0(row_ptr + (size_t) b * 22, dst_sc + b * 32);
        }
        q5_0_dequant_row(row_ptr, want_simd.data() + (size_t) r * (size_t) PLE_HEAD_DIM);
    }
    int bad = 0;
    bad += compare_bits(got, want_scalar, what, rows);
    std::string simd_label = std::string(what) + " [CPU SIMD vs scalar]";
    bad += compare_bits(want_simd, want_scalar, simd_label.c_str(), rows);
    return bad;
}

int check_cpu_iq4nl_simd(std::mt19937& rng) {
    const int blocks_per_row = PLE_HEAD_DIM / 32;
    const int64_t rows = (65536 + blocks_per_row - 1) / blocks_per_row;
    std::vector<uint8_t> raw((size_t) rows * (size_t) PLE_ROW_BYTES);
    for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
    uint32_t d = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b, ++d) {
            const uint16_t h = (uint16_t) (d & 0xffffu);
            std::memcpy(&raw[(size_t) r * (size_t) PLE_ROW_BYTES + (size_t) b * 18], &h, 2);
        }
    }
    std::vector<float> got_simd((size_t) rows * (size_t) PLE_HEAD_DIM);
    std::vector<float> want_scalar(got_simd.size());
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + (size_t) r * (size_t) PLE_ROW_BYTES;
        iq4nl_dequant_row(rp, got_simd.data() + (size_t) r * (size_t) PLE_HEAD_DIM);
        for (int b = 0; b < blocks_per_row; ++b) {
            strata::dequantize_iq4_nl(rp + (size_t) b * 18, want_scalar.data() + (size_t) r * (size_t) PLE_HEAD_DIM + b * 32);
        }
    }
    return compare_bits(got_simd, want_scalar, "IQ4_NL CPU SIMD vs scalar (all 65536 fp16 scales)", rows);
}

bool write_synthetic_ple_gguf(const std::filesystem::path& path, uint32_t ggml_type, uint64_t n_rows,
                              const std::vector<uint8_t>& payload) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    const char magic[4] = {'G', 'G', 'U', 'F'};
    f.write(magic, 4);
    put_u32(3u);      // version 3
    put_u64(1ull);    // tensor count
    put_u64(0ull);    // kv count
    const std::string tname = "per_layer_token_embd.weight";
    put_u64((uint64_t) tname.size());
    f.write(tname.data(), (std::streamsize) tname.size());
    put_u32(2u);                     // n_dims
    put_u64((uint64_t) PLE_HEAD_DIM); // ne0
    put_u64(n_rows);                 // ne1
    put_u32(ggml_type);              // type (6=Q5_0, 20=IQ4_NL)
    put_u64(0ull);                   // offset in data section
    const uint64_t pos = (uint64_t) f.tellp();
    const uint64_t aligned = (pos + 31ull) & ~31ull;
    if (aligned > pos) {
        std::vector<char> pad((size_t) (aligned - pos), 0);
        f.write(pad.data(), (std::streamsize) pad.size());
    }
    f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize) payload.size());
    return (bool) f;
}

int check_table_compact_and_dedup(PleFormat fmt, uint32_t ggml_type, uint32_t expected_rb, std::mt19937& rng) {
    namespace fs = std::filesystem;
    const uint64_t n_table_rows = 256;
    std::vector<uint8_t> payload((size_t) n_table_rows * (size_t) expected_rb);
    for (auto& b : payload) b = (uint8_t) (rng() & 0xffu);
    // Use well-behaved finite fp16 scales (~[-1, 1]) in the synthetic table
    const int blk_bytes = (fmt == PleFormat::Q5_0) ? 22 : 18;
    for (uint64_t r = 0; r < n_table_rows; ++r) {
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            // exponent 10..15 -> [0.03125, 1.0], random sign & mantissa
            const uint16_t sign = (uint16_t) ((rng() & 1u) << 15);
            const uint16_t exp = (uint16_t) ((10u + (rng() % 6u)) << 10);
            const uint16_t man = (uint16_t) (rng() & 0x3FFu);
            const uint16_t h = (uint16_t) (sign | exp | man);
            std::memcpy(&payload[(size_t) r * (size_t) expected_rb + (size_t) b * (size_t) blk_bytes], &h, 2);
        }
    }

    const fs::path tmp = fs::temp_directory_path() /
                         (std::string("strata_ple_compact_test_") + (fmt == PleFormat::Q5_0 ? "q5_0" : "iq4_nl") + ".gguf");
    if (!write_synthetic_ple_gguf(tmp, ggml_type, n_table_rows, payload)) {
        std::printf("  failed to write synthetic GGUF %s\n", tmp.string().c_str());
        return 1;
    }

    int bad = 0;
    {
        PleTable tbl;
        PleIoOptions io{};
        io.mode = PleIo::Mmap;
        io.lock = false;
        std::string err;
        if (!tbl.open(tmp.string(), err, io)) {
            std::printf("  PleTable::open failed: %s\n", err.c_str());
            fs::remove(tmp);
            return 1;
        }
        if (tbl.format_id() != fmt || tbl.row_bytes() != expected_rb) {
            std::printf("  unexpected format_id/row_bytes (%d, %u)\n", (int) tbl.format_id(), tbl.row_bytes());
            ++bad;
        }

        // 128-token chunk (2,048 row lookups >= 64-token dedup threshold) with ~4x duplicate rows + out-of-table rows
        constexpr size_t kTok = 128;
        constexpr size_t kRows = kTok * PLE_N_HEADS;
        std::vector<uint32_t> row_ids(kRows);
        for (size_t i = 0; i < kRows; ++i) {
            if (i % 97 == 0) row_ids[i] = (uint32_t) (n_table_rows + (i % 5));  // out-of-table -> +0.0f
            else if (i % 131 == 0) row_ids[i] = 0xFFFFFFFFu;                     // sentinel out-of-table -> +0.0f
            else row_ids[i] = (uint32_t) (rng() % 64u);                          // heavy duplication (~32x)
        }

        // Reference: row-by-row read_row
        std::vector<float> ref_row(kRows * (size_t) PLE_HEAD_DIM);
        for (size_t i = 0; i < kRows; ++i) {
            tbl.read_row(row_ids[i], ref_row.data() + i * (size_t) PLE_HEAD_DIM);
        }

        // Test gather_batch (with per-chunk dedup)
        std::vector<float> got_batch(kRows * (size_t) PLE_HEAD_DIM, -999.0f);
        if (!tbl.gather_batch(row_ids.data(), kTok, got_batch.data(), err)) {
            std::printf("  gather_batch failed: %s\n", err.c_str());
            ++bad;
        } else {
            const std::string lbl = std::string(tbl.format()) + " gather_batch (128t dedup) vs read_row";
            bad += compare_bits(got_batch, ref_row, lbl.c_str(), (int64_t) kRows);
        }

        // Test gather_raw_compact (with per-chunk dedup) + GPU dequant
        std::vector<uint8_t> raw_compact(kRows * (size_t) expected_rb, 0xA5);
        uint32_t out_rb = 0;
        if (!tbl.gather_raw_compact(row_ids.data(), kTok, raw_compact.data(), out_rb, err) || out_rb != expected_rb) {
            std::printf("  gather_raw_compact failed: rb=%u err=%s\n", out_rb, err.c_str());
            ++bad;
        } else {
            uint8_t* draw = nullptr;
            float* dout = nullptr;
            const size_t out_bytes = kRows * (size_t) PLE_HEAD_DIM * sizeof(float);
            if (cudaMalloc((void**) &draw, raw_compact.size()) != cudaSuccess ||
                cudaMalloc((void**) &dout, out_bytes) != cudaSuccess ||
                cudaMemcpy(draw, raw_compact.data(), raw_compact.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                std::printf("  CUDA alloc/copy failed for compact test\n");
                ++bad;
            } else {
                cudaMemset(dout, 0xff, out_bytes);
                if (fmt == PleFormat::Q5_0) ple_q5_0_dequant(draw, (int64_t) kRows, dout, nullptr);
                else ple_iq4nl_dequant(draw, (int64_t) kRows, dout, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> got_gpu(kRows * (size_t) PLE_HEAD_DIM);
                cudaMemcpy(got_gpu.data(), dout, out_bytes, cudaMemcpyDeviceToHost);
                const std::string lbl = std::string(tbl.format()) + " gather_raw_compact + GPU dequant vs read_row";
                bad += compare_bits(got_gpu, ref_row, lbl.c_str(), (int64_t) kRows);
            }
            if (draw) cudaFree(draw);
            if (dout) cudaFree(dout);
        }

        // Verify gather_raw_iq4nl wrapper behavior
        std::vector<uint8_t> iq_buf(kRows * (size_t) PLE_ROW_BYTES);
        const bool iq_ok = tbl.gather_raw_iq4nl(row_ids.data(), kTok, iq_buf.data());
        if (fmt == PleFormat::Q5_0 && iq_ok) {
            std::printf("  *** gather_raw_iq4nl unexpectedly returned true for Q5_0 table\n");
            ++bad;
        }
        if (fmt == PleFormat::IQ4_NL && (!iq_ok || iq_buf != raw_compact)) {
            std::printf("  *** gather_raw_iq4nl wrapper mismatch on IQ4_NL table\n");
            ++bad;
        }
        tbl.close();
    }
    std::error_code ec;
    fs::remove(tmp, ec);
    return bad;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device (skipped)\n");
        return 77;
    }
    std::printf("ple_q5_dequant_test (PLE_HEAD_DIM=%d, PLE_ROW_BYTES=%d, PLE_ROW_BYTES_Q5_0=%d):\n",
                PLE_HEAD_DIM, PLE_ROW_BYTES, PLE_ROW_BYTES_Q5_0);
    int bad = 0;
    std::mt19937 rng(20261210u);

    // 1. All 65,536 FP16 scale patterns in every block position with random qh & qs
    {
        const int blocks_per_row = PLE_HEAD_DIM / 32;
        const int64_t rows = (65536 + blocks_per_row - 1) / blocks_per_row;
        std::vector<uint8_t> raw((size_t) rows * (size_t) PLE_ROW_BYTES_Q5_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
        uint32_t d = 0;
        for (int64_t r = 0; r < rows; ++r) {
            for (int b = 0; b < blocks_per_row; ++b, ++d) {
                const uint16_t h = (uint16_t) (d & 0xffffu);
                std::memcpy(&raw[(size_t) r * (size_t) PLE_ROW_BYTES_Q5_0 + (size_t) b * 22], &h, 2);
            }
        }
        bad += check_gpu_q5_0(raw, rows, "Q5_0 every fp16 scale pattern, random qh/qs");
    }

    // 2. Random bytes with odd row count
    {
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * (size_t) PLE_ROW_BYTES_Q5_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
        bad += check_gpu_q5_0(raw, rows, "Q5_0 random bytes (odd row count)");
    }

    // 3. Out-of-table Q5_0 zero row -> exact +0.0f (0x00000000) on both CPU & GPU
    {
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * (size_t) PLE_ROW_BYTES_Q5_0);
        for (int64_t r = 0; r < rows; ++r) {
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = &raw[(size_t) r * (size_t) PLE_ROW_BYTES_Q5_0 + (size_t) b * 22];
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0xFF, 4);
                std::memset(blk + 6, 0, 16);
            }
        }
        bad += check_gpu_q5_0(raw, rows, "Q5_0 out-of-table row (d=+0, qh=0xFFFFFFFF, qs=0)");
        std::vector<float> cpu_out(PLE_HEAD_DIM);
        q5_0_dequant_row(raw.data(), cpu_out.data());
        for (float v : cpu_out) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            if (bits != 0u) {
                std::printf("  *** Q5_0 out-of-table row decoded to 0x%08x instead of +0.0f\n", bits);
                ++bad;
                break;
            }
        }
    }

    // 4. IQ4_NL CPU SIMD vs scalar across all 65,536 FP16 scales
    bad += check_cpu_iq4nl_simd(rng);

    // 5. End-to-end PleTable::gather_raw_compact + chunk dedup (128 tokens) + GPU dequant for BOTH Q5_0 and IQ4_NL
    bad += check_table_compact_and_dedup(PleFormat::Q5_0, 6u, (uint32_t) PLE_ROW_BYTES_Q5_0, rng);
    bad += check_table_compact_and_dedup(PleFormat::IQ4_NL, 20u, (uint32_t) PLE_ROW_BYTES, rng);

    std::printf("ple_q5_dequant_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
