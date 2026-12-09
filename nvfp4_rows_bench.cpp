#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;
constexpr int kTokens = 8;
constexpr int kExperts = 16;

int main(int argc, char** argv) {
    const int core = argc == 2 ? std::atoi(argv[1]) : 12;
    if (!SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << core)) return 1;
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);

    using Kernel = decltype(&cpu::nvfp4_256_gu_rows);
    const std::array modes = {
        std::pair<const char*, Kernel>{"avx2", cpu::nvfp4_256_gu_rows_base},
        std::pair<const char*, Kernel>{"vnni", cpu::cpu_avxvnni_ok() ? cpu::nvfp4_256_gu_rows_dpbusd : nullptr},
        std::pair<const char*, Kernel>{"vnni8", cpu::cpu_avxvnni_int8_ok() ? cpu::nvfp4_256_gu_rows_vnni : nullptr},
    };
    std::printf("mode,pinned_cpu,hidden,expert_ffn,rows,nt,us,weight_GBps,output_hash\n");
    for (const auto [n, rows] : {std::pair{2048, 512}, std::pair{2560, 640}}) {
        const size_t stride = ggml_row_size(GGML_TYPE_NVFP4, n);
        const size_t up = stride * rows, expert_bytes = 2 * up;
        std::vector<uint8_t> weights(expert_bytes * kExperts);
        std::mt19937 rng(31 + n);
        for (size_t i = 0; i < weights.size(); i += 36) {
            for (size_t j = 0; j < 4; ++j) weights[i + j] = static_cast<uint8_t>(0x20 + rng() % 24);
            for (size_t j = 4; j < 36; ++j) weights[i + j] = static_cast<uint8_t>(rng());
        }

        const auto* q8 = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_0);
        const size_t act_stride = ggml_row_size(GGML_TYPE_Q8_0, n);
        std::vector<uint8_t> xq(kTokens * act_stride);
        std::vector<float> x(n), y(kTokens * rows);
        const void* act[kTokens];
        float* out[kTokens];
        std::normal_distribution<float> normal(0.f, .25f);
        for (int t = 0; t < kTokens; ++t) {
            for (float& v : x) v = normal(rng);
            q8->from_float(x.data(), xq.data() + t * act_stride, n);
            act[t] = xq.data() + t * act_stride;
            out[t] = y.data() + t * rows;
        }

        for (const auto [mode, run] : modes) {
            if (!run) continue;
            for (int tile : {32, rows}) for (int nt : {2, 3, 4, 8}) {
                auto call = [&](int rep) {
                    const int r0 = (rep % (rows / tile)) * tile;
                    run(weights.data() + (rep % kExperts) * expert_bytes, stride, up, n, .09f, .11f, {},
                        act, nt, out, r0, r0 + tile);
                };
                for (int rep = 0; rep < 32; ++rep) call(rep);
                const int reps = tile == rows ? 192 : 1536;
                const auto start = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep) call(rep);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;

                uint64_t hash = 14695981039346656037ull;
                for (int e = 0; e < kExperts; ++e) {
                    run(weights.data() + e * expert_bytes, stride, up, n, .09f, .11f, {}, act, nt, out, 0, rows);
                    for (int j = 0; j < nt * rows; ++j) {
                        hash ^= std::bit_cast<uint32_t>(y[j]);
                        hash *= 1099511628211ull;
                    }
                }
                std::printf("%s,%d,%d,%d,%d,%d,%.3f,%.3f,%016llx\n", mode, core, n, rows, tile, nt, us,
                            2.0 * stride * tile / us / 1000, static_cast<unsigned long long>(hash));
            }
        }
    }
}
