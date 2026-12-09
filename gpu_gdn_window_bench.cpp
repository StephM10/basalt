#include "basalt/kernels/gdn_window.hpp"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;
constexpr int S = 128, HK = 16, HV = 32, N = 2048, V = HV * S, C = 2 * HK * S + V, TMAX = 16, NL = 24;
constexpr size_t YQ = 36 * V / 32, SF = S * V + 3 * C;
using Run = void (*)(const K::DecRecArgs*, int, void*, bool);

void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); } }
Run load(const wchar_t* f) {
    const HMODULE h = LoadLibraryW(f);
    const auto run = h ? reinterpret_cast<Run>(GetProcAddress(h, "run_gdn")) : nullptr;
    if (!run) { std::fprintf(stderr, "Could not load GDN benchmark DLL: %lu\n", GetLastError()); std::exit(1); }
    return run;
}
template<class T> std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v;
}
struct Arena {
    std::vector<void*> alloc;
    template<class T> T* put(const std::vector<T>& v) {
        T* p; ck(cudaMalloc(&p, v.size() * sizeof(T))); alloc.push_back(p);
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
    }
    ~Arena() { for (auto* p : alloc) cudaFree(p); }
};

// The recurrence in double, consuming the GPU's prepared q/k/v and gates. The two GPU builds are also compared bytewise.
double cpu_error(const K::DecRecArgs& a, int T) {
    const auto old = get(a.state, SF), h = get(a.h, T * C), gate = get(a.gate, T * HV), beta = get(a.beta, T * HV);
    const auto z = get(a.z, T * V), y = get(a.y, T * V);
    std::vector<double> s(old.begin(), old.end());
    double worst = 0;
    for (int t = 0; t < T; ++t) for (int v = 0; v < HV; ++v) {
        const float* q = h.data() + t * C + (v % HK) * S;
        const float* k = q + HK * S;
        double o[S], ss = 0, g = std::exp((double) gate[t * HV + v]);
        for (int c = 0; c < S; ++c) {
            auto at = [&](int r) -> double& { return s[(size_t) r * V + v * S + c]; };
            double kv = 0, oc = 0;
            for (int r = 0; r < S; ++r) kv += at(r) * k[r];
            const double d = (h[t * C + 2 * HK * S + v * S + c] - g * kv) * beta[t * HV + v];
            for (int r = 0; r < S; ++r) { at(r) = g * at(r) + k[r] * d; oc += at(r) * q[r]; }
            o[c] = oc / std::sqrt((double) S);
            ss += o[c] * o[c];
        }
        for (int c = 0; c < S; ++c) {
            const int i = t * V + v * S + c;
            const double expect = o[c] / std::sqrt(ss / S + a.eps) / (1 + std::exp(-(double) z[i]));
            const double diff = std::abs(y[i] - expect);
            if (!std::isfinite(y[i]) || diff > 3e-5 * (1 + std::abs(expect))) std::exit(2);
            worst = std::max(worst, diff);
        }
    }
    return worst;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp dev{}; ck(cudaGetDeviceProperties(&dev, 0));
    std::printf("%s, SM%d%d, L2 %d bytes, %d distinct GDN states\n", dev.name, dev.major, dev.minor, dev.l2CacheSize, NL);
    const Run fn[]{load(L"gpu_gdn_window_A.dll"), load(L"gpu_gdn_window_B.dll")};
    cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Arena mem;
    std::mt19937 rng(37);
    auto randf = [&](size_t n, float sd) {
        std::vector<float> v(n); std::normal_distribution<float> d(0.f, sd);
        for (float& x : v) x = d(rng);
        return mem.put(v);
    };
    auto bf = [&]() {
        std::vector<uint16_t> v(N * HV); std::normal_distribution<float> d(0.f, .025f);
        for (auto& x : v) { const uint32_t u = std::bit_cast<uint32_t>(d(rng)); x = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
        return mem.put(v);
    };
    auto zf = [&](size_t n) { return mem.put(std::vector<float>(n)); };
    K::DecRecArgs a;
    a.state = randf(SF, .05f); a.qkv = randf(TMAX * C, .25f); a.conv_w = randf(C * 4, .20f);
    a.x = randf(TMAX * N, .25f); a.w_alpha = bf(); a.w_beta = bf(); a.dt = randf(HV, .2f);
    a.ssm_a = mem.put(std::vector<float>(HV, -.4f)); a.z = randf(TMAX * V, .5f);
    a.gamma = mem.put(std::vector<float>(S, 1.f));
    a.h = zf(TMAX * C); a.gate = zf(TMAX * HV); a.beta = zf(TMAX * HV);
    a.y = zf(TMAX * V); a.o = zf(TMAX * V); a.yq = mem.put(std::vector<uint8_t>(TMAX * YQ));
    a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
    a.early_trigger = false;
    K::DecRecArgs layers[NL]; layers[0] = a;
    for (int i = 1; i < NL; ++i) { layers[i] = a; layers[i].state = randf(SF, .05f); }
    cudaEvent_t s, e; ck(cudaEventCreate(&s)); ck(cudaEventCreate(&e));
    for (bool split : {false, true}) {
        const char* mode = split ? "split+norm" : "cluster";
        fn[0](&a, TMAX, stream, split); ck(cudaStreamSynchronize(stream));
        const auto full = get(static_cast<uint8_t*>(a.yq), TMAX * YQ);
        double worst = 0;
        for (int t = 1; t <= TMAX; ++t) {
            fn[0](&a, t, stream, split); ck(cudaStreamSynchronize(stream));
            const auto y = get(a.y, t * V);
            const auto yq = get(static_cast<uint8_t*>(a.yq), t * YQ);
            const auto h = get(a.h, t * C), gate = get(a.gate, t * HV), beta = get(a.beta, t * HV);
            fn[1](&a, t, stream, split); ck(cudaStreamSynchronize(stream));
            const auto v = get(a.y, t * V);
            if (std::memcmp(y.data(), v.data(), y.size() * sizeof(float)) ||
                yq != get(static_cast<uint8_t*>(a.yq), t * YQ) || !std::equal(yq.begin(), yq.end(), full.begin()) ||
                h != get(a.h, t * C) || gate != get(a.gate, t * HV) || beta != get(a.beta, t * HV)) {
                std::fprintf(stderr, "%s T=%d differs\n", mode, t);
                return 1;
            }
            if (t == 8 || t == TMAX) worst = std::max(worst, cpu_error(a, t));
        }
        std::printf("PARITY,%s,1..16,bitwise,CPU max abs %.9g\n", mode, worst);
        for (int t : {1, 4, 8, 9, 12, 16}) {
            cudaGraph_t g[2]; cudaGraphExec_t exec[2];
            for (int k = 0; k < 2; ++k) {
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (auto& layer : layers) fn[k](&layer, t, stream, split);
                ck(cudaStreamEndCapture(stream, &g[k])); ck(cudaGraphInstantiate(&exec[k], g[k], 0));
            }
            for (int j = 0; j < 16; ++j) ck(cudaGraphLaunch(exec[j & 1], stream));
            ck(cudaStreamSynchronize(stream));
            const int order[]{0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1};
            constexpr int reps = 36;
            for (int arm = 0; arm < 16; ++arm) {
                ck(cudaEventRecord(s, stream));
                for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(exec[order[arm]], stream));
                ck(cudaEventRecord(e, stream)); ck(cudaEventSynchronize(e));
                float ms; ck(cudaEventElapsedTime(&ms, s, e));
                std::printf("BENCH,%s,%d,%d,%c,%.5f\n", mode, t, arm + 1, order[arm] ? 'B' : 'A',
                            1000.0 * ms / (reps * NL));
            }
            for (int k = 0; k < 2; ++k) { ck(cudaGraphExecDestroy(exec[k])); ck(cudaGraphDestroy(g[k])); }
        }
    }
    ck(cudaEventDestroy(s)); ck(cudaEventDestroy(e)); ck(cudaStreamDestroy(stream));
}
