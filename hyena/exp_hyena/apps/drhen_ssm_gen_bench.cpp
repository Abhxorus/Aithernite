// Generación token a token: TinyGPT (caché KV) frente a SSM (estado persistente). Mismas configuraciones que la fase B.
#include "drhen/ssm/ssm_lm.hpp"
#include "drhen/tf/tiny_gpt.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace drhen;
int main() {
    const int MAXL = 4096, W = 512, V = 12;
    tf::TinyGPT<float> tiny(tf::Config{V, 32, 4, 2, 128, MAXL, 1});
    ssm::LMConfig c; c.vocab = V; c.d_model = 64; c.layers = 3; c.heads = 4; c.head_dim = 8; c.state = 16; c.conv = 3; c.seed = 1;
    ssm::SSMLM<float> sm(c);
    std::printf("parámetros: TinyGPT(max_seq=%d) %zu, SSM %zu\n", MAXL, tiny.parameter_count(), sm.parameter_count());
    std::vector<int> toks(MAXL);
    tf::Rng r(7);
    for (auto& t : toks) t = int(r.below(V));
    auto time_tiny = [&](std::vector<double>& us) {
        auto cache = tiny.make_cache();
        for (int w = 0; w < MAXL / W; ++w) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < W; ++i) { auto lg = tiny.step(cache, toks[w * W + i]); asm volatile("" :: "r"(lg.data()) : "memory"); }
            us[w] = std::min(us[w], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / W);
        }
    };
    auto time_ssm = [&](std::vector<double>& us) {
        auto st = sm.new_state();
        std::vector<float> lg(V);
        for (int w = 0; w < MAXL / W; ++w) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < W; ++i) { sm.step(toks[w * W + i], st, lg.data()); asm volatile("" :: "r"(lg.data()) : "memory"); }
            us[w] = std::min(us[w], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / W);
        }
    };
    std::vector<double> a(MAXL / W, 1e18), b(MAXL / W, 1e18);
    for (int rep = 0; rep < 3; ++rep) { time_tiny(a); time_ssm(b); }
    std::printf("ventana de contexto | TinyGPT us/token | SSM us/token | TinyGPT/SSM | floats de memoria usados: Tiny(KV) SSM\n");
    auto st = sm.new_state();
    for (int w = 0; w < MAXL / W; ++w) {
        const int mid = w * W + W / 2;
        std::printf("%5d-%5d | %8.2f | %8.2f | %5.2f | %8d %6zu\n", w * W, (w + 1) * W, a[w], b[w], a[w] / b[w], 2 * 2 * 32 * mid, st.floats());
    }
}
