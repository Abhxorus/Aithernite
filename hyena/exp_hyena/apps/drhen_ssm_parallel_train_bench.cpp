// Benchmark de coste por actualización SSM. Compara el camino serial con
// forward/backward paralelos sobre las secuencias independientes del batch.
#include "drhen/ssm/ssm_lm.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace drhen;

namespace {
struct Timing {
    double forward_ms = 0.0;
    double backward_ms = 0.0;
    double optimizer_ms = 0.0;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

Timing run(int batch, int tokens, int repeats, int threads, int checkpoint,
           const std::vector<int>& x, const std::vector<int>& y,
           const std::vector<std::uint8_t>& mask) {
    ssm::LMConfig cfg;
    cfg.vocab = 12;
    cfg.d_model = 64;
    cfg.layers = 3;
    cfg.heads = 4;
    cfg.head_dim = 8;
    cfg.state = 16;
    cfg.conv = 3;
    cfg.seed = 20261201;
    cfg.checkpoint_stride = checkpoint;
    cfg.batch_threads = threads;

    ssm::SSMLM<float> model(cfg);
    tf::AdamW<float> optimizer;
    optimizer.lr = 3e-3;

    std::vector<double> fwd, bwd, opt;
    fwd.reserve(repeats); bwd.reserve(repeats); opt.reserve(repeats);
    for (int i = 0; i < repeats + 3; ++i) {
        model.zero_grad();
        const auto t0 = std::chrono::steady_clock::now();
        model.forward(x.data(), y.data(), batch, tokens, mask.data());
        const auto t1 = std::chrono::steady_clock::now();
        model.backward();
        const auto t2 = std::chrono::steady_clock::now();
        optimizer.step(model);
        const auto t3 = std::chrono::steady_clock::now();
        if (i >= 3) {
            fwd.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            bwd.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            opt.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        }
    }
    return {median(std::move(fwd)), median(std::move(bwd)), median(std::move(opt))};
}
}  // namespace

int main(int argc, char** argv) {
    const int batch = argc > 1 ? std::max(1, std::atoi(argv[1])) : 16;
    const int tokens = argc > 2 ? std::max(1, std::atoi(argv[2])) : 144;
    const int repeats = argc > 3 ? std::max(3, std::atoi(argv[3])) : 11;
    const int max_threads = argc > 4 ? std::max(1, std::atoi(argv[4])) : 3;
    const int checkpoint = argc > 5 ? std::max(0, std::atoi(argv[5])) : 16;
    const int vocab = 12;

    std::vector<int> x(std::size_t(batch) * tokens), y(x.size());
    std::vector<std::uint8_t> mask(x.size(), 1);
    tf::Rng rng(20261201 + tokens);
    for (auto& v : x) v = int(rng.below(vocab));
    for (auto& v : y) v = int(rng.below(vocab));

    std::printf("SSM parallel training benchmark | batch=%d tokens=%d repeats=%d checkpoint=%d\n",
                batch, tokens, repeats, checkpoint);
    std::printf("threads,forward_ms,backward_ms,adamw_ms,total_ms,speedup_vs_1\n");

    std::vector<Timing> results;
    for (int threads = 1; threads <= max_threads; ++threads) {
        const Timing t = run(batch, tokens, repeats, threads, checkpoint, x, y, mask);
        results.push_back(t);
        const double total = t.forward_ms + t.backward_ms + t.optimizer_ms;
        const double base = results.front().forward_ms + results.front().backward_ms + results.front().optimizer_ms;
        std::printf("%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", threads, t.forward_ms, t.backward_ms,
                    t.optimizer_ms, total, base / total);
    }
    return 0;
}
