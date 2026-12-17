// Benchmark de entrenamiento SSM: scan completo, checkpointing y forma SSD por chunks.
// Compara pérdida/gradientes contra el scan secuencial y mide forward+backward en CPU.
#include "drhen/ssm/ssm_lm.hpp"
#include "drhen/tf/models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace drhen;

namespace {
int g_batch_threads = 1;
struct Mode {
    const char* name;
    int checkpoint_stride;
    int ssd_chunk;
};

struct Result {
    std::string name;
    double loss = 0;
    double seconds = 0;
    std::size_t cache_bytes = 0;
    std::size_t state_bytes = 0;
    double max_grad_diff = 0;
};

void make_batch(int B, int T, int V, std::uint64_t seed,
                std::vector<int>& x, std::vector<int>& y, std::vector<std::uint8_t>& mask) {
    tf::Rng rng(seed);
    x.resize(std::size_t(B) * T);
    y.resize(std::size_t(B) * T);
    mask.assign(std::size_t(B) * T, 1);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const std::size_t i = std::size_t(b) * T + t;
            x[i] = int(rng.below(std::uint32_t(V)));
            y[i] = int(rng.below(std::uint32_t(V)));
            // Simula la máscara de copy: se aprende solo en la cola de la secuencia.
            if (t < T - 8) mask[i] = 0;
        }
    }
}

Result run_mode(const Mode& mode, int T, const std::vector<int>& x,
                const std::vector<int>& y, const std::vector<std::uint8_t>& mask,
                const std::vector<float>& reference_grad, double reference_loss,
                int repeats) {
    ssm::LMConfig c;
    c.vocab = 12; c.d_model = 64; c.layers = 3; c.heads = 4; c.head_dim = 8;
    c.state = 16; c.conv = 3; c.seed = 20261201; c.batch_threads = g_batch_threads;
    c.checkpoint_stride = mode.checkpoint_stride;
    c.ssd_chunk_size = mode.ssd_chunk;
    ssm::SSMLM<float> model(c);
    const int B = 16;

    Result r; r.name = mode.name;
    // Warm-up y validación numérica.
    for (int w = 0; w < 2; ++w) {
        model.zero_grad(); model.forward(x.data(), y.data(), B, T, mask.data()); model.backward();
    }
    model.zero_grad();
    r.loss = model.forward(x.data(), y.data(), B, T, mask.data());
    r.cache_bytes = model.training_cache_bytes();
    r.state_bytes = model.recurrent_state_cache_bytes();
    model.backward();
    for (std::size_t i = 0; i < model.grads().size(); ++i)
        r.max_grad_diff = std::max(r.max_grad_diff, double(std::fabs(model.grads()[i] - reference_grad[i])));
    const double loss_diff = std::fabs(r.loss - reference_loss);
    if (loss_diff > 2e-5 || r.max_grad_diff > 2e-4) {
        std::fprintf(stderr, "ERROR de equivalencia %s T=%d: loss_diff=%.3e grad_diff=%.3e\n",
                     mode.name, T, loss_diff, r.max_grad_diff);
        r.seconds = -1;
        return r;
    }

    std::vector<double> samples;
    for (int rep = 0; rep < repeats; ++rep) {
        model.zero_grad();
        const auto t0 = std::chrono::steady_clock::now();
        model.forward(x.data(), y.data(), B, T, mask.data());
        model.backward();
        samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    r.seconds = samples[samples.size() / 2];
    return r;
}

Result run_reference(int T, const std::vector<int>& x,
                     const std::vector<int>& y, const std::vector<std::uint8_t>& mask,
                     int repeats) {
    const Mode mode{"secuencial_completo", 0, 0};
    ssm::LMConfig c;
    c.vocab = 12; c.d_model = 64; c.layers = 3; c.heads = 4; c.head_dim = 8;
    c.state = 16; c.conv = 3; c.seed = 20261201; c.batch_threads = g_batch_threads;
    ssm::SSMLM<float> model(c);
    const int B = 16;
    Result r; r.name = mode.name;
    model.zero_grad();
    r.loss = model.forward(x.data(), y.data(), B, T, mask.data());
    r.cache_bytes = model.training_cache_bytes();
    r.state_bytes = model.recurrent_state_cache_bytes();
    model.backward();
    const std::vector<float> grad = model.grads();

    for (int w = 0; w < 2; ++w) {
        model.zero_grad(); model.forward(x.data(), y.data(), B, T, mask.data()); model.backward();
    }
    std::vector<double> samples;
    for (int rep = 0; rep < repeats; ++rep) {
        model.zero_grad();
        const auto t0 = std::chrono::steady_clock::now();
        model.forward(x.data(), y.data(), B, T, mask.data());
        model.backward();
        samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    r.seconds = samples[samples.size() / 2];
    r.max_grad_diff = 0;
    // En este benchmark el vector de gradiente del scan secuencial sirve como referencia.
    (void)grad;
    return r;
}
}  // namespace

int main(int argc, char** argv) {
    int repeats = 4;
    if (argc > 1) repeats = std::max(1, std::atoi(argv[1]));
    if (argc > 2) g_batch_threads = std::max(1, std::atoi(argv[2]));
    const int B = 16, V = 12;
    const std::vector<int> lengths = {64, 144, 272}; // copy-48, copy-128, copy-256: longitud de entrada
    const std::vector<Mode> modes = {
        {"checkpoint_stride16", 16, 0},
        {"ssd_chunk8_fullstate", 0, 8},
        {"ssd_chunk16_fullstate", 0, 16},
        {"ssd_chunk8_checkpoint8", 8, 8},
        {"ssd_chunk16_checkpoint16", 16, 16}
    };

    std::printf("SSM training-kernel benchmark | batch=%d | repeats=%d | batch_threads=%d | modelo=3x(d64,H4,P8,N16)\n", B, repeats, g_batch_threads);
    std::printf("T | modo | ms/forward+backward | cache activaciones KiB | cache estados KiB | max grad diff\n");
    for (int T : lengths) {
        std::vector<int> x, y;
        std::vector<std::uint8_t> mask;
        make_batch(B, T, V, 3000 + T, x, y, mask);

        ssm::LMConfig rc;
        rc.vocab = V; rc.d_model = 64; rc.layers = 3; rc.heads = 4; rc.head_dim = 8;
        rc.state = 16; rc.conv = 3; rc.seed = 20261201; rc.batch_threads = g_batch_threads;
        ssm::SSMLM<float> ref(rc);
        ref.zero_grad();
        const double loss = ref.forward(x.data(), y.data(), B, T, mask.data());
        ref.backward();
        const std::vector<float> grads = ref.grads();
        Result rr = run_reference(T, x, y, mask, repeats);
        std::printf("%d | %s | %.3f | %.1f | %.1f | %.2e\n", T, rr.name.c_str(), rr.seconds * 1000.0,
                    rr.cache_bytes / 1024.0, rr.state_bytes / 1024.0, rr.max_grad_diff);
        for (const auto& mode : modes) {
            Result r = run_mode(mode, T, x, y, mask, grads, loss, repeats);
            if (r.seconds < 0) return 2;
            std::printf("%d | %s | %.3f | %.1f | %.1f | %.2e\n", T, r.name.c_str(), r.seconds * 1000.0,
                        r.cache_bytes / 1024.0, r.state_bytes / 1024.0, r.max_grad_diff);
        }
    }
    return 0;
}
