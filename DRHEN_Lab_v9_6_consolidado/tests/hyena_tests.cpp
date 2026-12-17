// Pruebas del modelo Hyena: gradiente manual vs diferencias finitas (doble), causalidad, independencia del lote, determinismo.
#include "check.hpp"
#include "drhen/hyena/hyena_lm.hpp"

#include <cmath>
#include <vector>

using drhen::hyena::HyenaLM;
using drhen::hyena::LMConfig;

namespace {
LMConfig small_cfg(int order, std::uint64_t seed, int mlp = 0, bool wn = true) {
    LMConfig c; c.mlp_mult = mlp; c.window_norm = wn;
    c.vocab = 6; c.d_model = 6; c.layers = 2; c.order = order; c.short_conv = 3; c.filter_width = 5;
    c.pos_freqs = 2; c.pos_len = 16; c.seed = seed;
    return c;
}
}  // namespace

TEST(hyena_gradiente_coincide_con_diferencias_finitas_doble) {
    for (int variante : {0, 1, 2, 3, 4}) {
        const int order = variante == 4 ? 2 : variante + (variante < 3 ? 1 : 0);
        const int mlp = (variante == 3 || variante == 4) ? 2 : 0;
        HyenaLM<double> m(small_cfg(order == 4 ? 2 : order, 31 + variante, mlp, variante != 4));
        const int Bn = 2, Tn = 7;
        drhen::tf::Rng r(77);
        std::vector<int> x(Bn * Tn), y(Bn * Tn);
        for (auto& v : x) v = int(r.below(6));
        for (auto& v : y) v = int(r.below(6));
        std::vector<std::uint8_t> mask(Bn * Tn, 1);
        mask[3] = 0;
        auto loss = [&]() { return m.forward(x.data(), y.data(), Bn, Tn, mask.data()); };
        m.zero_grad(); loss(); m.backward();
        const auto g = m.grads();
        const double h = 1e-6;
        double peor = 0; std::size_t donde = 0;
        for (std::size_t i = 0; i < m.params().size(); ++i) {
            const double orig = m.params()[i];
            m.params()[i] = orig + h; const double lp = loss();
            m.params()[i] = orig - h; const double lm = loss();
            m.params()[i] = orig;
            const double fd = (lp - lm) / (2 * h);
            const double err = std::fabs(g[i] - fd) / std::max(1.0, std::max(std::fabs(g[i]), std::fabs(fd)));
            if (err > peor) { peor = err; donde = i; }
        }
        std::printf("   variante %d (orden %d, mlp %d): %zu parámetros, peor error relativo %.3e (índice %zu)\n", variante, order, mlp, m.params().size(), peor, donde);
        CHECK(peor < 1e-6);
    }
}

TEST(hyena_es_causal) {
    HyenaLM<double> m(small_cfg(2, 5));
    const int Tn = 9;
    std::vector<int> a = {1, 2, 3, 4, 5, 1, 2, 3, 4}, b = a;
    b[6] = 0; b[8] = 5;  // cambios a partir de t=6
    m.forward(a.data(), nullptr, 1, Tn); const auto pa = m.probs();
    m.forward(b.data(), nullptr, 1, Tn); const auto pb = m.probs();
    for (int t = 0; t < 6; ++t)
        for (int v = 0; v < 6; ++v) CHECK(std::fabs(pa[t * 6 + v] - pb[t * 6 + v]) < 1e-12);
    double dif = 0;
    for (int v = 0; v < 6; ++v) dif += std::fabs(pa[6 * 6 + v] - pb[6 * 6 + v]);
    CHECK(dif > 1e-9);
}

TEST(hyena_lote_independiente_y_prefijo_estable) {
    HyenaLM<double> m(small_cfg(2, 4));
    const int Tn = 6;
    std::vector<int> a = {1, 2, 3, 4, 5, 0}, b = {0, 5, 4, 3, 2, 1};
    std::vector<int> ab = a; ab.insert(ab.end(), b.begin(), b.end());
    m.forward(ab.data(), nullptr, 2, Tn); const auto par = m.probs();
    m.forward(a.data(), nullptr, 1, Tn); const auto solo = m.probs();
    for (std::size_t i = 0; i < solo.size(); ++i) CHECK(std::fabs(par[i] - solo[i]) < 1e-12);
    // el prefijo de una secuencia más larga da las mismas probabilidades (los filtros dependen solo de t)
    m.forward(a.data(), nullptr, 1, 4); const auto pre = m.probs();
    for (int i = 0; i < 4 * 6; ++i) CHECK(std::fabs(pre[i] - solo[i]) < 1e-12);
}

TEST(hyena_determinista) {
    HyenaLM<float> m1(small_cfg(2, 9)), m2(small_cfg(2, 9));
    CHECK(m1.params() == m2.params());
}

int main() { return check::run_all(); }
