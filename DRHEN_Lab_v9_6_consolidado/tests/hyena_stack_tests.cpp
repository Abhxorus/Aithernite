// Pruebas de HyenaStackLM: equivalencia con HyenaLM, gradiente con capas/cabezas activas variables y aislamiento de lo inactivo.
#include "check.hpp"
#include "drhen/hyena/hyena_lm.hpp"
#include "drhen/hyena/hyena_stack_lm.hpp"

#include <cmath>
#include <vector>

using namespace drhen::hyena;

namespace {
StackConfig cfg(int layers, int heads, std::uint64_t seed) {
    StackConfig c; c.vocab = 6; c.d_model = 6; c.layers = layers; c.order = 2; c.short_conv = 3; c.filter_width = 5;
    c.pos_freqs = 2; c.pos_len = 16; c.seed = seed; c.out_heads = heads;
    return c;
}
void data(std::vector<int>& x, std::vector<int>& y, int n) {
    drhen::tf::Rng r(77); x.resize(n); y.resize(n);
    for (auto& v : x) v = int(r.below(6));
    for (auto& v : y) v = int(r.below(6));
}
}  // namespace

TEST(stack_con_una_cabeza_equivale_a_hyenalm) {
    StackConfig sc = cfg(3, 1, 9); LMConfig lc = sc;
    HyenaStackLM<double> a(sc); HyenaLM<double> b(lc);
    CHECK(a.parameter_count() == b.parameter_count());
    std::vector<int> x, y; data(x, y, 14);
    const double la = a.forward(x.data(), y.data(), 2, 7), lb = b.forward(x.data(), y.data(), 2, 7);
    CHECK(std::fabs(la - lb) < 1e-12);
}

TEST(stack_gradiente_con_capas_y_cabeza_activas_parciales) {
    HyenaStackLM<double> m(cfg(4, 3, 21));
    m.set_active(2, 1);  // 2 de 4 capas, cabeza 1
    std::vector<int> x, y; data(x, y, 14);
    std::vector<std::uint8_t> mask(14, 1); mask[4] = 0;
    auto loss = [&]() { return m.forward(x.data(), y.data(), 2, 7, mask.data()); };
    m.zero_grad(); loss(); m.backward();
    const auto g = m.grads();
    const double h = 1e-6; double peor = 0;
    for (std::size_t i = 0; i < m.params().size(); ++i) {
        const double o = m.params()[i];
        m.params()[i] = o + h; const double lp = loss();
        m.params()[i] = o - h; const double lm = loss();
        m.params()[i] = o;
        const double fd = (lp - lm) / (2 * h);
        peor = std::max(peor, std::fabs(g[i] - fd) / std::max(1.0, std::max(std::fabs(g[i]), std::fabs(fd))));
    }
    std::printf("   peor error relativo %.3e en %zu parámetros\n", peor, m.params().size());
    CHECK(peor < 1e-6);
    // lo inactivo no recibe gradiente
    for (const auto& r : m.regions()) {
        const bool inactivo = r.name.rfind("l2.", 0) == 0 || r.name.rfind("l3.", 0) == 0 || r.name == "W_head.0" || r.name == "W_head.2" ||
                              r.name == "norm_f.0" || r.name == "norm_f.2";
        if (!inactivo) continue;
        for (std::size_t i = r.offset; i < r.offset + r.size; ++i) CHECK(g[i] == 0.0);
    }
}

TEST(stack_salida_de_tarea_vieja_no_depende_de_capas_o_cabezas_posteriores) {
    HyenaStackLM<double> m(cfg(4, 3, 5));
    std::vector<int> x, y; data(x, y, 14);
    m.set_active(2, 0); m.forward(x.data(), nullptr, 2, 7); const auto antes = m.probs();
    // perturbar capas 2-3 y cabezas 1-2
    for (const auto& r : m.regions())
        if (r.name.rfind("l2.", 0) == 0 || r.name.rfind("l3.", 0) == 0 || r.name == "W_head.1" || r.name == "norm_f.1" ||
            r.name == "W_head.2" || r.name == "norm_f.2")
            for (std::size_t i = r.offset; i < r.offset + r.size; ++i) m.params()[i] += 0.37;
    m.set_active(2, 0); m.forward(x.data(), nullptr, 2, 7); const auto despues = m.probs();
    for (std::size_t i = 0; i < antes.size(); ++i) CHECK(antes[i] == despues[i]);
}

int main() { return check::run_all(); }
