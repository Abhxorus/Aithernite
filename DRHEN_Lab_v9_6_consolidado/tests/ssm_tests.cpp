// Pruebas del SSM selectivo (paso 1: recurrencia secuencial, forward y backward manuales).
#include "check.hpp"
#include "drhen/ssm/selective_ssm.hpp"
#include "drhen/ssm/ssm_lm.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using drhen::ssm::Config;
using drhen::ssm::SelectiveSSM;

namespace {

Config small(std::uint64_t seed = 5) { return Config{6, 2, 3, 4, 3, seed}; }

std::vector<double> random_vec(std::size_t n, std::uint64_t seed) {
    drhen::tf::Rng r(seed);
    std::vector<double> v(n);
    for (auto& x : v) x = r.normal();
    return v;
}

// Pérdida lineal con pesos fijos: L = sum_{t,m} out[t,m] * R[t,m].
double loss_of(SelectiveSSM<double>& m, const std::vector<double>& u, int L, const std::vector<double>& R) {
    std::vector<double> out(std::size_t(L) * m.d_model());
    m.forward(u.data(), L, out.data());
    double s = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) s += out[i] * R[i];
    return s;
}

}  // namespace

// Gradiente analítico frente a diferencias centrales, en doble precisión, para TODOS los parámetros y la entrada.
TEST(gradiente_coincide_con_diferencias_finitas_doble) {
    const int L = 6;
    SelectiveSSM<double> m(small());
    const auto u = random_vec(std::size_t(L) * m.d_model(), 17);
    const auto R = random_vec(std::size_t(L) * m.d_model(), 23);

    std::vector<double> out(std::size_t(L) * m.d_model());
    m.forward(u.data(), L, out.data());
    m.zero_grad();
    std::vector<double> du(u.size());
    m.backward(R.data(), du.data());

    const double h = 1e-6;
    double peor = 0.0;
    std::string donde;
    auto revisar = [&](const std::string& nombre, double analitico, double fd) {
        const double err = std::fabs(analitico - fd) / std::max(1.0, std::max(std::fabs(analitico), std::fabs(fd)));
        if (err > peor) { peor = err; donde = nombre; }
    };

    int grupo = 0;
    for (auto [p, g] : m.param_groups()) {
        for (std::size_t i = 0; i < p->size(); ++i) {
            const double orig = (*p)[i];
            (*p)[i] = orig + h;
            const double lp = loss_of(m, u, L, R);
            (*p)[i] = orig - h;
            const double lm = loss_of(m, u, L, R);
            (*p)[i] = orig;
            revisar("grupo " + std::to_string(grupo) + " índice " + std::to_string(i), (*g)[i], (lp - lm) / (2 * h));
        }
        ++grupo;
    }
    auto uu = u;
    for (std::size_t i = 0; i < uu.size(); ++i) {
        const double orig = uu[i];
        uu[i] = orig + h;
        const double lp = loss_of(m, uu, L, R);
        uu[i] = orig - h;
        const double lm = loss_of(m, uu, L, R);
        uu[i] = orig;
        revisar("entrada u " + std::to_string(i), du[i], (lp - lm) / (2 * h));
    }
    if (peor > 1e-6) throw check::Failure{"peor error relativo " + std::to_string(peor) + " en " + donde};
}

// La salida en el tiempo t no depende de entradas posteriores a t.
TEST(recurrencia_es_causal) {
    const int L = 7;
    SelectiveSSM<double> m(small());
    auto u = random_vec(std::size_t(L) * m.d_model(), 31);
    std::vector<double> a(u.size()), b(u.size());
    m.forward(u.data(), L, a.data());
    for (int i = 0; i < m.d_model(); ++i) u[(L - 1) * m.d_model() + i] += 1.0;
    m.forward(u.data(), L, b.data());
    for (int t = 0; t < L - 1; ++t)
        for (int i = 0; i < m.d_model(); ++i)
            CHECK(std::fabs(a[t * m.d_model() + i] - b[t * m.d_model() + i]) < 1e-12);
}

// El decaimiento es estrictamente menor que 1 y positivo, y dt es positivo (estabilidad).
TEST(decaimiento_en_cero_uno) {
    const int L = 20;
    SelectiveSSM<double> m(small(9));
    const auto u = random_vec(std::size_t(L) * m.d_model(), 41);
    std::vector<double> out(std::size_t(L) * m.d_model());
    m.forward(u.data(), L, out.data());
    for (double a : m.cache().a) CHECK(a > 0.0 && a < 1.0);
    for (double dt : m.cache().dt) CHECK(dt > 0.0);
}

// Dualidad: la recurrencia coincide con la forma matricial y = (L ∘ C Bᵀ)(dt x) + D x,
// donde L_ts = prod_{k=s+1..t} a_k. Esto es la comprobación del paso 1 de la idea del paper.
TEST(dualidad_forma_matricial_coincide_con_recurrencia) {
    const int L = 8;
    const Config c = small(13);
    SelectiveSSM<double> m(c);
    const auto u = random_vec(std::size_t(L) * m.d_model(), 47);
    std::vector<double> out(std::size_t(L) * m.d_model());
    m.forward(u.data(), L, out.data());
    const auto& k = m.cache();
    const int di = m.d_inner(), dc = m.d_conv(), H = c.heads, P = c.head_dim, N = c.state;
    // Reconstruimos D desde la forma: y_t = sum_s M_ts * dt_s * x_s + D x_t. Para aislar D usamos
    // la diferencia entre la salida y la suma matricial, que debe ser exactamente D * x_t.
    // Como D es 1 al inicializar, esa diferencia es x_t.
    for (int t = 0; t < L; ++t)
        for (int h = 0; h < H; ++h)
            for (int pp = 0; pp < P; ++pp) {
                const int i = h * P + pp;
                double acc = 0.0;
                for (int s = 0; s <= t; ++s) {
                    double Lts = 1.0;
                    for (int q = s + 1; q <= t; ++q) Lts *= k.a[q * H + h];
                    double cb = 0.0;
                    for (int n = 0; n < N; ++n) cb += k.q[t * dc + di + N + n] * k.q[s * dc + di + n];
                    acc += Lts * cb * k.dt[s * H + h] * k.q[s * dc + i];
                }
                const double y_matricial = acc + k.q[t * dc + i];  // D = 1 en la inicialización
                CHECK(std::fabs(y_matricial - k.y[t * di + i]) < 1e-10);
            }
}

// Misma semilla, mismos pesos y misma salida, bit a bit.
TEST(determinismo_misma_semilla) {
    const int L = 5;
    SelectiveSSM<double> a(small(3)), b(small(3));
    const auto u = random_vec(std::size_t(L) * a.d_model(), 53);
    std::vector<double> oa(u.size()), ob(u.size());
    a.forward(u.data(), L, oa.data());
    b.forward(u.data(), L, ob.data());
    for (std::size_t i = 0; i < oa.size(); ++i) CHECK(oa[i] == ob[i]);
}

// Precisión simple y doble dan resultados cercanos (la implementación no depende del tipo).
TEST(float_y_double_coinciden_aproximadamente) {
    const int L = 6;
    SelectiveSSM<double> md(small(7));
    SelectiveSSM<float> mf(small(7));
    const auto ud = random_vec(std::size_t(L) * md.d_model(), 59);
    std::vector<float> uf(ud.begin(), ud.end());
    std::vector<double> od(ud.size());
    std::vector<float> of(ud.size());
    md.forward(ud.data(), L, od.data());
    mf.forward(uf.data(), L, of.data());
    for (std::size_t i = 0; i < od.size(); ++i) CHECK(std::fabs(od[i] - double(of[i])) < 1e-4);
}

TEST(configuracion_invalida_lanza) {
    bool lanzo = false;
    try {
        SelectiveSSM<double> bad(Config{0, 2, 3, 4, 3, 1});
    } catch (const std::invalid_argument&) {
        lanzo = true;
    }
    CHECK(lanzo);
}

// La inicialización multiescala conserva el número de parámetros y crea tiempos nominales distintos por cabeza.
TEST(inicializacion_multiescala_reparte_tiempos_temporales) {
    Config base_cfg{6, 3, 2, 3, 3, 71, 0};
    Config multi_cfg = base_cfg;
    multi_cfg.temporal_scale_init = 1;
    SelectiveSSM<double> base(base_cfg), multi(multi_cfg);
    auto gb = base.param_groups();
    auto gm = multi.param_groups();

    std::size_t base_count = 0, multi_count = 0;
    for (std::size_t i = 0; i < gb.size(); ++i) {
        base_count += gb[i].first->size();
        multi_count += gm[i].first->size();
    }
    CHECK(base_count == multi_count);

    const int di = base.d_inner();
    const int dc = base.d_conv();
    const int dp = 2 * di + 2 * 3 + 3;
    const int dr_offset = di + dc;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < dp; ++j) {
            const std::size_t idx = std::size_t(i) * dp + j;
            const double expected = j >= dr_offset ? (*gb[0].first)[idx] * 0.1 : (*gb[0].first)[idx];
            CHECK_NEAR((*gm[0].first)[idx], expected, 1e-14);
        }

    constexpr double dt_ref = 0.05;
    for (int h = 0; h < 3; ++h) {
        const double tau_expected = h == 0 ? 4.0 : h == 1 ? 16.0 : 64.0;
        const double dt0 = std::log1p(std::exp((*gm[3].first)[h]));
        const double amag = std::exp((*gm[4].first)[h]);
        const double tau_actual = 1.0 / (dt0 * amag);
        CHECK_NEAR(dt0, dt_ref, 1e-12);
        CHECK_NEAR(tau_actual, tau_expected, 1e-10);
    }
}

// El modo multiescala del modelo completo mantiene el presupuesto y produce logits/gradientes finitos.
TEST(inicializacion_multiescala_sin_atenuacion_aísla_el_efecto_de_dr) {
    Config base_cfg{6, 3, 2, 3, 3, 71, 0};
    Config with_cfg = base_cfg; with_cfg.temporal_scale_init = 1;
    Config without_cfg = base_cfg; without_cfg.temporal_scale_init = 2;
    SelectiveSSM<double> base(base_cfg), with_atten(with_cfg), without_atten(without_cfg);
    const auto gb = base.param_groups();
    const auto gw = with_atten.param_groups();
    const auto gn = without_atten.param_groups();

    for (std::size_t group = 0; group < gb.size(); ++group) {
        CHECK(gb[group].first->size() == gw[group].first->size());
        CHECK(gb[group].first->size() == gn[group].first->size());
    }
    const int di = base.d_inner();
    const int dc = base.d_conv();
    const int dp = 2 * di + 2 * 3 + 3;
    const int dr_offset = di + dc;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < dp; ++j) {
            const std::size_t idx = std::size_t(i) * dp + j;
            const double original = (*gb[0].first)[idx];
            const double attenuated = j >= dr_offset ? original * 0.1 : original;
            CHECK_NEAR((*gw[0].first)[idx], attenuated, 1e-14);
            CHECK_NEAR((*gn[0].first)[idx], original, 1e-14);
        }
    }
    for (std::size_t h = 0; h < 3; ++h) {
        CHECK_NEAR((*gw[3].first)[h], (*gn[3].first)[h], 1e-14);
        CHECK_NEAR((*gw[4].first)[h], (*gn[4].first)[h], 1e-14);
    }
}

TEST(lm_multiescala_mantiene_presupuesto_y_estabilidad) {
    drhen::ssm::LMConfig base_cfg;
    base_cfg.vocab = 7; base_cfg.d_model = 12; base_cfg.layers = 2; base_cfg.heads = 3;
    base_cfg.head_dim = 4; base_cfg.state = 5; base_cfg.conv = 3; base_cfg.seed = 173;
    base_cfg.checkpoint_stride = 4; base_cfg.batch_threads = 2;
    auto multi_cfg = base_cfg;
    multi_cfg.temporal_scale_init = 1;
    drhen::ssm::SSMLM<double> base(base_cfg), multi(multi_cfg);
    CHECK(base.parameter_count() == multi.parameter_count());
    CHECK(base.params().size() == multi.params().size());

    const int Bn = 3, Tn = 11;
    drhen::tf::Rng rng(991);
    std::vector<int> x(Bn * Tn), y(Bn * Tn);
    for (auto& v : x) v = int(rng.below(base_cfg.vocab));
    for (auto& v : y) v = int(rng.below(base_cfg.vocab));
    std::vector<std::uint8_t> mask(Bn * Tn, 1);
    base.zero_grad(); multi.zero_grad();
    const double lb = base.forward(x.data(), y.data(), Bn, Tn, mask.data());
    const double lm = multi.forward(x.data(), y.data(), Bn, Tn, mask.data());
    CHECK(std::isfinite(lb) && std::isfinite(lm));
    multi.backward();
    for (double v : multi.logits()) CHECK(std::isfinite(v));
    for (double v : multi.grads()) CHECK(std::isfinite(v));
}

// Gradiente del modelo completo (embeddings, norma previa, bloques, norma final y cabeza) frente a diferencias finitas.
TEST(lm_gradiente_coincide_con_diferencias_finitas_doble) {
    drhen::ssm::LMConfig c;
    c.vocab = 6; c.d_model = 6; c.layers = 2; c.heads = 2; c.head_dim = 2; c.state = 3; c.conv = 3; c.seed = 21;
    drhen::ssm::SSMLM<double> m(c);
    const int Bn = 2, Tn = 5;
    drhen::tf::Rng r(77);
    std::vector<int> x(Bn * Tn), y(Bn * Tn);
    for (auto& v : x) v = int(r.below(6));
    for (auto& v : y) v = int(r.below(6));
    std::vector<std::uint8_t> mask(Bn * Tn, 1);
    mask[2] = 0; mask[6] = 0;

    auto loss = [&]() { return m.forward(x.data(), y.data(), Bn, Tn, mask.data()); };
    m.zero_grad();
    loss();
    m.backward();
    const auto g = m.grads();
    const double h = 1e-6;
    double peor = 0.0;
    std::size_t donde = 0;
    for (std::size_t i = 0; i < m.params().size(); ++i) {
        const double orig = m.params()[i];
        m.params()[i] = orig + h;
        const double lp = loss();
        m.params()[i] = orig - h;
        const double lm = loss();
        m.params()[i] = orig;
        const double fd = (lp - lm) / (2 * h);
        const double err = std::fabs(g[i] - fd) / std::max(1.0, std::max(std::fabs(g[i]), std::fabs(fd)));
        if (err > peor) { peor = err; donde = i; }
    }
    if (peor > 1e-6) {
        std::string nombre = "?";
        for (const auto& reg : m.regions())
            if (donde >= reg.offset && donde < reg.offset + reg.size) nombre = reg.name;
        throw check::Failure{"peor error relativo " + std::to_string(peor) + " en " + nombre};
    }
}

// Dos secuencias del mismo lote no interfieren: el resultado de una no depende de la otra.
TEST(lm_lote_independiente_por_secuencia) {
    drhen::ssm::LMConfig c;
    c.vocab = 7; c.d_model = 8; c.layers = 2; c.heads = 2; c.head_dim = 2; c.state = 4; c.conv = 3; c.seed = 4;
    drhen::ssm::SSMLM<double> m(c);
    const int Tn = 6;
    std::vector<int> a = {1, 2, 3, 4, 5, 6}, b = {6, 5, 4, 3, 2, 1};
    std::vector<int> ab = a; ab.insert(ab.end(), b.begin(), b.end());
    m.forward(ab.data(), nullptr, 2, Tn);
    const auto pareja = m.probs();
    m.forward(a.data(), nullptr, 1, Tn);
    const auto solo = m.probs();
    for (std::size_t i = 0; i < solo.size(); ++i) CHECK(std::fabs(pareja[i] - solo[i]) < 1e-12);
}


// El backward paralelo por secuencias conserva logits y gradientes del camino serial.
TEST(lm_backward_paralelo_equivale_al_serial) {
    drhen::ssm::LMConfig serial;
    serial.vocab = 9; serial.d_model = 12; serial.layers = 2; serial.heads = 2;
    serial.head_dim = 4; serial.state = 5; serial.conv = 3; serial.seed = 1729;
    serial.checkpoint_stride = 4; serial.batch_threads = 1;
    auto parallel = serial;
    parallel.batch_threads = 3;
    drhen::ssm::SSMLM<double> a(serial), b(parallel);
    CHECK(a.params().size() == b.params().size());
    for (std::size_t i = 0; i < a.params().size(); ++i) CHECK(a.params()[i] == b.params()[i]);

    const int Bn = 5, Tn = 13;
    drhen::tf::Rng rng(9921);
    std::vector<int> x(Bn * Tn), y(Bn * Tn);
    for (auto& v : x) v = int(rng.below(9));
    for (auto& v : y) v = int(rng.below(9));
    std::vector<std::uint8_t> mask(Bn * Tn, 1);
    for (int i = 0; i < Bn * Tn; i += 5) mask[i] = 0;

    a.zero_grad(); b.zero_grad();
    const double la = a.forward(x.data(), y.data(), Bn, Tn, mask.data());
    const double lb = b.forward(x.data(), y.data(), Bn, Tn, mask.data());
    CHECK(std::fabs(la - lb) < 1e-12);
    CHECK(a.logits().size() == b.logits().size());
    for (std::size_t i = 0; i < a.logits().size(); ++i) CHECK(std::fabs(a.logits()[i] - b.logits()[i]) < 1e-12);
    a.backward(); b.backward();
    CHECK(a.grads().size() == b.grads().size());
    for (std::size_t i = 0; i < a.grads().size(); ++i) CHECK(std::fabs(a.grads()[i] - b.grads()[i]) < 1e-9);
}

// La forma SSD por bloques y el backward con checkpoints deben reproducir el scan secuencial.
TEST(ssd_bloques_y_checkpoint_backward_equivalen_al_scan_secuencial) {
    const int L = 19;
    const Config cfg = small(81);
    SelectiveSSM<double> ref(cfg), opt(cfg);
    const auto u = random_vec(std::size_t(L) * ref.d_model(), 91);
    const auto R = random_vec(std::size_t(L) * ref.d_model(), 92);
    std::vector<double> a(std::size_t(L) * ref.d_model()), b(a.size()), du_a(u.size()), du_b(u.size());
    typename SelectiveSSM<double>::Cache cache_ref, cache_opt;

    ref.forward(u.data(), L, a.data(), cache_ref);
    opt.forward(u.data(), L, b.data(), cache_opt, 4, 3);
    for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::fabs(a[i] - b[i]) < 1e-10);
    CHECK(cache_opt.S.empty());
    CHECK(cache_opt.state_checkpoints.size() < cache_ref.S.size());

    ref.zero_grad(); opt.zero_grad();
    ref.backward(R.data(), du_a.data(), cache_ref);
    opt.backward(R.data(), du_b.data(), cache_opt);
    for (std::size_t i = 0; i < du_a.size(); ++i) CHECK(std::fabs(du_a[i] - du_b[i]) < 1e-9);
    auto pg_ref = ref.param_groups();
    auto pg_opt = opt.param_groups();
    CHECK(pg_ref.size() == pg_opt.size());
    for (std::size_t g = 0; g < pg_ref.size(); ++g) {
        const auto& ga = *pg_ref[g].second;
        const auto& gb = *pg_opt[g].second;
        CHECK(ga.size() == gb.size());
        for (std::size_t i = 0; i < ga.size(); ++i) CHECK(std::fabs(ga[i] - gb[i]) < 1e-9);
    }
}

// El modelo de lenguaje completo integra la ruta SSD/checkpoint sin cambiar logits ni gradientes.
TEST(lm_ssd_checkpoint_equivale_al_forward_backward_completo) {
    drhen::ssm::LMConfig a;
    a.vocab = 7; a.d_model = 8; a.layers = 2; a.heads = 2; a.head_dim = 2; a.state = 4; a.conv = 3; a.seed = 131;
    drhen::ssm::LMConfig b = a;
    b.checkpoint_stride = 3;
    b.ssd_chunk_size = 3;
    drhen::ssm::SSMLM<double> ref(a), opt(b);
    CHECK(ref.params().size() == opt.params().size());
    for (std::size_t i = 0; i < ref.params().size(); ++i) CHECK(ref.params()[i] == opt.params()[i]);

    const int Bn = 2, Tn = 11;
    std::vector<int> x(Bn * Tn), y(Bn * Tn);
    drhen::tf::Rng rng(818);
    for (auto& v : x) v = int(rng.below(7));
    for (auto& v : y) v = int(rng.below(7));
    std::vector<std::uint8_t> mask(Bn * Tn, 1);
    for (int i = 0; i < Bn * Tn; i += 4) mask[i] = 0;

    ref.zero_grad(); opt.zero_grad();
    const double la = ref.forward(x.data(), y.data(), Bn, Tn, mask.data());
    const double lb = opt.forward(x.data(), y.data(), Bn, Tn, mask.data());
    CHECK(std::fabs(la - lb) < 1e-10);
    CHECK(ref.logits().size() == opt.logits().size());
    for (std::size_t i = 0; i < ref.logits().size(); ++i) CHECK(std::fabs(ref.logits()[i] - opt.logits()[i]) < 1e-10);
    ref.backward(); opt.backward();
    CHECK(ref.grads().size() == opt.grads().size());
    for (std::size_t i = 0; i < ref.grads().size(); ++i) CHECK(std::fabs(ref.grads()[i] - opt.grads()[i]) < 1e-9);
    CHECK(opt.recurrent_state_cache_bytes() < ref.recurrent_state_cache_bytes());
    CHECK(opt.training_cache_bytes() < ref.training_cache_bytes());
}

TEST(lm_multiescala_sin_atenuacion_produce_gradientes_finitos) {
    drhen::ssm::LMConfig c;
    c.vocab = 5; c.d_model = 4; c.layers = 1; c.heads = 2; c.head_dim = 2;
    c.state = 2; c.conv = 2; c.seed = 812; c.temporal_scale_init = 2;
    drhen::ssm::SSMLM<double> m(c);
    const int Bn = 1, Tn = 4;
    const std::vector<int> x{1, 2, 3, 4};
    const std::vector<int> y{2, 3, 4, 1};
    const std::vector<std::uint8_t> mask(Bn * Tn, 1);
    m.zero_grad();
    const double loss = m.forward(x.data(), y.data(), Bn, Tn, mask.data());
    m.backward();
    CHECK(std::isfinite(loss));
    for (double g : m.grads()) CHECK(std::isfinite(g));
}

TEST(lm_multiescala_gradiente_coincide_con_diferencias_finitas) {
    drhen::ssm::LMConfig c;
    c.vocab = 5; c.d_model = 4; c.layers = 1; c.heads = 2; c.head_dim = 2;
    c.state = 2; c.conv = 2; c.seed = 811; c.temporal_scale_init = 1;
    drhen::ssm::SSMLM<double> m(c);
    const int Bn = 1, Tn = 4;
    const std::vector<int> x{1, 2, 3, 4};
    const std::vector<int> y{2, 3, 4, 1};
    const std::vector<std::uint8_t> mask(Bn * Tn, 1);
    m.zero_grad();
    m.forward(x.data(), y.data(), Bn, Tn, mask.data());
    m.backward();
    const auto analytic = m.grads();
    const double h = 1e-6;
    double worst = 0.0;
    for (std::size_t i = 0; i < m.params().size(); ++i) {
        const double original = m.params()[i];
        m.params()[i] = original + h;
        const double lp = m.forward(x.data(), y.data(), Bn, Tn, mask.data());
        m.params()[i] = original - h;
        const double lm = m.forward(x.data(), y.data(), Bn, Tn, mask.data());
        m.params()[i] = original;
        const double fd = (lp - lm) / (2.0 * h);
        const double err = std::fabs(analytic[i] - fd) /
            std::max(1.0, std::max(std::fabs(analytic[i]), std::fabs(fd)));
        worst = std::max(worst, err);
    }
    CHECK(worst < 1e-6);
}

int main() { return check::run_all(); }
