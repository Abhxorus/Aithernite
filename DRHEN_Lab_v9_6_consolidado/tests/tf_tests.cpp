// Pruebas de TinyGPT (transformer propio de D.R.H.E.N.).
#include "check.hpp"
#include "drhen/tf/corpus.hpp"
#include "drhen/tf/models.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace drhen::tf;

namespace {
Config tiny(std::uint64_t seed = 3) { return Config{7, 8, 2, 2, 16, 6, seed}; }

std::vector<int> random_tokens(int n, int vocab, std::uint64_t seed) {
    Rng r(seed);
    std::vector<int> v(n);
    for (auto& x : v) x = static_cast<int>(r.below(static_cast<std::uint32_t>(vocab)));
    return v;
}
}  // namespace

// Gradiente analítico frente a diferencias centrales, en doble precisión, para TODOS los parámetros.
TEST(gradiente_coincide_con_diferencias_finitas_doble) {
    TinyGPT<double> m(tiny());
    // perturbar un poco ganancias/sesgos para que no queden en valores triviales
    Rng r(11);
    for (auto& p : m.params()) p += 0.05 * r.normal();
    const int B = 2, Tn = 5;
    const auto x = random_tokens(B * Tn, 7, 5), y = random_tokens(B * Tn, 7, 6);
    std::vector<std::uint8_t> mask(B * Tn, 1);
    mask[3] = 0; mask[7] = 0;
    m.zero_grad();
    m.forward(x.data(), y.data(), B, Tn, mask.data());
    m.backward();
    const auto g = m.grads();
    double peor = 0.0;
    std::string donde;
    const double h = 1e-5;
    for (const auto& reg : m.regions())
        for (std::size_t i = reg.offset; i < reg.offset + reg.size; ++i) {
            const double orig = m.params()[i];
            m.params()[i] = orig + h;
            const double lp = m.forward(x.data(), y.data(), B, Tn, mask.data());
            m.params()[i] = orig - h;
            const double lm = m.forward(x.data(), y.data(), B, Tn, mask.data());
            m.params()[i] = orig;
            const double num = (lp - lm) / (2 * h);
            const double err = std::fabs(num - g[i]) / std::max(1e-7, std::fabs(num) + std::fabs(g[i]));
            const double abs = std::fabs(num - g[i]);
            const double e = std::min(err, abs * 1e3);
            if (e > peor) { peor = e; donde = reg.name; }
        }
    if (!(peor < 1e-5)) throw check::Failure{"error relativo máximo " + std::to_string(peor) + " en " + donde};
}

// La predicción en t no puede depender de tokens posteriores.
TEST(atencion_es_causal) {
    TinyGPT<double> m(tiny());
    auto x = random_tokens(6, 7, 9);
    m.forward(x.data(), nullptr, 1, 6);
    const auto a = m.logits();
    x[4] = (x[4] + 1) % 7;
    m.forward(x.data(), nullptr, 1, 6);
    const auto b = m.logits();
    for (int i = 0; i < 4 * 7; ++i) CHECK_NEAR(a[i], b[i], 1e-12);
    bool cambia = false;
    for (int i = 4 * 7; i < 6 * 7; ++i) cambia |= std::fabs(a[i] - b[i]) > 1e-9;
    CHECK(cambia);
}

// Generar con caché KV da los mismos logits que el forward completo.
TEST(cache_kv_igual_a_forward_completo) {
    Config c{11, 16, 4, 3, 32, 12, 4};
    TinyGPT<float> m(c);
    Rng r(2);
    for (auto& p : m.params()) p += static_cast<float>(0.05 * r.normal());
    const auto x = random_tokens(12, 11, 3);
    m.forward(x.data(), nullptr, 1, 12);
    const auto full = m.logits();
    auto cache = m.make_cache();
    for (int t = 0; t < 12; ++t) {
        const auto lg = m.step(cache, x[t]);
        for (int v = 0; v < 11; ++v) CHECK_NEAR(lg[v], full[t * 11 + v], 2e-5);
    }
    bool lanza = false;
    try { m.step(cache, 0); } catch (const std::out_of_range&) { lanza = true; }
    CHECK(lanza);
}

TEST(lotes_independientes) {
    TinyGPT<double> m(tiny());
    const auto x = random_tokens(10, 7, 21);
    m.forward(x.data(), nullptr, 2, 5);
    const auto both = m.logits();
    m.forward(x.data() + 5, nullptr, 1, 5);
    const auto second = m.logits();
    for (int i = 0; i < 35; ++i) CHECK_NEAR(both[35 + i], second[i], 1e-12);
}

TEST(inicializacion_determinista_y_portable) {
    TinyGPT<float> a(tiny(7)), b(tiny(7)), c(tiny(8));
    CHECK(a.params() == b.params());
    CHECK(a.params() != c.params());
    // Valor de referencia del generador propio: si cambia en otro compilador, la inicialización no es portable.
    Rng r(42);
    double s = 0;
    for (int i = 0; i < 1000; ++i) s += r.normal();
    CHECK_NEAR(s, -18.542342, 1e-4);  // medido con g++ 13; MSVC debe dar lo mismo
}

TEST(guardar_y_cargar) {
    TinyGPT<float> m(Config{9, 12, 3, 2, 24, 8, 5});
    const std::string path = "tf_test_model.bin";
    m.save(path);
    auto n = TinyGPT<float>::load(path);
    CHECK(n.params() == m.params());
    CHECK(n.config().d_model == 12 && n.config().n_heads == 3 && n.config().max_seq == 8);
    { std::FILE* f = std::fopen(path.c_str(), "wb"); std::fputs("XXXXbasura", f); std::fclose(f); }
    bool lanza = false;
    try { (void)TinyGPT<float>::load(path); } catch (const std::runtime_error&) { lanza = true; }
    CHECK(lanza);
    std::remove(path.c_str());
}

TEST(entradas_invalidas) {
    bool a = false, b = false, c = false;
    try { TinyGPT<float> m(Config{7, 10, 3, 1, 8, 4, 1}); } catch (const std::invalid_argument&) { a = true; }
    TinyGPT<float> m(tiny());
    const std::vector<int> x = {1, 2, 99};
    try { m.forward(x.data(), nullptr, 1, 3); } catch (const std::out_of_range&) { b = true; }
    const std::vector<int> big(7, 0);
    try { m.forward(big.data(), nullptr, 1, 7); } catch (const std::invalid_argument&) { c = true; }
    CHECK(a && b && c);
}

TEST(adamw_salta_gradiente_no_finito_y_recorta) {
    TinyGPT<float> m(tiny());
    AdamW<float> opt;
    const auto antes = m.params();
    m.zero_grad();
    m.grads()[3] = std::numeric_limits<float>::quiet_NaN();
    const auto s = opt.step(m);
    CHECK(s.skipped);
    CHECK(m.params() == antes);
    CHECK(opt.skipped() == 1 && opt.steps() == 0);
    m.zero_grad();
    for (auto& g : m.grads()) g = 10.0F;
    const auto s2 = opt.step(m);
    CHECK(s2.clipped && !s2.skipped);
    CHECK(m.params() != antes);
}

TEST(sin_weight_decay_en_ganancias_y_embeddings) {
    TinyGPT<float> m(tiny());
    AdamW<float> opt;
    opt.weight_decay = 0.5;
    opt.lr = 0.1;
    const auto antes = m.params();
    m.zero_grad();
    opt.step(m);  // gradiente cero: solo actúa el decay
    for (const auto& r : m.regions())
        for (std::size_t i = r.offset; i < r.offset + r.size; ++i) {
            if (r.decay) CHECK_NEAR(m.params()[i], antes[i] * 0.95F, 1e-6);
            else CHECK(m.params()[i] == antes[i]);
        }
}

// Debe memorizar una secuencia corta: prueba de extremo a extremo del entrenamiento.
TEST(sobreajusta_una_secuencia) {
    TinyGPT<float> m(Config{6, 16, 2, 2, 32, 10, 1});
    AdamW<float> opt;
    opt.lr = 1e-2;
    const std::vector<int> s = {0, 1, 2, 3, 4, 5, 1, 3, 5, 0, 2};
    float loss = 0;
    for (int it = 0; it < 300; ++it) {
        m.zero_grad();
        loss = m.forward(s.data(), s.data() + 1, 1, 10);
        m.backward();
        opt.step(m);
    }
    CHECK(loss < 0.05F);
}

namespace {
// Gradiente analítico frente a diferencias centrales para cualquier modelo (doble precisión, todos los parámetros).
template <class M> double peor_error_gradiente(M& m, int B, int Tn, int vocab, std::string& donde) {
    Rng r(11);
    for (auto& p : m.params()) p += 0.05 * r.normal();
    const auto x = random_tokens(B * Tn, vocab, 5), y = random_tokens(B * Tn, vocab, 6);
    std::vector<std::uint8_t> mask(B * Tn, 1);
    mask[1] = 0; mask[B * Tn - 2] = 0;
    m.zero_grad();
    m.forward(x.data(), y.data(), B, Tn, mask.data());
    m.backward();
    const auto g = m.grads();
    double peor = 0.0;
    const double h = 1e-5;
    for (const auto& reg : m.regions())
        for (std::size_t i = reg.offset; i < reg.offset + reg.size; ++i) {
            const double orig = m.params()[i];
            m.params()[i] = orig + h;
            const double lp = m.forward(x.data(), y.data(), B, Tn, mask.data());
            m.params()[i] = orig - h;
            const double lm = m.forward(x.data(), y.data(), B, Tn, mask.data());
            m.params()[i] = orig;
            const double num = (lp - lm) / (2 * h);
            const double rel = std::fabs(num - g[i]) / std::max(1e-7, std::fabs(num) + std::fabs(g[i]));
            const double e = std::min(rel, std::fabs(num - g[i]) * 1e3);
            if (e > peor) { peor = e; donde = reg.name; }
        }
    return peor;
}
}  // namespace

TEST(gradiente_mlp_doble) {
    MLPLM<double> m(SeqConfig{7, 4, 6, 3, 2});
    std::string d;
    const double e = peor_error_gradiente(m, 2, 5, 7, d);
    if (!(e < 1e-5)) throw check::Failure{"MLP: error " + std::to_string(e) + " en " + d};
}

TEST(gradiente_gru_doble) {
    GRULM<double> m(SeqConfig{7, 4, 6, 0, 2});
    std::string d;
    const double e = peor_error_gradiente(m, 2, 6, 7, d);
    if (!(e < 1e-5)) throw check::Failure{"GRU: error " + std::to_string(e) + " en " + d};
}

TEST(gru_es_causal_y_recuerda_lejos) {
    GRULM<double> m(SeqConfig{7, 4, 6, 0, 2});
    auto x = random_tokens(8, 7, 3);
    m.forward(x.data(), nullptr, 1, 8);
    const auto a = m.logits();
    x[5] = (x[5] + 1) % 7;
    m.forward(x.data(), nullptr, 1, 8);
    const auto b = m.logits();
    for (int i = 0; i < 5 * 7; ++i) CHECK_NEAR(a[i], b[i], 1e-12);
    auto y = random_tokens(8, 7, 3);
    m.forward(y.data(), nullptr, 1, 8);
    const auto c = m.logits();
    y[0] = (y[0] + 1) % 7;  // el primer símbolo influye en la última predicción (memoria de estado)
    m.forward(y.data(), nullptr, 1, 8);
    CHECK(std::fabs(c[7 * 7] - m.logits()[7 * 7]) > 1e-9);
}

TEST(mlp_solo_ve_su_ventana) {
    MLPLM<double> m(SeqConfig{7, 4, 6, 3, 2});
    auto x = random_tokens(8, 7, 4);
    m.forward(x.data(), nullptr, 1, 8);
    const auto a = m.logits();
    x[2] = (x[2] + 1) % 7;  // fuera de la ventana de la posición 7 (ve 5,6,7)
    m.forward(x.data(), nullptr, 1, 8);
    const auto b = m.logits();
    for (int v = 0; v < 7; ++v) CHECK_NEAR(a[7 * 7 + v], b[7 * 7 + v], 1e-12);
    CHECK(std::fabs(a[2 * 7] - b[2 * 7]) > 1e-9);
}

TEST(adamw_generico_entrena_mlp_y_gru) {
    const std::vector<int> s = {0, 1, 2, 3, 4, 5, 1, 3, 5, 0, 2};
    MLPLM<float> a(SeqConfig{6, 8, 32, 3, 1});
    GRULM<float> g(SeqConfig{6, 8, 32, 0, 1});
    AdamW<float> oa, og;
    oa.lr = og.lr = 1e-2;
    float la = 0, lg = 0;
    for (int it = 0; it < 400; ++it) {
        a.zero_grad(); la = a.forward(s.data(), s.data() + 1, 1, 10); a.backward(); oa.step(a);
        g.zero_grad(); lg = g.forward(s.data(), s.data() + 1, 1, 10); g.backward(); og.step(g);
    }
    CHECK(la < 0.1F);
    CHECK(lg < 0.1F);
}

TEST(corpus_independientes_y_sin_pares_reservados) {
    const auto a = make_corpus(CorpusKind::Entreno, 1, 20000), b = make_corpus(CorpusKind::Entreno, 2, 20000);
    const auto a2 = make_corpus(CorpusKind::Entreno, 1, 20000);
    CHECK(a.sym == a2.sym);
    CHECK(a.sym != b.sym);
    CHECK(a.sym.size() == 20000 && a.flag.size() == 20000);
    const std::string t = a.text();
    // el par sujeto 0 ("el gato") + verbo (0*5+3)%12 = "canta" está reservado
    CHECK(t.find("el gato canta") == std::string::npos);
    CHECK(t.find("come el libro") == std::string::npos);
    const std::string c = make_corpus(CorpusKind::Composicional, 1, 20000).text();
    CHECK(c.find("el gato canta") != std::string::npos || c.find("come el libro") != std::string::npos);
    const auto o = make_corpus(CorpusKind::Otra, 1, 5000).text();
    CHECK(o.find("gato") == std::string::npos && o.find("zorro") != std::string::npos);
    for (auto v : a.sym) CHECK(v < 27);
}

int main() { return check::run_all(); }
