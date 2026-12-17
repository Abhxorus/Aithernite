// drhen_cl_bench (v8.3): aprendizaje continuo — aprender, retener, adaptarse y transferir.
//
// Mundo: puertas descritas por color (8) y forma (8) en dos lugares, castillo (tarea A) y cueva (tarea B).
// Ambas tareas usan LOS MISMOS símbolos de color y forma, con reglas distintas: solo el símbolo de lugar, al
// inicio de la secuencia, dice qué regla aplica. Así las tareas compiten por los mismos pesos (posible olvido) y
// hay que recordar el contexto. La respuesta es una de 16 palancas (4 colores × 4 posiciones).
// Regla factorizada: color de palanca = P[color de puerta], posición = Q[forma] (en la cueva, R y S). 16 de las 64
// combinaciones de cada lugar nunca se entrenan: una tabla no puede responderlas; una red que capte la estructura sí.
// Secuencia de 8 símbolos: lugar en la posición 0, color y forma entre distractores.
//
// Fases: A (castillo) → B (cueva) → evaluación de A sin entrenar (retención) → A' (cambia P en 2 colores) → final.
// Métodos: secuencial (ajuste fino ingenuo), repeticion (búfer de ejemplos pasados, sin actualizar),
//          repeticion_contraste (búfer indexado por situación: lo nuevo sustituye a lo viejo), tabla (memoria externa).
#include "drhen/tf/models.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#define DRHEN_HAS_FTZ 1
#endif

using namespace drhen::tf;

namespace {

constexpr int kVocab = 26;     // 0-7 colores, 8-15 formas, 16 castillo, 17 cueva, 18-25 distractores
constexpr int kClasses = 16;   // palancas
constexpr int kL = 8;          // longitud de la secuencia
constexpr int kEvalEvery = 250;
constexpr double kUmbral = 0.9;

struct World {
    std::array<int, 8> P{}, Q{}, R{}, S{}, P2{};  // P2 = P tras el cambio
    std::array<bool, 8> changed{};
    std::vector<std::pair<int, int>> holdA, holdB;  // combinaciones reservadas (índices 0..7)
    bool held(const std::vector<std::pair<int, int>>& h, int a, int b) const {
        return std::find(h.begin(), h.end(), std::make_pair(a, b)) != h.end();
    }
};

std::array<int, 8> balanced(Rng& r) {
    std::array<int, 8> v = {0, 0, 1, 1, 2, 2, 3, 3};
    for (int i = 7; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
    return v;
}

World make_world(std::uint64_t seed) {
    Rng r(seed * 2654435761ULL + 99);
    World w;
    w.P = balanced(r); w.Q = balanced(r); w.R = balanced(r); w.S = balanced(r);
    w.P2 = w.P;
    int c1 = r.below(8), c2 = (c1 + 1 + r.below(7)) % 8;
    for (int c : {c1, c2}) { w.P2[c] = (w.P[c] + 1 + r.below(3)) % 4; w.changed[c] = true; }
    auto hold = [&](std::vector<std::pair<int, int>>& h) {
        const int o1 = r.below(8);
        const int o2 = (o1 + 1 + r.below(7)) % 8;
        for (int a = 0; a < 8; ++a) { h.push_back({a, (a + o1) % 8}); h.push_back({a, (a + o2) % 8}); }
    };
    hold(w.holdA); hold(w.holdB);
    return w;
}

enum class Task { A, B, A2 };

struct Example {
    std::array<int, kL> seq{};
    int label = 0;
    int key = 0;  // tarea*64 + a*8 + b (A y A2 comparten clave: misma situación)
};

int label_of(const World& w, Task t, int a, int b) {
    if (t == Task::A) return 4 * w.P[a] + w.Q[b];
    if (t == Task::A2) return 4 * w.P2[a] + w.Q[b];
    return 4 * w.R[a] + w.S[b];
}

Example make_example(const World& w, Task t, int a, int b, Rng& r) {
    Example e;
    for (auto& x : e.seq) x = 18 + static_cast<int>(r.below(8));
    e.seq[0] = t == Task::B ? 17 : 16;  // lugar
    const int i = 1 + static_cast<int>(r.below(3));
    const int j = i + 1 + static_cast<int>(r.below(kL - 1 - i));
    e.seq[i] = a;
    e.seq[j] = 8 + b;
    e.label = label_of(w, t, a, b);
    e.key = (t == Task::B ? 64 : 0) + a * 8 + b;
    return e;
}

Example sample_train(const World& w, Task t, Rng& r) {
    const auto& h = t == Task::B ? w.holdB : w.holdA;
    for (;;) {
        const int a = r.below(8), b = r.below(8);
        if (!w.held(h, a, b)) return make_example(w, t, a, b, r);
    }
}

// Conjuntos de evaluación: 4 variantes (distractores distintos) por combinación.
struct EvalSet { std::vector<Example> ex; };
EvalSet eval_set(const World& w, Task t, bool holdout, int filter /*0 todos, 1 cambiados, 2 sin cambio*/, std::uint64_t seed) {
    Rng r(seed);
    EvalSet s;
    const auto& h = t == Task::B ? w.holdB : w.holdA;
    for (int a = 0; a < 8; ++a)
        for (int b = 0; b < 8; ++b) {
            if (w.held(h, a, b) != holdout) continue;
            if (filter == 1 && !w.changed[a]) continue;
            if (filter == 2 && w.changed[a]) continue;
            for (int v = 0; v < 4; ++v) s.ex.push_back(make_example(w, t, a, b, r));
        }
    return s;
}

// ---------------- aprendices ----------------
struct Learner {
    virtual ~Learner() = default;
    virtual void train_batch(const std::vector<Example>& b) = 0;
    virtual double accuracy(const EvalSet& s) = 0;
    virtual std::vector<float> snapshot() const { return {}; }
};

class TableLearner : public Learner {
public:
    void train_batch(const std::vector<Example>& b) override {
        for (const auto& e : b) { table_[e.key] = e.label; ++freq_[e.label]; }
    }
    double accuracy(const EvalSet& s) override {
        const int fallback = static_cast<int>(std::max_element(freq_.begin(), freq_.end()) - freq_.begin());
        double ok = 0;
        for (const auto& e : s.ex) {
            auto it = table_.find(e.key);
            ok += (it != table_.end() ? it->second : fallback) == e.label;
        }
        return s.ex.empty() ? 0 : ok / s.ex.size();
    }
    std::size_t entries() const { return table_.size(); }
private:
    std::map<int, int> table_;
    std::array<long, kClasses> freq_{};
};

template <class M> class NetLearner : public Learner {
public:
    NetLearner(M model, double lr) : m_(std::move(model)) { opt_.lr = lr; opt_.weight_decay = 0.0; }
    void train_batch(const std::vector<Example>& b) override {
        const int B = static_cast<int>(b.size());
        x_.assign(static_cast<std::size_t>(B) * kL, 0);
        y_.assign(static_cast<std::size_t>(B) * kL, 0);
        mask_.assign(static_cast<std::size_t>(B) * kL, 0);
        for (int i = 0; i < B; ++i) {
            for (int t = 0; t < kL; ++t) x_[i * kL + t] = b[i].seq[t];
            y_[i * kL + kL - 1] = b[i].label;
            mask_[i * kL + kL - 1] = 1;
        }
        m_.zero_grad();
        m_.forward(x_.data(), y_.data(), B, kL, mask_.data());
        m_.backward();
        opt_.step(m_);
    }
    double accuracy(const EvalSet& s) override {
        double ok = 0;
        const int CH = 128;
        for (std::size_t i = 0; i < s.ex.size(); i += CH) {
            const int B = static_cast<int>(std::min<std::size_t>(CH, s.ex.size() - i));
            std::vector<int> x(static_cast<std::size_t>(B) * kL);
            for (int j = 0; j < B; ++j)
                for (int t = 0; t < kL; ++t) x[j * kL + t] = s.ex[i + j].seq[t];
            m_.forward(x.data(), nullptr, B, kL);
            const auto& p = m_.probs();
            for (int j = 0; j < B; ++j) {
                const auto* row = &p[(static_cast<std::size_t>(j) * kL + kL - 1) * kVocab];
                const int best = static_cast<int>(std::max_element(row, row + kClasses) - row);  // solo las 16 palancas
                ok += best == s.ex[i + j].label;
            }
        }
        return s.ex.empty() ? 0 : ok / s.ex.size();
    }
    std::vector<float> snapshot() const override { return m_.params(); }
private:
    M m_;
    AdamW<float> opt_;
    std::vector<int> x_, y_;
    std::vector<std::uint8_t> mask_;
};

// ---------------- configuración ----------------
Config tf_cfg(std::uint64_t seed) { return Config{kVocab, 32, 4, 2, 128, kL, seed}; }
std::size_t target_params() { return TinyGPT<float>(tf_cfg(1)).parameter_count(); }
SeqConfig gru_cfg(std::uint64_t seed) {
    int best = 8;
    for (int h = 8; h < 400; ++h) {
        const std::size_t E = 32, H = h;
        if (kVocab * E + 3 * (E * H + H * H + H) + H + H * kVocab + kVocab > target_params()) break;
        best = h;
    }
    return SeqConfig{kVocab, 32, best, kL, seed};
}
SeqConfig mlp_cfg(std::uint64_t seed) {
    const std::size_t E = 16, fixed = (kVocab + 1) * E + kVocab, per = kL * E + 1 + kVocab;
    return SeqConfig{kVocab, static_cast<int>(E), static_cast<int>((target_params() - fixed) / per), kL, seed};
}

std::unique_ptr<Learner> make_learner(const std::string& arch, std::uint64_t seed, double lr, std::size_t& params) {
    if (arch == "tabla") { params = 0; return std::make_unique<TableLearner>(); }
    if (arch == "tinygpt") { TinyGPT<float> m(tf_cfg(seed)); params = m.parameter_count(); return std::make_unique<NetLearner<TinyGPT<float>>>(std::move(m), lr); }
    if (arch == "gru") { GRULM<float> m(gru_cfg(seed)); params = m.parameter_count(); return std::make_unique<NetLearner<GRULM<float>>>(std::move(m), lr); }
    MLPLM<float> m(mlp_cfg(seed));
    params = m.parameter_count();
    return std::make_unique<NetLearner<MLPLM<float>>>(std::move(m), lr);
}

struct Budgets { long a = 6000, b = 6000, a2 = 3000; };

struct Job { std::string arch, method; std::uint64_t seed = 1; double lr = 3e-3; };

struct PhaseChange { double rel_l2 = 0, participation = 0; };

struct Result {
    Job job;
    std::size_t params = 0, memory_items = 0;
    double seconds = 0;
    // fase A
    long a_learn = -1;                  // ejemplos hasta 90 % en A vistas (-1 = nunca)
    double a_seen = 0, a_hold = 0;
    // fase B
    long b_learn = -1;
    double b_seen = 0, b_hold = 0;
    double a_after_b = 0, a_hold_after_b = 0;
    // fase A'
    long a2_learn = -1;                 // ejemplos hasta 90 % en combinaciones cambiadas vistas
    double a2_changed = 0, a2_unchanged = 0, a2_hold_changed = 0, a2_hold_unchanged = 0, b_after_a2 = 0;
    PhaseChange chg[3];
    std::vector<std::array<double, 5>> curve;  // ejemplo, A vistas, A reservadas, B vistas, A' cambiadas
};

PhaseChange param_change(const std::vector<float>& before, const std::vector<float>& after) {
    PhaseChange c;
    if (before.empty()) return c;
    double n0 = 0, d2 = 0, d1 = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const double d = static_cast<double>(after[i]) - before[i];
        n0 += static_cast<double>(before[i]) * before[i];
        d2 += d * d;
        d1 += std::fabs(d);
    }
    c.rel_l2 = std::sqrt(d2 / std::max(n0, 1e-30));
    c.participation = d2 > 0 ? d1 * d1 / (before.size() * d2) : 0;  // fracción efectiva de parámetros que cargan el cambio
    return c;
}

Result run(const Job& j, const Budgets& bud) {
    Result R;
    R.job = j;
    const World w = make_world(j.seed);
    const auto eA = eval_set(w, Task::A, false, 0, j.seed * 11 + 1), eAh = eval_set(w, Task::A, true, 0, j.seed * 11 + 2);
    const auto eB = eval_set(w, Task::B, false, 0, j.seed * 11 + 3), eBh = eval_set(w, Task::B, true, 0, j.seed * 11 + 4);
    const auto e2c = eval_set(w, Task::A2, false, 1, j.seed * 11 + 5), e2u = eval_set(w, Task::A2, false, 2, j.seed * 11 + 6);
    const auto e2hc = eval_set(w, Task::A2, true, 1, j.seed * 11 + 7), e2hu = eval_set(w, Task::A2, true, 2, j.seed * 11 + 8);
    auto L = make_learner(j.arch, j.seed, j.lr, R.params);
    Rng r(j.seed * 7777 + std::hash<std::string>{}(j.method) % 1000);
    const bool replay = j.method == "repeticion" || j.method == "repeticion_contraste";
    const bool keyed = j.method == "repeticion_contraste";
    std::vector<Example> buffer;            // repetición ingenua: muestreo de reservorio
    std::map<int, std::vector<Example>> keybuf;  // con contraste: hasta 8 ejemplos recientes por situación; una etiqueta nueva borra los viejos
    long seen_total = 0;
    const std::size_t cap = 1000;
    const int B = 16;
    const auto t0 = std::chrono::steady_clock::now();
    long counter = 0;

    auto phase = [&](Task t, long budget, const EvalSet& target, long& learned) {
        const auto before = L->snapshot();
        std::vector<Example> batch;
        for (long n = 0; n < budget; n += B) {
            batch.clear();
            for (int i = 0; i < B; ++i) batch.push_back(sample_train(w, t, r));
            std::vector<Example> fresh = batch;
            if (replay) {
                std::vector<const Example*> pool;
                if (keyed) for (const auto& kv : keybuf) for (const auto& e : kv.second) pool.push_back(&e);
                else for (const auto& e : buffer) pool.push_back(&e);
                if (!pool.empty())
                    for (int i = 0; i < B; ++i) batch.push_back(*pool[r.below(static_cast<std::uint32_t>(pool.size()))]);
            }
            L->train_batch(batch);
            for (const auto& e : fresh) {
                ++seen_total;
                if (keyed) {
                    auto& v = keybuf[e.key];
                    if (!v.empty() && v.front().label != e.label) v.clear();  // contraste: la regla cambió, lo viejo se descarta
                    v.push_back(e);
                    if (v.size() > 8) v.erase(v.begin());
                }
                else if (replay) {
                    if (buffer.size() < cap) buffer.push_back(e);
                    else { const std::uint64_t k = r.next() % static_cast<std::uint64_t>(seen_total); if (k < cap) buffer[k] = e; }
                }
            }
            counter += B;
            // Evaluar al cruzar cada múltiplo de kEvalEvery (el lote de 16 no divide a 250).
            if ((n + B) / kEvalEvery != n / kEvalEvery || n + B >= budget) {
                const double acc = L->accuracy(target);
                if (learned < 0 && acc >= kUmbral) learned = n + B;
                R.curve.push_back({double(counter), L->accuracy(eA), L->accuracy(eAh), L->accuracy(eB), L->accuracy(e2c)});
            }
        }
        return param_change(before, L->snapshot());
    };

    R.chg[0] = phase(Task::A, bud.a, eA, R.a_learn);
    R.a_seen = L->accuracy(eA); R.a_hold = L->accuracy(eAh);
    R.chg[1] = phase(Task::B, bud.b, eB, R.b_learn);
    R.b_seen = L->accuracy(eB); R.b_hold = L->accuracy(eBh);
    R.a_after_b = L->accuracy(eA); R.a_hold_after_b = L->accuracy(eAh);
    R.chg[2] = phase(Task::A2, bud.a2, e2c, R.a2_learn);
    R.a2_changed = L->accuracy(e2c); R.a2_unchanged = L->accuracy(e2u);
    R.a2_hold_changed = L->accuracy(e2hc); R.a2_hold_unchanged = L->accuracy(e2hu);
    R.b_after_a2 = L->accuracy(eB);
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (j.arch == "tabla") R.memory_items = static_cast<TableLearner*>(L.get())->entries();
    else {
        std::size_t n = buffer.size();
        for (const auto& kv : keybuf) n += kv.second.size();
        R.memory_items = n;
    }
    return R;
}

// ---------------- estadística y salida ----------------
struct MS { double m = 0, sd = 0; };
MS ms(const std::vector<double>& v) {
    MS r;
    if (v.empty()) return r;
    for (double x : v) r.m += x;
    r.m /= v.size();
    for (double x : v) r.sd += (x - r.m) * (x - r.m);
    r.sd = v.size() > 1 ? std::sqrt(r.sd / (v.size() - 1)) : 0;
    return r;
}
std::string pct(const std::vector<double>& v) {
    const auto s = ms(v);
    std::ostringstream o;
    o << std::fixed << std::setprecision(0) << 100 * s.m << " ± " << 100 * s.sd;
    return o.str();
}
std::string learn_str(const std::vector<long>& v, long budget) {
    std::vector<double> ok;
    int never = 0;
    for (long x : v) { if (x < 0) ++never; else ok.push_back(double(x)); }
    std::ostringstream o;
    if (ok.empty()) o << "nunca";
    else {
        std::vector<double> s = ok;
        std::sort(s.begin(), s.end());
        o << std::fixed << std::setprecision(0) << s[s.size() / 2];
    }
    if (never) o << " (" << never << "/" << v.size() << " no llegan en " << budget << ")";
    return o.str();
}
std::array<double, 3> boot(const std::vector<double>& d) {
    if (d.empty()) return {NAN, NAN, NAN};
    Rng r(12345);
    std::vector<double> bs;
    for (int i = 0; i < 4000; ++i) {
        double s = 0;
        for (std::size_t k = 0; k < d.size(); ++k) s += d[r.below(static_cast<std::uint32_t>(d.size()))];
        bs.push_back(s / d.size());
    }
    std::sort(bs.begin(), bs.end());
    return {ms(d).m, bs[100], bs[3899]};
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/cl_bench";
    int seeds = 10, threads = std::max(1u, std::thread::hardware_concurrency());
    bool rapido = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a); return argv[++i]; };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--rapido") rapido = true;
            else if (a == "--help" || a == "-h") { std::cout << "Uso: drhen_cl_bench [--out DIR] [--seeds N] [--threads T] [--rapido]\n"; return 0; }
            else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1 || threads < 1) throw std::invalid_argument("--seeds y --threads deben ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }
    Budgets bud;
    if (rapido) { seeds = std::min(seeds, 2); bud = {2000, 2000, 1000}; }
    std::filesystem::create_directories(out);
    const auto T0 = std::chrono::steady_clock::now();

    const std::vector<std::string> archs = {"mlp", "gru", "tinygpt"};
    const std::vector<std::string> methods = {"secuencial", "repeticion", "repeticion_contraste"};
    std::mutex io;
    auto run_all = [&](const std::vector<Job>& jobs, bool verbose) {
        std::vector<Result> res(jobs.size());
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; ++t)
            ts.emplace_back([&]() {
#ifdef DRHEN_HAS_FTZ
                _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
                _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
                for (;;) {
                    const std::size_t i = next++;
                    if (i >= jobs.size()) return;
                    res[i] = run(jobs[i], bud);
                    std::lock_guard<std::mutex> g(io);
                    const auto& r = res[i];
                    std::cout << std::fixed << std::setprecision(0) << (verbose ? "" : "  calibración ") << r.job.arch << " "
                              << r.job.method << " lr=" << std::setprecision(3) << r.job.lr << " s" << r.job.seed << std::setprecision(0)
                              << ": A " << 100 * r.a_seen << "/" << 100 * r.a_hold << " %, A tras B " << 100 * r.a_after_b
                              << " %, A' cambiadas " << 100 * r.a2_changed << " %, B final " << 100 * r.b_after_a2 << " % ("
                              << std::setprecision(1) << r.seconds << " s)" << std::endl;
                }
            });
        for (auto& t : ts) t.join();
        return res;
    };

    // Calibración: tasa de aprendizaje por arquitectura con «secuencial» en mundos 1001-1002 (no evaluados después).
    // Criterio: aprender A cuanto antes (y mejor acierto final como desempate).
    std::map<std::string, double> lr;
    {
        std::vector<Job> cj;
        for (const auto& a : archs)
            for (double l : {1e-3, 3e-3, 1e-2})
                for (std::uint64_t s : {1001ULL, 1002ULL}) cj.push_back({a, "secuencial", s, l});
        const auto cr = run_all(cj, false);
        std::ofstream cal(out + "/calibracion.csv");
        cal << "arch,lr,seed,a_learn,a_seen\n";
        std::map<std::pair<std::string, double>, double> score;
        for (const auto& r : cr) {
            cal << r.job.arch << ',' << r.job.lr << ',' << r.job.seed << ',' << r.a_learn << ',' << r.a_seen << '\n';
            score[{r.job.arch, r.job.lr}] += (r.a_learn < 0 ? 2.0 * bud.a : double(r.a_learn)) - 100.0 * r.a_seen;
        }
        for (const auto& a : archs) {
            double best = 1e18;
            for (double l : {1e-3, 3e-3, 1e-2})
                if (score[{a, l}] < best) { best = score[{a, l}]; lr[a] = l; }
            std::cout << "lr " << a << " = " << std::setprecision(4) << lr[a] << "\n";
        }
    }

    std::vector<Job> jobs;
    for (int s = 1; s <= seeds; ++s) {
        jobs.push_back({"tabla", "memoria_externa", static_cast<std::uint64_t>(s), 0});
        for (const auto& a : archs)
            for (const auto& m : methods) jobs.push_back({a, m, static_cast<std::uint64_t>(s), lr[a]});
    }
    const auto res = run_all(jobs, true);

    std::ofstream csv(out + "/results.csv"), cur(out + "/curves.csv");
    csv << "arch,method,seed,lr,params,memory_items,seconds,a_learn,a_seen,a_hold,b_learn,b_seen,b_hold,a_after_b,a_hold_after_b,"
           "a2_learn,a2_changed,a2_unchanged,a2_hold_changed,a2_hold_unchanged,b_after_a2,chgA_rel,chgA_part,chgB_rel,chgB_part,chgA2_rel,chgA2_part\n";
    cur << "arch,method,seed,examples,acc_A_seen,acc_A_hold,acc_B_seen,acc_A2_changed\n";
    for (const auto& r : res) {
        csv << r.job.arch << ',' << r.job.method << ',' << r.job.seed << ',' << r.job.lr << ',' << r.params << ',' << r.memory_items << ','
            << r.seconds << ',' << r.a_learn << ',' << r.a_seen << ',' << r.a_hold << ',' << r.b_learn << ',' << r.b_seen << ',' << r.b_hold
            << ',' << r.a_after_b << ',' << r.a_hold_after_b << ',' << r.a2_learn << ',' << r.a2_changed << ',' << r.a2_unchanged << ','
            << r.a2_hold_changed << ',' << r.a2_hold_unchanged << ',' << r.b_after_a2;
        for (const auto& c : r.chg) csv << ',' << c.rel_l2 << ',' << c.participation;
        csv << '\n';
        for (const auto& c : r.curve)
            cur << r.job.arch << ',' << r.job.method << ',' << r.job.seed << ',' << c[0] << ',' << c[1] << ',' << c[2] << ',' << c[3] << ',' << c[4] << '\n';
    }

    auto pick = [&](const std::string& a, const std::string& m) {
        std::vector<const Result*> v;
        for (const auto& r : res) if (r.job.arch == a && r.job.method == m) v.push_back(&r);
        std::sort(v.begin(), v.end(), [](auto x, auto y) { return x->job.seed < y->job.seed; });
        return v;
    };
    auto col = [](const std::vector<const Result*>& v, auto f) { std::vector<double> o; for (auto r : v) o.push_back(f(*r)); return o; };
    auto lcol = [](const std::vector<const Result*>& v, auto f) { std::vector<long> o; for (auto r : v) o.push_back(f(*r)); return o; };
    std::vector<std::pair<std::string, std::string>> rows = {{"tabla", "memoria_externa"}};
    for (const auto& m : methods) for (const auto& a : archs) rows.push_back({a, m});

    std::ofstream md(out + "/summary.md");
    md << "# Aprendizaje continuo v8.3 — aprender, retener, adaptarse, transferir\n\n";
    md << "Semillas: " << seeds << " (cada una con su propio mundo: reglas, combinaciones reservadas y cambio). Presupuestos: A " << bud.a
       << ", B " << bud.b << ", A' " << bud.a2 << " ejemplos; lote 16 (+16 de repetición). Umbral de aprendizaje: 90 %, medido cada "
       << kEvalEvery << " ejemplos. Tasa de aprendizaje calibrada en mundos 1001-1002: MLP " << lr["mlp"] << ", GRU " << lr["gru"]
       << ", TinyGPT " << lr["tinygpt"] << ". Parámetros ≈ " << target_params() << " por red.\n\n";
    md << "Azar: 6 % (1 de 16). Las «reservadas» son combinaciones nunca entrenadas: solo se aciertan entendiendo la regla factorizada.\n\n";

    md << "## 1. Aprender y transferir (fase A)\n\n| Aprendiz | Método | Ejemplos hasta 90 % (mediana) | A vistas | A reservadas |\n|---|---|---|---|---|\n";
    for (const auto& [a, m] : rows) {
        const auto v = pick(a, m);
        md << "| " << a << " | " << m << " | " << learn_str(lcol(v, [](const Result& r) { return r.a_learn; }), bud.a) << " | "
           << pct(col(v, [](const Result& r) { return r.a_seen; })) << " % | " << pct(col(v, [](const Result& r) { return r.a_hold; })) << " % |\n";
    }
    md << "\n## 2. Retener (A medida después de aprender B, sin volver a entrenar A)\n\n| Aprendiz | Método | A al terminar A | A tras B | B vistas | B reservadas |\n|---|---|---|---|---|---|\n";
    for (const auto& [a, m] : rows) {
        const auto v = pick(a, m);
        md << "| " << a << " | " << m << " | " << pct(col(v, [](const Result& r) { return r.a_seen; })) << " % | "
           << pct(col(v, [](const Result& r) { return r.a_after_b; })) << " % | " << pct(col(v, [](const Result& r) { return r.b_seen; }))
           << " % | " << pct(col(v, [](const Result& r) { return r.b_hold; })) << " % |\n";
    }
    md << "\n## 3. Adaptarse a un cambio de regla (A': 2 de los 8 colores cambian de palanca)\n\n"
          "| Aprendiz | Método | Ejemplos hasta 90 % en lo cambiado | Cambiadas (vistas) | Sin cambio (vistas) | Cambiadas reservadas | Sin cambio reservadas | B al final |\n"
          "|---|---|---|---|---|---|---|---|\n";
    for (const auto& [a, m] : rows) {
        const auto v = pick(a, m);
        md << "| " << a << " | " << m << " | " << learn_str(lcol(v, [](const Result& r) { return r.a2_learn; }), bud.a2) << " | "
           << pct(col(v, [](const Result& r) { return r.a2_changed; })) << " % | " << pct(col(v, [](const Result& r) { return r.a2_unchanged; }))
           << " % | " << pct(col(v, [](const Result& r) { return r.a2_hold_changed; })) << " % | "
           << pct(col(v, [](const Result& r) { return r.a2_hold_unchanged; })) << " % | " << pct(col(v, [](const Result& r) { return r.b_after_a2; }))
           << " % |\n";
    }
    md << "\n«Cambiadas reservadas»: combinaciones nunca vistas cuyo color cambió. Solo se aciertan si el cambio aprendido en las vistas se generaliza.\n";
    md << "\n## 4. Coste de aprender\n\n| Aprendiz | Método | s/corrida | Memoria guardada (ejemplos o entradas) | Cambio relativo de pesos A / B / A' | Fracción efectiva de pesos que cargan el cambio A / B / A' |\n|---|---|---|---|---|---|\n";
    for (const auto& [a, m] : rows) {
        const auto v = pick(a, m);
        std::ostringstream c1, c2;
        for (int p = 0; p < 3; ++p) {
            c1 << (p ? " / " : "") << std::fixed << std::setprecision(2) << ms(col(v, [p](const Result& r) { return r.chg[p].rel_l2; })).m;
            c2 << (p ? " / " : "") << std::fixed << std::setprecision(2) << ms(col(v, [p](const Result& r) { return r.chg[p].participation; })).m;
        }
        md << "| " << a << " | " << m << " | " << std::fixed << std::setprecision(1) << ms(col(v, [](const Result& r) { return r.seconds; })).m
           << " | " << std::setprecision(0) << ms(col(v, [](const Result& r) { return double(r.memory_items); })).m << " | "
           << (a == "tabla" ? "—" : c1.str()) << " | " << (a == "tabla" ? "—" : c2.str()) << " |\n";
    }
    md << "\nFracción efectiva = (Σ|Δ|)² / (N·ΣΔ²): 1 si todos los pesos cambian por igual, cercana a 0 si el cambio se concentra en pocos.\n";

    md << "\n## 5. Comparaciones pareadas (puntos porcentuales, IC 95 % por bootstrap sobre semillas)\n\n| Comparación | Diferencia | IC 95 % | Lectura |\n|---|---|---|---|\n";
    auto diff = [&](const std::string& label, const std::vector<const Result*>& A, const std::vector<const Result*>& Bv, auto f) {
        std::vector<double> d;
        for (std::size_t i = 0; i < std::min(A.size(), Bv.size()); ++i) d.push_back(f(*A[i]) - f(*Bv[i]));
        const auto b = boot(d);
        md << "| " << label << " | " << std::showpos << std::fixed << std::setprecision(1) << 100 * b[0] << " | [" << 100 * b[1] << ", "
           << 100 * b[2] << "]" << std::noshowpos << " | " << (b[1] > 0 ? "primero mayor" : b[2] < 0 ? "primero menor" : "sin diferencia demostrable") << " |\n";
    };
    for (const auto& a : archs) {
        diff(a + ": retención A tras B, repetición − secuencial", pick(a, "repeticion"), pick(a, "secuencial"), [](const Result& r) { return r.a_after_b; });
        diff(a + ": cambiadas en A', contraste − repetición", pick(a, "repeticion_contraste"), pick(a, "repeticion"), [](const Result& r) { return r.a2_changed; });
        diff(a + ": cambiadas reservadas, contraste − tabla", pick(a, "repeticion_contraste"), pick("tabla", "memoria_externa"), [](const Result& r) { return r.a2_hold_changed; });
        diff(a + ": A reservadas, contraste − tabla", pick(a, "repeticion_contraste"), pick("tabla", "memoria_externa"), [](const Result& r) { return r.a_hold; });
    }
    diff("GRU − MLP: A reservadas (contraste)", pick("gru", "repeticion_contraste"), pick("mlp", "repeticion_contraste"), [](const Result& r) { return r.a_hold; });
    diff("TinyGPT − MLP: A reservadas (contraste)", pick("tinygpt", "repeticion_contraste"), pick("mlp", "repeticion_contraste"), [](const Result& r) { return r.a_hold; });
    diff("TinyGPT − GRU: A reservadas (contraste)", pick("tinygpt", "repeticion_contraste"), pick("gru", "repeticion_contraste"), [](const Result& r) { return r.a_hold; });

    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    md << "\nTiempo total: " << std::fixed << std::setprecision(1) << total << " s en " << threads << " hilos. Curvas en `curves.csv`, detalle en `results.csv`.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
