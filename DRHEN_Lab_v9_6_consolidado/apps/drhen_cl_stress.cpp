// drhen_cl_stress (v8.4): prueba de estrés de la memoria con contraste.
//
// Mismo mundo de puertas que drhen_cl_bench (castillo = tarea A, cueva = tarea B, mismos símbolos, regla factorizada,
// 16 combinaciones reservadas por lugar), con tres escenarios:
//   S1 cambios_repetidos: A(v0) → B → A(v1: cambian 2 colores) → A(v0: la regla vieja vuelve) → A(v2: cambian otros 2)
//   S2 ruido:             A → B → A(v1), con un 10 % de etiquetas de entrenamiento falsas (la evaluación usa las verdaderas)
//   S3 contexto:          castillo y cueva empiezan con LA MISMA regla; después cambia solo el castillo
//                         (la cueva debe conservar la regla vieja para esos mismos colores)
// Memorias (cada una alimenta la repetición de la red y además puede responder directamente):
//   sin_memoria · repeticion (reservorio de 1000, nunca se corrige) · contraste (una etiqueta distinta borra lo viejo)
//   · confianza (reemplaza solo tras 3 observaciones coincidentes) · versionada (como confianza, pero guarda las
//   versiones anteriores: si una regla vieja vuelve, la restaura con 2 observaciones y recupera sus ejemplos).
// Se mide la RED sola y el SISTEMA (la memoria responde las situaciones que conoce; la red, el resto).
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
#include <memory>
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

constexpr int kVocab = 26, kClasses = 16, kL = 8, kEvalEvery = 250, kB = 16;
constexpr double kUmbral = 0.9;

using Map8 = std::array<int, 8>;

std::array<int, 8> balanced(Rng& r) {
    Map8 v = {0, 0, 1, 1, 2, 2, 3, 3};
    for (int i = 7; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
    return v;
}

struct World {
    Map8 PA[3]{}, QA{}, PB{}, QB{};       // versiones del castillo (v0, v1, v2); cueva fija
    std::vector<std::pair<int, int>> holdA, holdB;
    bool held(int task, int a, int b) const {
        const auto& h = task ? holdB : holdA;
        return std::find(h.begin(), h.end(), std::make_pair(a, b)) != h.end();
    }
};

World make_world(std::uint64_t seed, bool same_rule) {
    Rng r(seed * 2654435761ULL + 4242);
    World w;
    w.PA[0] = balanced(r); w.QA = balanced(r);
    w.PB = balanced(r); w.QB = balanced(r);
    if (same_rule) { w.PB = w.PA[0]; w.QB = w.QA; }
    // v1 cambia 2 colores; v2 cambia otros 2 (distintos) respecto de v0
    int c[4];
    c[0] = r.below(8);
    for (int k = 1; k < 4; ++k) {
        int x;
        do x = r.below(8); while (std::find(c, c + k, x) != c + k);
        c[k] = x;
    }
    w.PA[1] = w.PA[0]; w.PA[2] = w.PA[0];
    for (int k = 0; k < 2; ++k) w.PA[1][c[k]] = (w.PA[0][c[k]] + 1 + r.below(3)) % 4;
    for (int k = 2; k < 4; ++k) w.PA[2][c[k]] = (w.PA[0][c[k]] + 1 + r.below(3)) % 4;
    auto hold = [&](std::vector<std::pair<int, int>>& h) {
        const int o1 = r.below(8), o2 = (o1 + 1 + r.below(7)) % 8;
        for (int a = 0; a < 8; ++a) { h.push_back({a, (a + o1) % 8}); h.push_back({a, (a + o2) % 8}); }
    };
    hold(w.holdA); hold(w.holdB);
    return w;
}

struct Example {
    std::array<int, kL> seq{};
    int label = 0, key = 0;
};

struct Phase {
    std::string name;
    int task = 0;      // 0 castillo, 1 cueva
    int version = 0;   // versión de la regla del castillo vigente
    long budget = 0;
};

int true_label(const World& w, int task, int version, int a, int b) {
    return task ? 4 * w.PB[a] + w.QB[b] : 4 * w.PA[version][a] + w.QA[b];
}

Example make_example(int task, int a, int b, int label, Rng& r) {
    Example e;
    for (auto& x : e.seq) x = 18 + static_cast<int>(r.below(8));
    e.seq[0] = task ? 17 : 16;
    const int i = 1 + static_cast<int>(r.below(3));
    const int j = i + 1 + static_cast<int>(r.below(kL - 1 - i));
    e.seq[i] = a;
    e.seq[j] = 8 + b;
    e.label = label;
    e.key = task * 64 + a * 8 + b;
    return e;
}

// ---------------- memorias ----------------
struct Memory {
    virtual ~Memory() = default;
    virtual void observe(const Example& e, int truth) = 0;   // truth solo se usa para contar cambios falsos
    virtual void pool(std::vector<const Example*>& out) const = 0;
    virtual int lookup(int key) const = 0;                   // -1 si no sabe
    virtual std::size_t size() const = 0;
    long false_switches = 0, switches = 0;
};

struct NoMemory : Memory {
    void observe(const Example&, int) override {}
    void pool(std::vector<const Example*>&) const override {}
    int lookup(int) const override { return -1; }
    std::size_t size() const override { return 0; }
};

struct Reservoir : Memory {
    std::vector<Example> buf;
    long seen = 0;
    Rng r{12345};
    void observe(const Example& e, int) override {
        ++seen;
        if (buf.size() < 1000) buf.push_back(e);
        else { const auto k = r.next() % static_cast<std::uint64_t>(seen); if (k < 1000) buf[k] = e; }
    }
    void pool(std::vector<const Example*>& out) const override { for (const auto& e : buf) out.push_back(&e); }
    int lookup(int key) const override {  // etiqueta mayoritaria guardada para esa situación
        std::array<int, kClasses> c{};
        int n = 0;
        for (const auto& e : buf) if (e.key == key) { ++c[e.label]; ++n; }
        return n ? static_cast<int>(std::max_element(c.begin(), c.end()) - c.begin()) : -1;
    }
    std::size_t size() const override { return buf.size(); }
};

// Memoria indexada por situación. threshold = observaciones coincidentes necesarias para cambiar de etiqueta;
// versioned = guarda versiones anteriores y las restaura con threshold_old observaciones.
struct Keyed : Memory {
    struct Slot {
        int cur = -1;
        std::vector<Example> ex;                          // ejemplos de la versión vigente (≤ 8)
        std::map<int, std::vector<Example>> pending;      // candidatos a nueva etiqueta
        std::map<int, std::vector<Example>> archive;      // versiones anteriores (solo si versioned)
    };
    int threshold = 1, threshold_old = 1;
    bool versioned = false;
    std::map<int, Slot> slots;
    Keyed(int t, int t_old, bool v) : threshold(t), threshold_old(t_old), versioned(v) {}
    static void push8(std::vector<Example>& v, const Example& e) { v.push_back(e); if (v.size() > 8) v.erase(v.begin()); }
    void observe(const Example& e, int truth) override {
        Slot& s = slots[e.key];
        if (s.cur < 0) { s.cur = e.label; push8(s.ex, e); return; }
        if (e.label == s.cur) { push8(s.ex, e); s.pending.clear(); return; }
        auto& p = s.pending[e.label];
        push8(p, e);
        const bool known = versioned && s.archive.count(e.label);
        if (static_cast<int>(p.size()) >= (known ? threshold_old : threshold)) {
            if (versioned) s.archive[s.cur] = s.ex;
            std::vector<Example> next = known ? s.archive[e.label] : std::vector<Example>{};
            for (const auto& x : p) push8(next, x);
            if (known) s.archive.erase(e.label);
            s.cur = e.label;
            s.ex = next;
            s.pending.clear();
            ++switches;
            if (e.label != truth) ++false_switches;
        }
    }
    void pool(std::vector<const Example*>& out) const override {
        for (const auto& kv : slots) for (const auto& e : kv.second.ex) out.push_back(&e);
    }
    int lookup(int key) const override { auto it = slots.find(key); return it == slots.end() ? -1 : it->second.cur; }
    std::size_t size() const override {
        std::size_t n = 0;
        for (const auto& kv : slots) {
            n += kv.second.ex.size();
            for (const auto& a : kv.second.archive) n += a.second.size();
            for (const auto& p : kv.second.pending) n += p.second.size();
        }
        return n;
    }
};

std::unique_ptr<Memory> make_memory(const std::string& m) {
    if (m == "repeticion") return std::make_unique<Reservoir>();
    if (m == "contraste") return std::make_unique<Keyed>(1, 1, false);
    if (m == "confianza") return std::make_unique<Keyed>(3, 3, false);
    if (m == "versionada") return std::make_unique<Keyed>(3, 2, true);
    return std::make_unique<NoMemory>();
}

// ---------------- red ----------------
struct Net {
    virtual ~Net() = default;
    virtual void train(const std::vector<Example>& b) = 0;
    virtual std::vector<int> predict(const std::vector<Example>& xs) = 0;
};
template <class M> struct NetImpl : Net {
    M m;
    AdamW<float> opt;
    NetImpl(M model, double lr) : m(std::move(model)) { opt.lr = lr; opt.weight_decay = 0.0; }
    void train(const std::vector<Example>& b) override {
        const int B = static_cast<int>(b.size());
        std::vector<int> x(B * kL), y(B * kL, 0);
        std::vector<std::uint8_t> mask(B * kL, 0);
        for (int i = 0; i < B; ++i) {
            for (int t = 0; t < kL; ++t) x[i * kL + t] = b[i].seq[t];
            y[i * kL + kL - 1] = b[i].label;
            mask[i * kL + kL - 1] = 1;
        }
        m.zero_grad();
        m.forward(x.data(), y.data(), B, kL, mask.data());
        m.backward();
        opt.step(m);
    }
    std::vector<int> predict(const std::vector<Example>& xs) override {
        std::vector<int> out;
        for (std::size_t i = 0; i < xs.size(); i += 128) {
            const int B = static_cast<int>(std::min<std::size_t>(128, xs.size() - i));
            std::vector<int> x(B * kL);
            for (int j = 0; j < B; ++j) for (int t = 0; t < kL; ++t) x[j * kL + t] = xs[i + j].seq[t];
            m.forward(x.data(), nullptr, B, kL);
            const auto& p = m.probs();
            for (int j = 0; j < B; ++j) {
                const auto* row = &p[(static_cast<std::size_t>(j) * kL + kL - 1) * kVocab];
                out.push_back(static_cast<int>(std::max_element(row, row + kClasses) - row));
            }
        }
        return out;
    }
};

Config tf_cfg(std::uint64_t seed) { return Config{kVocab, 32, 4, 2, 128, kL, seed}; }
std::size_t target_params() { return TinyGPT<float>(tf_cfg(1)).parameter_count(); }
std::unique_ptr<Net> make_net(const std::string& arch, std::uint64_t seed) {
    if (arch == "gru") {
        int best = 8;
        for (int h = 8; h < 400; ++h) {
            const std::size_t E = 32, H = h;
            if (kVocab * E + 3 * (E * H + H * H + H) + H + H * kVocab + kVocab > target_params()) break;
            best = h;
        }
        return std::make_unique<NetImpl<GRULM<float>>>(GRULM<float>(SeqConfig{kVocab, 32, best, kL, seed}), 0.01);
    }
    const std::size_t E = 16, fixed = (kVocab + 1) * E + kVocab, per = kL * E + 1 + kVocab;
    return std::make_unique<NetImpl<MLPLM<float>>>(
        MLPLM<float>(SeqConfig{kVocab, static_cast<int>(E), static_cast<int>((target_params() - fixed) / per), kL, seed}), 0.01);
}

// ---------------- evaluación ----------------
struct Acc { double net = 0, sys = 0; };
// filter: 0 vistas, 1 reservadas; colors: si no vacío, solo esos colores
std::vector<Example> eval_examples(const World& w, int task, int version, bool holdout, const std::vector<int>& colors, std::uint64_t seed) {
    Rng r(seed);
    std::vector<Example> v;
    for (int a = 0; a < 8; ++a) {
        if (!colors.empty() && std::find(colors.begin(), colors.end(), a) == colors.end()) continue;
        for (int b = 0; b < 8; ++b) {
            if (w.held(task, a, b) != holdout) continue;
            for (int k = 0; k < 4; ++k) v.push_back(make_example(task, a, b, true_label(w, task, version, a, b), r));
        }
    }
    return v;
}
Acc evaluate(Net& net, const Memory& mem, const std::vector<Example>& xs) {
    Acc a;
    if (xs.empty()) return a;
    const auto p = net.predict(xs);
    for (std::size_t i = 0; i < xs.size(); ++i) {
        a.net += p[i] == xs[i].label;
        const int m = mem.lookup(xs[i].key);
        a.sys += (m >= 0 ? m : p[i]) == xs[i].label;
    }
    a.net /= xs.size();
    a.sys /= xs.size();
    return a;
}

struct PhaseResult {
    long learn_net = -1, learn_sys = -1;   // ejemplos hasta 90 % en lo que cambió (o en toda la tarea si es nueva)
    Acc target, task_seen, task_hold, other;   // other = el otro lugar (retención)
    Acc other_changed_colors;              // S3: en la cueva, los colores que cambiaron en el castillo
};

struct Job { std::string scenario, arch, memory; std::uint64_t seed = 1; };
struct Result {
    Job job;
    std::vector<PhaseResult> phases;
    long false_switches = 0, switches = 0;
    std::size_t mem_size = 0;
    double seconds = 0;
};

std::vector<Phase> scenario_phases(const std::string& s) {
    if (s == "cambios_repetidos")
        return {{"A v0", 0, 0, 6000}, {"B", 1, 0, 6000}, {"A v1 (cambio)", 0, 1, 3000}, {"A v0 (vuelve)", 0, 0, 3000}, {"A v2 (otro cambio)", 0, 2, 3000}};
    // ruido y contexto: A → B → A v1
    return {{"A v0", 0, 0, 6000}, {"B", 1, 0, 6000}, {"A v1 (cambio)", 0, 1, 3000}};
}

Result run(const Job& j) {
    Result R;
    R.job = j;
    const bool same = j.scenario == "contexto";
    const double noise = j.scenario == "ruido" ? 0.10 : 0.0;
    const World w = make_world(j.seed, same);
    auto net = make_net(j.arch, j.seed);
    auto mem = make_memory(j.memory);
    const bool replay = j.memory != "sin_memoria";
    Rng r(j.seed * 7919 + std::hash<std::string>{}(j.memory + j.scenario) % 100000);
    const auto t0 = std::chrono::steady_clock::now();
    const auto phases = scenario_phases(j.scenario);
    int prev_version = 0;
    std::uint64_t es = j.seed * 1000;
    for (std::size_t pi = 0; pi < phases.size(); ++pi) {
        const Phase& ph = phases[pi];
        // colores cuya regla cambió respecto de la fase anterior del castillo
        std::vector<int> changed;
        if (ph.task == 0 && pi > 0)
            for (int a = 0; a < 8; ++a) if (w.PA[ph.version][a] != w.PA[prev_version][a]) changed.push_back(a);
        const bool new_task = (pi == 0) || (ph.task == 1);
        const auto target = eval_examples(w, ph.task, ph.version, false, new_task ? std::vector<int>{} : changed, ++es);
        PhaseResult P;
        std::vector<Example> batch;
        for (long n = 0; n < ph.budget; n += kB) {
            batch.clear();
            std::vector<Example> fresh;
            std::vector<int> truth;
            for (int i = 0; i < kB; ++i) {
                int a, b;
                do { a = r.below(8); b = r.below(8); } while (w.held(ph.task, a, b));
                const int t = true_label(w, ph.task, ph.version, a, b);
                const int lab = (noise > 0 && r.uniform() < noise) ? static_cast<int>(r.below(kClasses)) : t;
                fresh.push_back(make_example(ph.task, a, b, lab, r));
                truth.push_back(t);
            }
            batch = fresh;
            if (replay) {
                std::vector<const Example*> pool;
                mem->pool(pool);
                if (!pool.empty()) for (int i = 0; i < kB; ++i) batch.push_back(*pool[r.below(static_cast<std::uint32_t>(pool.size()))]);
            }
            net->train(batch);
            for (int i = 0; i < kB; ++i) mem->observe(fresh[i], truth[i]);
            if ((n + kB) / kEvalEvery != n / kEvalEvery || n + kB >= ph.budget) {
                const Acc a = evaluate(*net, *mem, target);
                if (P.learn_net < 0 && a.net >= kUmbral) P.learn_net = n + kB;
                if (P.learn_sys < 0 && a.sys >= kUmbral) P.learn_sys = n + kB;
            }
        }
        P.target = evaluate(*net, *mem, target);
        P.task_seen = evaluate(*net, *mem, eval_examples(w, ph.task, ph.version, false, {}, ++es));
        P.task_hold = evaluate(*net, *mem, eval_examples(w, ph.task, ph.version, true, {}, ++es));
        const int other = 1 - ph.task;
        const int other_version = ph.task == 1 ? prev_version : 0;
        P.other = evaluate(*net, *mem, eval_examples(w, other, other_version, false, {}, ++es));
        if (ph.task == 0 && !changed.empty())
            P.other_changed_colors = evaluate(*net, *mem, eval_examples(w, 1, 0, false, changed, ++es));
        R.phases.push_back(P);
        if (ph.task == 0) prev_version = ph.version;
    }
    R.false_switches = mem->false_switches;
    R.switches = mem->switches;
    R.mem_size = mem->size();
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return R;
}

// ---------------- salida ----------------
std::string pct(const std::vector<double>& v) {
    double m = 0, sd = 0;
    for (double x : v) m += x;
    m /= v.size();
    for (double x : v) sd += (x - m) * (x - m);
    sd = v.size() > 1 ? std::sqrt(sd / (v.size() - 1)) : 0;
    std::ostringstream o;
    o << std::fixed << std::setprecision(0) << 100 * m << " ± " << 100 * sd;
    return o.str();
}
std::string learn(const std::vector<long>& v, long budget) {
    std::vector<long> ok;
    int never = 0;
    for (long x : v) { if (x < 0) ++never; else ok.push_back(x); }
    std::ostringstream o;
    if (ok.empty()) o << "nunca";
    else { std::sort(ok.begin(), ok.end()); o << ok[ok.size() / 2]; }
    if (never) o << " (" << never << " de " << v.size() << " no llegan en " << budget << ")";
    return o.str();
}
double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/cl_stress";
    int seeds = 10, threads = std::max(1u, std::thread::hardware_concurrency());
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a); return argv[++i]; };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--help" || a == "-h") { std::cout << "Uso: drhen_cl_stress [--out DIR] [--seeds N] [--threads T]\n"; return 0; }
            else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1 || threads < 1) throw std::invalid_argument("--seeds y --threads deben ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }
    std::filesystem::create_directories(out);
    const std::vector<std::string> scenarios = {"cambios_repetidos", "ruido", "contexto"};
    const std::vector<std::string> archs = {"mlp", "gru"};
    const std::vector<std::string> mems = {"sin_memoria", "repeticion", "contraste", "confianza", "versionada"};
    std::vector<Job> jobs;
    for (const auto& s : scenarios) for (const auto& a : archs) for (const auto& m : mems)
        for (int k = 1; k <= seeds; ++k) jobs.push_back({s, a, m, static_cast<std::uint64_t>(k)});
    std::vector<Result> res(jobs.size());
    std::atomic<std::size_t> nextj{0};
    std::mutex io;
    const auto T0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t)
        ts.emplace_back([&]() {
#ifdef DRHEN_HAS_FTZ
            _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
            _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
            for (;;) {
                const std::size_t i = nextj++;
                if (i >= jobs.size()) return;
                res[i] = run(jobs[i]);
                std::lock_guard<std::mutex> g(io);
                const auto& r = res[i];
                std::cout << "[" << (i + 1) << "/" << jobs.size() << "] " << r.job.scenario << " " << r.job.arch << " " << r.job.memory
                          << " s" << r.job.seed << ": final red " << std::fixed << std::setprecision(0) << 100 * r.phases.back().task_seen.net
                          << " %, sistema " << 100 * r.phases.back().task_seen.sys << " %, otro lugar " << 100 * r.phases.back().other.net
                          << "/" << 100 * r.phases.back().other.sys << " % (" << std::setprecision(1) << r.seconds << " s)" << std::endl;
            }
        });
    for (auto& t : ts) t.join();

    std::ofstream csv(out + "/results.csv");
    csv << "scenario,arch,memory,seed,phase,learn_net,learn_sys,target_net,target_sys,seen_net,seen_sys,hold_net,hold_sys,other_net,other_sys,"
           "other_changed_net,other_changed_sys,false_switches,switches,mem_size,seconds\n";
    for (const auto& r : res)
        for (std::size_t p = 0; p < r.phases.size(); ++p) {
            const auto& P = r.phases[p];
            csv << r.job.scenario << ',' << r.job.arch << ',' << r.job.memory << ',' << r.job.seed << ',' << p << ',' << P.learn_net << ','
                << P.learn_sys << ',' << P.target.net << ',' << P.target.sys << ',' << P.task_seen.net << ',' << P.task_seen.sys << ','
                << P.task_hold.net << ',' << P.task_hold.sys << ',' << P.other.net << ',' << P.other.sys << ',' << P.other_changed_colors.net
                << ',' << P.other_changed_colors.sys << ',' << r.false_switches << ',' << r.switches << ',' << r.mem_size << ',' << r.seconds << '\n';
        }

    auto pick = [&](const std::string& s, const std::string& a, const std::string& m) {
        std::vector<const Result*> v;
        for (const auto& r : res) if (r.job.scenario == s && r.job.arch == a && r.job.memory == m) v.push_back(&r);
        return v;
    };
    auto col = [](const std::vector<const Result*>& v, auto f) { std::vector<double> o; for (auto r : v) o.push_back(f(*r)); return o; };
    auto lcol = [](const std::vector<const Result*>& v, auto f) { std::vector<long> o; for (auto r : v) o.push_back(f(*r)); return o; };
    auto both = [&](const std::vector<const Result*>& v, auto f) {  // "red / sistema"
        return pct(col(v, [&](const Result& r) { return f(r).net; })) + " / " + pct(col(v, [&](const Result& r) { return f(r).sys; }));
    };

    std::ofstream md(out + "/summary.md");
    md << "# Prueba de estrés de la memoria con contraste (v8.4)\n\n";
    md << "Semillas: " << seeds << " (cada una con su propio mundo). MLP y GRU de ≈ " << target_params()
       << " parámetros, lr 0,01 (calibrada en v8.3). Lote 16 + 16 de repetición. Umbral 90 %, evaluado cada 250 ejemplos.\n\n"
          "Cada celda «red / sistema»: la red sola, y el sistema completo (la memoria responde las situaciones que conoce; la red, el resto). "
          "Azar = 6 %.\n\n";

    // S1
    md << "## S1. Cambios repetidos: A v0 → B → A v1 → A v0 (vuelve) → A v2\n\n"
          "Ejemplos hasta 90 % en los colores que cambiaron (mediana; red / sistema):\n\n"
          "| Red | Memoria | Cambio 1 (v1) | Vuelve la regla vieja (v0) | Cambio 2 (v2) | A final: vistas | A final: reservadas | B final | Memoria (ejemplos) |\n"
          "|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& a : archs)
        for (const auto& m : mems) {
            const auto v = pick("cambios_repetidos", a, m);
            md << "| " << a << " | " << m;
            for (int p : {2, 3, 4})
                md << " | " << learn(lcol(v, [p](const Result& r) { return r.phases[p].learn_net; }), 3000) << " / "
                   << learn(lcol(v, [p](const Result& r) { return r.phases[p].learn_sys; }), 3000);
            md << " | " << both(v, [](const Result& r) { return r.phases[4].task_seen; }) << " | "
               << both(v, [](const Result& r) { return r.phases[4].task_hold; }) << " | " << both(v, [](const Result& r) { return r.phases[4].other; })
               << " | " << std::fixed << std::setprecision(0) << mean(col(v, [](const Result& r) { return double(r.mem_size); })) << " |\n";
        }
    // S2
    md << "\n## S2. Ruido: 10 % de etiquetas de entrenamiento falsas (A → B → A v1)\n\n"
          "| Red | Memoria | A tras B | Cambiadas en A v1 | A v1 sin cambio | A v1 reservadas | B final | Cambios de memoria (falsos / total) |\n"
          "|---|---|---|---|---|---|---|---|\n";
    for (const auto& a : archs)
        for (const auto& m : mems) {
            const auto v = pick("ruido", a, m);
            md << "| " << a << " | " << m << " | " << both(v, [](const Result& r) { return r.phases[1].other; }) << " | "
               << both(v, [](const Result& r) { return r.phases[2].target; }) << " | ";
            // sin cambio = vistas totales ponderadas: se aproxima con task_seen (incluye las cambiadas)
            md << both(v, [](const Result& r) { return r.phases[2].task_seen; }) << " | " << both(v, [](const Result& r) { return r.phases[2].task_hold; })
               << " | " << both(v, [](const Result& r) { return r.phases[2].other; }) << " | " << std::fixed << std::setprecision(0)
               << mean(col(v, [](const Result& r) { return double(r.false_switches); })) << " / "
               << mean(col(v, [](const Result& r) { return double(r.switches); })) << " |\n";
        }
    md << "\n«A v1 sin cambio» es el acierto en todas las vistas de A v1 (incluye las cambiadas). Un cambio de memoria es falso si la nueva etiqueta "
          "no es la verdadera. Con 2 colores cambiados hay 12 situaciones vistas que deben cambiar.\n";
    // S3
    md << "\n## S3. Contexto: castillo y cueva empiezan con la misma regla; luego cambia solo el castillo\n\n"
          "| Red | Memoria | Castillo: cambiadas (deben ser nuevas) | Cueva: mismos colores (deben seguir viejas) | Cueva completa | Castillo reservadas | Ejemplos hasta 90 % |\n"
          "|---|---|---|---|---|---|---|\n";
    for (const auto& a : archs)
        for (const auto& m : mems) {
            const auto v = pick("contexto", a, m);
            md << "| " << a << " | " << m << " | " << both(v, [](const Result& r) { return r.phases[2].target; }) << " | "
               << both(v, [](const Result& r) { return r.phases[2].other_changed_colors; }) << " | "
               << both(v, [](const Result& r) { return r.phases[2].other; }) << " | " << both(v, [](const Result& r) { return r.phases[2].task_hold; })
               << " | " << learn(lcol(v, [](const Result& r) { return r.phases[2].learn_net; }), 3000) << " / "
               << learn(lcol(v, [](const Result& r) { return r.phases[2].learn_sys; }), 3000) << " |\n";
        }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    md << "\nTiempo total: " << std::fixed << std::setprecision(1) << total << " s en " << threads << " hilos. Detalle por fase en `results.csv`.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
