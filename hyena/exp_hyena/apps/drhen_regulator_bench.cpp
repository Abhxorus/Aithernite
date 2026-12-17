// drhen_regulator_bench (v8.7): ¿puede el sistema descubrir que un atributo antes irrelevante empezó a importar?
//
// Atributos: lugar(2) color(8) forma(8) material(4) iluminación(4) posición(4). Luz «apagada» = iluminación 2-3.
// Fase 1: una red MLP aprende la regla antigua (colores 0-5) y se congela; su relevancia dice lugar/color/forma.
// Fase 2: llegan 1500 observaciones (5 % de ruido aleatorio) de un mundo cambiado:
//   A global:      con luz apagada la palanca cambia, en todas partes
//   B contextual:  solo en el castillo
//   C interacción: solo en el castillo y para un color
//   D sensor:      nada cambia, pero las observaciones con posición 3 (un «sensor») mienten siempre igual (prueba de estrés)
// Variantes:
//   red_congelada · relevancia_fija (memoria por lugar/color/forma, mayoría) · red_reentrenada (sigue entrenando con lo nuevo)
//   · division (si los recuerdos de una situación se contradicen, busca el atributo que los separa —validación dejando uno
//     fuera— y divide solo esa situación) · division_activa (además, ante una contradicción pide al mundo observaciones que
//     difieren en un solo atributo: un experimento controlado; presupuesto 400)
//   · division_compartida (como division, pero si ya hay ≥ 3 situaciones divididas por un atributo, a las demás les basta
//     menos evidencia para dividirse por ese mismo atributo: la relevancia como hipótesis compartida).
// La red reentrenada guarda también todas las observaciones y repasa 48 de ellas por cada 16 nuevas (misma memoria que las demás).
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

constexpr int kAttrs = 6, kVocab = 30, kClasses = 16;
constexpr std::array<int, kAttrs> kCard = {2, 8, 8, 4, 4, 4};
constexpr std::array<int, kAttrs> kOff = {0, 2, 10, 18, 22, 26};
const char* kAttrName[kAttrs] = {"lugar", "color", "forma", "material", "iluminación", "posición"};
constexpr int kStream = 1500, kEvalEvery = 100, kActiveBudget = 400;
constexpr double kNoise = 0.05;

using Sit = std::array<int, kAttrs>;

std::array<int, 8> balanced(Rng& r) {
    std::array<int, 8> v = {0, 0, 1, 1, 2, 2, 3, 3};
    for (int i = 7; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
    return v;
}

struct World {
    std::string scenario;
    std::array<int, 8> P[2]{}, Q[2]{};
    int color_c = 0;
    int old_label(const Sit& s) const { return 4 * P[s[0]][s[1]] + Q[s[0]][s[2]]; }
    // ¿depende esta situación (lugar, color, forma) de la iluminación en el mundo nuevo?
    bool depends(const Sit& s) const {
        if (scenario == "A_global") return true;
        if (scenario == "B_contextual") return s[0] == 0;
        if (scenario == "C_interaccion") return s[0] == 0 && s[1] == color_c;
        return false;
    }
    int true_label(const Sit& s) const {
        if (depends(s) && s[4] >= 2) return 4 * ((P[s[0]][s[1]] + 1) % 4) + Q[s[0]][s[2]];
        return old_label(s);
    }
    // Lo que se observa: verdad + sensor mentiroso (D) + ruido aleatorio.
    int observe(const Sit& s, Rng& r) const {
        int y = true_label(s);
        if (scenario == "D_sensor" && s[5] == 3) y = 4 * ((P[s[0]][s[1]] + 2) % 4) + Q[s[0]][s[2]];
        if (r.uniform() < kNoise) y = static_cast<int>(r.below(kClasses));
        return y;
    }
};

World make_world(const std::string& sc, std::uint64_t seed) {
    Rng r(seed * 6364136223846793005ULL + 1442695040888963407ULL);
    World w;
    w.scenario = sc;
    for (int l = 0; l < 2; ++l) { w.P[l] = balanced(r); w.Q[l] = balanced(r); }
    w.color_c = r.below(6);
    return w;
}

Sit random_sit(Rng& r) {
    Sit s;
    s[0] = r.below(2); s[1] = r.below(6); s[2] = r.below(8);
    for (int a = 3; a < kAttrs; ++a) s[a] = r.below(kCard[a]);
    return s;
}
std::vector<int> tokens(const Sit& s) { std::vector<int> t(kAttrs); for (int a = 0; a < kAttrs; ++a) t[a] = kOff[a] + s[a]; return t; }
int key_of(const Sit& s) { return s[0] * 64 + s[1] * 8 + s[2]; }

// ---------------- red ----------------
struct Net {
    MLPLM<float> m;
    AdamW<float> opt;
    explicit Net(std::uint64_t seed) : m(SeqConfig{kVocab, 16, 96, kAttrs, seed}) { opt.weight_decay = 0.0; }
    void train(const std::vector<std::pair<Sit, int>>& b, double lr) {
        const int B = static_cast<int>(b.size());
        std::vector<int> x, y(B * kAttrs, 0);
        std::vector<std::uint8_t> mask(B * kAttrs, 0);
        for (int i = 0; i < B; ++i) {
            auto t = tokens(b[i].first);
            x.insert(x.end(), t.begin(), t.end());
            y[i * kAttrs + kAttrs - 1] = b[i].second;
            mask[i * kAttrs + kAttrs - 1] = 1;
        }
        opt.lr = lr;
        m.zero_grad();
        m.forward(x.data(), y.data(), B, kAttrs, mask.data());
        m.backward();
        opt.step(m);
    }
    std::vector<int> predict(const std::vector<Sit>& xs) {
        std::vector<int> out;
        for (std::size_t i = 0; i < xs.size(); i += 256) {
            const int B = static_cast<int>(std::min<std::size_t>(256, xs.size() - i));
            std::vector<int> x;
            for (int j = 0; j < B; ++j) { auto t = tokens(xs[i + j]); x.insert(x.end(), t.begin(), t.end()); }
            m.forward(x.data(), nullptr, B, kAttrs);
            const auto& p = m.probs();
            for (int j = 0; j < B; ++j) {
                const float* row = &p[(static_cast<std::size_t>(j) * kAttrs + kAttrs - 1) * kVocab];
                out.push_back(static_cast<int>(std::max_element(row, row + kClasses) - row));
            }
        }
        return out;
    }
    // Relevancia por sensibilidad (como v8.6)
    std::array<double, kAttrs> relevance(Rng& r) {
        std::vector<Sit> base;
        for (int i = 0; i < 512; ++i) base.push_back(random_sit(r));
        const auto p0 = predict(base);
        std::array<double, kAttrs> w{};
        for (int a = 0; a < kAttrs; ++a) {
            auto alt = base;
            for (auto& s : alt) { int v; const int card = a == 1 ? 6 : kCard[a]; do v = r.below(card); while (v == s[a]); s[a] = v; }
            const auto p1 = predict(alt);
            double ch = 0;
            for (std::size_t i = 0; i < base.size(); ++i) ch += p0[i] != p1[i];
            w[a] = ch / base.size();
        }
        return w;
    }
};

// ---------------- memoria con división por contradicción ----------------
struct Obs { Sit s; int y; };
struct Leaf {
    std::vector<Obs> obs;
    int split_attr = -1;      // atributo por el que se dividió esta situación (-1 = sin dividir)
    int investigations = 0;
};

int majority(const std::vector<int>& labels) {
    if (labels.empty()) return -1;
    std::array<int, kClasses> c{};
    for (int y : labels) ++c[y];
    return static_cast<int>(std::max_element(c.begin(), c.end()) - c.begin());
}
// Acierto dejando uno fuera: cada observación se predice con la mayoría de las demás de su grupo.
double loo_accuracy(const std::vector<Obs>& obs, int attr) {
    std::map<int, std::array<int, kClasses>> groups;
    for (const auto& o : obs) groups[attr < 0 ? 0 : o.s[attr]][o.y]++;
    double ok = 0;
    for (const auto& o : obs) {
        auto c = groups[attr < 0 ? 0 : o.s[attr]];
        c[o.y]--;
        const int best = static_cast<int>(std::max_element(c.begin(), c.end()) - c.begin());
        ok += (c[best] > 0 && best == o.y);
    }
    return obs.empty() ? 0 : ok / obs.size();
}

struct SplitMemory {
    std::map<int, Leaf> leaves;
    long requests = 0;
    bool shared = false;
    std::array<int, kAttrs> split_count{};
    void try_split(Leaf& L) {
        if (L.split_attr >= 0 || L.obs.size() < 4) return;
        const double base = loo_accuracy(L.obs, -1);
        if (base >= 0.85) return;
        int best = -1;
        double bacc = 0;
        for (int a = 3; a < kAttrs; ++a) {
            const double acc = loo_accuracy(L.obs, a);
            if (acc > bacc) { bacc = acc; best = a; }
        }
        if (best < 0) return;
        const bool own_evidence = L.obs.size() >= 6 && bacc >= 0.8 && bacc - base >= 0.2;
        // Relevancia compartida: si otras situaciones ya se dividieron por este atributo, basta menos evidencia.
        const bool shared_evidence = shared && split_count[best] >= 3 && bacc - base >= 0.1;
        if (own_evidence || shared_evidence) { L.split_attr = best; split_count[best]++; }
    }
    void add(const Obs& o) {
        Leaf& L = leaves[key_of(o.s)];
        L.obs.push_back(o);
        try_split(L);
    }
    // -1 si la memoria no sabe responder
    int predict(const Sit& q) const {
        auto it = leaves.find(key_of(q));
        if (it == leaves.end() || it->second.obs.empty()) return -1;
        const Leaf& L = it->second;
        std::vector<int> ys;
        for (const auto& o : L.obs) if (L.split_attr < 0 || o.s[L.split_attr] == q[L.split_attr]) ys.push_back(o.y);
        if (ys.empty()) for (const auto& o : L.obs) ys.push_back(o.y);
        return majority(ys);
    }
    std::size_t size() const { std::size_t n = 0; for (const auto& kv : leaves) n += kv.second.obs.size(); return n; }
};

// ---------------- ejecución ----------------
struct Job { std::string scenario, variant; std::uint64_t seed = 1; };
struct Result {
    Job job;
    double acc = 0, acc_changed = 0, acc_unchanged = 0;
    long detect = -1;                // observaciones hasta 90 % en las situaciones cambiadas
    int needless_splits = 0, wrong_attr_splits = 0, missing_splits = 0, correct_splits = 0;
    long requests = 0;
    std::size_t memory = 0;
    double ilum_relevance = -1;      // red reentrenada: relevancia de iluminación al final
    std::array<int, kAttrs> split_attr_count{};
    double seconds = 0;
};

struct Queries {
    std::vector<Sit> s;
    std::vector<int> y;
    std::vector<bool> changed;
};
Queries make_queries(const World& w, Rng& r) {
    Queries q;
    for (int l = 0; l < 2; ++l) for (int c = 0; c < 6; ++c) for (int f = 0; f < 8; ++f) for (int il = 0; il < 4; ++il) for (int k = 0; k < 2; ++k) {
        Sit s = {l, c, f, static_cast<int>(r.below(4)), il, static_cast<int>(r.below(4))};
        q.s.push_back(s);
        q.y.push_back(w.true_label(s));
        q.changed.push_back(w.true_label(s) != w.old_label(s));
    }
    return q;
}

Result run(const Job& j) {
    Result R;
    R.job = j;
    const auto t0 = std::chrono::steady_clock::now();
    const World w = make_world(j.scenario, j.seed);
    Rng r(j.seed * 2862933555777941757ULL + 3037000493ULL);
    Net net(j.seed);
    for (int it = 0; it < 250; ++it) {  // fase 1: 8000 ejemplos de la regla antigua, sin ruido
        std::vector<std::pair<Sit, int>> b;
        for (int i = 0; i < 32; ++i) { Sit s = random_sit(r); b.push_back({s, w.old_label(s)}); }
        net.train(b, 0.01);
    }
    const Queries Q = make_queries(w, r);
    const auto net_pred0 = net.predict(Q.s);
    SplitMemory mem;
    mem.shared = j.variant == "division_compartida";
    std::vector<std::pair<Sit, int>> seen_all;  // red reentrenada: todas las observaciones, para repasar
    std::map<int, std::vector<int>> fixed_mem;  // relevancia fija: clave lugar/color/forma → etiquetas
    std::vector<std::pair<Sit, int>> pending;
    Rng world_rng(j.seed * 97 + 11);            // el mundo (ruido de observaciones, también de las pedidas)
    auto evaluate = [&](double& acc, double& ch, double& un) {
        std::vector<int> pred;
        if (j.variant == "red_reentrenada" || j.variant == "red_congelada") pred = net.predict(Q.s);
        else {
            pred.resize(Q.s.size());
            for (std::size_t i = 0; i < Q.s.size(); ++i) {
                int p = -1;
                if (j.variant == "relevancia_fija") { auto it = fixed_mem.find(key_of(Q.s[i])); if (it != fixed_mem.end()) p = majority(it->second); }
                else p = mem.predict(Q.s[i]);
                pred[i] = p >= 0 ? p : net_pred0[i];
            }
        }
        double a = 0, c = 0, u = 0, nc = 0, nu = 0;
        for (std::size_t i = 0; i < Q.s.size(); ++i) {
            const bool ok = pred[i] == Q.y[i];
            a += ok;
            if (Q.changed[i]) { c += ok; ++nc; } else { u += ok; ++nu; }
        }
        acc = a / Q.s.size(); ch = nc ? c / nc : 1; un = nu ? u / nu : 1;
    };
    for (int n = 0; n < kStream; ++n) {
        const Sit s = random_sit(r);
        const int y = w.observe(s, world_rng);
        if (j.variant == "relevancia_fija") fixed_mem[key_of(s)].push_back(y);
        else if (j.variant == "red_reentrenada") {
            pending.push_back({s, y});
            seen_all.push_back({s, y});
            if (pending.size() == 16) {
                std::vector<std::pair<Sit, int>> b = pending;
                for (int k = 0; k < 48; ++k) b.push_back(seen_all[r.below(static_cast<std::uint32_t>(seen_all.size()))]);
                net.train(b, 0.003);
                pending.clear();
            }
        } else if (j.variant == "division" || j.variant == "division_activa" || j.variant == "division_compartida") {
            mem.add({s, y});
            if (j.variant == "division_activa") {
                Leaf& L = mem.leaves[key_of(s)];
                // contradicción sin resolver: pedir experimentos controlados (cambiar un solo atributo)
                if (L.split_attr < 0 && L.investigations < 2 && mem.requests < kActiveBudget && L.obs.size() >= 2) {
                    const Obs& e2 = L.obs.back();
                    const Obs* e1 = nullptr;
                    for (auto it = L.obs.rbegin() + 1; it != L.obs.rend(); ++it) if (it->y != e2.y) { e1 = &*it; break; }
                    if (e1) {
                        ++L.investigations;
                        const Obs a = *e1, b = e2;  // copias: L.obs crecerá
                        for (int at = 3; at < kAttrs && mem.requests < kActiveBudget; ++at) {
                            if (a.s[at] == b.s[at]) continue;
                            for (int rep = 0; rep < 2 && mem.requests < kActiveBudget; ++rep) {
                                Sit x = a.s;
                                x[at] = b.s[at];
                                mem.add({x, w.observe(x, world_rng)});
                                ++mem.requests;
                                Sit z = b.s;  // y el experimento inverso
                                z[at] = a.s[at];
                                mem.add({z, w.observe(z, world_rng)});
                                ++mem.requests;
                            }
                        }
                    }
                }
            }
        }
        if ((n + 1) % kEvalEvery == 0) {
            double a, c, u;
            evaluate(a, c, u);
            if (R.detect < 0 && c >= 0.9) R.detect = n + 1;
        }
    }
    evaluate(R.acc, R.acc_changed, R.acc_unchanged);
    if (j.variant == "division" || j.variant == "division_activa" || j.variant == "division_compartida") {
        for (const auto& [k, L] : mem.leaves) {
            const Sit s = {k / 64, (k / 8) % 8, k % 8, 0, 0, 0};
            const bool dep = w.depends(s);
            if (L.split_attr >= 0) R.split_attr_count[L.split_attr]++;
            if (dep && L.split_attr == 4) ++R.correct_splits;
            else if (dep && L.split_attr < 0) ++R.missing_splits;
            else if (dep) ++R.wrong_attr_splits;
            else if (L.split_attr >= 0) ++R.needless_splits;
        }
        R.requests = mem.requests;
        R.memory = mem.size();
    } else if (j.variant == "relevancia_fija") {
        for (const auto& kv : fixed_mem) R.memory += kv.second.size();
    }
    if (j.variant == "red_reentrenada") { Rng rr(j.seed + 5); R.ilum_relevance = net.relevance(rr)[4]; }
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return R;
}

double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
std::string pct(const std::vector<double>& v) {
    const double m = mean(v);
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    std::ostringstream o;
    o << std::fixed << std::setprecision(0) << 100 * m << " ± " << 100 * (v.size() > 1 ? std::sqrt(s / (v.size() - 1)) : 0);
    return o.str();
}
std::string detect_str(const std::vector<long>& v) {
    std::vector<long> ok;
    int never = 0;
    for (long x : v) { if (x < 0) ++never; else ok.push_back(x); }
    std::ostringstream o;
    if (ok.empty()) o << "nunca";
    else { std::sort(ok.begin(), ok.end()); o << ok[ok.size() / 2]; }
    if (never) o << " (" << never << " de " << v.size() << " nunca)";
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/regulator_bench";
    int seeds = 10, threads = std::max(1u, std::thread::hardware_concurrency());
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a); return argv[++i]; };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--help" || a == "-h") { std::cout << "Uso: drhen_regulator_bench [--out DIR] [--seeds N] [--threads T]\n"; return 0; }
            else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1 || threads < 1) throw std::invalid_argument("--seeds y --threads deben ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }
    std::filesystem::create_directories(out);
    const std::vector<std::string> scenarios = {"A_global", "B_contextual", "C_interaccion", "D_sensor"};
    const std::vector<std::string> variants = {"red_congelada", "relevancia_fija", "red_reentrenada", "division", "division_compartida", "division_activa"};
    std::vector<Job> jobs;
    for (const auto& s : scenarios) for (const auto& v : variants) for (int k = 1; k <= seeds; ++k) jobs.push_back({s, v, static_cast<std::uint64_t>(k)});
    std::vector<Result> res(jobs.size());
    std::atomic<std::size_t> nx{0};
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
                const std::size_t i = nx++;
                if (i >= jobs.size()) return;
                res[i] = run(jobs[i]);
                std::lock_guard<std::mutex> g(io);
                std::cout << "[" << i + 1 << "/" << jobs.size() << "] " << res[i].job.scenario << " " << res[i].job.variant << " s" << res[i].job.seed
                          << ": " << std::fixed << std::setprecision(0) << 100 * res[i].acc << " % (cambiadas " << 100 * res[i].acc_changed << " %)" << std::endl;
            }
        });
    for (auto& t : ts) t.join();

    std::ofstream csv(out + "/results.csv");
    csv << "scenario,variant,seed,acc,acc_changed,acc_unchanged,detect,correct_splits,missing_splits,wrong_attr_splits,needless_splits,requests,memory,ilum_relevance\n";
    for (const auto& r : res)
        csv << r.job.scenario << ',' << r.job.variant << ',' << r.job.seed << ',' << r.acc << ',' << r.acc_changed << ',' << r.acc_unchanged << ',' << r.detect
            << ',' << r.correct_splits << ',' << r.missing_splits << ',' << r.wrong_attr_splits << ',' << r.needless_splits << ',' << r.requests << ','
            << r.memory << ',' << r.ilum_relevance << '\n';

    std::ofstream md(out + "/summary.md");
    md << "# Regulador contextual v8.7 — descubrir que un atributo empezó a importar\n\n";
    md << "Semillas: " << seeds << ". Flujo de " << kStream << " observaciones con " << 100 * kNoise << " % de ruido aleatorio; evaluación cada " << kEvalEvery
       << " sobre todas las situaciones conocidas × 4 iluminaciones. «Detecta» = observaciones del flujo hasta 90 % en las situaciones cambiadas "
          "(las peticiones activas no cuentan como flujo, se informan aparte). Situaciones posibles: 96 (2 lugares × 6 colores × 8 formas).\n\n";
    const std::map<std::string, std::string> desc = {
        {"A_global", "A. La iluminación importa en todas partes (96 situaciones dependen)"},
        {"B_contextual", "B. Importa solo en el castillo (48 situaciones dependen)"},
        {"C_interaccion", "C. Importa solo en el castillo y para un color (8 situaciones dependen)"},
        {"D_sensor", "D. Nada cambia; las observaciones con posición 3 mienten siempre igual (0 situaciones dependen)"}};
    for (const auto& sc : scenarios) {
        md << "## " << desc.at(sc) << "\n\n| Variante | Acierto | Cambiadas | Sin cambio | Detecta | Divisiones correctas / faltantes / por atributo equivocado / innecesarias | Peticiones | Memoria |\n|---|---|---|---|---|---|---|---|\n";
        for (const auto& v : variants) {
            std::vector<const Result*> rs;
            for (const auto& r : res) if (r.job.scenario == sc && r.job.variant == v) rs.push_back(&r);
            auto col = [&](auto f) { std::vector<double> o; for (auto r : rs) o.push_back(f(*r)); return o; };
            std::vector<long> det;
            for (auto r : rs) det.push_back(r->detect);
            md << "| " << v << " | " << pct(col([](const Result& r) { return r.acc; })) << " % | "
               << (sc == "D_sensor" ? std::string("—") : pct(col([](const Result& r) { return r.acc_changed; })) + " %") << " | "
               << pct(col([](const Result& r) { return r.acc_unchanged; })) << " % | " << (sc == "D_sensor" ? std::string("—") : detect_str(det)) << " | ";
            if (v.rfind("division", 0) == 0)
                md << std::fixed << std::setprecision(1) << mean(col([](const Result& r) { return double(r.correct_splits); })) << " / "
                   << mean(col([](const Result& r) { return double(r.missing_splits); })) << " / " << mean(col([](const Result& r) { return double(r.wrong_attr_splits); }))
                   << " / " << mean(col([](const Result& r) { return double(r.needless_splits); })) << " | " << std::setprecision(0)
                   << mean(col([](const Result& r) { return double(r.requests); })) << " | " << mean(col([](const Result& r) { return double(r.memory); })) << " |\n";
            else if (v == "red_reentrenada")
                md << "relevancia de iluminación tras reentrenar: " << pct(col([](const Result& r) { return r.ilum_relevance; })) << " % | — | pesos |\n";
            else md << "— | — | " << (v == "relevancia_fija" ? std::to_string(kStream) : std::string("pesos")) << " |\n";
        }
        for (const auto& v : variants) {
            if (v.rfind("division", 0) != 0) continue;
            std::array<double, kAttrs> cnt{};
            for (const auto& r : res) if (r.job.scenario == sc && r.job.variant == v) for (int a = 0; a < kAttrs; ++a) cnt[a] += r.split_attr_count[a];
            md << "\n`" << v << "` divide por: ";
            for (int a = 3; a < kAttrs; ++a) md << kAttrName[a] << " " << std::fixed << std::setprecision(1) << cnt[a] / seeds << (a < kAttrs - 1 ? ", " : "");
            md << " (situaciones por semilla).";
        }
        md << "\n\n";
    }
    md << "«Divisiones»: al final, por situación: correcta = depende de la iluminación y se dividió por iluminación; faltante = depende y no se dividió; "
          "equivocada = depende pero se dividió por otro atributo; innecesaria = no depende y se dividió. Medias por semilla.\n";
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    md << "\nTiempo total: " << std::fixed << std::setprecision(1) << total << " s en " << threads << " hilos.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
