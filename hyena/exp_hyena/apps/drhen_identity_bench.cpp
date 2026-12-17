// drhen_identity_bench (v8.5): ¿puede la memoria reconocer que dos experiencias son la misma situación sin que
// nadie le dé la identidad?
//
// Cada situación tiene 6 atributos: lugar (2), color (8), forma (8) — relevantes — y material (4), iluminación (4),
// posición (4) — irrelevantes: cambian en cada observación sin afectar al resultado. Resultado: una de 16 palancas,
// regla factorizada por lugar (4·P_lugar[color] + Q_lugar[forma]).
//
// Fase 1: una red MLP aprende la regla antigua (colores 0-5, ambos lugares) y se congela.
// Fase 2: la regla del castillo cambia para 2 colores. Solo la MEMORIA recibe 3 observaciones de cada situación
//         cambiada (8 formas × 2 colores), cada una con atributos irrelevantes distintos. La red no se reentrena.
// Prueba (atributos irrelevantes nuevos):
//   cambiadas   — escenario A: hay que reconocer la situación pese a la apariencia distinta y usar la regla nueva
//   enganosas   — escenario B: mismos colores y formas pero en la cueva (no cambiaron): la memoria debe rechazar
//   desconocidas— escenario D: colores 6-7, nunca vistos: la memoria debe rechazar
//   sin_cambio  — castillo con otros colores: la memoria debe rechazar (la red ya sabe)
// Memorias: exacta (recibe la identidad: techo), cruda (atributos coincidentes, sin saber cuáles importan),
//           aprendida (capa oculta de la red congelada, similitud coseno),
//           relevancia (v8.5b: coincidencia de atributos ponderada por la relevancia que la red asigna a cada atributo),
//           hibrida (v8.5b: la representación aprendida propone candidatos con coseno ≥ 0,80; la relevancia decide).
// Cada una con un barrido de umbrales.
#include "drhen/tf/models.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#define DRHEN_HAS_FTZ 1
#endif

using namespace drhen::tf;

namespace {

int g_phase1_iters = 250;     // lotes de 32 en la fase 1
double g_weight_decay = 0.0;

constexpr int kAttrs = 6, kVocab = 30, kClasses = 16;
constexpr std::array<int, kAttrs> kCard = {2, 8, 8, 4, 4, 4};
constexpr std::array<int, kAttrs> kOff = {0, 2, 10, 18, 22, 26};  // desplazamiento de cada atributo en el vocabulario

using Sit = std::array<int, kAttrs>;  // lugar, color, forma, material, iluminación, posición

std::array<int, 8> balanced(Rng& r) {
    std::array<int, 8> v = {0, 0, 1, 1, 2, 2, 3, 3};
    for (int i = 7; i > 0; --i) std::swap(v[i], v[r.below(i + 1)]);
    return v;
}

struct World {
    std::array<int, 8> P[2]{}, Q[2]{}, Pnew{};
    int c1 = 0, c2 = 1;
    int label(const Sit& s, bool after) const {
        const int l = s[0], c = s[1], f = s[2];
        const int p = (after && l == 0) ? Pnew[c] : P[l][c];
        return 4 * p + Q[l][f];
    }
};

World make_world(std::uint64_t seed) {
    Rng r(seed * 911382323ULL + 17);
    World w;
    for (int l = 0; l < 2; ++l) { w.P[l] = balanced(r); w.Q[l] = balanced(r); }
    w.c1 = r.below(6);
    do w.c2 = r.below(6); while (w.c2 == w.c1);
    w.Pnew = w.P[0];
    for (int c : {w.c1, w.c2}) w.Pnew[c] = (w.P[0][c] + 1 + r.below(3)) % 4;
    return w;
}

Sit random_irrelevant(Sit s, Rng& r) {
    for (int a = 3; a < kAttrs; ++a) s[a] = r.below(kCard[a]);
    return s;
}

std::vector<int> tokens(const Sit& s) {
    std::vector<int> t(kAttrs);
    for (int a = 0; a < kAttrs; ++a) t[a] = kOff[a] + s[a];
    return t;
}

struct Query { Sit s; int type = 0; int label = 0; bool should_retrieve = false; };

// ---------------- memorias ----------------
struct Entry { Sit s; std::vector<float> emb; int label = 0; };

struct Retrieval { bool hit = false; int label = -1; };

// Devuelve, para cada consulta, la mejor puntuación y la etiqueta del recuerdo más parecido.
struct Scored { double score = -1e9; int label = -1; };

Scored exact_score(const std::vector<Entry>& mem, const Sit& q) {
    Scored best;
    for (const auto& e : mem)
        if (e.s[0] == q[0] && e.s[1] == q[1] && e.s[2] == q[2]) { best.score = 1; best.label = e.label; }
    return best;
}
Scored raw_score(const std::vector<Entry>& mem, const Sit& q) {
    Scored best;
    for (const auto& e : mem) {
        int m = 0;
        for (int a = 0; a < kAttrs; ++a) m += e.s[a] == q[a];
        if (m > best.score) { best.score = m; best.label = e.label; }
    }
    return best;
}
Scored learned_score(const std::vector<Entry>& mem, const std::vector<float>& q) {
    Scored best;
    double nq = 0;
    for (float x : q) nq += double(x) * x;
    nq = std::sqrt(std::max(nq, 1e-12));
    for (const auto& e : mem) {
        double d = 0, ne = 0;
        for (std::size_t i = 0; i < q.size(); ++i) { d += double(q[i]) * e.emb[i]; ne += double(e.emb[i]) * e.emb[i]; }
        const double c = d / (nq * std::sqrt(std::max(ne, 1e-12)));
        if (c > best.score) { best.score = c; best.label = e.label; }
    }
    return best;
}

// Coincidencia de atributos ponderada por relevancia (1 = coinciden todos los atributos que importan).
double weighted_match(const Sit& a, const Sit& b, const std::array<double, kAttrs>& w) {
    double s = 0, t = 0;
    for (int k = 0; k < kAttrs; ++k) { t += w[k]; s += w[k] * (a[k] == b[k]); }
    return t > 0 ? s / t : 0;
}
Scored relevance_score(const std::vector<Entry>& mem, const Sit& q, const std::array<double, kAttrs>& w) {
    Scored best;
    for (const auto& e : mem) {
        const double m = weighted_match(e.s, q, w);
        if (m > best.score) { best.score = m; best.label = e.label; }
    }
    return best;
}
// Híbrida: candidatos por coseno ≥ 0,80 en la representación aprendida; entre ellos, el de mayor coincidencia ponderada.
Scored hybrid_score(const std::vector<Entry>& mem, const Sit& q, const std::vector<float>& qe, const std::array<double, kAttrs>& w) {
    Scored best;
    double nq = 0;
    for (float x : qe) nq += double(x) * x;
    nq = std::sqrt(std::max(nq, 1e-12));
    for (const auto& e : mem) {
        double d = 0, ne = 0;
        for (std::size_t i = 0; i < qe.size(); ++i) { d += double(qe[i]) * e.emb[i]; ne += double(e.emb[i]) * e.emb[i]; }
        if (d / (nq * std::sqrt(std::max(ne, 1e-12))) < 0.80) continue;
        const double m = weighted_match(e.s, q, w);
        if (m > best.score) { best.score = m; best.label = e.label; }
    }
    return best;
}

struct Net {
    MLPLM<float> m;
    explicit Net(std::uint64_t seed) : m(SeqConfig{kVocab, 16, 96, kAttrs, seed}) {}
    // predicciones y representación (capa oculta en la última posición) para un lote de situaciones
    void run(const std::vector<Sit>& xs, std::vector<int>& pred, std::vector<std::vector<float>>& emb) {
        const int B = static_cast<int>(xs.size()), H = m.config().hidden;
        std::vector<int> x;
        for (const auto& s : xs) { auto t = tokens(s); x.insert(x.end(), t.begin(), t.end()); }
        m.forward(x.data(), nullptr, B, kAttrs);
        pred.assign(B, 0);
        emb.assign(B, std::vector<float>(H));
        const auto& p = m.probs();
        const auto& h = m.hidden();
        for (int i = 0; i < B; ++i) {
            const std::size_t row = static_cast<std::size_t>(i) * kAttrs + kAttrs - 1;
            const float* pr = &p[row * kVocab];
            pred[i] = static_cast<int>(std::max_element(pr, pr + kClasses) - pr);
            std::copy(&h[row * H], &h[row * H] + H, emb[i].begin());
        }
    }
};

struct ThresholdResult {
    // por tipo de consulta: fracción recuperada y fracción recuperada con la etiqueta correcta
    std::array<double, 4> retrieved{}, correct{};
    double system_known = 0;   // acierto del sistema (memoria si recupera; red si no) en cambiadas+engañosas+sin_cambio
    double coverage = 0, precision = 0;  // sobre todas las consultas
};

struct SeedResult {
    double net_train_acc = 0;
    std::array<double, 4> net_acc{};  // red sola por tipo (desconocidas: frente a la regla, sin sentido real)
    std::map<std::string, std::vector<ThresholdResult>> mem;  // por memoria, por umbral
    double ms_per_query_raw = 0, ms_per_query_learned = 0;
    std::size_t entries = 0;
    std::array<double, kAttrs> relevance{};
};

const std::vector<double> kRawThr = {3, 4, 5, 6};
const std::vector<double> kLearnThr = {0.80, 0.90, 0.95, 0.98, 0.99};
const std::vector<double> kRelThr = {0.70, 0.80, 0.90, 0.95, 0.99};

SeedResult run_seed(std::uint64_t seed) {
    SeedResult R;
    const World w = make_world(seed);
    Rng r(seed * 31337 + 5);
    Net net(seed);
    AdamW<float> opt;
    opt.lr = 0.01;
    opt.weight_decay = g_weight_decay;
    // Fase 1: regla antigua, colores 0-5, ambos lugares
    const int B = 32;
    std::vector<int> x(B * kAttrs), y(B * kAttrs, 0);
    std::vector<std::uint8_t> mask(B * kAttrs, 0);
    for (int i = 0; i < B; ++i) mask[i * kAttrs + kAttrs - 1] = 1;
    for (int it = 0; it < g_phase1_iters; ++it) {  // 250 lotes = 8000 ejemplos
        for (int i = 0; i < B; ++i) {
            Sit s = random_irrelevant({static_cast<int>(r.below(2)), static_cast<int>(r.below(6)), static_cast<int>(r.below(8)), 0, 0, 0}, r);
            auto t = tokens(s);
            std::copy(t.begin(), t.end(), x.begin() + i * kAttrs);
            y[i * kAttrs + kAttrs - 1] = w.label(s, false);
        }
        net.m.zero_grad();
        net.m.forward(x.data(), y.data(), B, kAttrs, mask.data());
        net.m.backward();
        opt.step(net.m);
    }
    // Relevancia de cada atributo según la red: fracción de predicciones que cambian al sustituir ese atributo por otro valor.
    {
        std::vector<Sit> base;
        for (int i = 0; i < 512; ++i)
            base.push_back(random_irrelevant({static_cast<int>(r.below(2)), static_cast<int>(r.below(6)), static_cast<int>(r.below(8)), 0, 0, 0}, r));
        std::vector<int> p0;
        std::vector<std::vector<float>> e0;
        net.run(base, p0, e0);
        for (int a = 0; a < kAttrs; ++a) {
            std::vector<Sit> alt = base;
            for (auto& s : alt) {
                int v;
                const int card = a == 1 ? 6 : kCard[a];  // los colores 6-7 no se usaron en la fase 1
                do v = r.below(card); while (v == s[a]);
                s[a] = v;
            }
            std::vector<int> p1;
            std::vector<std::vector<float>> e1;
            net.run(alt, p1, e1);
            double ch = 0;
            for (std::size_t i = 0; i < base.size(); ++i) ch += p0[i] != p1[i];
            R.relevance[a] = ch / base.size();
        }
    }
    // Fase 2: la memoria recibe 3 observaciones de cada situación cambiada (castillo, c1/c2, 8 formas)
    std::vector<Entry> mem;
    {
        std::vector<Sit> obs;
        for (int c : {w.c1, w.c2})
            for (int f = 0; f < 8; ++f)
                for (int k = 0; k < 3; ++k) obs.push_back(random_irrelevant({0, c, f, 0, 0, 0}, r));
        std::vector<int> pred;
        std::vector<std::vector<float>> emb;
        net.run(obs, pred, emb);
        for (std::size_t i = 0; i < obs.size(); ++i) mem.push_back({obs[i], emb[i], w.label(obs[i], true)});
    }
    R.entries = mem.size();
    // Consultas (irrelevantes nuevos)
    std::vector<Query> qs;
    for (int f = 0; f < 8; ++f)
        for (int k = 0; k < 4; ++k) {
            for (int c : {w.c1, w.c2}) {
                Sit a = random_irrelevant({0, c, f, 0, 0, 0}, r);
                qs.push_back({a, 0, w.label(a, true), true});
                Sit b = random_irrelevant({1, c, f, 0, 0, 0}, r);
                qs.push_back({b, 1, w.label(b, true), false});
            }
            for (int c : {6, 7}) {
                Sit d = random_irrelevant({static_cast<int>(r.below(2)), c, f, 0, 0, 0}, r);
                qs.push_back({d, 2, w.label(d, true), false});
            }
        }
    for (int c = 0; c < 6; ++c) {
        if (c == w.c1 || c == w.c2) continue;
        for (int f = 0; f < 8; ++f) {
            Sit s = random_irrelevant({0, c, f, 0, 0, 0}, r);
            qs.push_back({s, 3, w.label(s, true), false});
        }
    }
    std::vector<Sit> qsit;
    for (const auto& q : qs) qsit.push_back(q.s);
    std::vector<int> pred;
    std::vector<std::vector<float>> emb;
    net.run(qsit, pred, emb);
    // acierto de la red en la regla antigua (control de que aprendió)
    {
        std::vector<Sit> tr;
        for (int l = 0; l < 2; ++l) for (int c = 0; c < 6; ++c) for (int f = 0; f < 8; ++f) tr.push_back(random_irrelevant({l, c, f, 0, 0, 0}, r));
        std::vector<int> p2;
        std::vector<std::vector<float>> e2;
        net.run(tr, p2, e2);
        double ok = 0;
        for (std::size_t i = 0; i < tr.size(); ++i) ok += p2[i] == w.label(tr[i], false);
        R.net_train_acc = ok / tr.size();
    }
    std::array<int, 4> cnt{};
    for (std::size_t i = 0; i < qs.size(); ++i) { R.net_acc[qs[i].type] += pred[i] == qs[i].label; ++cnt[qs[i].type]; }
    for (int t = 0; t < 4; ++t) R.net_acc[t] /= std::max(1, cnt[t]);

    auto evaluate = [&](auto score_fn, const std::vector<double>& thrs, double* ms) {
        std::vector<Scored> sc(qs.size());
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < qs.size(); ++i) sc[i] = score_fn(i);
        if (ms) *ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / qs.size();
        std::vector<ThresholdResult> out;
        for (double th : thrs) {
            ThresholdResult T;
            double sys_ok = 0, sys_n = 0, answered = 0, ans_ok = 0;
            for (std::size_t i = 0; i < qs.size(); ++i) {
                const bool hit = sc[i].score >= th;
                const int t = qs[i].type;
                T.retrieved[t] += hit;
                T.correct[t] += hit && sc[i].label == qs[i].label;
                if (hit) { ++answered; ans_ok += sc[i].label == qs[i].label; }
                if (t != 2) { sys_ok += (hit ? sc[i].label : pred[i]) == qs[i].label; ++sys_n; }
            }
            for (int t = 0; t < 4; ++t) { T.retrieved[t] /= std::max(1, cnt[t]); T.correct[t] /= std::max(1, cnt[t]); }
            T.system_known = sys_ok / sys_n;
            T.coverage = answered / qs.size();
            T.precision = answered ? ans_ok / answered : 0;
            out.push_back(T);
        }
        return out;
    };
    R.mem["exacta"] = evaluate([&](std::size_t i) { return exact_score(mem, qs[i].s); }, {1.0}, nullptr);
    R.mem["cruda"] = evaluate([&](std::size_t i) { return raw_score(mem, qs[i].s); }, kRawThr, &R.ms_per_query_raw);
    R.mem["aprendida"] = evaluate([&](std::size_t i) { return learned_score(mem, emb[i]); }, kLearnThr, &R.ms_per_query_learned);
    R.mem["relevancia"] = evaluate([&](std::size_t i) { return relevance_score(mem, qs[i].s, R.relevance); }, kRelThr, nullptr);
    R.mem["hibrida"] = evaluate([&](std::size_t i) { return hybrid_score(mem, qs[i].s, emb[i], R.relevance); }, kRelThr, nullptr);
    return R;
}

double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
double sd(const std::vector<double>& v) {
    const double m = mean(v);
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return v.size() > 1 ? std::sqrt(s / (v.size() - 1)) : 0;
}
std::string pct(const std::vector<double>& v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(0) << 100 * mean(v) << " ± " << 100 * sd(v);
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
#ifdef DRHEN_HAS_FTZ
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    std::string out = "reports/identity_bench";
    int seeds = 10;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a); return argv[++i]; };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--fase1") g_phase1_iters = std::stoi(next());
            else if (a == "--wd") g_weight_decay = std::stod(next());
            else if (a == "--help" || a == "-h") { std::cout << "Uso: drhen_identity_bench [--out DIR] [--seeds N] [--fase1 LOTES] [--wd DECAY]\n"; return 0; }
            else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1) throw std::invalid_argument("--seeds debe ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }
    std::filesystem::create_directories(out);
    const auto T0 = std::chrono::steady_clock::now();
    std::vector<SeedResult> res;
    for (int s = 1; s <= seeds; ++s) {
        res.push_back(run_seed(static_cast<std::uint64_t>(s)));
        std::cout << "semilla " << s << ": red en regla antigua " << std::fixed << std::setprecision(0) << 100 * res.back().net_train_acc << " %" << std::endl;
    }
    // umbral elegido en semillas de calibración 1001-1003 por acierto del sistema (desempate: menos falsas asociaciones)
    std::map<std::string, int> chosen;
    {
        std::vector<SeedResult> cal;
        for (std::uint64_t s : {1001ULL, 1002ULL, 1003ULL}) cal.push_back(run_seed(s));
        for (const auto& [name, v] : cal[0].mem) {
            int best = 0;
            double bscore = -1;
            for (std::size_t t = 0; t < v.size(); ++t) {
                double sc = 0;
                for (const auto& c : cal) {
                    const auto& T = c.mem.at(name)[t];
                    sc += T.system_known - 0.5 * (T.retrieved[1] + T.retrieved[2] + T.retrieved[3]) / 3.0;
                }
                if (sc > bscore) { bscore = sc; best = static_cast<int>(t); }
            }
            chosen[name] = best;
        }
    }
    auto thr_label = [](const std::string& name, std::size_t t) {
        std::ostringstream o;
        if (name == "exacta") o << "identidad dada";
        else if (name == "cruda") o << "≥ " << kRawThr[t] << " de 6 atributos iguales";
        else if (name == "aprendida") o << "coseno ≥ " << std::setprecision(2) << std::fixed << kLearnThr[t];
        else o << "coincidencia ponderada ≥ " << std::setprecision(2) << std::fixed << kRelThr[t];
        return o.str();
    };

    std::ofstream csv(out + "/results.csv");
    csv << "seed,memory,threshold,retr_cambiadas,correct_cambiadas,retr_enganosas,retr_desconocidas,retr_sin_cambio,system_known,coverage,precision\n";
    for (std::size_t i = 0; i < res.size(); ++i)
        for (const auto& [name, v] : res[i].mem)
            for (std::size_t t = 0; t < v.size(); ++t) {
                const auto& T = v[t];
                csv << (i + 1) << ',' << name << ',' << thr_label(name, t) << ',' << T.retrieved[0] << ',' << T.correct[0] << ',' << T.retrieved[1]
                    << ',' << T.retrieved[2] << ',' << T.retrieved[3] << ',' << T.system_known << ',' << T.coverage << ',' << T.precision << '\n';
            }

    std::ofstream md(out + "/summary.md");
    md << "# Identidad de situaciones v8.5 — ¿reconoce la memoria «la misma situación» sin que se la den?\n\n";
    md << "Fase 1: " << g_phase1_iters << " lotes de 32, weight decay " << g_weight_decay << ". ";
    md << "Semillas: " << seeds << ". Red MLP (" << res[0].entries << " recuerdos en memoria por semilla: 16 situaciones cambiadas × 3 observaciones). "
          "Acierto de la red en la regla antigua tras la fase 1: " << pct([&] { std::vector<double> v; for (auto& r : res) v.push_back(r.net_train_acc); return v; }())
       << " %.\n\n";
    md << "Tipos de consulta (todas con atributos irrelevantes nuevos):\n\n"
          "- **cambiadas** (escenario A): situaciones guardadas en memoria con otra apariencia; hay que recuperarlas y responder con la regla nueva.\n"
          "- **engañosas** (escenario B): mismos colores y formas, pero en la cueva, donde la regla no cambió; la memoria debe rechazar.\n"
          "- **desconocidas** (escenario D): colores nunca vistos; la memoria debe rechazar.\n"
          "- **sin_cambio**: castillo con colores no cambiados; la memoria debe rechazar (la red ya sabe).\n\n";
    md << "## Red sola (sin memoria)\n\n| Cambiadas | Engañosas | Sin cambio |\n|---|---|---|\n";
    {
        std::array<std::vector<double>, 4> v;
        for (auto& r : res) for (int t = 0; t < 4; ++t) v[t].push_back(r.net_acc[t]);
        md << "| " << pct(v[0]) << " % | " << pct(v[1]) << " % | " << pct(v[3]) << " % |\n\n";
        md << "La red congelada sigue con la regla antigua: falla las cambiadas (salvo coincidencias) y acierta el resto.\n\n";
    }
    {
        const char* an[kAttrs] = {"lugar", "color", "forma", "material", "iluminación", "posición"};
        md << "## Relevancia que la red asigna a cada atributo\n\nFracción de predicciones que cambian al sustituir el atributo (media de semillas):\n\n| ";
        for (int a = 0; a < kAttrs; ++a) md << an[a] << " | ";
        md << "\n|";
        for (int a = 0; a < kAttrs; ++a) md << "---|";
        md << "\n| ";
        for (int a = 0; a < kAttrs; ++a) { std::vector<double> v; for (auto& rr : res) v.push_back(rr.relevance[a]); md << pct(v) << " % | "; }
        md << "\n\n";
    }
    md << "## Memorias, todos los umbrales\n\n"
          "| Memoria | Umbral | Recupera bien las cambiadas | Falsa asociación: engañosas | Falsa asociación: desconocidas | Falsa asociación: sin cambio | Acierto del sistema (conocidas) | Cobertura | Precisión al responder |\n"
          "|---|---|---|---|---|---|---|---|---|\n";
    for (const std::string name : {"exacta", "cruda", "aprendida", "relevancia", "hibrida"}) {
        const std::size_t nt = res[0].mem.at(name).size();
        for (std::size_t t = 0; t < nt; ++t) {
            auto col = [&](auto f) { std::vector<double> v; for (auto& r : res) v.push_back(f(r.mem.at(name)[t])); return v; };
            md << "| " << name << (static_cast<int>(t) == chosen[name] && name != "exacta" ? " **(elegido)**" : "") << " | " << thr_label(name, t) << " | "
               << pct(col([](const ThresholdResult& T) { return T.correct[0]; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.retrieved[1]; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.retrieved[2]; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.retrieved[3]; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.system_known; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.coverage; })) << " % | "
               << pct(col([](const ThresholdResult& T) { return T.precision; })) << " % |\n";
        }
    }
    md << "\n«(elegido)»: umbral escogido en semillas de calibración 1001-1003 (máximo acierto del sistema, penalizando falsas asociaciones), "
          "no en las de evaluación. Cobertura = fracción de todas las consultas en que la memoria responde; precisión = acierto cuando responde.\n\n";
    md << "Coste: " << res[0].entries << " recuerdos; búsqueda lineal ≈ " << std::fixed << std::setprecision(4)
       << mean([&] { std::vector<double> v; for (auto& r : res) v.push_back(r.ms_per_query_raw); return v; }()) << " ms/consulta (cruda) y "
       << mean([&] { std::vector<double> v; for (auto& r : res) v.push_back(r.ms_per_query_learned); return v; }()) << " ms/consulta (aprendida, sin contar el forward de la red).\n";
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    md << "\nTiempo total: " << std::setprecision(1) << total << " s.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
