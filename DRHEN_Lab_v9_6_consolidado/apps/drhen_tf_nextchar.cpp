// drhen_tf_nextchar: control transformer para la tarea nextchar del laboratorio SNN (archivado).
// Mismo corpus sintético (27 símbolos). Entrenamiento supervisado con entropía cruzada.
#include "drhen/lab/tasks.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using drhen::tf::AdamW;
using drhen::tf::Config;
using drhen::tf::Rng;
using drhen::tf::TinyGPT;

namespace {

constexpr int kV = 27;

struct RunSpec {
    std::string name;
    int context = 2;
    long budget = 6000;  // nº de predicciones vistas en entrenamiento
    int d = 48, layers = 2, heads = 4, ff = 192;
    double lr = 3e-3;
    int batch = 32;
};

struct EvalResult { double acc = 0, bits = 0; long n = 0; };
struct RunResult {
    RunSpec spec;
    std::uint64_t seed = 0;
    std::size_t params = 0;
    long steps = 0, skipped = 0;
    double seconds = 0, final_loss = 0;
    EvalResult in_sample, held_out;
    double macs_per_decision = 0;
};

// Techo de consulta por contexto (n-grama exacto). En muestra: tabla de todo el corpus.
// Fuera de muestra: tabla del 90 % inicial, evaluada en el 10 % final con retroceso a contextos más cortos.
struct Lookup { double acc_in = 0, bits_in = 0, acc_out = 0, bits_out = 0; };

Lookup lookup_ceiling(const std::vector<std::uint8_t>& c, int k, std::size_t split) {
    using Row = std::array<double, kV>;
    auto key = [&](std::size_t q, int len) { return std::string(c.begin() + (q - len), c.begin() + q); };
    Lookup L;
    {
        std::map<std::string, Row> t;
        for (std::size_t q = k; q < c.size(); ++q) t[key(q, k)][c[q]] += 1;
        double hits = 0, bits = 0, n = 0;
        for (auto& [_, r] : t) {
            const double s = std::accumulate(r.begin(), r.end(), 0.0);
            hits += *std::max_element(r.begin(), r.end());
            for (double x : r) if (x > 0) bits -= x * std::log2(x / s);
            n += s;
        }
        L.acc_in = hits / n; L.bits_in = bits / n;
    }
    std::vector<std::map<std::string, Row>> tabs(k + 1);
    for (int len = 0; len <= k; ++len)
        for (std::size_t q = len; q < split; ++q) tabs[len][key(q, len)][c[q]] += 1;
    double hits = 0, bits = 0, n = 0;
    for (std::size_t q = split + k; q < c.size(); ++q) {
        for (int len = k; len >= 0; --len) {
            auto it = tabs[len].find(key(q, len));
            if (it == tabs[len].end()) continue;
            const Row& r = it->second;
            const double s = std::accumulate(r.begin(), r.end(), 0.0);
            const int best = static_cast<int>(std::max_element(r.begin(), r.end()) - r.begin());
            hits += best == c[q];
            const double p = (r[c[q]] + 0.01) / (s + 0.01 * kV);  // suavizado mínimo para no dar bits infinitos
            bits -= std::log2(p);
            n += 1;
            break;
        }
    }
    L.acc_out = hits / n; L.bits_out = bits / n;
    return L;
}

EvalResult evaluate(TinyGPT<float>& m, const std::vector<std::uint8_t>& c, std::size_t first, std::size_t last, int k) {
    EvalResult r;
    const int B = 256;
    std::vector<int> x;
    std::vector<int> y;
    std::vector<std::uint8_t> mask;
    std::vector<std::size_t> qs;
    auto flush = [&]() {
        if (qs.empty()) return;
        const int b = static_cast<int>(qs.size());
        m.forward(x.data(), nullptr, b, k);
        const auto& p = m.probs();
        for (int i = 0; i < b; ++i) {
            const float* row = &p[(static_cast<std::size_t>(i) * k + (k - 1)) * kV];
            const int best = static_cast<int>(std::max_element(row, row + kV) - row);
            const int tgt = c[qs[i]];
            r.acc += best == tgt;
            r.bits -= std::log2(std::max(row[tgt], 1e-12F));
            ++r.n;
        }
        x.clear(); qs.clear();
    };
    for (std::size_t q = first; q < last; ++q) {
        for (int j = 0; j < k; ++j) x.push_back(c[q - k + j]);
        qs.push_back(q);
        if (static_cast<int>(qs.size()) == B) flush();
    }
    flush();
    if (r.n) { r.acc /= r.n; r.bits /= r.n; }
    return r;
}

double macs_per_decision(const RunSpec& s) {
    // Generación con caché KV, contexto completo k: proyecciones + atención + MLP por capa, más la salida.
    const double D = s.d, F = s.ff, k = s.context;
    return s.layers * (4 * D * D + 2 * D * F + 2 * k * D) + D * kV;
}

RunResult run(const RunSpec& s, std::uint64_t seed, const std::vector<std::uint8_t>& c, std::size_t split,
              std::ofstream& curves) {
    RunResult R;
    R.spec = s; R.seed = seed;
    Config cfg{kV, s.d, s.heads, s.layers, s.ff, s.context, seed};
    TinyGPT<float> m(cfg);
    R.params = m.parameter_count();
    AdamW<float> opt;
    Rng rng(seed * 7919 + 13);
    const int k = s.context, B = s.batch;
    const long steps = std::max<long>(1, (s.budget + static_cast<long>(B) * k - 1) / (static_cast<long>(B) * k));
    const long warm = std::max<long>(1, std::min<long>(50, steps / 10));
    std::vector<int> x(B * k), y(B * k);
    const auto t0 = std::chrono::steady_clock::now();
    double ema = 0;
    const long log_every = std::max<long>(1, steps / 25);
    for (long it = 0; it < steps; ++it) {
        for (int b = 0; b < B; ++b) {
            const std::size_t p = rng.below(static_cast<std::uint32_t>(split - k - 1));
            for (int j = 0; j < k; ++j) { x[b * k + j] = c[p + j]; y[b * k + j] = c[p + j + 1]; }
        }
        const double prog = it < warm ? double(it + 1) / warm : double(it - warm) / std::max<long>(1, steps - warm);
        opt.lr = it < warm ? s.lr * prog : s.lr * (0.1 + 0.9 * 0.5 * (1 + std::cos(3.141592653589793 * prog)));
        m.zero_grad();
        const float loss = m.forward(x.data(), y.data(), B, k);
        m.backward();
        opt.step(m);
        ema = it == 0 ? loss : 0.95 * ema + 0.05 * loss;
        if (it % log_every == 0 || it == steps - 1)
            curves << s.name << ',' << seed << ',' << it << ',' << (it + 1) * static_cast<long>(B) * k << ',' << loss << ','
                   << ema << '\n';
    }
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    R.steps = steps; R.skipped = opt.skipped(); R.final_loss = ema;
    R.in_sample = evaluate(m, c, k, c.size(), k);
    R.held_out = evaluate(m, c, split + k, c.size(), k);
    R.macs_per_decision = macs_per_decision(s);
    return R;
}

std::vector<RunSpec> suite() {
    std::vector<RunSpec> v;
    v.push_back({"k2_igual_presupuesto", 2, 6000, 48, 2, 4, 192});
    v.push_back({"k2_igual_presupuesto_pequeno", 2, 6000, 16, 1, 2, 64});
    v.push_back({"k2_convergido", 2, 200000, 48, 2, 4, 192});
    v.push_back({"k3_convergido", 3, 200000, 48, 2, 4, 192});
    v.push_back({"k16_convergido", 16, 200000, 48, 2, 4, 192});
    return v;
}

struct MS { double m = 0, sd = 0; };
MS stats(const std::vector<double>& v) {
    MS r;
    for (double x : v) r.m += x;
    r.m /= v.size();
    for (double x : v) r.sd += (x - r.m) * (x - r.m);
    r.sd = v.size() > 1 ? std::sqrt(r.sd / (v.size() - 1)) : 0;
    return r;
}
std::string pm(const std::vector<double>& v, double scale, int prec, const char* unit = "") {
    const auto s = stats(v);
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << s.m * scale << unit << " ± " << s.sd * scale;
    return o.str();
}

void usage() {
    std::cout << "Uso: drhen_tf_nextchar [--out DIR] [--seeds N] [--seed-start S] [--rapido]\n"
                 "       [--context K --budget P --d D --layers L --heads H --ff F --lr LR --batch B]\n"
                 "Sin --context ejecuta la batería estándar (5 configuraciones).\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/tf_nextchar";
    int seeds = 5;
    std::uint64_t seed_start = 1;
    bool single = false, rapido = false;
    RunSpec one{"personalizado"};
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a);
                return argv[++i];
            };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--seed-start") seed_start = std::stoull(next());
            else if (a == "--rapido") rapido = true;
            else if (a == "--context") { one.context = std::stoi(next()); single = true; }
            else if (a == "--budget") one.budget = std::stol(next());
            else if (a == "--d") one.d = std::stoi(next());
            else if (a == "--layers") one.layers = std::stoi(next());
            else if (a == "--heads") one.heads = std::stoi(next());
            else if (a == "--ff") one.ff = std::stoi(next());
            else if (a == "--lr") one.lr = std::stod(next());
            else if (a == "--batch") one.batch = std::stoi(next());
            else if (a == "--help" || a == "-h") { usage(); return 0; }
            else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1) throw std::invalid_argument("--seeds debe ser >= 1");
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        usage();
        return 2;
    }
    auto specs = single ? std::vector<RunSpec>{one} : suite();
    if (rapido) { for (auto& s : specs) s.budget = std::min(s.budget, 20000L); seeds = std::min(seeds, 2); }

    const auto& c = drhen::lab::nextchar_corpus();
    const std::size_t split = c.size() * 9 / 10;
    std::filesystem::create_directories(out);
    std::ofstream curves(out + "/curves.csv"), csv(out + "/results.csv");
    curves << "config,seed,step,predictions_seen,loss,loss_ema\n";
    csv << "config,seed,context,budget,d_model,layers,heads,d_ff,params,steps,skipped_steps,seconds,final_loss_ema,"
           "acc_in_sample,bits_in_sample,acc_held_out,bits_held_out,macs_per_decision\n";

    std::map<int, Lookup> ceilings;
    std::vector<RunResult> all;
    const auto T0 = std::chrono::steady_clock::now();
    for (const auto& s : specs) {
        if (!ceilings.count(s.context)) ceilings[s.context] = lookup_ceiling(c, s.context, split);
        for (int i = 0; i < seeds; ++i) {
            const auto R = run(s, seed_start + i, c, split, curves);
            all.push_back(R);
            csv << s.name << ',' << R.seed << ',' << s.context << ',' << s.budget << ',' << s.d << ',' << s.layers << ','
                << s.heads << ',' << s.ff << ',' << R.params << ',' << R.steps << ',' << R.skipped << ',' << R.seconds << ','
                << R.final_loss << ',' << R.in_sample.acc << ',' << R.in_sample.bits << ',' << R.held_out.acc << ','
                << R.held_out.bits << ',' << R.macs_per_decision << '\n';
            std::cout << std::fixed << std::setprecision(1) << s.name << " semilla " << R.seed << ": en muestra "
                      << 100 * R.in_sample.acc << " %, fuera de muestra " << 100 * R.held_out.acc << " %, "
                      << std::setprecision(2) << R.held_out.bits << " bits, " << R.seconds << " s\n";
        }
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();

    std::ofstream md(out + "/summary.md");
    md << "# Control transformer para `nextchar` (TinyGPT, CPU)\n\n";
    md << "Corpus sintético del laboratorio SNN (" << c.size() << " símbolos, 27 clases). Entrenamiento con el 90 % inicial; "
          "«fuera de muestra» = 10 % final nunca visto. «En muestra» recorre todo el corpus, como la evaluación SNN del paso 6. "
          "Semillas: " << seeds << " (" << seed_start << "–" << seed_start + seeds - 1 << "). Media ± desviación estándar.\n\n";
    md << "## Techos de referencia (consulta exacta por contexto)\n\n| Contexto | En muestra: acierto | bits | Fuera de muestra: acierto | bits |\n|---|---|---|---|---|\n";
    for (const auto& [k, L] : ceilings)
        md << "| " << k << " | " << std::fixed << std::setprecision(1) << 100 * L.acc_in << " % | " << std::setprecision(3)
           << L.bits_in << " | " << std::setprecision(1) << 100 * L.acc_out << " % | " << std::setprecision(3) << L.bits_out << " |\n";
    md << "\nCon contextos largos la consulta exacta en muestra memoriza el corpus (techo engañoso); el valor útil es el de fuera de muestra.\n\n";
    md << "## Resultados\n\n| Configuración | Ctx | Predicciones vistas | Parámetros | En muestra | Fuera de muestra | bits (fuera) | MAC/decisión | s/semilla |\n|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& s : specs) {
        std::vector<double> ai, ao, bo, sec;
        std::size_t params = 0;
        double macs = 0;
        long skipped = 0;
        for (const auto& R : all)
            if (R.spec.name == s.name) {
                ai.push_back(R.in_sample.acc); ao.push_back(R.held_out.acc); bo.push_back(R.held_out.bits);
                sec.push_back(R.seconds); params = R.params; macs = R.macs_per_decision; skipped += R.skipped;
            }
        md << "| `" << s.name << "` | " << s.context << " | " << s.budget << " | " << params << " | " << pm(ai, 100, 1, " %")
           << " | " << pm(ao, 100, 1, " %") << " | " << pm(bo, 1, 3) << " | " << static_cast<long>(macs) << " | "
           << pm(sec, 1, 1) << " |\n";
        if (skipped) md << "\n> Aviso: " << skipped << " pasos saltados por gradiente no finito en `" << s.name << "`.\n";
    }
    md << "\n## Comparación con el laboratorio SNN archivado (paso 6, `reports/arch_lab_step6`)\n\n"
          "Contexto 2, 6000 episodios, evaluación en muestra, 5 semillas. **Diferencia importante:** allí cada episodio daba solo "
          "una recompensa ±1 (aprendizaje por refuerzo); aquí cada ejemplo da el símbolo correcto (entropía cruzada). "
          "Mismo número de ejemplos, mucha más información por ejemplo.\n\n"
          "| Arquitectura | Eval en muestra | Operaciones/decisión | Parámetros o sinapsis |\n|---|---|---|---|\n"
          "| Mejor política constante | 21.2 % | — | — |\n"
          "| `ann_counts` (MLP, refuerzo) | 37.6 % ± 3.3 | 2646 MAC | 2792 |\n"
          "| `eprop_symmetric` (SNN) | 33.6 % ± 4.3 | 47595 eventos | 14066 |\n"
          "| `stab_all` (SNN) | 27.4 % ± 10.6 | 47643 eventos | 14066 |\n\n";
    md << "Tiempo total: " << std::fixed << std::setprecision(1) << total << " s (un hilo, CPU). Detalle en `results.csv` y `curves.csv`.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
