// drhen_seq_bench (v8.2): batería secuencial corregida.
//  - Presupuesto contado en DECISIONES con contexto completo (una ventana = una decisión).
//  - Modos: sup_ultima (pérdida solo en la última posición), sup_todas (todas las posiciones de la ventana),
//           refuerzo (REINFORCE con recompensa ±1 en la última posición, como las SNN del paso 6).
//  - Arquitecturas con el mismo número aproximado de parámetros: MLP de ventana, GRU, TinyGPT.
//  - Cada semilla usa corpus propios (entrenamiento y tres evaluaciones) y una inicialización propia.
//  - La tasa de aprendizaje se calibra antes, en corpus distintos de los de evaluación.
#include "drhen/tf/corpus.hpp"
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
#include <numeric>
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

constexpr int kV = 27;
constexpr std::size_t kTrainLen = 36000, kEvalLen = 12000, kEvalPositions = 3000;

struct Job {
    std::string arch, mode;
    int k = 2;
    long budget = 6000;
    std::uint64_t seed = 1;
    double lr = 3e-3;
    bool calibration = false;
};

struct Metric { double acc = 0, bits = 0, acc_flag = 0; long n = 0, nflag = 0; };
struct Result {
    Job job;
    std::size_t params = 0;
    double seconds = 0;
    long skipped = 0;
    Metric misma, comp, otra;
};

// ---------------- tamaños igualados ----------------
Config tf_cfg(int k, std::uint64_t seed) { return Config{kV, 32, 4, 2, 128, k, seed}; }
std::size_t target_params(int k) { return TinyGPT<float>(tf_cfg(k, 1)).parameter_count(); }
SeqConfig gru_cfg(int k, std::uint64_t seed) {
    const std::size_t target = target_params(k);
    int best = 8;
    for (int h = 8; h < 400; ++h) {
        const std::size_t E = 32, H = h;
        const std::size_t p = kV * E + 3 * (E * H + H * H + H) + H + H * kV + kV;
        if (p > target) break;
        best = h;
    }
    return SeqConfig{kV, 32, best, k, seed};
}
SeqConfig mlp_cfg(int k, std::uint64_t seed) {
    const std::size_t target = target_params(k), E = 16;
    const std::size_t fixed = (kV + 1) * E + kV, per = static_cast<std::size_t>(k) * E + 1 + kV;
    return SeqConfig{kV, static_cast<int>(E), static_cast<int>((target - fixed) / per), k, seed};
}

// ---------------- n-grama con retroceso (referencia) ----------------
struct NGram {
    int k;
    std::vector<std::map<std::string, std::array<int, kV>>> tabs;
    NGram(const std::vector<std::uint8_t>& c, int k_) : k(k_), tabs(k_ + 1) {
        for (int len = 0; len <= k; ++len)
            for (std::size_t q = len; q < c.size(); ++q) tabs[len][std::string(c.begin() + (q - len), c.begin() + q)][c[q]]++;
    }
    int predict(const std::vector<std::uint8_t>& c, std::size_t q) const {
        for (int len = k; len >= 0; --len) {
            auto it = tabs[len].find(std::string(c.begin() + (q - len), c.begin() + q));
            if (it != tabs[len].end()) return static_cast<int>(std::max_element(it->second.begin(), it->second.end()) - it->second.begin());
        }
        return 0;
    }
};

std::vector<std::size_t> eval_positions(std::size_t len, int k) {
    std::vector<std::size_t> v;
    const std::size_t span = len - k;
    const std::size_t step = std::max<std::size_t>(1, span / kEvalPositions);
    for (std::size_t q = k; q < len; q += step) v.push_back(q);
    return v;
}

Metric eval_ngram(const NGram& g, const Corpus& c, int k) {
    Metric m;
    for (auto q : eval_positions(c.sym.size(), k)) {
        const bool ok = g.predict(c.sym, q) == c.sym[q];
        m.acc += ok; ++m.n;
        if (c.flag[q]) { m.acc_flag += ok; ++m.nflag; }
    }
    if (m.n) m.acc /= m.n;
    if (m.nflag) m.acc_flag /= m.nflag;
    return m;
}

template <class M> Metric evaluate(M& model, const Corpus& c, int k) {
    Metric m;
    const auto pos = eval_positions(c.sym.size(), k);
    const int B = 128;
    for (std::size_t i = 0; i < pos.size(); i += B) {
        const int b = static_cast<int>(std::min<std::size_t>(B, pos.size() - i));
        std::vector<int> x(static_cast<std::size_t>(b) * k);
        for (int j = 0; j < b; ++j)
            for (int t = 0; t < k; ++t) x[static_cast<std::size_t>(j) * k + t] = c.sym[pos[i + j] - k + t];
        model.forward(x.data(), nullptr, b, k);
        const auto& p = model.probs();
        for (int j = 0; j < b; ++j) {
            const auto* row = &p[(static_cast<std::size_t>(j) * k + (k - 1)) * kV];
            const int best = static_cast<int>(std::max_element(row, row + kV) - row);
            const std::size_t q = pos[i + j];
            const bool ok = best == c.sym[q];
            m.acc += ok;
            m.bits -= std::log2(std::max(static_cast<double>(row[c.sym[q]]), 1e-12));
            ++m.n;
            if (c.flag[q]) { m.acc_flag += ok; ++m.nflag; }
        }
    }
    if (m.n) { m.acc /= m.n; m.bits /= m.n; }
    if (m.nflag) m.acc_flag /= m.nflag;
    return m;
}

struct Data {
    Corpus train, misma, comp, otra;
};

template <class M> Result train_eval(M& model, const Job& j, const Data& d) {
    Result R;
    R.job = j;
    R.params = model.parameter_count();
    AdamW<float> opt;
    Rng rng(j.seed * 104729 + static_cast<std::uint64_t>(j.k) * 31 + (j.mode == "refuerzo" ? 7 : 0));
    const int k = j.k, B = 32;
    const long steps = std::max<long>(1, (j.budget + B - 1) / B);
    const long warm = std::max<long>(1, std::min<long>(50, steps / 10));
    std::vector<int> x(B * k), y(B * k), a(B * k, 0);
    std::vector<std::uint8_t> mlast(B * k, 0), mall(B * k, 1), mpos(B * k), mneg(B * k);
    for (int b = 0; b < B; ++b) mlast[b * k + k - 1] = 1;
    const auto& c = d.train.sym;
    double baseline = 0;
    bool base_init = false;
    std::vector<float> acc_grad;
    const auto t0 = std::chrono::steady_clock::now();
    for (long it = 0; it < steps; ++it) {
        for (int b = 0; b < B; ++b) {
            const std::size_t p = rng.below(static_cast<std::uint32_t>(c.size() - k - 1));
            for (int t = 0; t < k; ++t) { x[b * k + t] = c[p + t]; y[b * k + t] = c[p + t + 1]; }
        }
        const double prog = it < warm ? double(it + 1) / warm : double(it - warm) / std::max<long>(1, steps - warm);
        opt.lr = it < warm ? j.lr * prog : j.lr * (0.1 + 0.9 * 0.5 * (1 + std::cos(3.141592653589793 * prog)));
        model.zero_grad();
        if (j.mode == "sup_ultima") {
            model.forward(x.data(), y.data(), B, k, mlast.data());
            model.backward();
        } else if (j.mode == "sup_todas") {
            model.forward(x.data(), y.data(), B, k, mall.data());
            model.backward();
        } else {  // refuerzo: muestrear acción en la última posición, recompensa ±1, REINFORCE con línea base
            model.forward(x.data(), nullptr, B, k);
            const auto& p = model.probs();
            int npos = 0, nneg = 0;
            double rsum = 0;
            std::fill(mpos.begin(), mpos.end(), 0);
            std::fill(mneg.begin(), mneg.end(), 0);
            for (int b = 0; b < B; ++b) {
                const auto* row = &p[(static_cast<std::size_t>(b) * k + k - 1) * kV];
                double u = rng.uniform(), acc = 0;
                int act = kV - 1;
                for (int v = 0; v < kV; ++v) { acc += row[v]; if (u < acc) { act = v; break; } }
                a[b * k + k - 1] = act;
                const bool ok = act == y[b * k + k - 1];
                rsum += ok ? 1.0 : -1.0;
                if (ok) { mpos[b * k + k - 1] = 1; ++npos; } else { mneg[b * k + k - 1] = 1; ++nneg; }
            }
            if (!base_init) { baseline = rsum / B; base_init = true; }
            const double A1 = 1.0 - baseline, A2 = -1.0 - baseline;
            acc_grad.assign(model.grads().size(), 0.0F);
            if (npos) {
                model.forward(x.data(), a.data(), B, k, mpos.data());
                model.backward();
                const float s = static_cast<float>(A1 * npos / B);
                for (std::size_t i = 0; i < acc_grad.size(); ++i) acc_grad[i] += model.grads()[i] * s;
                model.zero_grad();
            }
            if (nneg) {
                model.forward(x.data(), a.data(), B, k, mneg.data());
                model.backward();
                const float s = static_cast<float>(A2 * nneg / B);
                for (std::size_t i = 0; i < acc_grad.size(); ++i) acc_grad[i] += model.grads()[i] * s;
            }
            model.grads() = acc_grad;
            baseline = 0.9 * baseline + 0.1 * (rsum / B);
        }
        opt.step(model);
    }
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    R.skipped = opt.skipped();
    R.misma = evaluate(model, d.misma, k);
    if (!j.calibration) {
        R.comp = evaluate(model, d.comp, k);
        R.otra = evaluate(model, d.otra, k);
    }
    return R;
}

Result run_job(const Job& j, const Data& d) {
    if (j.arch == "tinygpt") { TinyGPT<float> m(tf_cfg(j.k, j.seed)); return train_eval(m, j, d); }
    if (j.arch == "gru") { GRULM<float> m(gru_cfg(j.k, j.seed)); return train_eval(m, j, d); }
    MLPLM<float> m(mlp_cfg(j.k, j.seed));
    return train_eval(m, j, d);
}

Data make_data(std::uint64_t seed) {
    return Data{make_corpus(CorpusKind::Entreno, seed, kTrainLen), make_corpus(CorpusKind::Misma, seed, kEvalLen),
                make_corpus(CorpusKind::Composicional, seed, kEvalLen), make_corpus(CorpusKind::Otra, seed, kEvalLen)};
}

std::vector<Result> run_all(std::vector<Job> jobs, std::map<std::uint64_t, Data>& data, int threads, bool verbose) {
    std::vector<Result> out(jobs.size());
    std::atomic<std::size_t> next{0};
    std::mutex io;
    auto worker = [&]() {
#ifdef DRHEN_HAS_FTZ
        // Desnormales a cero: un entrenamiento inestable puede producir valores diminutos que en x86 cuestan ~100x.
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
        for (;;) {
            const std::size_t i = next++;
            if (i >= jobs.size()) return;
            out[i] = run_job(jobs[i], data.at(jobs[i].seed));
            if (!verbose) {
                std::lock_guard<std::mutex> g(io);
                std::cout << "  calibración " << jobs[i].arch << " k=" << jobs[i].k << " lr=" << jobs[i].lr << ": bits "
                          << out[i].misma.bits << " (" << out[i].seconds << " s)" << std::endl;
            } else {
                std::lock_guard<std::mutex> g(io);
                const auto& r = out[i];
                std::cout << std::fixed << std::setprecision(1) << "[" << (i + 1) << "/" << jobs.size() << "] " << r.job.arch << " "
                          << r.job.mode << " k=" << r.job.k << " pres=" << r.job.budget << " s" << r.job.seed << ": misma "
                          << 100 * r.misma.acc << " %, comp " << 100 * r.comp.acc_flag << " %, otra " << 100 * r.otra.acc << " % ("
                          << r.seconds << " s)" << std::endl;
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
    return out;
}

// ---------------- estadística ----------------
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
    o << std::fixed << std::setprecision(1) << 100 * s.m << " ± " << 100 * s.sd;
    return o.str();
}
std::string num(const std::vector<double>& v, int p) {
    const auto s = ms(v);
    std::ostringstream o;
    o << std::fixed << std::setprecision(p) << s.m << " ± " << s.sd;
    return o.str();
}
// IC 95 % por bootstrap de la media de diferencias pareadas.
std::array<double, 3> boot(const std::vector<double>& d) {
    if (d.empty()) return {NAN, NAN, NAN};
    Rng r(12345);
    std::vector<double> bs;
    for (int i = 0; i < 4000; ++i) {
        double s = 0;
        for (std::size_t j = 0; j < d.size(); ++j) s += d[r.below(static_cast<std::uint32_t>(d.size()))];
        bs.push_back(s / d.size());
    }
    std::sort(bs.begin(), bs.end());
    return {ms(d).m, bs[100], bs[3899]};
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/seq_bench";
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
            else if (a == "--help" || a == "-h") {
                std::cout << "Uso: drhen_seq_bench [--out DIR] [--seeds N] [--threads T] [--rapido]\n";
                return 0;
            } else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1 || threads < 1) throw std::invalid_argument("--seeds y --threads deben ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }

    const std::vector<std::string> archs = {"mlp", "gru", "tinygpt"};
    const std::vector<std::string> modes = {"sup_ultima", "sup_todas", "refuerzo"};
    const std::vector<int> ks = {2, 16};
    const std::vector<long> budgets = rapido ? std::vector<long>{2000, 10000} : std::vector<long>{6000, 50000};
    const std::vector<double> lr_grid = {1e-3, 3e-3, 1e-2, 3e-2};
    if (rapido) seeds = std::min(seeds, 2);
    std::filesystem::create_directories(out);
    const auto T0 = std::chrono::steady_clock::now();

    // ---- calibración de la tasa de aprendizaje (corpus de entrenamiento 1001, validación 2001; nunca se evalúa con ellos) ----
    std::map<std::uint64_t, Data> data;
    {
        Data cal = make_data(1001);
        cal.misma = make_corpus(CorpusKind::Misma, 2001, kEvalLen);
        data.emplace(1001, cal);
    }
    std::map<std::pair<std::string, int>, double> lr;
    std::ofstream calcsv(out + "/calibracion.csv");
    calcsv << "arch,k,lr,acc_val,bits_val\n";
    {
        std::vector<Job> cj;
        for (const auto& a : archs)
            for (int k : ks)
                for (double l : lr_grid) cj.push_back({a, "sup_ultima", k, budgets.back(), 1001, l, true});
        std::cout << "Calibrando tasa de aprendizaje (" << cj.size() << " corridas)...\n";
        const auto cr = run_all(cj, data, threads, false);
        std::map<std::pair<std::string, int>, double> best_bits;
        for (const auto& r : cr) {
            calcsv << r.job.arch << ',' << r.job.k << ',' << r.job.lr << ',' << r.misma.acc << ',' << r.misma.bits << '\n';
            const auto key = std::make_pair(r.job.arch, r.job.k);
            if (!best_bits.count(key) || r.misma.bits < best_bits[key]) { best_bits[key] = r.misma.bits; lr[key] = r.job.lr; }
        }
        for (const auto& [key, l] : lr) std::cout << "  " << key.first << " k=" << key.second << ": lr " << l << "\n";
    }

    // ---- batería principal ----
    for (int s = 1; s <= seeds; ++s) data.emplace(s, make_data(s));
    std::vector<Job> jobs;
    for (int k : ks)
        for (long b : budgets)
            for (const auto& a : archs)
                for (const auto& m : modes)
                    for (int s = 1; s <= seeds; ++s) jobs.push_back({a, m, k, b, static_cast<std::uint64_t>(s), lr[{a, k}], false});
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job& x, const Job& y) { return x.k * x.budget > y.k * y.budget; });
    std::cout << "Batería: " << jobs.size() << " corridas en " << threads << " hilos\n";
    const auto res = run_all(jobs, data, threads, true);

    // referencias por semilla
    std::map<std::pair<int, int>, std::array<Metric, 3>> ref;  // (k, seed)
    std::map<std::pair<int, int>, double> constant;
    for (int k : ks)
        for (int s = 1; s <= seeds; ++s) {
            const auto& d = data.at(s);
            NGram g(d.train.sym, k);
            ref[{k, s}] = {eval_ngram(g, d.misma, k), eval_ngram(g, d.comp, k), eval_ngram(g, d.otra, k)};
            std::array<int, kV> cnt{};
            for (auto v : d.train.sym) cnt[v]++;
            const int mode = static_cast<int>(std::max_element(cnt.begin(), cnt.end()) - cnt.begin());
            double hit = 0;
            const auto pos = eval_positions(d.misma.sym.size(), k);
            for (auto q : pos) hit += d.misma.sym[q] == mode;
            constant[{k, s}] = hit / pos.size();
        }

    std::ofstream csv(out + "/results.csv");
    csv << "arch,mode,context,budget_decisions,seed,lr,params,seconds,skipped,acc_misma,bits_misma,acc_misma_verbo_objeto,"
           "acc_comp_todas,acc_comp_par_reservado,acc_otra,bits_otra\n";
    for (const auto& r : res)
        csv << r.job.arch << ',' << r.job.mode << ',' << r.job.k << ',' << r.job.budget << ',' << r.job.seed << ',' << r.job.lr << ','
            << r.params << ',' << r.seconds << ',' << r.skipped << ',' << r.misma.acc << ',' << r.misma.bits << ',' << r.misma.acc_flag
            << ',' << r.comp.acc << ',' << r.comp.acc_flag << ',' << r.otra.acc << ',' << r.otra.bits << '\n';

    auto pick = [&](const std::string& a, const std::string& m, int k, long b) {
        std::vector<const Result*> v;
        for (const auto& r : res)
            if (r.job.arch == a && r.job.mode == m && r.job.k == k && r.job.budget == b) v.push_back(&r);
        std::sort(v.begin(), v.end(), [](auto x, auto y) { return x->job.seed < y->job.seed; });
        return v;
    };
    auto col = [](const std::vector<const Result*>& v, auto f) { std::vector<double> o; for (auto r : v) o.push_back(f(*r)); return o; };
    auto diff_line = [&](std::ofstream& md, const std::string& label, const std::vector<const Result*>& A,
                         const std::vector<const Result*>& B, auto f) {
        std::vector<double> d;
        for (std::size_t i = 0; i < std::min(A.size(), B.size()); ++i) d.push_back(f(*A[i]) - f(*B[i]));
        const auto b = boot(d);
        md << "| " << label << " | " << std::showpos << std::fixed << std::setprecision(1) << 100 * b[0] << " | [" << 100 * b[1] << ", "
           << 100 * b[2] << "]" << std::noshowpos << " | "
           << (b[1] > 0 ? "primero mejor" : b[2] < 0 ? "primero peor" : "sin diferencia demostrable") << " |\n";
    };
    const auto f_misma = [](const Result& r) { return r.misma.acc; };

    std::ofstream md(out + "/summary.md");
    md << "# Batería secuencial v8.2 — MLP, GRU y TinyGPT con supervisión comparable\n\n";
    md << "Semillas: " << seeds << " (cada una con corpus propios de entrenamiento y evaluación, e inicialización propia). "
          "Presupuesto = decisiones con contexto completo (una ventana = una decisión). Lote 32. Evaluación sobre "
       << kEvalPositions << " posiciones por corpus.\n\n";
    md << "Corpus: **misma** = misma gramática, frases nuevas; **composicional** = frases con pares sujeto-verbo o verbo-objeto que "
          "nunca aparecen en entrenamiento (acierto medido en los caracteres de la palabra del par); **otra** = otra gramática con "
          "otras palabras (transferencia, se espera bajo).\n\n";
    md << "Modos: `sup_ultima` = entropía cruzada solo en la última posición; `sup_todas` = en todas las posiciones de la ventana "
          "(más señal por ventana con contextos cortos); `refuerzo` = REINFORCE con recompensa ±1 y línea base (la señal de las SNN del paso 6).\n\n";
    md << "## Tamaños (parámetros) y tasa de aprendizaje calibrada\n\n| Arquitectura | k=2 | k=16 | lr k=2 | lr k=16 |\n|---|---|---|---|---|\n";
    for (const auto& a : archs) {
        auto p2 = pick(a, "sup_ultima", 2, budgets[0]), p16 = pick(a, "sup_ultima", 16, budgets[0]);
        md << "| " << a << " | " << (p2.empty() ? 0 : p2[0]->params) << " | " << (p16.empty() ? 0 : p16[0]->params) << " | "
           << lr[{a, 2}] << " | " << lr[{a, 16}] << " |\n";
    }
    md << "\nCalibración: mejor bits de validación con `sup_ultima` y presupuesto " << budgets.back()
       << " en corpus 1001/2001 (detalle en `calibracion.csv`). La misma lr se usa en todos los modos y presupuestos.\n\n";

    for (int k : ks)
        for (long b : budgets) {
            md << "## Contexto " << k << ", " << b << " decisiones\n\n";
            md << "| Arquitectura | Modo | Misma: acierto | bits | Misma: verbo/objeto | Composicional: par reservado | Otra gramática | s/corrida |\n"
                  "|---|---|---|---|---|---|---|---|\n";
            for (const auto& m : modes)
                for (const auto& a : archs) {
                    const auto v = pick(a, m, k, b);
                    md << "| " << a << " | " << m << " | " << pct(col(v, f_misma)) << " % | "
                       << num(col(v, [](const Result& r) { return r.misma.bits; }), 2) << " | "
                       << pct(col(v, [](const Result& r) { return r.misma.acc_flag; })) << " % | "
                       << pct(col(v, [](const Result& r) { return r.comp.acc_flag; })) << " % | "
                       << pct(col(v, [](const Result& r) { return r.otra.acc; })) << " % | "
                       << num(col(v, [](const Result& r) { return r.seconds; }), 1) << " |\n";
                }
            std::vector<double> nm, nf, nc, no, cs;
            for (int s = 1; s <= seeds; ++s) {
                const auto& r = ref[{k, s}];
                nm.push_back(r[0].acc); nf.push_back(r[0].acc_flag); nc.push_back(r[1].acc_flag); no.push_back(r[2].acc);
                cs.push_back(constant[{k, s}]);
            }
            md << "| n-grama con retroceso | (tabla del corpus de entrenamiento) | " << pct(nm) << " % | — | " << pct(nf) << " % | " << pct(nc)
               << " % | " << pct(no) << " % | — |\n";
            md << "| Constante (símbolo más frecuente) | — | " << pct(cs) << " % | — | — | — | — | — |\n\n";

            md << "Diferencias pareadas en acierto «misma» (puntos porcentuales, IC 95 % por bootstrap sobre semillas):\n\n"
                  "| Comparación | Diferencia | IC 95 % | Lectura |\n|---|---|---|---|\n";
            for (const auto& m : modes) {
                diff_line(md, "GRU − MLP (" + m + ")", pick("gru", m, k, b), pick("mlp", m, k, b), f_misma);
                diff_line(md, "TinyGPT − MLP (" + m + ")", pick("tinygpt", m, k, b), pick("mlp", m, k, b), f_misma);
                diff_line(md, "TinyGPT − GRU (" + m + ")", pick("tinygpt", m, k, b), pick("gru", m, k, b), f_misma);
            }
            for (const auto& a : archs) {
                diff_line(md, a + ": sup_ultima − refuerzo", pick(a, "sup_ultima", k, b), pick(a, "refuerzo", k, b), f_misma);
                diff_line(md, a + ": sup_todas − sup_ultima", pick(a, "sup_todas", k, b), pick(a, "sup_ultima", k, b), f_misma);
            }
            if (k > 2)
                for (const auto& a : archs)
                    for (const std::string m : {"sup_ultima", "sup_todas"}) {
                        // Misma lista en ambos lados: la diferencia por semilla es comp − misma; se resta 0 del segundo.
                        const auto v = pick(a, m, k, b);
                        std::vector<double> d;
                        for (auto r : v) d.push_back(r->comp.acc_flag - r->misma.acc_flag);
                        const auto bb = boot(d);
                        md << "| " << a << " (" << m << "): composicional − misma (verbo/objeto) | " << std::showpos << std::fixed
                           << std::setprecision(1) << 100 * bb[0] << " | [" << 100 * bb[1] << ", " << 100 * bb[2] << "]" << std::noshowpos
                           << " | " << (bb[2] < 0 ? "penalización demostrable" : bb[1] > 0 ? "mejora" : "sin diferencia demostrable") << " |\n";
                    }
            md << "\n";
        }
    long skipped = 0;
    for (const auto& r : res) skipped += r.skipped;
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    md << "Pasos saltados por gradiente no finito: " << skipped << ". Tiempo total: " << std::fixed << std::setprecision(1) << total
       << " s en " << threads << " hilos. Detalle en `results.csv`.\n";
    std::cout << "Resumen en " << out << "/summary.md (" << total << " s)\n";
    return 0;
}
