// Paso 2 de la rama SSM: SSM selectivo frente a TinyGPT y GRU con parámetros casi iguales y el mismo presupuesto de pasos.
//
// Tareas:
//   charlm  : modelado de caracteres (corpus Entreno, evaluación en Misma y Composicional), ventanas de 32.
//   copy-d  : copiar 8 símbolos tras un retardo de d tokens de ruido. Evaluación con decodificación greedy libre
//             (sin teacher forcing), así el modelo no puede usar sus propias respuestas previas como pista.
//
// Mismo protocolo para las tres arquitecturas: mismo número de pasos, lote, programa de tasa de aprendizaje
// (calentamiento lineal + coseno) y AdamW por defecto. La tasa NO se afina por arquitectura: es una limitación.
#include "drhen/hyena/hyena_lm.hpp"
#include "drhen/ssm/ssm_lm.hpp"
#include "drhen/tf/corpus.hpp"
#include "drhen/tf/models.hpp"
#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <functional>
#include <tuple>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace drhen;

namespace {

constexpr int kCharV = 27;
constexpr int kCharW = 32;
constexpr int kCharBatch = 32;
constexpr int kCopyV = 12;  // 0 sin uso, 1..10 símbolos y ruido, 11 separador
constexpr int kCopyM = 8;
constexpr int kCopyBatchDefault = 16;
int g_copy_batch = kCopyBatchDefault;
constexpr int kCopyEval = 200;
constexpr std::size_t kTrainLen = 36000, kEvalLen = 12000;

enum class Arch { Tiny, Ssm, Gru, Hyena };
const char* arch_name(Arch a) { return a == Arch::Tiny ? "TinyGPT" : a == Arch::Ssm ? "SSM" : a == Arch::Hyena ? "Hyena" : "GRU"; }

struct Row {
    std::string task;
    Arch arch;
    std::uint64_t seed = 0;
    std::size_t params = 0;
    double seconds = 0;
    long skipped = 0;
    double m1 = 0, m2 = 0, m3 = 0, m4 = 0;  // charlm: m3 = bits Composicional solo en flag 1 (combinaciones nuevas), m4 = solo flag 0  // charlm: bits en Misma y Composicional. copy: exactitud por símbolo y por secuencia.
};

// ---------------- tamaños igualados ----------------
std::size_t tiny_count(int V, int maxseq) {
    return tf::TinyGPT<float>(tf::Config{V, 32, 4, 2, 128, maxseq, 1}).parameter_count();
}

tf::Config tiny_cfg(int V, int maxseq, std::uint64_t seed) { return tf::Config{V, 32, 4, 2, 128, maxseq, seed}; }

double g_ssm_budget = 1.0;  // multiplicador del presupuesto de parámetros (1.0 = igualar a TinyGPT)
double g_lr = 3e-3;
double g_warm = 0.1, g_minf = 0.1;     // fracción de calentamiento y tasa mínima relativa
double g_emb_std = 1.0; bool g_out_rescale = false;
int g_checkpoint_stride = 0, g_ssd_chunk_size = 0;
int g_batch_threads = 1;
int g_temporal_scale_init = 0;
std::string g_tag = "base";
long g_probe = 0;                       // cada cuántos pasos medir exactitud de copia durante el entrenamiento (0 = no)
std::vector<std::tuple<std::string, std::uint64_t, long, double>> g_curve;  // etiqueta, semilla, paso, exactitud

ssm::LMConfig ssm_cfg(int V, std::size_t target0, std::uint64_t seed) {
    const double target = double(target0) * g_ssm_budget;
    ssm::LMConfig best;
    double bestd = std::numeric_limits<double>::max();
    for (int layers : {2, 3, 4, 5, 6})
        for (int dm : {32, 40, 48, 64})
            for (int heads : {4, 8})
                for (int hd : {4, 8})
                    for (int N : {4, 6, 8, 12, 16, 24, 32, 48, 64}) {
                        ssm::LMConfig c;
                        c.emb_std = g_emb_std; c.out_rescale = g_out_rescale;
                        c.checkpoint_stride = g_checkpoint_stride; c.ssd_chunk_size = g_ssd_chunk_size;
                        c.batch_threads = g_batch_threads; c.temporal_scale_init = g_temporal_scale_init; c.vocab = V; c.d_model = dm; c.layers = layers; c.heads = heads; c.head_dim = hd; c.state = N; c.conv = 3; c.seed = seed;
                        const double p = double(ssm::SSMLM<float>(c).parameter_count());
                        const double d = std::abs(p - target);
                        // desempate: preferir la forma del paso 2 (d=32, 4 cabezas, P=8) si empata en cercanía (<0.5 %)
                        const bool close = d < bestd * 0.995;
                        if (close) { bestd = d; best = c; }
                    }
    return best;
}

int g_hy_order = 2, g_hy_width = 0;  // width 0 = elegir en la rejilla
double g_hy_freq = 6.0, g_hy_slow = 0.005;
hyena::LMConfig hyena_cfg(int V, std::size_t target, std::uint64_t seed) {
    hyena::LMConfig best;
    double bestd = std::numeric_limits<double>::max();
    for (int layers : {2, 3, 4, 5})
        for (int dm : {24, 32, 40, 48, 64})
            for (int wf : {8, 16, 32}) {
                if (g_hy_width && wf != g_hy_width) continue;
                hyena::LMConfig c;
                c.vocab = V; c.d_model = dm; c.layers = layers; c.order = g_hy_order; c.filter_width = wf;
                c.filter_freq = g_hy_freq; c.decay_slow = g_hy_slow; c.seed = seed;
                const double d = std::abs(double(hyena::HyenaLM<float>(c).parameter_count()) - double(target));
                if (d < bestd * 0.995) { bestd = d; best = c; }
            }
    return best;
}

tf::SeqConfig gru_cfg(int V, std::size_t target, std::uint64_t seed) {
    tf::SeqConfig best{V, 32, 8, 1, seed};
    std::size_t bestd = std::numeric_limits<std::size_t>::max();
    for (int h = 8; h < 400; ++h) {
        tf::SeqConfig c{V, 32, h, 1, seed};
        const std::size_t p = tf::GRULM<float>(c).parameter_count();
        const std::size_t d = p > target ? p - target : target - p;
        if (d < bestd) { bestd = d; best = c; }
        if (p > target) break;
    }
    return best;
}

// ---------------- entrenamiento común ----------------
struct Schedule {
    long steps;
    double lr;
    double at(long it) const {
        const long warm = std::max<long>(1, long(steps * g_warm));
        const double prog = it < warm ? double(it + 1) / warm : double(it - warm) / std::max<long>(1, steps - warm);
        return it < warm ? lr * prog : lr * (g_minf + (1 - g_minf) * 0.5 * (1 + std::cos(3.141592653589793 * prog)));
    }
};

// sample(x, y, mask) llena los buffers de un lote de B x W.
template <class M, class Sample>
long train(M& model, const Schedule& sch, int Bn, int W, Sample sample, std::function<void(long)> hook = nullptr) {
    tf::AdamW<float> opt;
    std::vector<int> x(std::size_t(Bn) * W), y(std::size_t(Bn) * W);
    std::vector<std::uint8_t> mask(std::size_t(Bn) * W, 1);
    for (long it = 0; it < sch.steps; ++it) {
        sample(x, y, mask);
        opt.lr = sch.at(it);
        model.zero_grad();
        model.forward(x.data(), y.data(), Bn, W, mask.data());
        model.backward();
        opt.step(model);
        if (hook && g_probe > 0 && ((it + 1) % g_probe == 0)) hook(it + 1);
    }
    return opt.skipped();
}

// ---------------- charlm ----------------
// Pérdida en bits restringida a posiciones con flag objetivo (-1 = todas, 0 = flag 0, 1 = flag 1). Ponderada por número de tokens.
double bits_on(auto& model, const tf::Corpus& c, int want = -1) {
    const int W = kCharW, Bn = 64;
    const std::size_t windows = (c.sym.size() - 1) / W;
    double total = 0, count = 0;
    std::vector<int> x, y;
    std::vector<std::uint8_t> mk;
    for (std::size_t w0 = 0; w0 < windows; w0 += Bn) {
        const int b = static_cast<int>(std::min<std::size_t>(Bn, windows - w0));
        x.assign(std::size_t(b) * W, 0);
        y.assign(std::size_t(b) * W, 0);
        mk.assign(std::size_t(b) * W, 0);
        double nsel = 0;
        for (int j = 0; j < b; ++j)
            for (int t = 0; t < W; ++t) {
                const std::size_t p = (w0 + j) * W + t;
                x[std::size_t(j) * W + t] = c.sym[p];
                y[std::size_t(j) * W + t] = c.sym[p + 1];
                const int f = c.flag[p + 1];
                const bool sel = want < 0 || f == want;
                mk[std::size_t(j) * W + t] = sel ? 1 : 0;
                nsel += sel;
            }
        if (nsel == 0) continue;
        total += double(model.forward(x.data(), y.data(), b, W, mk.data())) * nsel;
        count += nsel;
    }
    return total / count / std::log(2.0);
}

template <class M>
Row run_char(M& model, Arch a, std::uint64_t seed, long steps) {
    Row r;
    r.task = "charlm";
    r.arch = a;
    r.seed = seed;
    r.params = model.parameter_count();
    const auto train_c = tf::make_corpus(tf::CorpusKind::Entreno, seed, kTrainLen);
    const auto misma = tf::make_corpus(tf::CorpusKind::Misma, seed, kEvalLen);
    const auto comp = tf::make_corpus(tf::CorpusKind::Composicional, seed, kEvalLen);
    drhen::tf::Rng rng(seed * 104729 + 17);
    const auto t0 = std::chrono::steady_clock::now();
    r.skipped = train(model, Schedule{steps, g_lr}, kCharBatch, kCharW,
                      [&](std::vector<int>& x, std::vector<int>& y, std::vector<std::uint8_t>&) {
                          for (int b = 0; b < kCharBatch; ++b) {
                              const std::size_t p = rng.below(static_cast<std::uint32_t>(train_c.sym.size() - kCharW - 1));
                              for (int t = 0; t < kCharW; ++t) {
                                  x[std::size_t(b) * kCharW + t] = train_c.sym[p + t];
                                  y[std::size_t(b) * kCharW + t] = train_c.sym[p + t + 1];
                              }
                          }
                      });
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.m1 = bits_on(model, misma);
    r.m2 = bits_on(model, comp);
    r.m3 = bits_on(model, comp, 1);
    r.m4 = bits_on(model, comp, 0);
    return r;
}

// ---------------- copy con retardo ----------------
// Secuencia de entrenamiento: s (8) + ruido (d) + SEP + s. Se predicen solo los 8 símbolos finales.
int copy_len(int d) { return kCopyM + d + 1 + kCopyM; }

template <class M>
std::pair<double, double> eval_copy(M& model, std::uint64_t seed, int d, int E) {
    const int sep = kCopyV - 1;
    // Evaluación: decodificación greedy libre sobre ejemplos nuevos (semilla de evaluación distinta).
    drhen::tf::Rng ev(seed * 1000003 + std::uint64_t(d) * 97 + 999);
    const int P = kCopyM + d + 1;
    std::vector<std::vector<int>> s_true(E, std::vector<int>(kCopyM));
    std::vector<std::vector<int>> seq(E);
    for (int e = 0; e < E; ++e) {
        for (auto& v : s_true[e]) v = 1 + int(ev.below(10));
        seq[e] = s_true[e];
        for (int i = 0; i < d; ++i) seq[e].push_back(1 + int(ev.below(10)));
        seq[e].push_back(sep);
    }
    for (int step = 0; step < kCopyM; ++step) {
        const int len = P + step;
        std::vector<int> flat(std::size_t(E) * len);
        for (int e = 0; e < E; ++e) std::copy(seq[e].begin(), seq[e].end(), flat.begin() + std::size_t(e) * len);
        model.forward(flat.data(), nullptr, E, len);
        const auto& pr = model.probs();
        for (int e = 0; e < E; ++e) {
            const auto* row = &pr[(std::size_t(e) * len + len - 1) * kCopyV];
            const int best = int(std::max_element(row, row + kCopyV) - row);
            seq[e].push_back(best);
        }
    }
    double ok_sym = 0, ok_seq = 0;
    for (int e = 0; e < E; ++e) {
        int good = 0;
        for (int i = 0; i < kCopyM; ++i) good += seq[e][P + i] == s_true[e][i];
        ok_sym += good;
        ok_seq += good == kCopyM;
    }
    return {ok_sym, ok_seq};
}

template <class M>
Row run_copy(M& model, Arch a, std::uint64_t seed, int d, long steps) {
    Row r;
    r.task = "copy-" + std::to_string(d);
    r.arch = a;
    r.seed = seed;
    r.params = model.parameter_count();
    const int L = copy_len(d) - 1;  // posiciones de entrada
    const int sep = kCopyV - 1;
    drhen::tf::Rng rng(seed * 7919 + std::uint64_t(d) * 31 + 5);
    const auto t0 = std::chrono::steady_clock::now();
    r.skipped = train(model, Schedule{steps, g_lr}, g_copy_batch, L,
                      [&](std::vector<int>& x, std::vector<int>& y, std::vector<std::uint8_t>& mask) {
                          for (int b = 0; b < g_copy_batch; ++b) {
                              std::vector<int> z;
                              z.reserve(copy_len(d));
                              std::vector<int> s(kCopyM);
                              for (auto& v : s) { v = 1 + int(rng.below(10)); }
                              z.insert(z.end(), s.begin(), s.end());
                              for (int i = 0; i < d; ++i) z.push_back(1 + int(rng.below(10)));
                              z.push_back(sep);
                              z.insert(z.end(), s.begin(), s.end());
                              for (int t = 0; t < L; ++t) {
                                  x[std::size_t(b) * L + t] = z[t];
                                  y[std::size_t(b) * L + t] = z[t + 1];
                                  mask[std::size_t(b) * L + t] = (t >= kCopyM + d) ? 1 : 0;
                              }
                          }
                      }, [&](long it) { g_curve.emplace_back(g_tag + "/" + arch_name(a), seed, it,
                                                              eval_copy(model, seed + 555, d, 64).first / (64.0 * kCopyM)); });
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const auto ev0 = eval_copy(model, seed, d, kCopyEval);
    const double ok_sym = ev0.first, ok_seq = ev0.second; const int E = kCopyEval;
    r.m1 = ok_sym / (double(E) * kCopyM);
    r.m2 = ok_seq / E;
    return r;
}

// ---------------- despacho ----------------
Row dispatch_char(Arch a, std::uint64_t seed, long steps) {
    const std::size_t target = tiny_count(kCharV, kCharW);
    if (a == Arch::Tiny) { tf::TinyGPT<float> m(tiny_cfg(kCharV, kCharW, seed)); return run_char(m, a, seed, steps); }
    if (a == Arch::Ssm) { ssm::SSMLM<float> m(ssm_cfg(kCharV, target, seed)); return run_char(m, a, seed, steps); }
    if (a == Arch::Hyena) { hyena::HyenaLM<float> m(hyena_cfg(kCharV, target, seed)); return run_char(m, a, seed, steps); }
    tf::GRULM<float> m(gru_cfg(kCharV, target, seed));
    return run_char(m, a, seed, steps);
}

Row dispatch_copy(Arch a, std::uint64_t seed, int d, long steps) {
    const int L = copy_len(d) - 1;
    const std::size_t target = tiny_count(kCopyV, L);
    if (a == Arch::Tiny) { tf::TinyGPT<float> m(tiny_cfg(kCopyV, L, seed)); return run_copy(m, a, seed, d, steps); }
    if (a == Arch::Ssm) { ssm::SSMLM<float> m(ssm_cfg(kCopyV, target, seed)); return run_copy(m, a, seed, d, steps); }
    if (a == Arch::Hyena) { hyena::HyenaLM<float> m(hyena_cfg(kCopyV, target, seed)); return run_copy(m, a, seed, d, steps); }
    tf::GRULM<float> m(gru_cfg(kCopyV, target, seed));
    return run_copy(m, a, seed, d, steps);
}

// ---------------- estadística ----------------
struct MS { double m = 0, sd = 0; };
MS ms(const std::vector<double>& v) {
    MS r;
    if (v.empty()) return r;
    for (double x : v) r.m += x;
    r.m /= double(v.size());
    if (v.size() > 1) {
        for (double x : v) r.sd += (x - r.m) * (x - r.m);
        r.sd = std::sqrt(r.sd / double(v.size() - 1));
    }
    return r;
}

std::string fmt(MS s, int p) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(p) << s.m << " ± " << s.sd;
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "reports/ssm_bench";
    int seeds = 3;
    long steps = 2000;
    bool quick = false;
    std::vector<int> delays_arg;
    std::vector<Arch> archs_arg;
    bool do_char = true, do_copy = true;
    std::uint64_t seed0 = 1;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument("Falta valor para " + a); return argv[++i]; };
            if (a == "--out") out = next();
            else if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--steps") steps = std::stol(next());
            else if (a == "--seed-start") seed0 = std::stoull(next());
            else if (a == "--ssm-budget") g_ssm_budget = std::stod(next());
            else if (a == "--lr") g_lr = std::stod(next());
            else if (a == "--warm") g_warm = std::stod(next());
            else if (a == "--minf") g_minf = std::stod(next());
            else if (a == "--emb-std") g_emb_std = std::stod(next());
            else if (a == "--out-rescale") g_out_rescale = true;
            else if (a == "--checkpoint-stride") g_checkpoint_stride = std::stoi(next());
            else if (a == "--ssd-chunk") g_ssd_chunk_size = std::stoi(next());
            else if (a == "--batch-threads" || a == "--threads") g_batch_threads = std::stoi(next());
            else if (a == "--copy-batch") g_copy_batch = std::stoi(next());
            else if (a == "--ssm-temporal-scales") g_temporal_scale_init = 1;
            else if (a == "--ssm-temporal-scales-no-dr-attenuation") g_temporal_scale_init = 2;
            else if (a == "--tag") g_tag = next();
            else if (a == "--probe") g_probe = std::stol(next());
            else if (a == "--no-char") do_char = false;
            else if (a == "--no-copy") do_copy = false;
            else if (a == "--delays") { std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) delays_arg.push_back(std::stoi(t)); }
            else if (a == "--hy-order") g_hy_order = std::stoi(next());
            else if (a == "--hy-width") g_hy_width = std::stoi(next());
            else if (a == "--hy-freq") g_hy_freq = std::stod(next());
            else if (a == "--hy-slow") g_hy_slow = std::stod(next());
            else if (a == "--archs") { std::string s = next(); for (char ch : s) archs_arg.push_back(ch == 't' ? Arch::Tiny : ch == 's' ? Arch::Ssm : ch == 'h' ? Arch::Hyena : Arch::Gru); }
            else if (a == "--rapido") { quick = true; steps = 150; seeds = 1; }
            else if (a == "--help" || a == "-h") {
                std::cout << "Uso: drhen_ssm_bench_v2 [--out DIR] [--seeds N] [--steps N] [--delays 48] [--archs s] [--copy-batch N] [--ssm-temporal-scales | --ssm-temporal-scales-no-dr-attenuation]\n";
                return 0;
            } else throw std::invalid_argument("Opción desconocida: " + a);
        }
        if (seeds < 1 || steps < 1 || g_batch_threads < 1 || g_copy_batch < 1) throw std::invalid_argument("--seeds, --steps, --batch-threads y --copy-batch deben ser >= 1");
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }

    const std::vector<Arch> archs = archs_arg.empty() ? std::vector<Arch>{Arch::Tiny, Arch::Ssm, Arch::Gru} : archs_arg;
    const std::vector<int> delays = !delays_arg.empty() ? delays_arg : quick ? std::vector<int>{4, 16} : std::vector<int>{4, 16, 48};
    std::vector<Row> rows;
    const auto t_all = std::chrono::steady_clock::now();

    { auto c = ssm_cfg(kCopyV, tiny_count(kCopyV, copy_len(48) - 1), 1);
      std::cout << "SSM copy-48: capas " << c.layers << " d " << c.d_model << " cabezas " << c.heads << " P " << c.head_dim << " N " << c.state
                << " parámetros " << ssm::SSMLM<float>(c).parameter_count() << " (TinyGPT " << tiny_count(kCopyV, copy_len(48) - 1)
                << ", presupuesto x" << g_ssm_budget << ", lr " << g_lr
                << ", inicialización temporal " << (g_temporal_scale_init == 1 ? "multiescala + atenuación dr" : g_temporal_scale_init == 2 ? "multiescala sin atenuación dr" : "base") << ")\n"; }
    std::cout << "Pasos por corrida: " << steps << ", semillas: " << seeds << ", copy_batch: " << g_copy_batch << ", batch_threads: " << g_batch_threads << (quick ? " (modo rápido)" : "") << "\n";
    for (std::uint64_t seed = seed0; seed < seed0 + std::uint64_t(seeds); ++seed) {
        if (do_char) for (Arch a : archs) {
            std::cout << "charlm  " << arch_name(a) << " semilla " << seed << std::flush;
            rows.push_back(dispatch_char(a, seed, steps));
            std::cout << "  bits Misma " << std::fixed << std::setprecision(3) << rows.back().m1 << "  (" << rows.back().params << " parámetros, "
                      << std::setprecision(0) << rows.back().seconds << " s)\n";
        }
        if (do_copy) for (int d : delays)
            for (Arch a : archs) {
                std::cout << "copy-" << d << " " << arch_name(a) << " semilla " << seed << std::flush;
                rows.push_back(dispatch_copy(a, seed, d, steps));
                std::cout << "  exactitud por símbolo " << std::fixed << std::setprecision(3) << rows.back().m1
                          << ", por secuencia " << rows.back().m2 << "  (" << std::setprecision(0) << rows.back().seconds << " s)\n";
            }
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();

    // Tablas agregadas y diferencias pareadas (SSM - TinyGPT, GRU - TinyGPT) por semilla.
    std::map<std::string, std::map<Arch, std::vector<const Row*>>> by;
    for (const auto& r : rows) by[r.task][r.arch].push_back(&r);

    std::filesystem::create_directories(out);
    std::ofstream csv(out + "/results.csv", std::ios::binary);
    csv << "tarea,arquitectura,semilla,parametros,segundos,pasos_saltados,metrica1,metrica2,metrica3_nuevo,metrica4_conocido\n";
    for (const auto& r : rows)
        csv << r.task << "," << arch_name(r.arch) << "," << r.seed << "," << r.params << "," << std::setprecision(3) << r.seconds << ","
            << r.skipped << "," << std::setprecision(6) << r.m1 << "," << r.m2 << "," << r.m3 << "," << r.m4 << "\n";

    std::ostringstream md;
    md << "# Benchmark SSM frente a TinyGPT y GRU (paso 2, v9.1)\n\n";
    md << "Pasos por corrida: " << steps << ". Semillas: " << seeds << ". Batch copy: " << g_copy_batch << ". Tiempo total: " << std::fixed << std::setprecision(0) << total << " s.\n\n";
    md << "Inicialización temporal SSM: " << (g_temporal_scale_init == 1 ? "multiescala log-espaciada + atenuación dr" : g_temporal_scale_init == 2 ? "multiescala log-espaciada sin atenuación dr" : "base") << ".\n\n";
    md << "Tasa de aprendizaje fija (3e-3) para todas las arquitecturas, sin afinar. Parámetros igualados a TinyGPT en cada tarea.\n\n";
    md << "| Tarea | Arquitectura | Parámetros | Métrica 1 | Métrica 2 |\n|---|---|---|---|---|\n";
    for (const auto& [task, per] : by)
        for (Arch a : archs) {
            if (!per.count(a)) continue;
            const auto& v = per.at(a);
            std::vector<double> m1, m2;
            for (auto* r : v) { m1.push_back(r->m1); m2.push_back(r->m2); }
            md << "| " << task << " | " << arch_name(a) << " | " << v.front()->params << " | " << fmt(ms(m1), 3) << " | "
               << fmt(ms(m2), 3) << " |\n";
        }
    md << "\nMétrica 1: charlm = bits por carácter en Misma (menor es mejor); copy = exactitud por símbolo (mayor es mejor).\n";
    md << "Métrica 2: charlm = bits por carácter en Composicional (menor es mejor); copy = exactitud por secuencia completa (mayor es mejor).\n\n";

    md << "## Diferencias pareadas por semilla\n\n";
    md << "Diferencia = arquitectura - TinyGPT en la misma semilla. Con pocas semillas no hay intervalo de confianza fiable: se muestran los valores.\n\n";
    md << "| Tarea | Comparación | Métrica 1 (por semilla) | Métrica 2 (por semilla) |\n|---|---|---|---|\n";
    for (const auto& [task, per] : by)
        for (Arch a : {Arch::Ssm, Arch::Gru}) {
            if (!per.count(Arch::Tiny) || !per.count(a)) continue;
            const auto& base = per.at(Arch::Tiny);
            const auto& other = per.at(a);
            std::ostringstream s1, s2;
            s1 << std::fixed << std::setprecision(3);
            s2 << std::fixed << std::setprecision(3);
            for (std::size_t i = 0; i < base.size(); ++i) {
                s1 << (i ? ", " : "") << other[i]->m1 - base[i]->m1;
                s2 << (i ? ", " : "") << other[i]->m2 - base[i]->m2;
            }
            md << "| " << task << " | " << arch_name(a) << " - TinyGPT | " << s1.str() << " | " << s2.str() << " |\n";
        }

    if (!g_curve.empty()) {
        std::ofstream cv(out + "/curves.csv", std::ios::binary);
        cv << "etiqueta,semilla,paso,exactitud_simbolo\n";
        for (auto& [t, sd, st, ac] : g_curve) cv << t << "," << sd << "," << st << "," << ac << "\n";
    }
    std::ofstream(out + "/summary.md", std::ios::binary) << md.str();
    std::cout << "\n" << md.str() << "\nResultados en " << out << "/ (" << std::setprecision(0) << total << " s)\n";
    return 0;
}
