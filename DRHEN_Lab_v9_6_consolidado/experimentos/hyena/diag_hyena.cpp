// [VERSIÓN EXPERIMENTAL HYENA] Experimento multietapa de cinco tareas; mismo protocolo que el del SSM (D.R.H.E.N., rama v9.5+).
//
// Cada semilla recorre las tareas en orden y, tras cada fase, evalúa las CINCO tareas (las ya aprendidas miden retención,
// las aún no vistas sirven de línea base). Los pesos se conservan entre fases y AdamW se reinicia en cada una.
//   T1 copy-48       : 8 símbolos, 48 de ruido, separador SEP_COPY,  salida = los 8 símbolos
//   T2 copy-128      : igual con 128 de ruido
//   T3 copia inversa : 8 símbolos, 48 de ruido, SEP_REV,  salida = los 8 símbolos en orden inverso
//   T4 asociación    : 4 pares clave->valor (claves distintas), 48 de ruido, SEP_ASSOC, luego 4 consultas (claves en orden
//                      aleatorio) cada una seguida de su valor; solo se puntúan los valores
//   T5 recuperación  : secuencia A (8), 16 de ruido, secuencia B (8), 16 de ruido, marcador (RECALL_A | RECALL_B), salida = A o B
// Cada tarea tiene su propio separador/marcador para que la regla sea identificable (con el mismo disparador T1 y T3
// serían contradictorias). Evaluación con forzado de profesor sobre las posiciones de salida (misma métrica en las 5 tareas).
#include "drhen/hyena/hyena_lm.hpp"
#include "drhen/ssm/ssm_lm.hpp"
#include <sstream>
#include "drhen/tf/models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace drhen;

constexpr int V = 16;
constexpr int SEP_COPY = 11, SEP_REV = 12, SEP_ASSOC = 13, RECALL_A = 14, RECALL_B = 15;
constexpr int NTASKS = 5;
const char* kTaskName[NTASKS] = {"copy-48", "copy-128", "copia-inversa", "asociacion", "recuperacion"};

struct Batch { int L = 0; std::vector<int> x, y; std::vector<std::uint8_t> m; int outs = 0; };

int sym(tf::Rng& r) { return 1 + int(r.below(10)); }

// Genera un lote de B secuencias de la tarea t; todas tienen la misma longitud L.
Batch make_batch(int t, int B, tf::Rng& rng) {
    std::vector<std::vector<int>> zs(B);
    std::vector<std::vector<std::uint8_t>> ms(B);
    int outs = 0;
    for (int b = 0; b < B; ++b) {
        std::vector<int> z; std::vector<std::uint8_t> mk;  // mk[i] = 1 si el token z[i] es una salida puntuada
        auto push = [&](int v, bool out) { z.push_back(v); mk.push_back(out ? 1 : 0); };
        if (t <= 2) {
            const int d = t == 1 ? 128 : 48;
            std::vector<int> s(8); for (auto& v : s) v = sym(rng);
            for (int v : s) push(v, false);
            for (int i = 0; i < d; ++i) push(sym(rng), false);
            push(t == 2 ? SEP_REV : SEP_COPY, false);
            if (t == 2) for (int i = 7; i >= 0; --i) push(s[i], true); else for (int v : s) push(v, true);
            outs = 8;
        } else if (t == 3) {
            std::vector<int> keys = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
            for (int i = 9; i > 0; --i) std::swap(keys[i], keys[rng.below(i + 1)]);
            keys.resize(4);
            std::vector<int> val(4); for (auto& v : val) v = sym(rng);
            for (int i = 0; i < 4; ++i) { push(keys[i], false); push(val[i], false); }
            for (int i = 0; i < 48; ++i) push(sym(rng), false);
            push(SEP_ASSOC, false);
            std::vector<int> ord = {0, 1, 2, 3};
            for (int i = 3; i > 0; --i) std::swap(ord[i], ord[rng.below(i + 1)]);
            for (int i : ord) { push(keys[i], false); push(val[i], true); }
            outs = 4;
        } else {
            std::vector<int> A(8), Bq(8); for (auto& v : A) v = sym(rng); for (auto& v : Bq) v = sym(rng);
            for (int v : A) push(v, false);
            for (int i = 0; i < 16; ++i) push(sym(rng), false);
            for (int v : Bq) push(v, false);
            for (int i = 0; i < 16; ++i) push(sym(rng), false);
            const bool first = rng.below(2) == 0;
            push(first ? RECALL_A : RECALL_B, false);
            for (int v : (first ? A : Bq)) push(v, true);
            outs = 8;
        }
        zs[b] = z; ms[b] = mk;
    }
    Batch out; out.L = int(zs[0].size()) - 1; out.outs = outs;
    out.x.resize(std::size_t(B) * out.L); out.y.resize(out.x.size()); out.m.assign(out.x.size(), 0);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < out.L; ++i) {
            out.x[std::size_t(b) * out.L + i] = zs[b][i];
            out.y[std::size_t(b) * out.L + i] = zs[b][i + 1];
            out.m[std::size_t(b) * out.L + i] = ms[b][i + 1];
        }
    return out;
}

struct Acc { double sym = 0, seq = 0; };

// Exactitud por símbolo y por secuencia completa en E secuencias nuevas (semilla de evaluación fija por tarea).
template <class M>
Acc evaluate(M& model, int t, int E, std::uint64_t seed) {
    tf::Rng rng(seed);
    double ok_sym = 0, ok_seq = 0, total_sym = 0; int done = 0;
    while (done < E) {
        const int B = std::min(50, E - done);
        Batch b = make_batch(t, B, rng);
        model.forward(b.x.data(), b.y.data(), B, b.L, b.m.data());
        const auto& lg = model.logits();
        for (int i = 0; i < B; ++i) {
            bool all = true;
            for (int p = 0; p < b.L; ++p) {
                const std::size_t n = std::size_t(i) * b.L + p;
                if (!b.m[n]) continue;
                int best = 0; for (int v = 1; v < V; ++v) if (lg[n * V + v] > lg[n * V + best]) best = v;
                const bool ok = best == b.y[n];
                ok_sym += ok; total_sym += 1; all = all && ok;
            }
            ok_seq += all;
        }
        done += B;
    }
    return {ok_sym / total_sym, ok_seq / E};
}

double lr_at(long it, long steps, double lr, double warm_frac = 0.1, double minf = 0.1) {
    const long warm = std::max<long>(1, long(steps * warm_frac));
    const double prog = it < warm ? double(it + 1) / warm : double(it - warm) / std::max<long>(1, steps - warm);
    return it < warm ? lr * prog : lr * (minf + (1 - minf) * 0.5 * (1 + std::cos(3.141592653589793 * prog)));
}

struct HyOpt { int layers = 5, dm = 24, wf = 32, order = 2, mlp = 0; bool wnorm = true, fwd = true, fixlayers = false; double freq = 6.0, slow = 0.005; std::size_t match = 0; };
HyOpt g_h;

template <class M>
void run(M& model, const std::string& name, std::uint64_t seed, long steps, int batch, double lr, int probe,
         const std::vector<int>& tasks, const std::string& out, double replay = 0.0, int bufN = 256) {
    std::filesystem::create_directories(out);
    std::cout << name << " semilla " << seed << " parámetros " << model.parameter_count() << " tareas";
    for (int t : tasks) std::cout << " " << kTaskName[t];
    std::cout << " lr " << lr << " pasos/fase " << steps << "\n" << std::flush;
    std::ofstream ev(out + "/eval.csv"), cv(out + "/curves.csv");
    ev << "variante,semilla,fase,tarea_entrenada,tarea_evaluada,simbolo,secuencia,segundos_fase\n";
    cv << "variante,semilla,fase,tarea,paso,simbolo_probe\n";
    std::vector<Batch> buf(NTASKS);
    std::vector<bool> has(NTASKS, false);
    auto take = [&](int t, const std::vector<int>& idx) {
        const Batch& s0 = buf[t]; Batch b; b.L = s0.L; b.outs = s0.outs;
        for (int j : idx) {
            b.x.insert(b.x.end(), s0.x.begin() + std::size_t(j) * s0.L, s0.x.begin() + std::size_t(j + 1) * s0.L);
            b.y.insert(b.y.end(), s0.y.begin() + std::size_t(j) * s0.L, s0.y.begin() + std::size_t(j + 1) * s0.L);
            b.m.insert(b.m.end(), s0.m.begin() + std::size_t(j) * s0.L, s0.m.begin() + std::size_t(j + 1) * s0.L);
        }
        return b;
    };
    for (std::size_t ph = 0; ph < tasks.size(); ++ph) {
        const int tk = tasks[ph];
        tf::AdamW<float> opt;
        tf::Rng rng(seed * 104729 + tk * 13 + 1);
        tf::Rng rrng(seed * 7919 + ph * 31 + 3);
        std::vector<int> old;  // tareas ya vistas
        for (std::size_t q = 0; q < ph; ++q) old.push_back(tasks[q]);
        const int n_old = (replay > 0 && !old.empty()) ? int(std::lround(batch * replay)) : 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> acc;
        for (long it = 0; it < steps; ++it) {
            opt.lr = lr_at(it, steps, lr);
            if (n_old == 0) {
                Batch b = make_batch(tk, batch, rng);
                model.zero_grad();
                model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data());
                model.backward();
            } else {
                std::vector<std::vector<int>> pick(NTASKS);
                for (int j = 0; j < n_old; ++j) {
                    const int t = old[rrng.below(old.size())];
                    pick[t].push_back(int(rrng.below(bufN)));
                }
                acc.assign(model.params().size(), 0.f);
                auto add_group = [&](Batch& b, int n) {
                    model.zero_grad();
                    model.forward(b.x.data(), b.y.data(), n, b.L, b.m.data());
                    model.backward();
                    const float w = float(n) / float(batch);
                    for (std::size_t i = 0; i < acc.size(); ++i) acc[i] += w * model.grads()[i];
                };
                Batch fresh = make_batch(tk, batch - n_old, rng);
                add_group(fresh, batch - n_old);
                for (int t = 0; t < NTASKS; ++t)
                    if (!pick[t].empty()) { Batch rb = take(t, pick[t]); add_group(rb, int(pick[t].size())); }
                std::copy(acc.begin(), acc.end(), model.grads().begin());
            }
            opt.step(model);
            if (probe > 0 && (it + 1) % probe == 0) cv << name << "," << seed << "," << ph + 1 << "," << kTaskName[tk] << "," << it + 1 << "," << evaluate(model, tk, 64, seed + 555 + tk).sym << "\n";
        }
        {
            tf::Rng br(seed * 1000003 + 17 * tk + 99991);
            buf[tk] = make_batch(tk, bufN, br); has[tk] = true;
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "fase " << ph + 1 << " (" << kTaskName[tk] << ") " << std::fixed << std::setprecision(0) << secs << " s:";
        for (int t = 0; t < NTASKS; ++t) {
            const Acc a = evaluate(model, t, 200, seed * 31 + 1000 + t);
            ev << name << "," << seed << "," << ph + 1 << "," << kTaskName[tk] << "," << kTaskName[t] << "," << a.sym << "," << a.seq << "," << secs << "\n";
            std::cout << " " << std::setprecision(3) << a.sym;
        }
        std::cout << "\n" << std::flush;
        ev.flush(); cv.flush();
    }
}

int main(int argc, char** argv) {
    std::string model = "hy", out = "diag_out", tag = "";
    std::uint64_t seed = 101; long steps = 6000; int batch = 16, probe = 100, bufN = 256; double lr = 3e-3, replay = 0.0;
    std::vector<int> tasks;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model = next();
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--steps") steps = std::stol(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--probe") probe = std::stoi(next());
        else if (a == "--lr") lr = std::stod(next());
        else if (a == "--out") out = next();
        else if (a == "--tasks") { std::stringstream ss(next()); std::string x; while (std::getline(ss, x, ',')) tasks.push_back(std::stoi(x)); }
        else if (a == "--layers") g_h.layers = std::stoi(next());
        else if (a == "--dm") g_h.dm = std::stoi(next());
        else if (a == "--wf") g_h.wf = std::stoi(next());
        else if (a == "--order") g_h.order = std::stoi(next());
        else if (a == "--freq") g_h.freq = std::stod(next());
        else if (a == "--mlp") g_h.mlp = std::stoi(next());
        else if (a == "--wnorm") g_h.wnorm = std::stoi(next()) != 0;
        else if (a == "--fwd") g_h.fwd = std::stoi(next()) != 0;
        else if (a == "--fixlayers") g_h.fixlayers = true;
        else if (a == "--match") g_h.match = std::stoull(next());
        else if (a == "--replay") replay = std::stod(next());
        else if (a == "--buffer") bufN = std::stoi(next());
        else if (a == "--slow") g_h.slow = std::stod(next());
    }
    if (tasks.empty()) tasks = {0, 1, 2, 3, 4};
    if (model == "ssm") {
        ssm::LMConfig c; c.vocab = V; c.d_model = 64; c.layers = 3; c.heads = 4; c.head_dim = 8; c.state = 16; c.conv = 3;
        c.checkpoint_stride = 16; c.temporal_scale_init = 1; c.seed = seed;
        ssm::SSMLM<float> m(c);
        run(m, "ssm", seed, steps, batch, lr, probe, tasks, out, replay, bufN);
    } else {
        hyena::LMConfig c; c.vocab = V; c.d_model = g_h.dm; c.layers = g_h.layers; c.order = g_h.order; c.filter_width = g_h.wf;
        c.filter_freq = g_h.freq; c.decay_slow = g_h.slow; c.mlp_mult = g_h.mlp; c.window_norm = g_h.wnorm; c.filter_wd = g_h.fwd; c.seed = seed;
        if (g_h.match) {  // elegir capas y d_model para acercarse al presupuesto, con el resto fijo
            double bestd = 1e18; hyena::LMConfig best = c;
            for (int layers : {2, 3, 4, 5}) {
                if (g_h.fixlayers && layers != g_h.layers) continue;
                for (int dm = 16; dm <= 64; dm += 2) {
                    hyena::LMConfig k = c; k.layers = layers; k.d_model = dm;
                    const double d = std::abs(double(hyena::HyenaLM<float>(k).parameter_count()) - double(g_h.match));
                    if (d < bestd * 0.995) { bestd = d; best = k; }
                }
            }
            c = best;
        }
        hyena::HyenaLM<float> m(c);
        std::cout << "config capas " << c.layers << " d " << c.d_model << " wf " << c.filter_width << " orden " << c.order << " mlp " << c.mlp_mult << " freq " << c.filter_freq << " wnorm " << c.window_norm << " filtro_wd " << c.filter_wd << "\n";
        run(m, "hy", seed, steps, batch, lr, probe, tasks, out, replay, bufN);
    }
}
