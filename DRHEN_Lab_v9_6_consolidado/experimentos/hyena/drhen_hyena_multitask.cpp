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

constexpr std::size_t kTarget = 28548;  // parámetros del SSM multiescala con V=16
int g_order = 2;
hyena::LMConfig make_cfg(std::uint64_t seed) {
    hyena::LMConfig best; double bestd = 1e18;
    for (int layers : {2, 3, 4, 5})
        for (int dm : {24, 32, 40, 48, 64})
            for (int wf : {8, 16, 32}) {
                hyena::LMConfig c; c.vocab = V; c.d_model = dm; c.layers = layers; c.order = g_order; c.filter_width = wf; c.seed = seed;
                const double d = std::abs(double(hyena::HyenaLM<float>(c).parameter_count()) - double(kTarget));
                if (d < bestd * 0.995) { bestd = d; best = c; }
            }
    return best;
}

int main(int argc, char** argv) {
    std::string variant = "hy", out = "mt_out";
    std::uint64_t seed = 101; long steps = 6000; int stride = 16, batch = 16, phases = NTASKS, probe = 50; double lr = 3e-3;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--variant") variant = next();
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--steps") steps = std::stol(next());
        else if (a == "--stride") stride = std::stoi(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--phases") phases = std::stoi(next());
        else if (a == "--probe") probe = std::stoi(next());
        else if (a == "--lr") lr = std::stod(next());
        else if (a == "--out") out = next();
        else if (a == "--order") g_order = std::stoi(next());
    }
    
    std::filesystem::create_directories(out);
    hyena::HyenaLM<float> model(make_cfg(seed));
    { const auto& c = model.config(); std::cout << "config capas " << c.layers << " d " << c.d_model << " ancho filtro " << c.filter_width << " orden " << c.order << "\n"; }
    std::cout << "variante " << variant << " semilla " << seed << " parámetros " << model.parameter_count()  << " pasos/fase " << steps << "\n" << std::flush;
    std::ofstream ev(out + "/eval.csv"), cv(out + "/curves.csv");
    ev << "variante,semilla,fase,tarea_entrenada,tarea_evaluada,simbolo,secuencia,segundos_fase\n";
    cv << "variante,semilla,fase,tarea,paso,simbolo_probe\n";
    for (int ph = 0; ph < phases; ++ph) {
        tf::AdamW<float> opt;  // reinicio del optimizador entre fases
        tf::Rng rng(seed * 104729 + ph * 13 + 1);
        const auto t0 = std::chrono::steady_clock::now();
        for (long it = 0; it < steps; ++it) {
            Batch b = make_batch(ph, batch, rng);
            opt.lr = lr_at(it, steps, lr);
            model.zero_grad();
            model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data());
            model.backward();
            opt.step(model);
            if (probe > 0 && (it + 1) % probe == 0) cv << variant << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << it + 1 << "," << evaluate(model, ph, 64, seed + 555 + ph).sym << "\n";
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "fase " << ph + 1 << " (" << kTaskName[ph] << ") entrenada en " << std::fixed << std::setprecision(0) << secs << " s:";
        for (int t = 0; t < NTASKS; ++t) {
            const Acc a = evaluate(model, t, 200, seed * 31 + 1000 + t);
            ev << variant << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << kTaskName[t] << "," << a.sym << "," << a.seq << "," << secs << "\n";
            std::cout << " " << std::setprecision(3) << a.sym;
        }
        std::cout << "\n" << std::flush;
        ev.flush(); cv.flush();
    }
}
