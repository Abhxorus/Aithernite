// [P1 — LINEA BASE CORRECTA DE MEMORIA] Entrena cada tarea SOLA (una cabeza) con redes de varios tamanos para hallar la red mas pequena que la aprende. Programa independiente; cabecera copiada de drhen_derive3.cpp (banco de tareas, evaluate, lr_at).
// Z0 = red Hyena entrenada en T1 (copy-48) con exactamente el protocolo de la fase 1 de las corridas existentes (misma semilla, datos y optimizador).
// Z1 = derivacion de Z0 para T2 (copy-128): comparte los parametros de Z0 y solo puede modificar un subconjunto seleccionado (copy-on-write), mas una cabeza propia.
// Variantes de Z1: cabeza (solo cabeza propia, K=0), grad (K por sensibilidad de la perdida de T2 en Z0), mag (K por |w|, por region como PackNet),
// rand (K al azar, por region), anti (K con MENOR sensibilidad: control negativo), full (copia completa de Z0, todo entrenable).
// Sin replay, sin enrutamiento, sin abstencion. Pruebas de integridad: hashes, comparacion exacta, serializacion a disco y reconstruccion.
#include "drhen/hyena/hyena_stack_lm.hpp"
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
#include <sstream>
#include <cstring>
#include <map>
#include <set>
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



using Clock = std::chrono::steady_clock;
static std::uint64_t fnv(const std::vector<float>& v) { std::uint64_t h = 1469598103934665603ull; const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data()); for (std::size_t i = 0; i < v.size() * 4; ++i) { h ^= p[i]; h *= 1099511628211ull; } return h; }

struct Cfg { const char* name; int d, layers, wf; };
static const Cfg CFGS[] = {{"A_d8_L2_w8", 8, 2, 8}, {"B_d16_L2_w16", 16, 2, 16}, {"C_d16_L4_w16", 16, 4, 16}, {"D_d32_L2_w16", 32, 2, 16}, {"E_d32_L6_w16", 32, 6, 16}};
int main(int argc, char** argv) {
    std::uint64_t seed = 101; long steps = 3000; int batch = 16; double lr = 3e-3; std::string out = "minsize/run"; std::string cfgs = "A,B,C,D,E", tasks = "0,1,2,3,4";
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--seed") seed = std::stoull(next()); else if (a == "--out") out = next(); else if (a == "--cfgs") cfgs = next(); else if (a == "--tasks") tasks = next(); else if (a == "--steps") steps = std::stol(next()); else { std::cerr << "opcion desconocida\n"; return 2; } }
    std::filesystem::create_directories(out);
    std::ofstream res(out + "/minsize.csv", std::ios::app); if (res.tellp() == 0) res << "semilla,tarea,config,params,T_sym,T_seq,paso50,paso90,paso99,seg\n";
    std::ofstream cur(out + "/curvas.csv", std::ios::app); if (cur.tellp() == 0) cur << "semilla,tarea,config,paso,precision_64\n";
    for (char cc : cfgs) for (char tc : tasks) {
        if (tc == ',') continue; if (cc == ',') continue;
        const Cfg* C = nullptr; for (const auto& c : CFGS) if (c.name[0] == cc) C = &c; if (!C) continue; const int t = tc - '0';
        hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = C->d; cfg.layers = C->layers; cfg.order = 2; cfg.filter_width = C->wf; cfg.seed = seed; cfg.out_heads = 1;
        hyena::HyenaStackLM<float> model(cfg); const std::size_t n = model.params().size();
        tf::AdamW<float> opt; tf::Rng rng(seed * 104729 + t * 13 + 1); std::map<int, double> curve; const auto t0 = Clock::now();
        for (long it = 0; it < steps; ++it) { Batch b = make_batch(t, batch, rng); model.set_active(C->layers, 0); opt.lr = lr_at(it, steps, lr); model.zero_grad(); model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data()); model.backward(); opt.step(model);
            if ((it + 1) % 100 == 0) { model.set_active(C->layers, 0); curve[int(it + 1)] = evaluate(model, t, 64, seed + 555 + t).sym; } }
        const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
        model.set_active(C->layers, 0); const Acc a = evaluate(model, t, 200, seed * 31 + 1000 + t);
        auto first = [&](double th) { for (auto& kv : curve) if (kv.second >= th) return kv.first; return -1; };
        res << seed << "," << t << "," << C->name << "," << n << "," << a.sym << "," << a.seq << "," << first(0.5) << "," << first(0.9) << "," << first(0.99) << "," << secs << "\n"; res.flush();
        for (auto& kv : curve) cur << seed << "," << t << "," << C->name << "," << kv.first << "," << kv.second << "\n"; cur.flush();
        std::cout << "s" << seed << " T" << t << " " << C->name << " params=" << n << " acc=" << std::fixed << std::setprecision(3) << a.sym << " paso90=" << first(0.9) << " " << std::setprecision(0) << secs << " s\n" << std::flush;
    }
    return 0;
}
