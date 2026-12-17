// [PRUEBA DE PORTABILIDAD DE z] Programa independiente: aplica deltas Z1 (de A3) sobre bases distintas. No entrena nada. Cabecera copiada de drhen_derive3.cpp.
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

static std::vector<float> read_floats(const std::string& p, std::size_t n) { std::vector<float> v(n); std::ifstream f(p, std::ios::binary); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4)); if (!f) { std::cerr << "no se pudo leer " << p << "\n"; std::exit(3); } return v; }
static std::vector<std::pair<std::uint32_t, float>> read_delta(const std::string& p) { std::ifstream f(p, std::ios::binary); std::uint64_t c = 0; f.read(reinterpret_cast<char*>(&c), 8); std::vector<std::pair<std::uint32_t, float>> d(c); f.read(reinterpret_cast<char*>(d.data()), std::streamsize(c * 8)); if (!f) { std::cerr << "delta ilegible " << p << "\n"; std::exit(3); } return d; }
int main(int argc, char** argv) {
    const std::string drun = argc > 1 ? argv[1] : "derrun3", zdir = argc > 2 ? argv[2] : "derrun", outp = argc > 3 ? argv[3] : "portab/portabilidad.csv";
    const int d = 32, wf = 16, base = 2, extra = 1, total_layers = base + extra * (NTASKS - 1), heads = NTASKS; const int T2 = 3;
    auto make_cfg = [&](std::uint64_t sd) { hyena::StackConfig c; c.vocab = V; c.d_model = d; c.layers = total_layers; c.order = 2; c.filter_width = wf; c.seed = sd; c.out_heads = heads; return c; };
    hyena::HyenaStackLM<float> model(make_cfg(101)); const std::size_t n = model.params().size();
    auto init_of = [&](std::uint64_t sd) { hyena::HyenaStackLM<float> m(make_cfg(sd)); return m.params(); };
    auto set_params = [&](const std::vector<float>& s) { std::copy(s.begin(), s.end(), model.params().begin()); };
    auto ev = [&](std::uint64_t evseed, int t, int head) { model.set_active(total_layers, head); return evaluate(model, t, 200, evseed * 31 + 1000 + t); };
    std::ofstream out(outp); out << "semilla_delta,K,base,T1_cabeza0,T2_cabeza1,T2_referencia_A3,reproduce_referencia,params_distintos_de_base_tras_aplicar,bytes_delta,bytes_base_necesaria\n";
    std::cout << std::fixed << std::setprecision(4);
    for (std::uint64_t s : {101ull, 102ull}) {
        const std::uint64_t o = s == 101 ? 102 : 101;
        const auto Z0s = read_floats(zdir + "/s" + std::to_string(s) + "/Z0.bin", n), Z0o = read_floats(zdir + "/s" + std::to_string(o) + "/Z0.bin", n);
        const auto Inits = init_of(s), Init999 = init_of(999);
        struct Base { std::string name; const std::vector<float>* p; }; 
        const std::vector<Base> bases = {{"Z0_misma_semilla (referencia)", &Z0s}, {"sin_entrenar_misma_semilla (init de Z0)", &Inits}, {"sin_entrenar_semilla_999", &Init999}, {"Z0_otra_semilla (entrenada en T1)", &Z0o}};
        // 1) deltas dispersos de Z1 (gradiente)
        for (int K : {1000, 3000}) {
            const auto dl = read_delta(drun + "/K" + std::to_string(K) + "/s" + std::to_string(s) + "/Z1_grad.delta");
            // referencia A3 (Z1_T2) leida del csv
            double ref = -1; { std::ifstream cf(drun + "/K" + std::to_string(K) + "/s" + std::to_string(s) + "/derivacion.csv"); std::string line; std::getline(cf, line); while (std::getline(cf, line)) if (line.find(",grad,") != std::string::npos) { std::vector<std::string> f; std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) f.push_back(c); ref = std::stod(f[10]); } }
            for (const auto& b : bases) {
                std::vector<float> P = *b.p; for (auto& e : dl) P[e.first] = e.second; set_params(P);
                const Acc a1 = ev(s, 0, 0), a2 = ev(s, T2, 1); std::size_t dif = 0; for (std::size_t i = 0; i < n; ++i) dif += std::memcmp(&P[i], &(*b.p)[i], 4) != 0;
                const bool rep = std::abs(a2.sym - ref) < 1e-12;
                out << s << "," << K << ",\"" << b.name << "\"," << a1.sym << "," << a2.sym << "," << ref << "," << rep << "," << dif << "," << (8 + dl.size() * 8) << "," << (b.name.rfind("Z0", 0) == 0 ? n * 4 : 0) << "\n";
                std::cout << "s" << s << " K=" << K << " base=" << b.name << " | T1(c0) " << a1.sym << " | T2(c1) " << a2.sym << " | ref " << ref << (rep ? " [reproduce]" : "") << "\n";
            }
        }
        // 2) configuracion densa completa (red desde cero de A3): Z0 + delta casi completo -> vector denso F; guardarlo denso y aplicarlo a cualquier base
        const auto dls = read_delta(drun + "/K1000/s" + std::to_string(s) + "/Z1_scratch.delta");
        std::vector<float> F = Z0s; for (auto& e : dls) F[e.first] = e.second;
        double ref = -1; { std::ifstream cf(drun + "/K1000/s" + std::to_string(s) + "/derivacion.csv"); std::string line; std::getline(cf, line); while (std::getline(cf, line)) if (line.find(",scratch,") != std::string::npos) { std::vector<std::string> f; std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) f.push_back(c); ref = std::stod(f[10]); } }
        for (const auto& b : bases) {
            // (a) delta disperso de scratch (solo lo que difiere de Z0): las posiciones iguales a Z0 vienen de la base
            { std::vector<float> P = *b.p; for (auto& e : dls) P[e.first] = e.second; set_params(P); const Acc a2 = ev(s, T2, 1); const Acc a1 = ev(s, 0, 0);
              out << s << ",desde_cero_delta_disperso,\"" << b.name << "\"," << a1.sym << "," << a2.sym << "," << ref << "," << (std::abs(a2.sym - ref) < 1e-12) << "," << n << "," << (8 + dls.size() * 8) << "," << (b.name.rfind("Z0", 0) == 0 ? n * 4 : 0) << "\n";
              std::cout << "s" << s << " scratch-delta-disperso base=" << b.name << " | T2(c1) " << a2.sym << " | ref " << ref << "\n"; }
            // (b) configuracion densa: se sobrescriben TODOS los parametros (portable)
            { std::vector<float> P = *b.p; for (std::size_t i = 0; i < n; ++i) P[i] = F[i]; set_params(P); const Acc a2 = ev(s, T2, 1); const Acc a1 = ev(s, 0, 0); const bool same = std::memcmp(P.data(), F.data(), n * 4) == 0;
              out << s << ",desde_cero_densa_completa,\"" << b.name << "\"," << a1.sym << "," << a2.sym << "," << ref << "," << (std::abs(a2.sym - ref) < 1e-12) << "," << n << "," << n * 4 << "," << 0 << "\n";
              std::cout << "s" << s << " scratch-densa base=" << b.name << " | T2(c1) " << a2.sym << " | ref " << ref << " | bit-igual a F: " << same << "\n"; }
        }
    }
    return 0;
}
