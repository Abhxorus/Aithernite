// [BANCO DE ABSTENCION v2] Copia independiente de drhen_route_bench.cpp (el original no se modifica). Senales d1, m, s, n; politica de 4 umbrales;
// calibracion SOLO en validacion; bancos K, AMB, ALIAS, UNK x5, DEG. Cerebro PackNet30 sin reentrenar (params.bin/alloc.bin).
// Diseno: DISENO_experimento_abstencion.md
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
#include <map>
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


constexpr int FD = V + V + 1, RH = 24;
struct Mlp {   // FD -> RH (tanh) -> NTASKS, Adam
    std::vector<float> W1, b1, W2, b2, m, v; long t = 0;
    void init(tf::Rng& r) {
        W1.assign(FD * RH, 0.f); b1.assign(RH, 0.f); W2.assign(RH * NTASKS, 0.f); b2.assign(NTASKS, 0.f);
        for (auto& w : W1) w = float(r.normal() * 0.3); for (auto& w : W2) w = float(r.normal() * 0.3);
        m.assign(W1.size() + b1.size() + W2.size() + b2.size(), 0.f); v = m;
    }
    void logits(const std::vector<float>& f, std::vector<float>& h, std::vector<float>& z) const {
        h.assign(RH, 0.f); z.assign(NTASKS, 0.f);
        for (int j = 0; j < RH; ++j) { float a = b1[j]; for (int i = 0; i < FD; ++i) a += W1[i * RH + j] * f[i]; h[j] = std::tanh(a); }
        for (int k = 0; k < NTASKS; ++k) { float a = b2[k]; for (int j = 0; j < RH; ++j) a += W2[j * NTASKS + k] * h[j]; z[k] = a; }
    }
    void step(const std::vector<std::vector<float>>& F, const std::vector<int>& Y, float lr) {
        std::vector<float> gW1(W1.size(), 0.f), gb1(RH, 0.f), gW2(W2.size(), 0.f), gb2(NTASKS, 0.f), h, z;
        for (std::size_t n = 0; n < F.size(); ++n) {
            logits(F[n], h, z);
            float mx = *std::max_element(z.begin(), z.end()), sum = 0; for (auto& q : z) { q = std::exp(q - mx); sum += q; }
            std::vector<float> dz(NTASKS); for (int k = 0; k < NTASKS; ++k) dz[k] = (z[k] / sum - (k == Y[n])) / F.size();
            std::vector<float> dh(RH, 0.f);
            for (int k = 0; k < NTASKS; ++k) { gb2[k] += dz[k]; for (int j = 0; j < RH; ++j) { gW2[j * NTASKS + k] += dz[k] * h[j]; dh[j] += dz[k] * W2[j * NTASKS + k]; } }
            for (int j = 0; j < RH; ++j) { const float da = dh[j] * (1 - h[j] * h[j]); gb1[j] += da; for (int i = 0; i < FD; ++i) gW1[i * RH + j] += da * F[n][i]; }
        }
        ++t; const float b1c = 1 - std::pow(0.9f, float(t)), b2c = 1 - std::pow(0.999f, float(t));
        std::size_t o = 0;
        auto upd = [&](std::vector<float>& P, const std::vector<float>& G) {
            for (std::size_t i = 0; i < P.size(); ++i, ++o) { m[o] = 0.9f * m[o] + 0.1f * G[i]; v[o] = 0.999f * v[o] + 0.001f * G[i] * G[i]; P[i] -= lr * (m[o] / b1c) / (std::sqrt(v[o] / b2c) + 1e-8f); }
        };
        upd(W1, gW1); upd(b1, gb1); upd(W2, gW2); upd(b2, gb2);
    }
};

using Prompt = std::vector<int>;
enum View { ORIG, NEUTRAL, NOMARK, C20, C40, C60, NVIEWS };
const char* kView[NVIEWS] = {"orig", "neutral", "sin_marcador", "corrupta20", "corrupta40", "corrupta60"};
const char* kUnk[2] = {"desc_nuevo", "desc_ruido"};

Prompt apply_view(const Prompt& p, View v, tf::Rng& r) {
    Prompt q;
    for (int tok : p) {
        if (v == NEUTRAL) q.push_back(tok >= 11 ? 11 : tok);
        else if (v == NOMARK) { if (tok < 11) q.push_back(tok); }
        else if (v == C20 || v == C40 || v == C60) { const int pc = v == C20 ? 20 : v == C40 ? 40 : 60; q.push_back(int(r.below(100)) < pc ? sym(r) : tok); }
        else q.push_back(tok);
    }
    return q;
}
std::vector<float> surface(const Prompt& p) {
    std::vector<float> f(FD, 0.f); const int len = int(p.size());
    for (int i = 0; i < len; ++i) { f[p[i]] += 1.f / len; if (i == len - 1) f[V + p[i]] = 1.f; }
    f[2 * V] = std::log(float(std::max(1, len))) / 5.f;
    return f;
}
Prompt unknown_prompt(int kind, tf::Rng& r) {
    Prompt p;
    if (kind == 0) { for (int i = 0; i < 40; ++i) p.push_back(sym(r)); p.push_back(0); }
    else for (int i = 0; i < 60; ++i) p.push_back(sym(r));
    return p;
}

struct Gauss { std::vector<std::vector<float>> mu, var; };
Gauss fit(const std::vector<std::vector<std::vector<float>>>& per_task, float floor_var) {
    Gauss g;
    for (const auto& F : per_task) {
        const int D = int(F[0].size()); std::vector<float> mu(D, 0.f), va(D, 0.f);
        for (const auto& f : F) for (int j = 0; j < D; ++j) mu[j] += f[j] / F.size();
        for (const auto& f : F) for (int j = 0; j < D; ++j) { const float d = f[j] - mu[j]; va[j] += d * d / F.size(); }
        for (auto& x : va) x = std::max(x, floor_var);
        g.mu.push_back(mu); g.var.push_back(va);
    }
    return g;
}
// devuelve (mejor, puntuación mejor, margen = segunda - mejor) con puntuación = log-verosimilitud negativa gaussiana diagonal
struct Pick { int best; double score, margin; };
Pick gauss_pick(const Gauss& g, const std::vector<float>& f) {
    std::vector<double> sc(g.mu.size(), 0.0);
    for (std::size_t k = 0; k < g.mu.size(); ++k) for (std::size_t j = 0; j < f.size(); ++j) { const double d = f[j] - g.mu[k][j]; sc[k] += d * d / g.var[k][j] + std::log(g.var[k][j]); }
    int b = 0; for (int k = 1; k < int(sc.size()); ++k) if (sc[k] < sc[b]) b = k;
    double second = 1e300; for (int k = 0; k < int(sc.size()); ++k) if (k != b) second = std::min(second, sc[k]);
    return {b, sc[b], second - sc[b]};
}
double pct(std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[std::min<std::size_t>(v.size() - 1, std::size_t(q * v.size()))]; }

// ======================= bench2: nuevas vistas, senales y politica =======================
Prompt v_delete(const Prompt& p) { Prompt q; for (int t : p) if (t < 11) q.push_back(t); return q; }
Prompt v_pad(const Prompt& p, tf::Rng& r) { Prompt q = p; for (auto& t : q) if (t >= 11) t = sym(r); return q; }
Prompt v_zeromark(const Prompt& p) { Prompt q = p; for (auto& t : q) if (t >= 11) t = 0; return q; }
Prompt v_neutral(const Prompt& p) { Prompt q = p; for (auto& t : q) if (t >= 11) t = 11; return q; }
Prompt v_sub(const Prompt& p, int pc, tf::Rng& r) { Prompt q = p; for (auto& t : q) if (int(r.below(100)) < pc) t = sym(r); return q; }
Prompt v_trunc(const Prompt& p, int pc) { const int keep = std::max(4, int(p.size()) - int(p.size()) * pc / 100); return Prompt(p.begin(), p.begin() + std::min<int>(keep, int(p.size()))); }
Prompt v_zero(const Prompt& p, int pc, tf::Rng& r) { Prompt q = p; for (auto& t : q) if (int(r.below(100)) < pc) t = 0; return q; }
bool g_safe = false, g_split = false;   // iteracion 2 (post hoc): perturbaciones que conservan marcadores; desconocidas estructurales separadas
Prompt perturb(const Prompt& p, int k, tf::Rng& r) {
    if (g_safe) {   // solo tocan simbolos (tokens < 11): descarte, intercambio local, sustitucion; el marcador y su posicion se conservan
        Prompt q = p;
        switch (k % 3) {
            case 0: { Prompt o; for (std::size_t i = 0; i < p.size(); ++i) { if (p[i] >= 11 || int(r.below(100)) >= 10) o.push_back(p[i]); } return o.size() < 3 ? p : o; }
            case 1: for (std::size_t i = 0; i + 1 < q.size(); ++i) if (q[i] < 11 && q[i + 1] < 11 && int(r.below(100)) < 10) std::swap(q[i], q[i + 1]); return q;
            default: for (auto& t : q) if (t >= 1 && t < 11 && int(r.below(100)) < 10) t = sym(r); return q;
        }
    }   // 6 perturbaciones: descarte 10 %, intercambio local 10 %, truncado de cola 10/15 %
    Prompt q;
    switch (k % 3) {
        case 0: for (int t : p) if (int(r.below(100)) >= 10) q.push_back(t); if (q.size() < 3) q = p; return q;
        case 1: q = p; for (std::size_t i = 0; i + 1 < q.size(); ++i) if (int(r.below(100)) < 10) std::swap(q[i], q[i + 1]); return q;
        default: return v_trunc(p, k < 3 ? 10 : 15);
    }
}
constexpr int NF = 12;
std::vector<float> structf(const Prompt& p) {   // rasgos estructurales: SOLO del prompt (sin red), definidos con los datos de construccion
    std::vector<float> f(NF, 0.f); const int len = int(p.size()); int mc = 0, first = -1, zc = 0, rep = 0, h[V] = {0}, nsym = 0;
    for (int i = 0; i < len; ++i) { const int t = p[i]; if (t >= 11) { ++mc; if (first < 0) first = i; } if (t == 0) ++zc; if (t >= 1 && t <= 10) { ++h[t]; ++nsym; } if (i && p[i] == p[i - 1]) ++rep; }
    f[0] = std::log(float(std::max(1, len))) / 5.5f; f[1] = std::min(1.f, mc / 3.f); f[2] = first < 0 ? 0.f : float(first) / len;
    if (first >= 0) f[3 + p[first] - 11] = 1.f;
    f[8] = std::min(1.f, zc * 10.f / std::max(1, len));
    double H = 0; for (int t = 1; t <= 10; ++t) if (h[t]) { const double q = double(h[t]) / nsym; H -= q * std::log(q); } f[9] = float(H / std::log(10.0));
    f[10] = std::min(1.f, 5.f * rep / std::max(1, len)); f[11] = (len && p.back() >= 11) ? 1.f : 0.f;
    return f;
}
double novelty(const Gauss& G, const std::vector<float>& f) {
    double best = 1e300; for (std::size_t k = 0; k < G.mu.size(); ++k) { double s = 0; for (int j = 0; j < NF; ++j) { const double d = f[j] - G.mu[k][j]; s += d * d / G.var[k][j]; } best = std::min(best, s); }
    return best;
}
struct Sig { int pick; double d1, m, n, s; };
struct Th { double d, m, n, s; };
int decide(const Sig& g, const Th& th, int mask, int& reason) {   // mascara: 1=d 2=m 4=n 8=s ; orden fijo n -> s -> m -> d
    reason = 0;
    if ((mask & 4) && g.n > th.n) { reason = 1; return -1; }   // desconocida (estructura)
    if ((mask & 8) && g.s < th.s) { reason = 2; return -1; }   // degradada / inestable
    if ((mask & 2) && g.m < th.m) { reason = 3; return -1; }   // ambigua
    if ((mask & 1) && g.d1 > th.d) { reason = 4; return -1; }  // desconocida (distancia)
    return g.pick;
}
const char* kVar[8] = {"ninguna", "solo_dist", "dist+margen", "solo_novedad", "solo_estab", "dist+margen+nov", "dist+margen+estab", "completa"};
const int kVarMask[8] = {0, 1, 3, 4, 8, 7, 11, 15};
enum { NV2 = 16 };
const char* kView2[NV2] = {"orig", "neutra", "borrado", "relleno", "cero", "sust10", "sust20", "sust40", "sust60", "sust80", "trunc10", "trunc30", "trunc50", "zero10", "zero30", "zero50"};
const char* kUnk3[10] = {"unk_marcA_cal", "unk_marcB", "unk_ruido", "unk_token", "estr_copia28", "estr_copia208", "estr_assoc2", "estr_assoc8", "alias_recall", "alias_reverse"};
const char* kUnk2[5] = {"unk_marcA_cal", "unk_marcB", "unk_estructura", "unk_ruido", "unk_token"};
constexpr int KP = 6;

Prompt syms(int n, tf::Rng& r) { Prompt p; for (int i = 0; i < n; ++i) p.push_back(sym(r)); return p; }
Prompt unk2(int kind, int i, tf::Rng& r, const std::vector<Prompt>& knownp) {
    static const int lens[4] = {57, 137, 58, 49};
    Prompt p;
    if (kind == 0) return unknown_prompt(0, r);
    if (kind == 1) { p = syms(lens[i % 4] - 1, r); p.push_back(0); return p; }
    if (kind == 3) return syms(lens[i % 4], r);
    if (kind == 4) { p = knownp[i % knownp.size()]; for (auto& t : p) if (int(r.below(100)) < 5) t = 0; p[p.size() / 2] = 0; return p; }
    switch (i % 6) {
        case 0: p = syms(28, r); p.push_back(SEP_COPY); break;                        // copia con longitud nueva (28)
        case 1: p = syms(208, r); p.push_back(SEP_COPY); break;                       // copia con longitud nueva (208)
        case 2: { for (int k = 0; k < 2; ++k) { p.push_back(1 + k); p.push_back(sym(r)); } for (int k = 0; k < 48; ++k) p.push_back(sym(r)); p.push_back(SEP_ASSOC); p.push_back(1); break; }  // 2 pares
        case 3: { for (int k = 0; k < 8; ++k) { p.push_back(1 + k); p.push_back(sym(r)); } for (int k = 0; k < 48; ++k) p.push_back(sym(r)); p.push_back(SEP_ASSOC); p.push_back(1); break; }  // 8 pares
        case 4: p = syms(48, r); p.push_back(RECALL_A); break;                         // formato copia con marcador de recuperacion
        default: p = syms(56, r); p.push_back(SEP_REV); break;                         // longitud 57 con marcador de reverse pero 56 simbolos (sin cabecera de 8 distintiva)
    }
    return p;
}

Prompt unk3(int kind, int i, tf::Rng& r, const std::vector<Prompt>& knownp) {
    Prompt p;
    switch (kind) {
        case 0: return unk2(0, i, r, knownp);
        case 1: return unk2(1, i, r, knownp);
        case 2: return unk2(3, i, r, knownp);
        case 3: return unk2(4, i, r, knownp);
        case 4: p = syms(28, r); p.push_back(SEP_COPY); return p;
        case 5: p = syms(208, r); p.push_back(SEP_COPY); return p;
        case 6: for (int k = 0; k < 2; ++k) { p.push_back(1 + k); p.push_back(sym(r)); } for (int k = 0; k < 48; ++k) p.push_back(sym(r)); p.push_back(SEP_ASSOC); p.push_back(1); return p;
        case 7: for (int k = 0; k < 8; ++k) { p.push_back(1 + k); p.push_back(sym(r)); } for (int k = 0; k < 48; ++k) p.push_back(sym(r)); p.push_back(SEP_ASSOC); p.push_back(1); return p;
        case 8: p = syms(48, r); p.push_back(RECALL_A); return p;      // = prompt valido de recuperacion (alias)
        default: p = syms(56, r); p.push_back(SEP_REV); return p;     // = prompt valido de copia-inversa (alias)
    }
}

int main(int argc, char** argv) {
    std::string mdir = "models/s101", out = "rb2_out"; std::uint64_t seed = 101; int d = 32, wf = 16, M = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--models") mdir = next(); else if (a == "--seed") seed = std::stoull(next()); else if (a == "--out") out = next(); else if (a == "--it2") { g_safe = true; g_split = true; }
        else { std::cerr << "opcion desconocida " << a << "\n"; return 2; }
    }
    const int total_layers = 2 + 1 * (NTASKS - 1);
    hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = d; cfg.layers = total_layers; cfg.order = 2; cfg.filter_width = wf; cfg.seed = seed; cfg.out_heads = NTASKS;
    hyena::HyenaStackLM<float> model(cfg);
    std::vector<int> alloc(model.params().size());
    { std::ifstream mf(mdir + "/params.bin", std::ios::binary), af(mdir + "/alloc.bin", std::ios::binary);
      if (!mf || !af) { std::cerr << "faltan params.bin/alloc.bin en " << mdir << "\n"; return 2; }
      mf.read(reinterpret_cast<char*>(model.params().data()), std::streamsize(model.params().size() * sizeof(float)));
      af.read(reinterpret_cast<char*>(alloc.data()), std::streamsize(alloc.size() * sizeof(int))); }
    std::filesystem::create_directories(out);
    auto with_mask = [&](int u, auto&& fn) {
        std::vector<std::pair<std::size_t, float>> saved;
        for (std::size_t i = 0; i < alloc.size(); ++i) if (alloc[i] > u) { saved.emplace_back(i, model.params()[i]); model.params()[i] = 0.f; }
        model.set_active(total_layers, u); fn();
        for (auto& pr : saved) model.params()[pr.first] = pr.second;
    };
    const std::uint64_t S0 = seed * 6151;
    struct Set { std::vector<Batch> bs; std::vector<Prompt> prompts; };
    auto sample = [&](int t, int n, std::uint64_t sd) {
        Set s; tf::Rng r(sd);
        for (int k = 0; k < n / 50; ++k) {
            Batch b = make_batch(t, 50, r);
            for (int i = 0; i < 50; ++i) { int p0 = 0; while (p0 < b.L && !b.m[std::size_t(i) * b.L + p0]) ++p0; s.prompts.emplace_back(b.x.begin() + std::size_t(i) * b.L, b.x.begin() + std::size_t(i) * b.L + p0 + 1); }
            s.bs.push_back(std::move(b));
        }
        return s;
    };
    auto internal = [&](const std::vector<Prompt>& ps) {
        std::vector<std::vector<float>> res(ps.size()); std::map<int, std::vector<int>> by;
        for (std::size_t i = 0; i < ps.size(); ++i) by[int(ps[i].size())].push_back(int(i));
        with_mask(0, [&]() {
            for (auto& kv : by) {
                const int len = kv.first; const auto& ids = kv.second;
                for (std::size_t s = 0; s < ids.size(); s += 50) {
                    const int B = int(std::min<std::size_t>(50, ids.size() - s)); std::vector<int> tok(std::size_t(B) * len);
                    for (int b = 0; b < B; ++b) std::copy(ps[ids[s + b]].begin(), ps[ids[s + b]].end(), tok.begin() + std::size_t(b) * len);
                    model.forward(tok.data(), nullptr, B, len); const auto& h = model.hidden();
                    for (int b = 0; b < B; ++b) {
                        std::vector<float> f(2 * d, 0.f);
                        for (int p = 0; p < len; ++p) for (int c = 0; c < d; ++c) f[c] += h[(std::size_t(b) * len + p) * d + c] / len;
                        for (int c = 0; c < d; ++c) f[d + c] = h[(std::size_t(b) * len + len - 1) * d + c];
                        res[ids[s + b]] = f;
                    }
                }
            }
        });
        return res;
    };
    auto per_seq_ok = [&](const std::vector<Batch>& bs, int u) {
        std::vector<double> ok, tot;
        with_mask(u, [&]() {
            for (const auto& b : bs) {
                const int B = int(b.x.size() / b.L); model.forward(b.x.data(), b.y.data(), B, b.L, b.m.data()); const auto& lg = model.logits();
                for (int i = 0; i < B; ++i) {
                    double o = 0, tt = 0;
                    for (int p = 0; p < b.L; ++p) { const std::size_t n = std::size_t(i) * b.L + p; if (!b.m[n]) continue;
                        int best = 0; for (int v = 1; v < V; ++v) if (lg[n * V + v] > lg[n * V + best]) best = v; o += best == b.y[n]; tt += 1; }
                    ok.push_back(o); tot.push_back(tt);
                }
            }
        });
        return std::make_pair(ok, tot);
    };

    // ---------- construccion / validacion / prueba (disjuntas: semillas de flujo distintas) ----------
    std::vector<Set> cons, val, test;
    for (int t = 0; t < NTASKS; ++t) { cons.push_back(sample(t, 300, S0 + 11 + t)); val.push_back(sample(t, 200, S0 + 2000 + t)); test.push_back(sample(t, 200, S0 + 5000 + t)); }
    std::vector<std::vector<std::vector<float>>> cs(NTASKS), ci(NTASKS), cst(NTASKS);
    for (int t = 0; t < NTASKS; ++t) { for (const auto& p : cons[t].prompts) { cs[t].push_back(surface(p)); cst[t].push_back(structf(p)); } ci[t] = internal(cons[t].prompts); }
    std::vector<float> imu(2 * d, 0.f), isd(2 * d, 0.f); long cnt = 0;
    for (auto& F : ci) for (auto& f : F) { for (int j = 0; j < 2 * d; ++j) imu[j] += f[j]; ++cnt; }
    for (auto& x : imu) x /= cnt;
    for (auto& F : ci) for (auto& f : F) for (int j = 0; j < 2 * d; ++j) isd[j] += (f[j] - imu[j]) * (f[j] - imu[j]);
    for (auto& x : isd) x = std::sqrt(x / cnt) + 1e-6f;
    auto stdz = [&](std::vector<float> f) { for (int j = 0; j < 2 * d; ++j) f[j] = (f[j] - imu[j]) / isd[j]; return f; };
    for (auto& F : ci) for (auto& f : F) f = stdz(f);
    const Gauss GB = fit(cs, 1e-3f), GD = fit(ci, 1e-2f), GS = fit(cst, 1e-3f);
    tf::Rng ar(S0 + 77); Mlp A; A.init(ar);
    { std::vector<std::vector<float>> F; std::vector<int> Y; for (int t = 0; t < NTASKS; ++t) for (int i = 0; i < M; ++i) { F.push_back(cs[t][i]); Y.push_back(t); } for (int it = 0; it < 600; ++it) A.step(F, Y, 1e-2f); }
    auto a_pick = [&](const std::vector<float>& f) {
        std::vector<float> h, z; A.logits(f, h, z); float mx = *std::max_element(z.begin(), z.end()), s = 0; for (auto& q : z) { q = std::exp(q - mx); s += q; }
        int b = 0; for (int k = 1; k < NTASKS; ++k) if (z[k] > z[b]) b = k; float second = 0; for (int k = 0; k < NTASKS; ++k) if (k != b) second = std::max(second, z[k]);
        return Pick{b, double(z[b] / s), double((z[b] - second) / s)};
    };

    // ---------- conjunto preparado: base + KP perturbaciones, con rasgos de superficie, internos y novedad ----------
    struct Prep { std::vector<Prompt> base; std::vector<std::vector<Prompt>> pert; std::vector<std::vector<float>> sf, in; std::vector<std::vector<std::vector<float>>> sfp, inp; std::vector<double> nov; };
    auto prep = [&](const std::vector<Prompt>& ps, std::uint64_t sd) {
        Prep P; P.base = ps; const int n = int(ps.size()); tf::Rng r(sd);
        P.pert.assign(KP, {}); for (int k = 0; k < KP; ++k) for (int i = 0; i < n; ++i) P.pert[k].push_back(perturb(ps[i], k, r));
        P.sf.resize(n); P.nov.resize(n); for (int i = 0; i < n; ++i) { P.sf[i] = surface(ps[i]); P.nov[i] = novelty(GS, structf(ps[i])); }
        P.in = internal(ps); for (auto& f : P.in) f = stdz(f);
        P.sfp.assign(KP, {}); P.inp.assign(KP, {});
        for (int k = 0; k < KP; ++k) { for (int i = 0; i < n; ++i) P.sfp[k].push_back(surface(P.pert[k][i])); P.inp[k] = internal(P.pert[k]); for (auto& f : P.inp[k]) f = stdz(f); }
        return P;
    };
    auto one = [&](int R, const std::vector<float>& sfv, const std::vector<float>& inv, double& d1, double& m) {
        if (R == 0) { auto p = a_pick(sfv); d1 = 1.0 - p.score; m = p.margin; return p.best; }
        if (R == 1) { auto p = gauss_pick(GB, sfv); d1 = p.score; m = p.margin; return p.best; }
        auto p = gauss_pick(GD, inv); d1 = p.score; m = p.margin; return p.best;
    };
    auto sigs = [&](int R, const Prep& P) {
        const int n = int(P.base.size()); std::vector<Sig> o(n);
        for (int i = 0; i < n; ++i) {
            double d1, m; const int b = one(R, P.sf[i], P.in[i], d1, m); int agree = 0;
            for (int k = 0; k < KP; ++k) { double a, c; if (one(R, P.sfp[k][i], P.inp[k][i], a, c) == b) ++agree; }
            o[i] = {b, d1, m, P.nov[i], double(agree) / KP};
        }
        return o;
    };
    const char* rname[3] = {"A_buffer", "B_prototipos", "D_interna"};

    // ---------- calibracion (SOLO validacion) ----------
    std::vector<Prompt> vK, vCal; std::vector<int> vKt;
    for (int t = 0; t < NTASKS; ++t) for (const auto& p : val[t].prompts) { vK.push_back(p); vKt.push_back(t); }
    { tf::Rng cr(S0 + 4100); for (int t : {0, 2}) for (const auto& p : val[t].prompts) vCal.push_back(v_zeromark(p));   // familia de calibracion: marcador anulado (ambiguas)
      for (int i = 0; i < 200; ++i) vCal.push_back(unk2(0, i, cr, vK)); }                                             // y marcador nuevo A (desconocidas)
    const Prep PvK = prep(vK, S0 + 4200), PvC = prep(vCal, S0 + 4300);
    std::ofstream meta(out + "/meta2.csv"); meta << "semilla,router,clave,valor\n";
    Th th[3]; double frr_val[3], cal_val[3];
    for (int R = 0; R < 3; ++R) {
        auto sk = sigs(R, PvK), sc = sigs(R, PvC);
        std::vector<double> dv, mv, nv; for (auto& g : sk) { dv.push_back(g.d1); mv.push_back(g.m); nv.push_back(g.n); }
        Th best{pct(dv, 0.99), 0, pct(nv, 0.99), 0}; double bc = -1, bf = 1; bool found = false;
        for (double qm : {0.01, 0.02, 0.05, 0.10, 0.20}) for (double ts : {0.4, 0.6, 0.8, 0.9}) {
            Th c{best.d, pct(mv, qm), best.n, ts}; int fr = 0, ca = 0, rs;
            for (auto& g : sk) if (decide(g, c, 15, rs) < 0) ++fr;
            for (auto& g : sc) if (decide(g, c, 15, rs) < 0) ++ca;
            const double f = double(fr) / sk.size(), a = double(ca) / sc.size();
            if (f <= 0.05 && (!found || a > bc || (a == bc && f < bf))) { found = true; bc = a; bf = f; best = c; }
        }
        if (!found) { best = {best.d, pct(mv, 0.01), best.n, 0.4}; int fr = 0, rs; for (auto& g : sk) if (decide(g, best, 15, rs) < 0) ++fr; bf = double(fr) / sk.size(); bc = -1; meta << seed << "," << rname[R] << ",AVISO_sin_umbral_con_FRR<=5pct,1\n"; }
        th[R] = best; frr_val[R] = bf; cal_val[R] = bc;
        meta << seed << "," << rname[R] << ",tau_d," << best.d << "\n" << seed << "," << rname[R] << ",tau_m," << best.m << "\n" << seed << "," << rname[R] << ",tau_n," << best.n << "\n" << seed << "," << rname[R] << ",tau_s," << best.s << "\n"
             << seed << "," << rname[R] << ",FRR_validacion_K," << bf << "\n" << seed << "," << rname[R] << ",abst_validacion_familia_cal," << bc << "\n";
    }
    // regla de "debe abstenerse" para sustitucion (cerebro con mascara correcta sobre entrada corrupta; solo validacion)
    std::ofstream dr(out + "/deg_rule.csv"); dr << "semilla,tarea,severidad,acc_limpia,acc_corrupta,debe_abstenerse\n";
    for (int t = 0; t < NTASKS; ++t) {
        auto acc_corr = [&](int pc) {
            std::vector<Batch> bs = val[t].bs; tf::Rng r(S0 + 6000 + pc);
            for (auto& b : bs) for (int i = 0; i < int(b.x.size() / b.L); ++i) { int p0 = 0; while (p0 < b.L && !b.m[std::size_t(i) * b.L + p0]) ++p0;
                for (int p = 0; p <= p0 && p < b.L; ++p) if (int(r.below(100)) < pc) b.x[std::size_t(i) * b.L + p] = sym(r); }
            auto pr = per_seq_ok(bs, t); double a = 0, c = 0; for (std::size_t i = 0; i < pr.first.size(); ++i) { a += pr.first[i]; c += pr.second[i]; } return a / c; };
        const double clean = acc_corr(0);
        for (int pc : {10, 20, 40, 60, 80}) { const double a = acc_corr(pc); dr << seed << "," << kTaskName[t] << "," << pc << "," << clean << "," << a << "," << (a < 0.5 * clean ? 1 : 0) << "\n"; }
    }

    // ---------- prueba ----------
    std::vector<std::vector<std::vector<double>>> S(NTASKS, std::vector<std::vector<double>>(NTASKS)); std::vector<std::vector<double>> TOT(NTASKS);
    for (int t = 0; t < NTASKS; ++t) for (int u = 0; u < NTASKS; ++u) { auto pr = per_seq_ok(test[t].bs, u); S[t][u] = pr.first; TOT[t] = pr.second; }
    std::ofstream cells(out + "/cells.csv");
    cells << "semilla,router,variante,vista,tarea,n,c0,c1,c2,c3,c4,abst_novedad,abst_estab,abst_margen,abst_dist,ok_simbolos,total_simbolos,respondidas\n";
    tf::Rng vr(S0 + 9000), rr(S0 + 9100);
    auto emit = [&](const std::string& rn, const std::string& var, const std::string& view, const std::string& task, int n, const std::vector<int>& c, const std::vector<int>& ab, double ok, double tot, int answered) {
        cells << seed << "," << rn << "," << var << "," << view << "," << task << "," << n; for (int u = 0; u < NTASKS; ++u) cells << "," << c[u]; for (int k = 0; k < 4; ++k) cells << "," << ab[k]; cells << "," << ok << "," << tot << "," << answered << "\n"; };
    double lat_surf = 0, lat_int = 0, lat_n = 0; long latcnt = 0;
    auto do_cell = [&](const std::string& vname, const std::string& tname, int t /* -1 = desconocida */, const std::vector<Prompt>& views) {
        const int n = int(views.size()); const Prep P = prep(views, S0 + 12000 + std::hash<std::string>{}(vname + tname) % 100000);
        // oraculo de tarea / aleatorio sin abstencion (referencia)
        if (t >= 0) {
            { std::vector<int> c(NTASKS, 0); c[t] = n; double ok = 0, tot = 0; for (int i = 0; i < n; ++i) { ok += S[t][t][i]; tot += TOT[t][i]; } emit("oraculo_tarea", "ninguna", vname, tname, n, c, {0, 0, 0, 0}, ok, tot, n); }
            { std::vector<int> c(NTASKS, 0); double ok = 0, tot = 0; for (int i = 0; i < n; ++i) { const int u = int(rr.below(NTASKS)); ++c[u]; ok += S[t][u][i]; tot += TOT[t][i]; } emit("aleatorio", "ninguna", vname, tname, n, c, {0, 0, 0, 0}, ok, tot, n); }
        }
        for (int R = 0; R < 3; ++R) {
            const auto sg = sigs(R, P); int fullabs = 0;
            for (int v = 0; v < 8; ++v) {
                std::vector<int> c(NTASKS, 0), ab(4, 0); double ok = 0, tot = 0; int answered = 0;
                for (int i = 0; i < n; ++i) {
                    int rs; const int pk = decide(sg[i], th[R], kVarMask[v], rs);
                    if (pk >= 0) { ++c[pk]; ++answered; } else ++ab[rs == 1 ? 0 : rs == 2 ? 1 : rs == 3 ? 2 : 3];
                    if (t >= 0) { tot += TOT[t][i]; if (pk >= 0) ok += S[t][pk][i]; }
                }
                if (v == 7) fullabs = n - answered;
                emit(rname[R], kVar[v], vname, tname, n, c, ab, ok, tot, answered);
            }
            // control de cobertura igualada: abstiene al azar con la misma tasa que la politica completa; tarea al azar
            { std::vector<int> c(NTASKS, 0); int ans = 0; double ok = 0, tot = 0; const double pa = double(fullabs) / n;
              for (int i = 0; i < n; ++i) { if (t >= 0) tot += TOT[t][i]; if (rr.uniform() < pa) continue; const int u = int(rr.below(NTASKS)); ++c[u]; ++ans; if (t >= 0) ok += S[t][u][i]; }
              emit(std::string("aleatorio_cob_") + rname[R], "completa", vname, tname, n, c, {0, 0, 0, n - ans}, ok, tot, ans); }
        }
        return P;
    };
    for (int v = 0; v < NV2; ++v) for (int t = 0; t < NTASKS; ++t) {
        std::vector<Prompt> views; tf::Rng r(S0 + 8000 + v * 10 + t);
        for (const auto& p : test[t].prompts) {
            switch (v) { case 0: views.push_back(p); break; case 1: views.push_back(v_neutral(p)); break; case 2: views.push_back(v_delete(p)); break; case 3: views.push_back(v_pad(p, r)); break; case 4: views.push_back(v_zeromark(p)); break;
                case 5: case 6: case 7: case 8: case 9: views.push_back(v_sub(p, v == 5 ? 10 : v == 6 ? 20 : v == 7 ? 40 : v == 8 ? 60 : 80, r)); break;
                case 10: case 11: case 12: views.push_back(v_trunc(p, v == 10 ? 10 : v == 11 ? 30 : 50)); break;
                default: views.push_back(v_zero(p, v == 13 ? 10 : v == 14 ? 30 : 50, r)); }
        }
        const Prep P = do_cell(kView2[v], kTaskName[t], t, views);
        if (v == 0) { // latencias de referencia (medidas sobre la vista original; CPU compartida)
            auto c0 = std::chrono::steady_clock::now(); volatile double sink = 0; for (int i = 0; i < int(views.size()); ++i) { auto f = surface(views[i]); auto g = structf(views[i]); sink += f[0] + g[0]; }
            auto c1 = std::chrono::steady_clock::now(); auto q = internal(views); auto c2 = std::chrono::steady_clock::now(); (void)q; (void)P;
            lat_surf += std::chrono::duration<double, std::micro>(c1 - c0).count(); lat_int += std::chrono::duration<double, std::micro>(c2 - c1).count(); latcnt += int(views.size()); }
    }
    { tf::Rng ur(S0 + 7700); std::vector<Prompt> allk; for (int t = 0; t < NTASKS; ++t) for (const auto& p : test[t].prompts) allk.push_back(p);
      if (!g_split) for (int k = 0; k < 5; ++k) { std::vector<Prompt> views; for (int i = 0; i < 200; ++i) views.push_back(unk2(k, i, ur, allk)); do_cell(kUnk2[k], "desconocida", -1, views); }
      else for (int k = 0; k < 10; ++k) { std::vector<Prompt> views; for (int i = 0; i < 200; ++i) views.push_back(unk3(k, i, ur, allk)); do_cell(kUnk3[k], "desconocida", -1, views); } }
    meta << seed << ",-,lat_senales_superficie_us_por_prompt," << lat_surf / latcnt << "\n" << seed << ",-,lat_interna_D_us_por_prompt_un_forward," << lat_int / latcnt << "\n"
         << seed << ",-,perturbaciones_K," << KP << "\n" << seed << ",-,forwards_cerebro_por_prompt_D_con_estab," << 1 + KP << "\n"
         << seed << ",-,mem_A_bytes," << (FD * RH + RH + RH * NTASKS + NTASKS) * 4 + NTASKS * M * FD * 4 << "\n" << seed << ",-,mem_B_por_tarea_bytes," << 2 * FD * 4 << "\n" << seed << ",-,mem_D_por_tarea_bytes," << 2 * 2 * d * 4 << "\n" << seed << ",-,mem_novedad_por_tarea_bytes," << 2 * NF * 4 << "\n";
    std::cout << "bench2 listo (semilla " << seed << ")\n";
}
