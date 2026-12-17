// [BANCO DE ENRUTAMIENTO DIFÍCIL] Enrutadores A (supervisado con buffer), B (prototipos), D (representación interna de Hyena),
// oráculo y aleatorio sobre el modelo PackNet30 YA ENTRENADO (params.bin y alloc.bin de drhen_freeze_stack --save). No se reentrena el cerebro.
// Vistas que recibe el enrutador (el cerebro siempre recibe la entrada original): orig, neutral (todos los marcadores -> un mismo token),
// sin_marcador (marcadores eliminados), corrupta 20/40/60 %. Tareas desconocidas: "nuevo" (marcador 0 jamás visto) y "ruido".
// Separación de datos: construcción (prototipos, buffer, estandarización) / validación (umbrales de rechazo, solo tareas conocidas) / prueba.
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

int main(int argc, char** argv) {
    std::string mdir = "models/s101", out = "rb_out"; std::uint64_t seed = 101; int d = 32, wf = 16, base = 2, extra = 1, M = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--models") mdir = next(); else if (a == "--seed") seed = std::stoull(next()); else if (a == "--out") out = next();
        else if (a == "--d") d = std::stoi(next()); else if (a == "--wf") wf = std::stoi(next()); else if (a == "--M") M = std::stoi(next());
        else { std::cerr << "opción desconocida " << a << "\n"; return 2; }
    }
    const int total_layers = base + extra * (NTASKS - 1);
    hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = d; cfg.layers = total_layers; cfg.order = 2; cfg.filter_width = wf; cfg.seed = seed; cfg.out_heads = NTASKS;
    hyena::HyenaStackLM<float> model(cfg);
    std::vector<int> alloc(model.params().size());
    { std::ifstream mf(mdir + "/params.bin", std::ios::binary), af(mdir + "/alloc.bin", std::ios::binary);
      if (!mf || !af) { std::cerr << "faltan params.bin/alloc.bin en " << mdir << "\n"; return 2; }
      mf.read(reinterpret_cast<char*>(model.params().data()), std::streamsize(model.params().size() * sizeof(float)));
      af.read(reinterpret_cast<char*>(alloc.data()), std::streamsize(alloc.size() * sizeof(int)));
      if (!mf || !af) { std::cerr << "tamaño de archivo inesperado\n"; return 2; } }
    std::filesystem::create_directories(out);
    auto act_of = [&](int) { return total_layers; };   // packnet: todas las capas activas; la máscara solo anula pesos
    // máscara u: anula los pesos que pertenecen a tareas posteriores; la cabeza u se selecciona con set_active
    auto with_mask = [&](int u, auto&& fn) {
        std::vector<std::pair<std::size_t, float>> saved;
        for (std::size_t i = 0; i < alloc.size(); ++i) if (alloc[i] > u) { saved.emplace_back(i, model.params()[i]); model.params()[i] = 0.f; }
        model.set_active(act_of(u), u); fn();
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
    // representación interna: flujo residual del cerebro bajo la máscara 0 (pesos de la tarea 1, congelados): media sobre posiciones + último estado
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

    // ---------- construcción ----------
    std::vector<Set> cons, val, test;
    for (int t = 0; t < NTASKS; ++t) { cons.push_back(sample(t, 300 / 50 * 50, S0 + 11 + t)); val.push_back(sample(t, 200, S0 + 2000 + t)); test.push_back(sample(t, 200, S0 + 5000 + t)); }
    std::vector<std::vector<std::vector<float>>> cs(NTASKS), ci(NTASKS);
    for (int t = 0; t < NTASKS; ++t) {
        for (const auto& p : cons[t].prompts) cs[t].push_back(surface(p));
        ci[t] = internal(cons[t].prompts);
    }
    // estandarización de la representación interna (media/desv. de la construcción, todas las tareas)
    std::vector<float> imu(2 * d, 0.f), isd(2 * d, 0.f); long cnt = 0;
    for (auto& F : ci) for (auto& f : F) { for (int j = 0; j < 2 * d; ++j) imu[j] += f[j]; ++cnt; }
    for (auto& x : imu) x /= cnt;
    for (auto& F : ci) for (auto& f : F) for (int j = 0; j < 2 * d; ++j) isd[j] += (f[j] - imu[j]) * (f[j] - imu[j]);
    for (auto& x : isd) x = std::sqrt(x / cnt) + 1e-6f;
    auto stdz = [&](std::vector<float> f) { for (int j = 0; j < 2 * d; ++j) f[j] = (f[j] - imu[j]) / isd[j]; return f; };
    for (auto& F : ci) for (auto& f : F) f = stdz(f);
    const Gauss GB = fit(cs, 1e-3f), GD = fit(ci, 1e-2f);
    // B_aug (exploratorio): prototipos ajustados sobre una mezcla de vistas de los datos de construcción (solo tareas conocidas)
    std::vector<std::vector<std::vector<float>>> caug(NTASKS); { tf::Rng gr(S0 + 8800);
        for (int t = 0; t < NTASKS; ++t) for (const auto& p : cons[t].prompts) for (View vw : {ORIG, NEUTRAL, NOMARK, C20}) caug[t].push_back(surface(apply_view(p, vw, gr))); }
    const Gauss GA = fit(caug, 1e-3f);
    // A: MLP entrenado SOLO con el buffer (M vectores por tarea)
    tf::Rng ar(S0 + 77); Mlp A; A.init(ar);
    { std::vector<std::vector<float>> F; std::vector<int> Y;
      for (int t = 0; t < NTASKS; ++t) for (int i = 0; i < M; ++i) { F.push_back(cs[t][i]); Y.push_back(t); }
      for (int it = 0; it < 600; ++it) A.step(F, Y, 1e-2f); }
    auto a_pick = [&](const std::vector<float>& f) {
        std::vector<float> h, z; A.logits(f, h, z); float mx = *std::max_element(z.begin(), z.end()), s = 0; for (auto& q : z) { q = std::exp(q - mx); s += q; }
        int b = 0; for (int k = 1; k < NTASKS; ++k) if (z[k] > z[b]) b = k; float second = 0; for (int k = 0; k < NTASKS; ++k) if (k != b) second = std::max(second, z[k]);
        return Pick{b, double(z[b] / s), double((z[b] - second) / s)};   // score = confianza (mayor es mejor)
    };
    // ---------- calibración del rechazo (solo tareas conocidas, vista orig, conjunto de validación) ----------
    std::vector<double> vB, mB, vD, mD, vA, mA, vG, mG;
    for (int t = 0; t < NTASKS; ++t) {
        auto idv = internal(val[t].prompts);
        for (std::size_t i = 0; i < val[t].prompts.size(); ++i) {
            auto pb = gauss_pick(GB, surface(val[t].prompts[i])); vB.push_back(pb.score); mB.push_back(pb.margin);
            auto pd = gauss_pick(GD, stdz(idv[i])); vD.push_back(pd.score); mD.push_back(pd.margin);
            auto pa = a_pick(surface(val[t].prompts[i])); vA.push_back(pa.score); mA.push_back(pa.margin);
            auto pg = gauss_pick(GA, surface(val[t].prompts[i])); vG.push_back(pg.score); mG.push_back(pg.margin);
        }
    }
    const double tauB = pct(vB, 0.99), dB = pct(mB, 0.01), tauD = pct(vD, 0.99), dD = pct(mD, 0.01), tauA = pct(vA, 0.01), dA = pct(mA, 0.01), tauG = pct(vG, 0.99), dG = pct(mG, 0.01);
    std::ofstream meta(out + "/meta.csv");
    meta << "semilla,clave,valor\n";
    auto M_ = [&](const char* k, double v) { meta << seed << "," << k << "," << v << "\n"; };
    M_("tau_B", tauB); M_("delta_B", dB); M_("tau_D", tauD); M_("delta_D", dD); M_("tau_G", tauG); M_("delta_G", dG); M_("tau_A", tauA); M_("delta_A", dA);
    M_("mem_A_bytes", (FD * RH + RH + RH * NTASKS + NTASKS) * 4 + NTASKS * M * FD * 4); M_("mem_A_por_tarea_bytes", M * FD * 4);
    M_("mem_B_por_tarea_bytes", 2 * FD * 4); M_("mem_D_por_tarea_bytes", 2 * 2 * d * 4); M_("mem_D_estandarizacion_bytes", 2 * 2 * d * 4);

    // ---------- prueba ----------
    std::ofstream conf(out + "/bench_conf.csv"), accf(out + "/bench_acc.csv"), cm(out + "/cost_matrix.csv");
    conf << "semilla,router,vista,tarea,eleccion,n\n"; accf << "semilla,router,vista,tarea,n,respondidas,ok_simbolos,total_simbolos\n"; cm << "semilla,tarea,mascara,precision_simbolo\n";
    std::vector<std::vector<std::vector<double>>> S(NTASKS, std::vector<std::vector<double>>(NTASKS)); std::vector<std::vector<double>> TOT(NTASKS);
    for (int t = 0; t < NTASKS; ++t) for (int u = 0; u < NTASKS; ++u) {
        auto pr = per_seq_ok(test[t].bs, u); S[t][u] = pr.first; TOT[t] = pr.second;
        double a = 0, b = 0; for (std::size_t i = 0; i < pr.first.size(); ++i) { a += pr.first[i]; b += pr.second[i]; }
        cm << seed << "," << kTaskName[t] << "," << kTaskName[u] << "," << a / b << "\n";
    }
    const char* rn[] = {"oraculo", "A_buffer", "B_prototipos", "D_interna", "aleatorio", "B_aug"};
    tf::Rng vr(S0 + 9000), rr(S0 + 9100);
    double lat_us[5] = {0, 0, 0, 0, 0}; long lat_n = 0;
    for (int v = 0; v < NVIEWS; ++v) {
        for (int t = 0; t < NTASKS + 2; ++t) {
            const bool unk = t >= NTASKS;
            std::vector<Prompt> views;
            if (!unk) for (const auto& p : test[t].prompts) views.push_back(apply_view(p, View(v), vr));
            else { tf::Rng ur(S0 + 7000 + t); for (int i = 0; i < 200; ++i) views.push_back(apply_view(unknown_prompt(t - NTASKS, ur), View(v), vr)); }
            const int n = int(views.size());
            std::vector<std::vector<int>> pick(6, std::vector<int>(n, -1));
            auto c0 = std::chrono::steady_clock::now();
            std::vector<std::vector<float>> sf(n); for (int i = 0; i < n; ++i) sf[i] = surface(views[i]);
            auto c1 = std::chrono::steady_clock::now();
            auto iv = internal(views); for (auto& f : iv) f = stdz(f);
            auto c2 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                pick[0][i] = unk ? -1 : t;
                { auto pa = a_pick(sf[i]); pick[1][i] = (pa.score < tauA || pa.margin < dA) ? -1 : pa.best; }
                { auto pb = gauss_pick(GB, sf[i]); pick[2][i] = (pb.score > tauB || pb.margin < dB) ? -1 : pb.best; }
                { auto pd = gauss_pick(GD, iv[i]); pick[3][i] = (pd.score > tauD || pd.margin < dD) ? -1 : pd.best; }
                pick[4][i] = int(rr.below(NTASKS));
                { auto pg = gauss_pick(GA, sf[i]); pick[5][i] = (pg.score > tauG || pg.margin < dG) ? -1 : pg.best; }
            }
            if (v == ORIG && !unk) { lat_us[1] += std::chrono::duration<double, std::micro>(c1 - c0).count(); lat_us[3] += std::chrono::duration<double, std::micro>(c2 - c1).count(); lat_n += n; }
            const std::string tname = unk ? kUnk[t - NTASKS] : kTaskName[t];
            for (int r = 0; r < 6; ++r) {
                if (unk && r == 0) continue;   // el oráculo no existe para tareas desconocidas
                std::vector<int> cnt(NTASKS + 1, 0); double ok = 0, tot = 0; int answered = 0;
                for (int i = 0; i < n; ++i) {
                    const int pk = pick[r][i]; ++cnt[pk < 0 ? NTASKS : pk];
                    if (!unk) { tot += TOT[t][i]; if (pk >= 0) { ok += S[t][pk][i]; ++answered; } }
                }
                for (int u = 0; u <= NTASKS; ++u) conf << seed << "," << rn[r] << "," << kView[v] << "," << tname << "," << (u == NTASKS ? "abstiene" : kTaskName[u]) << "," << cnt[u] << "\n";
                if (!unk) accf << seed << "," << rn[r] << "," << kView[v] << "," << tname << "," << n << "," << answered << "," << ok << "," << tot << "\n";
            }
        }
    }
    M_("latencia_A_us_por_prompt", lat_us[1] / lat_n); M_("latencia_D_us_por_prompt", lat_us[3] / lat_n);
    // latencia de una pasada completa del cerebro (máscara 4, un lote) como referencia
    { auto t0 = std::chrono::steady_clock::now(); int ns = 0; for (const auto& b : test[3].bs) { with_mask(4, [&]() { model.forward(b.x.data(), b.y.data(), int(b.x.size() / b.L), b.L, b.m.data()); }); ns += int(b.x.size() / b.L); }
      M_("latencia_cerebro_us_por_secuencia", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ns); }

    // ---------- uso compartido de pesos protegidos: ablación de los pesos de la tarea k dentro de la máscara de la tarea t>k ----------
    std::ofstream ab(out + "/ablacion.csv"); ab << "semilla,tarea,pesos_de,pesos_ablacionados,precision_completa,precision_sin_k,precision_control_aleatorio\n";
    std::vector<long> nown(NTASKS, 0); for (int a : alloc) if (a >= 0) ++nown[a];
    for (int t = 1; t < NTASKS; ++t) for (int k = 0; k < t; ++k) {
        auto acc_with = [&](const std::vector<char>& kill) {
            std::vector<std::pair<std::size_t, float>> saved; for (std::size_t i = 0; i < kill.size(); ++i) if (kill[i]) { saved.emplace_back(i, model.params()[i]); model.params()[i] = 0.f; }
            auto pr = per_seq_ok(test[t].bs, t); for (auto& q : saved) model.params()[q.first] = q.second;
            double a = 0, b = 0; for (std::size_t i = 0; i < pr.first.size(); ++i) { a += pr.first[i]; b += pr.second[i]; } return a / b; };
        std::vector<char> kill(alloc.size(), 0), rnd(alloc.size(), 0); long nk = 0;
        for (std::size_t i = 0; i < alloc.size(); ++i) if (alloc[i] == k) { kill[i] = 1; ++nk; }
        // control: mismo número de pesos al azar entre los de la máscara t (propiedad ≤ t, excluidos los de k)
        std::vector<std::size_t> pool; for (std::size_t i = 0; i < alloc.size(); ++i) if (alloc[i] >= 0 && alloc[i] <= t && alloc[i] != k) pool.push_back(i);
        tf::Rng cr(S0 + 31 * t + k); for (long j = 0; j < nk && !pool.empty(); ++j) { const std::size_t pidx = cr.below(pool.size()); rnd[pool[pidx]] = 1; }
        const double full = acc_with(std::vector<char>(alloc.size(), 0));
        ab << seed << "," << kTaskName[t] << "," << kTaskName[k] << "," << nk << "," << full << "," << acc_with(kill) << "," << acc_with(rnd) << "\n";
    }
    std::cout << "banco de enrutamiento listo (semilla " << seed << ")\n";
}
