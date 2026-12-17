// [EXPERIMENTO "PILA CONGELADA"] ¿Congelar lo aprendido y extender una capa nueva encima evita el olvido? (hipótesis 3DSC, fase 2)
//
// Mismo protocolo de cinco tareas que drhen_hyena_multitask.cpp (mismas tareas, mismos conjuntos de evaluación, AdamW reiniciado por fase).
// Estrategias (--strategy):
//   plain  : entrenamiento secuencial normal (línea base de olvido).
//   replay : como plain, pero con probabilidad --replay-p cada lote es de una tarea anterior elegida al azar.
//   ewc    : como plain, con penalización EWC (Fisher diagonal empírica por tarea, ancla = pesos al terminar cada tarea).
//   stack  : capas base para la tarea 1; cada tarea posterior añade --extra capas ENCIMA y una cabeza propia. Tras cada fase se
//            congela todo lo entrenado (capas, cabeza y filas de embedding de símbolos ya usados). La tarea t se evalúa con las
//            capas base + extra de las tareas 2..t y su cabeza: usa los pesos de abajo pero no los modifica. Requiere conocer la
//            tarea (oráculo): es el límite superior de la idea, sin enrutador.
//   stack + --copy-init 1 : la capa nueva (y su cabeza) arranca como COPIA de la capa (cabeza) anterior en vez de ruido aleatorio.
//   packnet: congelado PARCIAL por importancia (|peso|) en las matrices de las capas. Al terminar cada tarea se conserva la fracción --keep
//            de los pesos libres con mayor |w| (propiedad de esa tarea, congelados), el resto se pone a 0, queda libre para tareas futuras
//            y se reajustan los conservados (--ft-frac de los pasos). La tarea t se evalúa anulando los pesos que pertenecen a tareas posteriores
//            (necesita saber la tarea, como stack). Cabezas por tarea.
// --task-heads 1 da una cabeza de salida por tarea también a plain/replay/ewc (separa el efecto de la cabeza del de congelar).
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
#include <vector>

using namespace drhen;

constexpr int V = 16;
constexpr int SEP_COPY = 11, SEP_REV = 12, SEP_ASSOC = 13, RECALL_A = 14, RECALL_B = 15;
constexpr int NTASKS = 5;
const char* kTaskName[NTASKS] = {"copy-48", "copy-128", "copia-inversa", "asociacion", "recuperacion"};
int PERM[NTASKS] = {0, 1, 2, 3, 4};   // [P2] fase -> tarea del banco (permutacion del orden de aprendizaje)

struct Batch { int L = 0; std::vector<int> x, y; std::vector<std::uint8_t> m; int outs = 0; };

int sym(tf::Rng& r) { return 1 + int(r.below(10)); }

// Genera un lote de B secuencias de la tarea t; todas tienen la misma longitud L.
Batch make_batch(int t, int B, tf::Rng& rng) {
    t = PERM[t];   // [P2] t es el indice de fase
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


int main(int argc, char** argv) {
    std::string strategy = "plain", out = "fs_out", save_dir, selmode = "mag", perm_s, keeps_s; int sel_batches = 64;
    std::uint64_t seed = 101; long steps = 6000; int batch = 16, phases = NTASKS, probe = 100, d = 32, wf = 16, base = 2, extra = 1, layers = -1;
    int task_heads = 0, copy_init = 0, route = 0; double lr = 3e-3, replay_p = 0.3, ewc_lambda = 1000, keep = 0.3, ft_frac = 0.2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--strategy") strategy = next();
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--steps") steps = std::stol(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--phases") phases = std::stoi(next());
        else if (a == "--probe") probe = std::stoi(next());
        else if (a == "--lr") lr = std::stod(next());
        else if (a == "--d") d = std::stoi(next());
        else if (a == "--wf") wf = std::stoi(next());
        else if (a == "--base") base = std::stoi(next());
        else if (a == "--extra") extra = std::stoi(next());
        else if (a == "--layers") layers = std::stoi(next());
        else if (a == "--task-heads") task_heads = std::stoi(next());
        else if (a == "--save") save_dir = next();
        else if (a == "--route") route = std::stoi(next());
        else if (a == "--copy-init") copy_init = std::stoi(next());
        else if (a == "--keep") keep = std::stod(next());
        else if (a == "--ft-frac") ft_frac = std::stod(next());
        else if (a == "--replay-p") replay_p = std::stod(next());
        else if (a == "--ewc-lambda") ewc_lambda = std::stod(next());
        else if (a == "--sel") selmode = next();
        else if (a == "--perm") perm_s = next();
        else if (a == "--keeps") keeps_s = next();
        else if (a == "--sel-batches") sel_batches = std::stoi(next());
        else if (a == "--out") out = next();
        else { std::cerr << "opción desconocida " << a << "\n"; return 2; }
    }
    if (!perm_s.empty()) {   // [P2] p.ej. 0,1,2,4,3
        const char* orig[NTASKS]; for (int i = 0; i < NTASKS; ++i) orig[i] = kTaskName[i];
        std::stringstream ps(perm_s); std::string tok; int i = 0; bool okp = true; std::vector<int> seen(NTASKS, 0);
        while (std::getline(ps, tok, ',') && i < NTASKS) { int v = std::stoi(tok); if (v < 0 || v >= NTASKS || seen[v]) okp = false; else { seen[v] = 1; PERM[i] = v; kTaskName[i] = orig[v]; } ++i; }
        if (!okp || i != NTASKS) { std::cerr << "--perm invalido\n"; return 2; }
    }
    std::vector<double> keeps;   // [P3] fraccion de pesos libres que conserva cada fase (si vacio: --keep para todas)
    { std::stringstream ks(keeps_s); std::string tk; while (std::getline(ks, tk, ',')) keeps.push_back(std::stod(tk)); }
    auto keep_of = [&](int ph) { return ph < int(keeps.size()) ? keeps[ph] : keep; };
    if (selmode != "mag" && selmode != "grad") { std::cerr << "--sel debe ser mag|grad\n"; return 2; }
    const bool stack = strategy == "stack", packnet = strategy == "packnet";
    if (!stack && !packnet && strategy != "plain" && strategy != "replay" && strategy != "ewc") { std::cerr << "estrategia desconocida\n"; return 2; }
    const int total_layers = stack ? base + extra * (NTASKS - 1) : (layers > 0 ? layers : base + extra * (NTASKS - 1));
    const int heads = (stack || packnet || task_heads) ? NTASKS : 1;
    auto head_of = [&](int t) { return heads > 1 ? t : 0; };
    auto act_of = [&](int t) { return stack ? base + extra * t : total_layers; };

    hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = d; cfg.layers = total_layers; cfg.order = 2; cfg.filter_width = wf; cfg.seed = seed; cfg.out_heads = heads;
    hyena::HyenaStackLM<float> model(cfg);
    const auto& regions = model.regions();
    std::filesystem::create_directories(out);

    // primer uso de cada símbolo (para congelar solo las filas de embedding ya utilizadas)
    std::vector<int> first_use(V, NTASKS);
    for (int t = 0; t < NTASKS; ++t) {
        tf::Rng r(999 + t);
        for (int k = 0; k < 30; ++k) { Batch b = make_batch(t, 8, r); for (int v : b.x) first_use[v] = std::min(first_use[v], t); for (int v : b.y) first_use[v] = std::min(first_use[v], t); }
    }
    // máscara de parámetros entrenables por fase (solo estrategia stack)
    auto train_mask = [&](int ph) {
        std::vector<unsigned char> m(model.params().size(), 0);
        const int lo = ph == 0 ? 0 : base + extra * (ph - 1), hi = base + extra * ph;
        for (const auto& r : regions) {
            bool on = false;
            for (int l = lo; l < hi; ++l) if (r.name.rfind("l" + std::to_string(l) + ".", 0) == 0) on = true;
            if (r.name == "W_head." + std::to_string(ph) || r.name == "norm_f." + std::to_string(ph)) on = true;
            if (on) std::fill(m.begin() + r.offset, m.begin() + r.offset + r.size, 1);
        }
        for (int v = 0; v < V; ++v)
            if (first_use[v] == ph) std::fill(m.begin() + model.emb_offset() + std::size_t(v) * d, m.begin() + model.emb_offset() + std::size_t(v + 1) * d, 1);
        return m;
    };

    // packnet: propiedad de cada parámetro (-1 = libre)
    std::vector<int> alloc(model.params().size(), -1);
    std::vector<unsigned char> prunable(model.params().size(), 0), layer_other(model.params().size(), 0);
    for (const auto& r : regions) {
        if (r.name.empty() || r.name[0] != 'l') continue;
        const std::string suf = r.name.substr(r.name.find('.') + 1);
        const bool mat = suf == "W_in" || suf == "W_out" || suf == "filt_W1" || suf == "filt_W2" || suf == "filt_W3" || suf == "short_w";
        std::fill((mat ? prunable : layer_other).begin() + r.offset, (mat ? prunable : layer_other).begin() + r.offset + r.size, 1);
    }
    auto pn_mask = [&](int ph, bool kept_only) {
        std::vector<unsigned char> m(model.params().size(), 0);
        for (std::size_t i = 0; i < m.size(); ++i) {
            if (prunable[i]) m[i] = kept_only ? (alloc[i] == ph) : (alloc[i] == -1 || alloc[i] == ph);
            else if (layer_other[i]) m[i] = ph == 0;           // normas, sesgos, skip: se entrenan en la tarea 1 y quedan fijos
        }
        for (const auto& r : regions)
            if (r.name == "W_head." + std::to_string(ph) || r.name == "norm_f." + std::to_string(ph)) std::fill(m.begin() + r.offset, m.begin() + r.offset + r.size, 1);
        for (int v = 0; v < V; ++v)
            if (first_use[v] == ph) std::fill(m.begin() + model.emb_offset() + std::size_t(v) * d, m.begin() + model.emb_offset() + std::size_t(v + 1) * d, 1);
        return m;
    };
    auto find_region = [&](const std::string& name) -> const tf::Region* {
        for (const auto& r : regions) if (r.name == name) return &r;
        return nullptr;
    };
    auto copy_region = [&](const std::string& dst, const std::string& src) {
        const auto *a = find_region(dst), *b = find_region(src);
        if (a && b && a->size == b->size) std::copy(model.params().begin() + b->offset, model.params().begin() + b->offset + b->size, model.params().begin() + a->offset);
    };
    // evaluación de la tarea t (packnet: anula los pesos que pertenecen a tareas posteriores)
    auto eval_task = [&](int t, int E, std::uint64_t es) {
        model.set_active(act_of(t), head_of(t));
        if (!packnet) return evaluate(model, t, E, es);
        std::vector<std::pair<std::size_t, float>> saved;
        for (std::size_t i = 0; i < alloc.size(); ++i)
            if (prunable[i] && alloc[i] > t) { saved.emplace_back(i, model.params()[i]); model.params()[i] = 0.f; }
        const Acc a = evaluate(model, t, E, es);
        for (auto& pr : saved) model.params()[pr.first] = pr.second;
        return a;
    };

    std::cout << "estrategia " << strategy << " semilla " << seed << " capas " << total_layers << " d " << d << " cabezas " << heads
              << " parámetros " << model.parameter_count() << " pasos/fase " << steps << "\n" << std::flush;
    std::ofstream ev(out + "/eval.csv"), cv(out + "/curves.csv");
    ev << "estrategia,semilla,fase,tarea_entrenada,tarea_evaluada,simbolo,secuencia,segundos_fase,parametros_entrenables\n";
    cv << "estrategia,semilla,fase,tarea,paso,simbolo_probe\n";

    std::vector<std::vector<float>> snaps; std::vector<std::vector<unsigned char>> masks;      // verificación del congelado
    std::vector<std::vector<float>> fisher, anchor;                                           // EWC
    std::vector<std::vector<double>> acc_matrix;
    tf::Rng sel(seed * 7 + 5);

    // ======== ENRUTADORES (solo packnet, --route 1): elegir la máscara SIN que se indique la tarea ========
    // Entrada del enrutador: el prompt (tokens hasta el primer token de salida): histograma de símbolos, último token y log(longitud).
    constexpr int FD = V + V + 1, RH = 24;
    auto prompt_feat = [&](const Batch& b, int i, bool noisy, tf::Rng& nr) {
        std::vector<float> f(FD, 0.f);
        int p0 = 0; while (p0 < b.L && !b.m[std::size_t(i) * b.L + p0]) ++p0;
        const int len = p0 + 1;
        for (int p = 0; p < len; ++p) {
            int tok = b.x[std::size_t(i) * b.L + p];
            if (noisy && p < len - 1 && nr.below(100) < 20) tok = 1 + int(nr.below(10));   // 20 % de tokens del prompt corrompidos
            f[tok] += 1.f / len;
            if (p == len - 1) f[V + tok] = 1.f;
        }
        f[2 * V] = std::log(float(len)) / 5.f;
        return f;
    };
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
    tf::Rng rr(seed * 977 + 3), rn(seed * 131 + 9);
    Mlp A_seq, A_buf; A_seq.init(rr); A_buf.init(rr);
    std::vector<std::vector<std::vector<float>>> buffer;               // M vectores de características por tarea pasada (solo A_buf)
    std::vector<std::vector<float>> proto_mu, proto_var;               // B: media y varianza diagonal por tarea
    const int BUF_M = 32, RSTEPS = 400;
    std::ofstream rc, ra, cm, pw;
    if (route) {
        rc.open(out + "/routing_conf.csv"); ra.open(out + "/routing_acc.csv"); cm.open(out + "/cost_matrix.csv"); pw.open(out + "/pesos.csv");
        rc << "semilla,fase,router,tarea_real,mascara_elegida,n\n"; ra << "semilla,fase,router,tarea_real,precision_simbolo,identificacion\n";
        cm << "semilla,tarea,mascara,precision_simbolo\n"; pw << "semilla,fase,dueno,pesos\n";
    }
    const bool masked = stack || packnet;
    for (int ph = 0; ph < phases; ++ph) {
        tf::AdamW<float> opt; tf::Rng rng(seed * 104729 + ph * 13 + 1);
        std::vector<unsigned char> mask; std::vector<float> ref;
        std::size_t trainable = model.parameter_count();
        if (stack && copy_init && ph > 0) {   // la capa nueva y su cabeza arrancan como copia de lo anterior
            const int lo = base + extra * (ph - 1), hi = base + extra * ph;
            for (int l = lo; l < hi; ++l)
                for (const auto& r : regions)
                    if (r.name.rfind("l" + std::to_string(l) + ".", 0) == 0)
                        copy_region(r.name, "l" + std::to_string(l - extra) + r.name.substr(r.name.find('.')));
            copy_region("W_head." + std::to_string(ph), "W_head." + std::to_string(ph - 1));
            copy_region("norm_f." + std::to_string(ph), "norm_f." + std::to_string(ph - 1));
        }
        if (stack) mask = train_mask(ph);
        if (packnet) mask = pn_mask(ph, false);
        if (masked) { ref = model.params(); trainable = std::size_t(std::count(mask.begin(), mask.end(), 1)); }
        const auto t0 = std::chrono::steady_clock::now();
        auto run_steps = [&](long n, double lrp, bool do_probe) {
            for (long it = 0; it < n; ++it) {
                int task = ph;
                if (strategy == "replay" && ph > 0 && double(sel.below(1000000)) / 1e6 < replay_p) task = int(sel.below(ph));
                Batch b = make_batch(task, batch, rng);
                model.set_active(act_of(task), head_of(task));
                opt.lr = lr_at(it, n, lrp);
                model.zero_grad();
                model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data());
                model.backward();
                auto& g = model.grads(); auto& p = model.params();
                if (strategy == "ewc")
                    for (int k = 0; k < ph; ++k)
                        for (std::size_t i = 0; i < p.size(); ++i) g[i] += float(ewc_lambda) * fisher[k][i] * (p[i] - anchor[k][i]);
                if (masked) for (std::size_t i = 0; i < p.size(); ++i) if (!mask[i]) g[i] = 0.f;
                opt.step(model);
                if (masked) for (std::size_t i = 0; i < p.size(); ++i) if (!mask[i]) p[i] = ref[i];
                if (do_probe && probe > 0 && (it + 1) % probe == 0) {
                    model.set_active(act_of(ph), head_of(ph));
                    cv << strategy << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << it + 1 << "," << evaluate(model, ph, 64, seed + 555 + ph).sym << "\n";
                }
            }
        };
        run_steps(steps, lr, true);
        if (packnet) {
            if (ph < NTASKS - 1) {   // poda por importancia: conservar la fracción `keep` de los pesos libres con mayor |w|
                std::vector<float> imp;   // [P2] importancia de Taylor de primer orden: w^2 * media(g^2) sobre sel_batches lotes de la tarea actual
                if (selmode == "grad") {
                    imp.assign(model.params().size(), 0.f); tf::Rng ir(seed * 31 + 99 + ph); model.set_active(act_of(ph), head_of(ph));
                    for (int n = 0; n < sel_batches; ++n) { Batch b = make_batch(ph, batch, ir); model.zero_grad(); model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data()); model.backward(); for (std::size_t i = 0; i < imp.size(); ++i) imp[i] += model.grads()[i] * model.grads()[i] / float(sel_batches); }
                    for (std::size_t i = 0; i < imp.size(); ++i) imp[i] *= model.params()[i] * model.params()[i];
                }
                for (const auto& r : regions) {
                    if (!prunable[r.offset]) continue;
                    std::vector<std::pair<float, std::size_t>> fr;
                    for (std::size_t i = r.offset; i < r.offset + r.size; ++i) if (alloc[i] == -1) fr.emplace_back(selmode == "grad" ? imp[i] : std::fabs(model.params()[i]), i);
                    std::sort(fr.begin(), fr.end(), [](auto& x, auto& y) { return x.first > y.first; });
                    const std::size_t nk = std::size_t(std::ceil(keep_of(ph) * fr.size()));
                    for (std::size_t k = 0; k < fr.size(); ++k) { if (k < nk) alloc[fr[k].second] = ph; else model.params()[fr[k].second] = 0.f; }
                }
                mask = pn_mask(ph, true); ref = model.params(); opt = tf::AdamW<float>();
                run_steps(std::max<long>(1, long(steps * ft_frac)), lr * 0.3, false);
            } else {
                for (std::size_t i = 0; i < alloc.size(); ++i) if (prunable[i] && alloc[i] == -1) alloc[i] = ph;
                mask = pn_mask(ph, true);
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (masked) { snaps.push_back(model.params()); masks.push_back(mask); }
        if (strategy == "ewc") {  // Fisher diagonal empírica: media de g^2 por secuencia de la tarea recién aprendida
            std::vector<float> F(model.params().size(), 0.f); tf::Rng fr(seed * 31 + 77 + ph); const int N = 200;
            model.set_active(act_of(ph), head_of(ph));
            for (int n = 0; n < N; ++n) {
                Batch b = make_batch(ph, 1, fr);
                model.zero_grad(); model.forward(b.x.data(), b.y.data(), 1, b.L, b.m.data()); model.backward();
                for (std::size_t i = 0; i < F.size(); ++i) F[i] += model.grads()[i] * model.grads()[i] / N;
            }
            fisher.push_back(F); anchor.push_back(model.params());
        }
        std::cout << "fase " << ph + 1 << " (" << kTaskName[ph] << ") entrenada en " << std::fixed << std::setprecision(0) << secs << " s:";
        std::vector<double> row;
        for (int t = 0; t < NTASKS; ++t) {
            const Acc a = eval_task(t, 200, seed * 31 + 1000 + t);
            row.push_back(a.sym);
            ev << strategy << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << kTaskName[t] << "," << a.sym << "," << a.seq << "," << secs << "," << trainable << "\n";
            std::cout << " " << std::setprecision(3) << a.sym;
        }

        if (packnet && route) {
            // 1) actualizar enrutadores con los datos de la tarea recién aprendida
            std::vector<std::vector<float>> cur; for (int n = 0; n < 8; ++n) { Batch b = make_batch(ph, 64, rr); for (int i = 0; i < 64; ++i) cur.push_back(prompt_feat(b, i, false, rn)); }
            for (int it = 0; it < RSTEPS; ++it) {
                std::vector<std::vector<float>> F; std::vector<int> Y;
                for (int i = 0; i < 64; ++i) { F.push_back(cur[rr.below(cur.size())]); Y.push_back(ph); }
                A_seq.step(F, Y, 1e-2f);
                std::vector<std::vector<float>> F2 = F; std::vector<int> Y2 = Y;
                F2.resize(32); Y2.resize(32);
                for (int k = 0; k < ph; ++k) for (int q = 0; q < 32 / std::max(1, ph) + 1 && F2.size() < 64; ++q) { F2.push_back(buffer[k][rr.below(buffer[k].size())]); Y2.push_back(k); }
                A_buf.step(F2, Y2, 1e-2f);
            }
            buffer.emplace_back(cur.begin(), cur.begin() + BUF_M);
            { std::vector<float> mu(FD, 0.f), var(FD, 0.f); const int N = 500;
              for (int n = 0; n < N; ++n) for (int i = 0; i < FD; ++i) mu[i] += cur[n % cur.size()][i] / N;
              for (int n = 0; n < N; ++n) for (int i = 0; i < FD; ++i) { const float dlt = cur[n % cur.size()][i] - mu[i]; var[i] += dlt * dlt / N; }
              proto_mu.push_back(mu); proto_var.push_back(var); }
            // 2) puntuar cada secuencia de cada tarea vista bajo cada máscara candidata (misma muestra para todos los enrutadores)
            const int nseen = ph + 1;
            auto per_seq_ok = [&](const std::vector<Batch>& bs, int u, std::vector<double>& tot) {
                model.set_active(act_of(u), head_of(u));
                std::vector<std::pair<std::size_t, float>> saved;
                for (std::size_t i = 0; i < alloc.size(); ++i) if (prunable[i] && alloc[i] > u) { saved.emplace_back(i, model.params()[i]); model.params()[i] = 0.f; }
                std::vector<double> ok; tot.clear();
                for (const auto& b : bs) {
                    const int B = int(b.x.size() / b.L);
                    model.forward(b.x.data(), b.y.data(), B, b.L, b.m.data());
                    const auto& lg = model.logits();
                    for (int i = 0; i < B; ++i) {
                        double o = 0, tt = 0;
                        for (int p = 0; p < b.L; ++p) {
                            const std::size_t n = std::size_t(i) * b.L + p; if (!b.m[n]) continue;
                            int best = 0; for (int v2 = 1; v2 < V; ++v2) if (lg[n * V + v2] > lg[n * V + best]) best = v2;
                            o += best == b.y[n]; tt += 1;
                        }
                        ok.push_back(o); tot.push_back(tt);
                    }
                }
                for (auto& pr : saved) model.params()[pr.first] = pr.second;
                return ok;
            };
            const char* names[] = {"oracle", "A_seq", "A_buf", "B", "aleatorio", "A_buf_ruido", "B_ruido"};
            for (int t = 0; t < nseen; ++t) {
                tf::Rng er(seed * 31 + 1000 + t); std::vector<Batch> bs;
                for (int k = 0; k < 4; ++k) bs.push_back(make_batch(t, 50, er));
                std::vector<std::vector<double>> S(nseen); std::vector<double> tot;
                for (int u = 0; u < nseen; ++u) S[u] = per_seq_ok(bs, u, tot);
                if (ph == phases - 1) for (int u = 0; u < nseen; ++u) { double a = 0, b2 = 0; for (std::size_t i = 0; i < tot.size(); ++i) { a += S[u][i]; b2 += tot[i]; } cm << seed << "," << kTaskName[t] << "," << kTaskName[u] << "," << a / b2 << "\n"; }
                std::vector<std::vector<int>> pick(7, std::vector<int>(tot.size(), 0));
                std::size_t i = 0;
                for (const auto& b : bs) for (int q = 0; q < int(b.x.size() / b.L); ++q, ++i) {
                    const auto f = prompt_feat(b, q, false, rn), fn = prompt_feat(b, q, true, rn);
                    std::vector<float> h, z;
                    auto arg = [&](const Mlp& M, const std::vector<float>& ff) { M.logits(ff, h, z); int best = 0; for (int k = 1; k < nseen; ++k) if (z[k] > z[best]) best = k; return best; };
                    auto protoc = [&](const std::vector<float>& ff) { int best = 0; double bs2 = 1e300;
                        for (int k = 0; k < nseen; ++k) { double sc = 0; for (int j = 0; j < FD; ++j) { const double vv = std::max(1e-3f, proto_var[k][j]); const double dd = ff[j] - proto_mu[k][j]; sc += dd * dd / vv + std::log(vv); } if (sc < bs2) { bs2 = sc; best = k; } }
                        return best; };
                    pick[0][i] = t; pick[1][i] = arg(A_seq, f); pick[2][i] = arg(A_buf, f); pick[3][i] = protoc(f);
                    pick[4][i] = int(rn.below(nseen)); pick[5][i] = arg(A_buf, fn); pick[6][i] = protoc(fn);
                }
                for (int r = 0; r < 7; ++r) {
                    double a = 0, b2 = 0, idn = 0; std::vector<int> cnt(nseen, 0);
                    for (std::size_t k = 0; k < tot.size(); ++k) { a += S[pick[r][k]][k]; b2 += tot[k]; idn += pick[r][k] == t; ++cnt[pick[r][k]]; }
                    ra << seed << "," << ph + 1 << "," << names[r] << "," << kTaskName[t] << "," << a / b2 << "," << idn / tot.size() << "\n";
                    for (int u = 0; u < nseen; ++u) rc << seed << "," << ph + 1 << "," << names[r] << "," << kTaskName[t] << "," << kTaskName[u] << "," << cnt[u] << "\n";
                }
            }
            for (int k = -1; k < NTASKS; ++k) { long c = 0; for (std::size_t i = 0; i < alloc.size(); ++i) if (prunable[i] && alloc[i] == k) ++c; pw << seed << "," << ph + 1 << "," << (k < 0 ? "libre" : kTaskName[k]) << "," << c << "\n"; }
            rc.flush(); ra.flush(); cm.flush(); pw.flush();
            std::cout << "  enrutamiento fase " << ph + 1 << " listo\n" << std::flush;
        }
        acc_matrix.push_back(row);
        std::cout << "\n" << std::flush; ev.flush(); cv.flush();
    }
    // verificación: lo congelado no cambió en ninguna fase posterior
    std::string verdict = "n/a";
    if (masked) {
        bool ok = true;
        for (std::size_t k = 0; k < snaps.size(); ++k)
            for (std::size_t i = 0; i < snaps[k].size(); ++i) if (masks[k][i] && snaps[k][i] != model.params()[i]) { ok = false; break; }
        verdict = ok ? "OK" : "FALLA";
    }
    if (!save_dir.empty()) {   // guarda pesos y propiedad de cada peso (para pruebas posteriores sin reentrenar)
        std::filesystem::create_directories(save_dir);
        std::ofstream mf(save_dir + "/params.bin", std::ios::binary); mf.write(reinterpret_cast<const char*>(model.params().data()), std::streamsize(model.params().size() * sizeof(float)));
        std::ofstream af(save_dir + "/alloc.bin", std::ios::binary); af.write(reinterpret_cast<const char*>(alloc.data()), std::streamsize(alloc.size() * sizeof(int)));
    }
    // resumen
    const int last = int(acc_matrix.size()) - 1;
    double fin = 0, forg = 0; int nf = 0;
    for (int t = 0; t <= last; ++t) fin += acc_matrix[last][t];
    fin /= (last + 1);
    for (int t = 0; t < last; ++t) { double best = 0; for (int p = t; p <= last; ++p) best = std::max(best, acc_matrix[p][t]); forg += best - acc_matrix[last][t]; ++nf; }
    std::ofstream sm(out + "/resumen.csv");
    sm << "estrategia,semilla,parametros,precision_final_media,olvido_medio,congelado_verificado,pasos_por_fase\n"
       << strategy << "," << seed << "," << model.parameter_count() << "," << fin << "," << (nf ? forg / nf : 0.0) << "," << verdict << "," << steps << "\n";
    std::cout << "RESUMEN precisión final media " << std::setprecision(3) << fin << " olvido medio " << (nf ? forg / nf : 0.0) << " congelado verificado: " << verdict << "\n";
}
