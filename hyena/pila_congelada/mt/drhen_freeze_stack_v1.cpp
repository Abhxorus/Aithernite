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


int main(int argc, char** argv) {
    std::string strategy = "plain", out = "fs_out";
    std::uint64_t seed = 101; long steps = 6000; int batch = 16, phases = NTASKS, probe = 100, d = 32, wf = 16, base = 2, extra = 1, layers = -1;
    int task_heads = 0; double lr = 3e-3, replay_p = 0.3, ewc_lambda = 1000;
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
        else if (a == "--replay-p") replay_p = std::stod(next());
        else if (a == "--ewc-lambda") ewc_lambda = std::stod(next());
        else if (a == "--out") out = next();
        else { std::cerr << "opción desconocida " << a << "\n"; return 2; }
    }
    const bool stack = strategy == "stack";
    if (!stack && strategy != "plain" && strategy != "replay" && strategy != "ewc") { std::cerr << "estrategia desconocida\n"; return 2; }
    const int total_layers = stack ? base + extra * (NTASKS - 1) : (layers > 0 ? layers : base + extra * (NTASKS - 1));
    const int heads = (stack || task_heads) ? NTASKS : 1;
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

    std::cout << "estrategia " << strategy << " semilla " << seed << " capas " << total_layers << " d " << d << " cabezas " << heads
              << " parámetros " << model.parameter_count() << " pasos/fase " << steps << "\n" << std::flush;
    std::ofstream ev(out + "/eval.csv"), cv(out + "/curves.csv");
    ev << "estrategia,semilla,fase,tarea_entrenada,tarea_evaluada,simbolo,secuencia,segundos_fase,parametros_entrenables\n";
    cv << "estrategia,semilla,fase,tarea,paso,simbolo_probe\n";

    std::vector<std::vector<float>> snaps; std::vector<std::vector<unsigned char>> masks;      // verificación del congelado
    std::vector<std::vector<float>> fisher, anchor;                                           // EWC
    std::vector<std::vector<double>> acc_matrix;
    tf::Rng sel(seed * 7 + 5);
    for (int ph = 0; ph < phases; ++ph) {
        tf::AdamW<float> opt; tf::Rng rng(seed * 104729 + ph * 13 + 1);
        std::vector<unsigned char> mask; std::vector<float> ref;
        std::size_t trainable = model.parameter_count();
        if (stack) { mask = train_mask(ph); ref = model.params(); trainable = std::size_t(std::count(mask.begin(), mask.end(), 1)); }
        const auto t0 = std::chrono::steady_clock::now();
        for (long it = 0; it < steps; ++it) {
            int task = ph;
            if (strategy == "replay" && ph > 0 && double(sel.below(1000000)) / 1e6 < replay_p) task = int(sel.below(ph));
            Batch b = make_batch(task, batch, rng);
            model.set_active(act_of(task), head_of(task));
            opt.lr = lr_at(it, steps, lr);
            model.zero_grad();
            model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data());
            model.backward();
            auto& g = model.grads(); auto& p = model.params();
            if (strategy == "ewc")
                for (int k = 0; k < ph; ++k)
                    for (std::size_t i = 0; i < p.size(); ++i) g[i] += float(ewc_lambda) * fisher[k][i] * (p[i] - anchor[k][i]);
            if (stack) for (std::size_t i = 0; i < p.size(); ++i) if (!mask[i]) g[i] = 0.f;
            opt.step(model);
            if (stack) for (std::size_t i = 0; i < p.size(); ++i) if (!mask[i]) p[i] = ref[i];
            if (probe > 0 && (it + 1) % probe == 0) {
                model.set_active(act_of(ph), head_of(ph));
                cv << strategy << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << it + 1 << "," << evaluate(model, ph, 64, seed + 555 + ph).sym << "\n";
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (stack) { snaps.push_back(model.params()); masks.push_back(mask); }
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
            model.set_active(act_of(t), head_of(t));
            const Acc a = evaluate(model, t, 200, seed * 31 + 1000 + t);
            row.push_back(a.sym);
            ev << strategy << "," << seed << "," << ph + 1 << "," << kTaskName[ph] << "," << kTaskName[t] << "," << a.sym << "," << a.seq << "," << secs << "," << trainable << "\n";
            std::cout << " " << std::setprecision(3) << a.sym;
        }
        acc_matrix.push_back(row);
        std::cout << "\n" << std::flush; ev.flush(); cv.flush();
    }
    // verificación: lo congelado no cambió en ninguna fase posterior
    std::string verdict = "n/a";
    if (stack) {
        bool ok = true;
        for (std::size_t k = 0; k < snaps.size(); ++k)
            for (std::size_t i = 0; i < snaps[k].size(); ++i) if (masks[k][i] && snaps[k][i] != model.params()[i]) { ok = false; break; }
        verdict = ok ? "OK" : "FALLA";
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
