// [EXPERIMENTO A3 — DERIVACION HACIA ASOCIACION: T1 = copy-48, T2 = asociacion; copia de drhen_derive2.cpp (A2) con solo T2=3 y exclusivos declarados = K+576] Copia de drhen_derive.cpp (Experimento A), independiente. Programa independiente (no modifica drhen_freeze_stack.cpp ni nada existente).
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

int main(int argc, char** argv) {
    std::string out = "der_out", models = "models"; std::uint64_t seed = 101; long steps = 3000; int batch = 16, d = 32, wf = 16, base = 2, extra = 1, probe_batches = 64; double lr = 3e-3; long budget = 0;
    std::string variants = "scratch,grad,rand,mag"; std::string z0file; const int T2 = 3;   // T2 = asociacion (indice 3 del banco); ranura de cabeza 1
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--seed") seed = std::stoull(next()); else if (a == "--steps") steps = std::stol(next()); else if (a == "--out") out = next(); else if (a == "--models") models = next();
        else if (a == "--budget") budget = std::stol(next()); else if (a == "--variants") variants = next(); else if (a == "--z0") z0file = next(); else if (a == "--lr") lr = std::stod(next()); else { std::cerr << "opcion desconocida " << a << "\n"; return 2; } }
    const int total_layers = base + extra * (NTASKS - 1), heads = NTASKS;
    hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = d; cfg.layers = total_layers; cfg.order = 2; cfg.filter_width = wf; cfg.seed = seed; cfg.out_heads = heads;
    hyena::HyenaStackLM<float> model(cfg);
    const auto& regions = model.regions(); const std::size_t n = model.params().size();
    std::filesystem::create_directories(out);
    std::vector<int> first_use(V, NTASKS);
    for (int t = 0; t < NTASKS; ++t) { tf::Rng r(999 + t); for (int k = 0; k < 30; ++k) { Batch b = make_batch(t, 8, r); for (int v : b.x) first_use[v] = std::min(first_use[v], t); for (int v : b.y) first_use[v] = std::min(first_use[v], t); } }
    std::vector<unsigned char> prunable(n, 0), layer_other(n, 0); std::vector<int> layer_of(n, -1);
    for (const auto& r : regions) {
        if (r.name.empty() || r.name[0] != 'l') continue;
        const std::string suf = r.name.substr(r.name.find('.') + 1); const int lay = std::stoi(r.name.substr(1, r.name.find('.') - 1));
        const bool mat = suf == "W_in" || suf == "W_out" || suf == "filt_W1" || suf == "filt_W2" || suf == "filt_W3" || suf == "short_w";
        for (std::size_t i = r.offset; i < r.offset + r.size; ++i) { (mat ? prunable : layer_other)[i] = 1; layer_of[i] = lay; }
    }
    long prunable_total = 0; for (auto p : prunable) prunable_total += p;
    auto find_region = [&](const std::string& nm) -> const tf::Region* { for (const auto& r : regions) if (r.name == nm) return &r; return nullptr; };
    auto copy_region = [&](const std::string& dst, const std::string& src) { const auto *a = find_region(dst), *b = find_region(src);
        if (a && b && a->size == b->size) std::copy(model.params().begin() + b->offset, model.params().begin() + b->offset + b->size, model.params().begin() + a->offset); };
    auto set_params = [&](const std::vector<float>& s) { std::copy(s.begin(), s.end(), model.params().begin()); };
    auto ev = [&](int t, int head) { model.set_active(total_layers, head); return evaluate(model, t, 200, seed * 31 + 1000 + t); };
    auto head_mask = [&](int ph) { std::vector<unsigned char> m(n, 0);
        for (const auto& r : regions) if (r.name == "W_head." + std::to_string(ph) || r.name == "norm_f." + std::to_string(ph)) std::fill(m.begin() + r.offset, m.begin() + r.offset + r.size, 1);
        for (int v = 0; v < V; ++v) if (first_use[v] == T2) std::fill(m.begin() + model.emb_offset() + std::size_t(v) * d, m.begin() + model.emb_offset() + std::size_t(v + 1) * d, 1);
        return m; };
    // presupuesto: nº de pesos que PackNet30 asigna a la tarea 2 (alloc.bin de la corrida guardada) y su asignacion (para medir solape)
    std::vector<int> pn_alloc;
    { std::ifstream af(models + "/s" + std::to_string(seed) + "/alloc.bin", std::ios::binary); if (af) { pn_alloc.resize(n); af.read(reinterpret_cast<char*>(pn_alloc.data()), std::streamsize(n * 4)); } }
    long pn_owner1 = 0; if (!pn_alloc.empty()) for (int a : pn_alloc) pn_owner1 += a == 1;
    const long HEAD_P = 544, EMB_P = d; if (budget <= 0) budget = 1000; const long TOTAL_EXCL = budget + HEAD_P + EMB_P;   // [A3] exclusivos declarados = K + 544 (cabeza) + 32 (embedding del marcador nuevo 13)   // 910 exclusivos = 544 de cabeza + 32 del embedding del marcador nuevo + K pesos de matriz

    // ---------------- Z0: entrenamiento de T1 (protocolo identico a la fase 1 de 'plain' con cabezas por tarea) ----------------
    std::cout << "semilla " << seed << " n=" << n << " prunables=" << prunable_total << " presupuesto K=" << budget << " (PackNet30 asigno " << pn_owner1 << " a T2)\n" << std::flush;
    const std::vector<float> Init = model.params();
    double secs_z0 = 0;
    if (!z0file.empty()) { std::ifstream zf(z0file, std::ios::binary); if (!zf) { std::cerr << "no se pudo abrir " << z0file << "\n"; return 2; } std::vector<float> zz(n); zf.read(reinterpret_cast<char*>(zz.data()), std::streamsize(n * 4)); std::copy(zz.begin(), zz.end(), model.params().begin()); }
    else { tf::AdamW<float> opt; tf::Rng rng(seed * 104729 + 0 * 13 + 1); const auto t0 = Clock::now();
      for (long it = 0; it < steps; ++it) { Batch b = make_batch(0, batch, rng); model.set_active(total_layers, 0); opt.lr = lr_at(it, steps, lr); model.zero_grad(); model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data()); model.backward(); opt.step(model); }
      secs_z0 = std::chrono::duration<double>(Clock::now() - t0).count(); }
    const std::vector<float> Z0 = model.params(); const std::uint64_t h0 = fnv(Z0);
    const Acc z0_t1 = ev(0, 0), z0_t2_h0 = ev(T2, 0), z0_t2_h1 = ev(T2, 1);
    std::cout << "Z0 " << (z0file.empty() ? "entrenado" : "cargado de " + z0file) << " (hash " << std::hex << h0 << std::dec << ") " << std::fixed << std::setprecision(0) << secs_z0 << " s: T1 " << std::setprecision(4) << z0_t1.sym << " | T2=asociacion (cabeza 0) " << z0_t2_h0.sym << " | T2 (cabeza 1 sin entrenar) " << z0_t2_h1.sym << "\n" << std::flush;
    if (z0file.empty()) { std::ofstream zf(out + "/Z0.bin", std::ios::binary); zf.write(reinterpret_cast<const char*>(Z0.data()), std::streamsize(n * 4)); } else std::filesystem::copy_file(z0file, out + "/Z0.bin", std::filesystem::copy_options::overwrite_existing);
    std::ofstream res(out + "/derivacion.csv", std::ios::app);
    if (res.tellp() == 0) res << "semilla,metodo,K_seleccionados,modificados,sin_cambio_entre_seleccionados,exclusivos_Z1_total,compartidos_con_Z0,Z0_T1,Z0_T2_cabeza0,Z1_T1,Z1_T2,seg_entrenamiento,recon_us,switch_us,bytes_Z0,bytes_Z1_exclusivos,bytes_copia_completa,solape_con_packnet_T2,i1_hash_Z0,i2_no_seleccionados_iguales,i3_Z0_T1_tras,i4_reconstruccion_bit_exacta,i5_disco_igual_resultados,i6_aislamiento,exclusivos_declarados,paso50,paso90,paso99,inferencia_T2_s_200seq,inferencia_Z0_T1_s_200seq,hash_Z0_antes,hash_Z0_despues,hash_Z1,Z0_T1_despues,bytes_archivo_delta,K_matriz,K_cabeza,K_embedding\n";
    std::ofstream ld(out + "/capas.csv", std::ios::app); if (ld.tellp() == 0) ld << "semilla,metodo,capa,seleccionados,prunables_en_capa\n";
    std::vector<long> prun_layer(total_layers, 0); for (std::size_t i = 0; i < n; ++i) if (prunable[i]) ++prun_layer[layer_of[i]];

    // ---------------- puntuaciones de sensibilidad (gradiente de la perdida de T2 en Z0, cabeza 1 copiada de la 0) ----------------
    std::vector<double> score(n, 0.0);
    { set_params(Z0); copy_region("W_head.1", "W_head.0"); copy_region("norm_f.1", "norm_f.0"); tf::Rng pr(seed * 777 + 1);
      for (int b = 0; b < probe_batches; ++b) { Batch bb = make_batch(T2, batch, pr); model.set_active(total_layers, 1); model.zero_grad(); model.forward(bb.x.data(), bb.y.data(), batch, bb.L, bb.m.data()); model.backward();
          const auto& g = model.grads(); for (std::size_t i = 0; i < n; ++i) if (prunable[i]) score[i] += double(g[i]) * g[i] / probe_batches; } }
    auto select_global = [&](bool top, long K) { std::vector<std::size_t> idx; for (std::size_t i = 0; i < n; ++i) if (prunable[i]) idx.push_back(i);
        std::nth_element(idx.begin(), idx.begin() + std::min<long>(K, long(idx.size())) - 1, idx.end(), [&](std::size_t a, std::size_t b) { return top ? score[a] > score[b] : score[a] < score[b]; });
        idx.resize(std::min<long>(K, long(idx.size()))); return idx; };
    auto select_region = [&](bool use_mag, long K, tf::Rng& rg) { std::vector<std::size_t> out_idx; const double frac = double(K) / double(prunable_total);
        std::map<std::size_t, std::size_t> quota; { std::vector<std::pair<double, std::size_t>> rem; long assigned = 0; for (const auto& r : regions) { if (!prunable[r.offset]) continue; const double ex = frac * r.size; quota[r.offset] = std::size_t(std::floor(ex)); assigned += long(quota[r.offset]); rem.emplace_back(ex - std::floor(ex), r.offset); }
          std::sort(rem.begin(), rem.end(), [](auto& a, auto& b) { return a.first > b.first; }); for (std::size_t k = 0; assigned < K && k < rem.size(); ++k, ++assigned) ++quota[rem[k].second]; }
        for (const auto& r : regions) { if (!prunable[r.offset]) continue; std::vector<std::size_t> idx; for (std::size_t i = r.offset; i < r.offset + r.size; ++i) idx.push_back(i);
            const std::size_t nk = quota[r.offset];
            if (use_mag) std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return std::fabs(Z0[a]) > std::fabs(Z0[b]); });
            else for (std::size_t i = idx.size() - 1; i > 0; --i) std::swap(idx[i], idx[rg.below(std::uint32_t(i + 1))]);
            out_idx.insert(out_idx.end(), idx.begin(), idx.begin() + nk); }
        return out_idx; };

    std::vector<std::string> vlist; { std::stringstream ss(variants); std::string tok; while (std::getline(ss, tok, ',')) if (!tok.empty()) vlist.push_back(tok); }
    for (const auto& name : vlist) {
        long K = budget; std::string kind = name; const auto at = name.find('@'); if (at != std::string::npos) { kind = name.substr(0, at); K = std::stol(name.substr(at + 1)); }
        std::vector<std::size_t> sel; tf::Rng rg(seed * 4242 + 11);
        std::vector<unsigned char> mask = head_mask(1);
        if (kind == "scratch") { K = 0; }
        else if (kind == "grad") sel = select_global(true, K);
        else if (kind == "mag") sel = select_region(true, K, rg);
        else if (kind == "rand") sel = select_region(false, K, rg);
        else { std::cerr << "variante desconocida " << name << "\n"; return 2; }
        if (kind == "scratch") std::fill(mask.begin(), mask.end(), 1);
        for (auto i : sel) mask[i] = 1;
        const long ksel = long(sel.size());
        // ----- entrenamiento de Z1 (parte de Z0 con la cabeza 1 copiada de la 0; solo se actualizan los indices permitidos) -----
        if (kind == "scratch") set_params(Init); else { set_params(Z0); copy_region("W_head.1", "W_head.0"); copy_region("norm_f.1", "norm_f.0"); }
        const std::vector<float> ref = model.params();
        const std::vector<float> Z1init = ref; std::map<int, double> curve;
        tf::AdamW<float> opt; tf::Rng rng(seed * 104729 + 1 * 13 + 1); const auto t0 = Clock::now();
        for (long it = 0; it < steps; ++it) { Batch b = make_batch(T2, batch, rng); model.set_active(total_layers, 1); opt.lr = lr_at(it, steps, lr); model.zero_grad(); model.forward(b.x.data(), b.y.data(), batch, b.L, b.m.data()); model.backward();
            auto& g = model.grads(); auto& p = model.params(); for (std::size_t i = 0; i < n; ++i) if (!mask[i]) g[i] = 0.f; opt.step(model); for (std::size_t i = 0; i < n; ++i) if (!mask[i]) p[i] = ref[i];
            if ((it + 1) % 100 == 0) { model.set_active(total_layers, 1); curve[int(it + 1)] = evaluate(model, T2, 64, seed + 555 + T2).sym; } }
        const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
        const std::vector<float> Z1 = model.params();
        // ----- metricas -----
        const Acc a_t1 = ev(0, 0), a_t2 = ev(T2, 1);
        { std::ofstream cf(out + "/curvas.csv", std::ios::app); if (cf.tellp() == 0) cf << "semilla,metodo,paso,precision_T2_64\n"; for (auto& kv : curve) cf << seed << "," << name << "," << kv.first << "," << kv.second << "\n"; }
        auto first_step = [&](double th) { for (auto& kv : curve) if (kv.second >= th) return kv.first; return -1; };
        const int s50 = first_step(0.5), s90 = first_step(0.9), s99 = first_step(0.99);
        std::vector<double> tinf; for (int k = 0; k < 3; ++k) { auto a = Clock::now(); (void)ev(T2, 1); tinf.push_back(std::chrono::duration<double>(Clock::now() - a).count()); } std::sort(tinf.begin(), tinf.end());
        const std::uint64_t h1 = fnv(Z1);
        long changed = 0, unchanged_sel = 0, nonsel_equal_bad = 0, diff_total = 0;
        std::vector<std::pair<std::uint32_t, float>> delta;   // todo lo que difiere de Z0 (exclusivo de Z1)
        for (std::size_t i = 0; i < n; ++i) { const bool same = std::memcmp(&Z1[i], &Z0[i], 4) == 0; if (!same) { ++diff_total; delta.emplace_back(std::uint32_t(i), Z1[i]); }
            if (!mask[i] && !same) ++nonsel_equal_bad; }
        std::vector<unsigned char> issel(n, 0); for (auto i : sel) issel[i] = 1;
        for (std::size_t i = 0; i < n; ++i) if (issel[i]) { if (std::memcmp(&Z1[i], &Z0[i], 4) == 0) ++unchanged_sel; else ++changed; }
        // i1: Z0 intacto (hash) ; i3: Z0 reevaluada desde el snapshot separado, mismos resultados
        const bool i1 = fnv(Z0) == h0;   // el snapshot de Z0 nunca se paso al optimizador
        set_params(Z0); const Acc z0b_t1 = ev(0, 0), z0b_t2 = ev(T2, 0); const bool i3 = z0b_t1.sym == z0_t1.sym && z0b_t2.sym == z0_t2_h0.sym; const double inf_z0 = [&]{ std::vector<double> t; for (int k = 0; k < 3; ++k) { auto a = Clock::now(); (void)ev(0, 0); t.push_back(std::chrono::duration<double>(Clock::now() - a).count()); } std::sort(t.begin(), t.end()); return t[1]; }();
        // i4/i5: serializar Z1 a disco (solo lo exclusivo), reconstruir desde Z0.bin + delta y comparar bit a bit; reevaluar
        const std::string zf = out + "/Z1_" + name + ".delta"; { std::ofstream f(zf, std::ios::binary); std::uint64_t cnt = delta.size(); f.write(reinterpret_cast<const char*>(&cnt), 8); f.write(reinterpret_cast<const char*>(delta.data()), std::streamsize(delta.size() * sizeof(delta[0]))); }
        std::vector<float> Zd(n); { std::ifstream f(out + "/Z0.bin", std::ios::binary); f.read(reinterpret_cast<char*>(Zd.data()), std::streamsize(n * 4)); }
        const bool z0disk = fnv(Zd) == h0;
        std::vector<std::pair<std::uint32_t, float>> dl; { std::ifstream f(zf, std::ios::binary); std::uint64_t cnt = 0; f.read(reinterpret_cast<char*>(&cnt), 8); dl.resize(cnt); f.read(reinterpret_cast<char*>(dl.data()), std::streamsize(cnt * sizeof(dl[0]))); }
        std::vector<float> Zr = Zd; for (auto& pr : dl) Zr[pr.first] = pr.second;
        const bool i4 = std::memcmp(Zr.data(), Z1.data(), n * 4) == 0 && z0disk;
        set_params(Zr); const Acc r_t1 = ev(0, 0), r_t2 = ev(T2, 1); const bool i5 = r_t1.sym == a_t1.sym && r_t2.sym == a_t2.sym;
        // i6: aislamiento: Z1 reconstruida no comparte memoria con Z0 y modificarla no cambia Z0
        std::vector<float> Zm = Z0; for (auto& pr : dl) Zm[pr.first] = pr.second; const bool distinct = Zm.data() != Z0.data(); for (auto& pr : dl) Zm[pr.first] += 1.f; const bool i6 = distinct && fnv(Z0) == h0 && fnv(Zm) != h0;
        // i2: los parametros no permitidos son bit a bit los de Z0
        const bool i2 = nonsel_equal_bad == 0;
        // costes: reconstruccion Z0 -> Z1 (copia + dispersion) y cambio Z0<->Z1 incremental (solo los indices del delta)
        std::vector<double> tr, ts; std::vector<float> buf(n), cur = Z0;
        for (int k = 0; k < 300; ++k) { auto a = Clock::now(); std::copy(Z0.begin(), Z0.end(), buf.begin()); for (auto& pr : dl) buf[pr.first] = pr.second; tr.push_back(std::chrono::duration<double, std::micro>(Clock::now() - a).count()); }
        for (int k = 0; k < 300; ++k) { auto a = Clock::now(); if (k % 2 == 0) for (auto& pr : dl) cur[pr.first] = pr.second; else for (auto& pr : dl) cur[pr.first] = Z0[pr.first]; ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - a).count()); }
        std::sort(tr.begin(), tr.end()); std::sort(ts.begin(), ts.end());
        long ov = 0; if (!pn_alloc.empty()) for (auto i : sel) ov += pn_alloc[i] == 1;
        const long excl = diff_total; // parametros de Z1 que difieren de Z0 (incluye cabeza 1 propia)
        res << seed << "," << name << "," << ksel << "," << changed << "," << unchanged_sel << "," << excl << "," << long(n) - excl << "," << z0_t1.sym << "," << z0_t2_h0.sym << "," << a_t1.sym << "," << a_t2.sym << "," << secs << "," << tr[tr.size() / 2] << "," << ts[ts.size() / 2]
            << "," << n * 4 << "," << delta.size() * 8 << "," << n * 4 << "," << (pn_alloc.empty() || ksel == 0 ? -1.0 : double(ov) / ksel) << "," << i1 << "," << i2 << "," << i3 << "," << i4 << "," << i5 << "," << i6 << "," << (kind == "scratch" ? long(n) : TOTAL_EXCL) << "," << s50 << "," << s90 << "," << s99 << "," << tinf[1] << "," << inf_z0 << "," << h0 << "," << fnv(Z0) << "," << h1 << "," << z0b_t1.sym << "," << (8 + delta.size() * 8) << "," << ksel << "," << (kind == "scratch" ? 0 : HEAD_P) << "," << (kind == "scratch" ? 0 : EMB_P) << "\n"; res.flush();
        std::vector<long> cl(total_layers, 0); for (auto i : sel) ++cl[layer_of[i]];
        for (int l = 0; l < total_layers; ++l) ld << seed << "," << name << "," << l << "," << cl[l] << "," << prun_layer[l] << "\n"; ld.flush();
        std::cout << "Z1[" << name << "] K=" << ksel << " modificados " << changed << " | Z1 en T1 " << std::setprecision(4) << a_t1.sym << " | Z1 en T2 " << a_t2.sym << " | " << std::setprecision(0) << secs << " s | integridad " << i1 << i2 << i3 << i4 << i5 << i6 << "\n" << std::flush;
    }
}
