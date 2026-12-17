// [PRUEBA M1 DE ALMACENAMIENTO/RECUPERACION DE CONFIGURACIONES] Independiente (no modifica nada). Carga los pesos PackNet30 YA ENTRENADOS (params.bin/alloc.bin).
// Compara 4 disposiciones de almacenamiento del MISMO aprendizaje: A PackNet convencional (pesos + etiqueta int32, mascara aplicada en sitio),
// B configuraciones completas, C diferencial por parches, D dispersa (pool + etiquetas de 3 bits + sobrescrituras). No entrena: el aprendizaje es el mismo.
// Mide: exactitud real del cerebro con la configuracion reconstruida, RAM, disco, reconstruccion, SWITCH, capacidad restante, y un test de fallo por
// modificacion in situ de pesos compartidos.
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
#include <cstring>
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


using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

struct StoreFull { std::vector<std::vector<float>> cfg; };                       // B
struct StoreDiff { std::vector<std::pair<std::uint32_t, float>> always; std::vector<float> base0; std::vector<std::vector<std::pair<std::uint32_t, float>>> patch; };   // C: config0 dispersa + parches por tarea (indice, valor)
struct StoreSparse { std::vector<float> pool; std::vector<std::uint8_t> lab3; std::vector<std::pair<std::uint32_t, float>> over; };  // D: pool + etiquetas 3 bits (valor 0 = libre, 1..5 = tarea+1) + overrides vacios
struct StorePack { std::vector<float> w; std::vector<int> owner; };              // A
int lab_get(const std::vector<std::uint8_t>& l, std::size_t i) { const std::size_t b = i * 3, by = b >> 3; const int sh = int(b & 7); int v = (l[by] >> sh); if (sh > 5) v |= l[by + 1] << (8 - sh); return v & 7; }
void lab_set(std::vector<std::uint8_t>& l, std::size_t i, int v) { const std::size_t b = i * 3, by = b >> 3; const int sh = int(b & 7); l[by] = std::uint8_t((l[by] & ~(7 << sh)) | (v << sh)); if (sh > 5) l[by + 1] = std::uint8_t((l[by + 1] & ~(7 >> (8 - sh))) | (v >> (8 - sh))); }

int main(int argc, char** argv) {
    std::string mdir = "models/s101", out = "md_out"; std::uint64_t seed = 101; int d = 32, wf = 16;
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--models") mdir = next(); else if (a == "--seed") seed = std::stoull(next()); else if (a == "--out") out = next(); else { std::cerr << "opcion desconocida " << a << "\n"; return 2; } }
    const int total_layers = 2 + (NTASKS - 1);
    hyena::StackConfig cfg; cfg.vocab = V; cfg.d_model = d; cfg.layers = total_layers; cfg.order = 2; cfg.filter_width = wf; cfg.seed = seed; cfg.out_heads = NTASKS;
    hyena::HyenaStackLM<float> model(cfg);
    const std::size_t n = model.params().size();
    std::vector<int> alloc(n);
    { std::ifstream mf(mdir + "/params.bin", std::ios::binary), af(mdir + "/alloc.bin", std::ios::binary); if (!mf || !af) { std::cerr << "faltan archivos\n"; return 2; }
      mf.read(reinterpret_cast<char*>(model.params().data()), std::streamsize(n * 4)); af.read(reinterpret_cast<char*>(alloc.data()), std::streamsize(n * 4)); }
    const std::vector<float> P0 = model.params();
    std::filesystem::create_directories(out);

    // --- datos de prueba (mismas semillas de flujo que el banco: S0+5000+t) ---
    const std::uint64_t S0 = seed * 6151;
    std::vector<std::vector<Batch>> tb(NTASKS);
    for (int t = 0; t < NTASKS; ++t) { tf::Rng r(S0 + 5000 + t); for (int k = 0; k < 4; ++k) tb[t].push_back(make_batch(t, 50, r)); }
    auto acc_cfg = [&](const std::vector<float>& W, int t) {     // exactitud por simbolo con la configuracion W y la cabeza t
        std::copy(W.begin(), W.end(), model.params().begin()); model.set_active(total_layers, t);
        double ok = 0, tot = 0;
        for (const auto& b : tb[t]) { const int B = int(b.x.size() / b.L); model.forward(b.x.data(), b.y.data(), B, b.L, b.m.data()); const auto& lg = model.logits();
            for (int i = 0; i < B; ++i) for (int p = 0; p < b.L; ++p) { const std::size_t q = std::size_t(i) * b.L + p; if (!b.m[q]) continue; int best = 0; for (int v = 1; v < V; ++v) if (lg[q * V + v] > lg[q * V + best]) best = v; ok += best == b.y[q]; tot += 1; } }
        return ok / tot; };
    auto cfg_ref = [&](int t) { std::vector<float> w(n); for (std::size_t i = 0; i < n; ++i) w[i] = (alloc[i] < 0 || alloc[i] <= t) ? P0[i] : 0.f; return w; };  // referencia: definicion de PackNet30 (-1 = parametros siempre activos: no podables)

    // --- construccion de las 4 disposiciones ---
    StorePack A; A.w = P0; A.owner = alloc;
    StoreFull B; for (int t = 0; t < NTASKS; ++t) B.cfg.push_back(cfg_ref(t));
    StoreDiff C; C.patch.resize(NTASKS);
    for (std::size_t i = 0; i < n; ++i) { if (alloc[i] >= 0) C.patch[alloc[i]].emplace_back(std::uint32_t(i), P0[i]); else C.always.emplace_back(std::uint32_t(i), P0[i]); }
    C.base0.assign(n, 0.f);   // C: config 0 = parche 0 sobre ceros (base dispersa); config t = config t-1 + parche t
    StoreSparse D; D.pool = P0; D.lab3.assign((n * 3 + 7) / 8 + 1, 0); for (std::size_t i = 0; i < n; ++i) lab_set(D.lab3, i, alloc[i] + 1);
    // --- bytes (RAM de las estructuras) ---
    auto bytesA = n * 4 + n * 4, bytesB = std::size_t(NTASKS) * n * 4; std::size_t bytesC = C.always.size() * 8; for (auto& p : C.patch) bytesC += p.size() * 8; auto bytesD = n * 4 + D.lab3.size();
    // disco: se escriben de verdad
    auto wr = [&](const std::string& nm, const void* p, std::size_t b) { std::ofstream f(out + "/" + nm, std::ios::binary); f.write(static_cast<const char*>(p), std::streamsize(b)); f.close(); return std::filesystem::file_size(out + "/" + nm); };
    auto diskA = wr("A.bin", A.w.data(), n * 4) + wr("A_own.bin", A.owner.data(), n * 4);
    std::size_t diskB = 0; for (int t = 0; t < NTASKS; ++t) diskB += wr("B" + std::to_string(t) + ".bin", B.cfg[t].data(), n * 4);
    std::size_t diskC = wr("Cbase.bin", C.always.data(), C.always.size() * 8); for (int t = 0; t < NTASKS; ++t) diskC += wr("C" + std::to_string(t) + ".bin", C.patch[t].data(), C.patch[t].size() * 8);
    auto diskD = wr("D_pool.bin", D.pool.data(), n * 4) + wr("D_lab.bin", D.lab3.data(), D.lab3.size());
    // --- materializaciones ---
    std::vector<float> buf(n);
    auto mat = [&](char r, int t) {
        switch (r) {
            case 'A': for (std::size_t i = 0; i < n; ++i) buf[i] = (A.owner[i] < 0 || A.owner[i] <= t) ? A.w[i] : 0.f; break;
            case 'B': std::copy(B.cfg[t].begin(), B.cfg[t].end(), buf.begin()); break;
            case 'C': std::fill(buf.begin(), buf.end(), 0.f); for (auto& pr : C.always) buf[pr.first] = pr.second; for (int k = 0; k <= t; ++k) for (auto& pr : C.patch[k]) buf[pr.first] = pr.second; break;
            default: for (std::size_t i = 0; i < n; ++i) { const int l = lab_get(D.lab3, i); buf[i] = (l == 0 || l <= t + 1) ? D.pool[i] : 0.f; } for (auto& o : D.over) buf[o.first] = o.second; break;
        } };
    std::ofstream mo(out + "/memdim_resultados.csv"); mo << "semilla,disposicion,tarea,exacta_bit,precision,precision_referencia,reconstruccion_us_mediana\n";
    const char* rn[4] = {"A_packnet", "B_completas", "C_diferencial", "D_dispersa_ref"}; const char rc[4] = {'A', 'B', 'C', 'D'};
    std::vector<std::vector<double>> accR(4, std::vector<double>(NTASKS));
    for (int r = 0; r < 4; ++r) for (int t = 0; t < NTASKS; ++t) {
        mat(rc[r], t); const auto ref = cfg_ref(t); const bool exact = std::memcmp(buf.data(), ref.data(), n * 4) == 0;
        std::vector<double> ts; for (int k = 0; k < 400; ++k) { auto t0 = Clock::now(); mat(rc[r], t); ts.push_back(us_since(t0)); }
        std::sort(ts.begin(), ts.end()); const double a = acc_cfg(buf, t), aref = acc_cfg(ref, t); accR[r][t] = a;
        mo << seed << "," << rn[r] << "," << kTaskName[t] << "," << exact << "," << a << "," << aref << "," << ts[ts.size() / 2] << "\n";
    }
    // --- SWITCH entre configuraciones (flujo de 2000 cambios aleatorios entre tareas, tarea de destino ~ uniforme): tiempo medio y elementos escritos ---
    std::ofstream so(out + "/switch.csv"); so << "semilla,disposicion,cambios,tiempo_medio_us,elementos_escritos_medios\n";
    tf::Rng sr(S0 + 321); std::vector<int> seq; for (int i = 0; i < 2000; ++i) seq.push_back(int(sr.below(NTASKS)));
    for (int r = 0; r < 4; ++r) {
        std::vector<float> cur = cfg_ref(0); int ct = 0; double tot_us = 0; double elems = 0; bool ok = true;
        for (int tgt : seq) {
            auto t0 = Clock::now(); long wrote = 0;
            if (tgt != ct) {
                const int lo = std::min(ct, tgt), hi = std::max(ct, tgt);
                if (r == 1) { std::copy(B.cfg[tgt].begin(), B.cfg[tgt].end(), cur.begin()); wrote = long(n); }
                else if (r == 2) { for (int k = lo + 1; k <= hi; ++k) for (auto& pr : C.patch[k]) { cur[pr.first] = tgt > ct ? pr.second : 0.f; ++wrote; } }
                else if (r == 0) { for (std::size_t i = 0; i < n; ++i) { const int o = A.owner[i]; if (o > lo && o <= hi) { cur[i] = tgt > ct ? A.w[i] : 0.f; ++wrote; } } }
                else { for (std::size_t i = 0; i < n; ++i) { const int o = lab_get(D.lab3, i) - 1; if (o > lo && o <= hi) { cur[i] = tgt > ct ? D.pool[i] : 0.f; ++wrote; } } }
                ct = tgt;
            }
            tot_us += us_since(t0); elems += double(wrote);
        }
        ok = (std::memcmp(cur.data(), cfg_ref(ct).data(), n * 4) == 0);
        so << seed << "," << rn[r] << "," << seq.size() << "," << tot_us / seq.size() << "," << elems / seq.size() << "\n";
        if (!ok) std::cerr << "ERROR: SWITCH incremental no reproduce la configuracion en " << rn[r] << "\n";
    }
    // --- memoria / capacidad / reutilizacion ---
    std::ofstream mm(out + "/memoria.csv"); mm << "semilla,disposicion,ram_bytes,disco_bytes\n";
    mm << seed << ",A_packnet," << bytesA << "," << diskA << "\n" << seed << ",B_completas," << bytesB << "," << diskB << "\n" << seed << ",C_diferencial," << bytesC << "," << diskC << "\n" << seed << ",D_dispersa_ref," << bytesD << "," << diskD << "\n";
    std::ofstream cp(out + "/capacidad.csv"); cp << "semilla,tras_tarea,parametros_propios,acumulados_podables,podables_sin_asignar,siempre_activos\n";
    std::vector<long> own(NTASKS, 0); long freeL = 0; for (int a : alloc) if (a >= 0) ++own[a]; else ++freeL;
    const long prunable_total = long(n) - freeL; long cum = 0; for (int t = 0; t < NTASKS; ++t) { cum += own[t]; cp << seed << "," << kTaskName[t] << "," << own[t] << "," << cum << "," << prunable_total - cum << "," << freeL << "\n"; }
    // --- test de fallo: ruido relativo 5 % en los pesos de UN propietario g, evaluando las 5 configuraciones (modificacion in situ de pesos compartidos) ---
    std::ofstream fo(out + "/fallo_compartido.csv"); fo << "semilla,ruido_en_pesos_de,tarea_evaluada,precision,precision_limpia,participan_configs\n";
    for (int g = -2; g < NTASKS; ++g) {
        std::vector<float> Pn = P0; tf::Rng nr(S0 + 600 + g);
        if (g >= -1) for (std::size_t i = 0; i < n; ++i) if (alloc[i] == g) Pn[i] = P0[i] * float(1.0 + 0.05 * nr.normal());
        for (int t = 0; t < NTASKS; ++t) { std::vector<float> w(n); for (std::size_t i = 0; i < n; ++i) w[i] = (alloc[i] < 0 || alloc[i] <= t) ? Pn[i] : 0.f;
            fo << seed << "," << (g == -2 ? "ninguno" : g == -1 ? "siempre_activos" : kTaskName[g]) << "," << kTaskName[t] << "," << acc_cfg(w, t) << "," << accR[0][t] << "," << (g == -2 ? 0 : g == -1 ? NTASKS : NTASKS - g) << "\n"; }
    }
    std::cout << "prueba M1 lista (semilla " << seed << ")\n";
}
