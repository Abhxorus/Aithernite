// TinyGPT: transformer causal pequeño, escrito para D.R.H.E.N. (sin dependencias, C++20, solo CPU).
//
// Diseño propio (no copia código externo):
//  - Todos los parámetros viven en UN vector plano con regiones con nombre. Eso simplifica AdamW, el recorte
//    de gradiente global, la detección de NaN, el guardado y la prueba de gradiente parámetro por parámetro.
//  - Plantilla sobre el tipo escalar: float para entrenar, double para verificar el gradiente con tolerancia
//    estricta (1e-6) en vez de tolerancias holgadas de float.
//  - Generador aleatorio propio (splitmix64 + Box-Muller): la inicialización es la misma en MSVC y en g++
//    (std::normal_distribution no garantiza eso).
//  - Pre-LayerNorm, atención multicabeza causal, MLP con GELU (tanh), cabeza de salida sin atar.
//  - Caché KV para generar token a token sin recalcular el prefijo.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace drhen::tf {

struct Config {
    int vocab = 27;
    int d_model = 48;
    int n_heads = 4;
    int n_layers = 2;
    int d_ff = 192;
    int max_seq = 32;
    std::uint64_t seed = 1;
};

struct Region {
    std::string name;
    std::size_t offset = 0;
    std::size_t size = 0;
    bool decay = false;  // ¿recibe weight decay? (solo matrices de proyección)
};

// splitmix64 + Box-Muller: determinista y portable.
class Rng {
public:
    explicit Rng(std::uint64_t s) : state_(s) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    std::uint32_t below(std::uint32_t n) { return static_cast<std::uint32_t>(uniform() * n) % n; }
    double normal() {
        if (has_spare_) { has_spare_ = false; return spare_; }
        double u1 = uniform(), u2 = uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        const double r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
        spare_ = r * std::sin(a);
        has_spare_ = true;
        return r * std::cos(a);
    }
private:
    std::uint64_t state_;
    double spare_ = 0.0;
    bool has_spare_ = false;
};

namespace detail {
// C[N,M] (+)= A[N,K] · B[K,M]
template <class T> void mm(const T* A, const T* B, T* C, int N, int K, int M, bool acc) {
    if (!acc) std::fill(C, C + static_cast<std::size_t>(N) * M, T(0));
    for (int n = 0; n < N; ++n) {
        T* c = C + static_cast<std::size_t>(n) * M;
        for (int k = 0; k < K; ++k) {
            const T a = A[static_cast<std::size_t>(n) * K + k];
            const T* b = B + static_cast<std::size_t>(k) * M;
            for (int m = 0; m < M; ++m) c[m] += a * b[m];
        }
    }
}
// dW[K,M] += X[N,K]^T · dY[N,M]
template <class T> void mm_tn(const T* X, const T* dY, T* dW, int N, int K, int M) {
    for (int n = 0; n < N; ++n) {
        const T* dy = dY + static_cast<std::size_t>(n) * M;
        for (int k = 0; k < K; ++k) {
            const T x = X[static_cast<std::size_t>(n) * K + k];
            T* w = dW + static_cast<std::size_t>(k) * M;
            for (int m = 0; m < M; ++m) w[m] += x * dy[m];
        }
    }
}
// dX[N,K] += dY[N,M] · W[K,M]^T
template <class T> void mm_nt(const T* dY, const T* W, T* dX, int N, int K, int M) {
    for (int n = 0; n < N; ++n) {
        const T* dy = dY + static_cast<std::size_t>(n) * M;
        for (int k = 0; k < K; ++k) {
            const T* w = W + static_cast<std::size_t>(k) * M;
            T s = 0;
            for (int m = 0; m < M; ++m) s += dy[m] * w[m];
            dX[static_cast<std::size_t>(n) * K + k] += s;
        }
    }
}
template <class T> T gelu(T x) {
    const T c = T(0.7978845608028654);
    return T(0.5) * x * (T(1) + std::tanh(c * (x + T(0.044715) * x * x * x)));
}
template <class T> T gelu_grad(T x) {
    const T c = T(0.7978845608028654);
    const T inner = c * (x + T(0.044715) * x * x * x);
    const T t = std::tanh(inner);
    return T(0.5) * (T(1) + t) + T(0.5) * x * (T(1) - t * t) * c * (T(1) + T(3) * T(0.044715) * x * x);
}
}  // namespace detail

template <class T>
class TinyGPT {
public:
    struct Layer {
        std::size_t ln1g, ln1b, wq, wk, wv, wo, ln2g, ln2b, w1, b1, w2, b2;
    };

    explicit TinyGPT(const Config& c) : cfg_(c) {
        if (c.vocab < 2 || c.d_model < 1 || c.n_heads < 1 || c.n_layers < 0 || c.d_ff < 1 || c.max_seq < 1)
            throw std::invalid_argument("TinyGPT: configuración no válida");
        if (c.d_model % c.n_heads != 0) throw std::invalid_argument("TinyGPT: d_model debe ser múltiplo de n_heads");
        const std::size_t D = c.d_model, F = c.d_ff, V = c.vocab;
        tok_ = add("tok_emb", V * D, false);
        pos_ = add("pos_emb", static_cast<std::size_t>(c.max_seq) * D, false);
        for (int l = 0; l < c.n_layers; ++l) {
            const std::string p = "l" + std::to_string(l) + ".";
            Layer L{};
            L.ln1g = add(p + "ln1.g", D, false); L.ln1b = add(p + "ln1.b", D, false);
            L.wq = add(p + "wq", D * D, true); L.wk = add(p + "wk", D * D, true);
            L.wv = add(p + "wv", D * D, true); L.wo = add(p + "wo", D * D, true);
            L.ln2g = add(p + "ln2.g", D, false); L.ln2b = add(p + "ln2.b", D, false);
            L.w1 = add(p + "w1", D * F, true); L.b1 = add(p + "b1", F, false);
            L.w2 = add(p + "w2", F * D, true); L.b2 = add(p + "b2", D, false);
            layers_.push_back(L);
        }
        lnfg_ = add("lnf.g", D, false); lnfb_ = add("lnf.b", D, false);
        wout_ = add("w_out", D * V, true);
        params_.assign(total_, T(0));
        grads_.assign(total_, T(0));
        init(c.seed);
    }

    // ----- acceso -----
    const Config& config() const { return cfg_; }
    std::vector<T>& params() { return params_; }
    const std::vector<T>& params() const { return params_; }
    std::vector<T>& grads() { return grads_; }
    const std::vector<Region>& regions() const { return regions_; }
    std::size_t parameter_count() const { return total_; }
    void zero_grad() { std::fill(grads_.begin(), grads_.end(), T(0)); }

    // ----- paso hacia delante con pérdida (cachea activaciones para backward) -----
    // tokens/targets: [B*Tn]. mask (opcional): 1 = cuenta para la pérdida. Devuelve pérdida media en nats.
    T forward(const int* tokens, const int* targets, int B, int Tn, const std::uint8_t* mask = nullptr) {
        if (Tn < 1 || Tn > cfg_.max_seq || B < 1) throw std::invalid_argument("TinyGPT::forward: forma no válida");
        B_ = B; T_ = Tn;
        const int N = B * Tn, D = cfg_.d_model, V = cfg_.vocab;
        resize_cache(N);
        tokens_.assign(tokens, tokens + N);
        for (int n = 0; n < N; ++n) {
            const int id = tokens[n], t = n % Tn;
            if (id < 0 || id >= V) throw std::out_of_range("TinyGPT: token fuera del vocabulario");
            for (int d = 0; d < D; ++d) x0_[n * D + d] = P(tok_)[id * D + d] + P(pos_)[t * D + d];
        }
        const T* x = x0_.data();
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            layer_forward(l, x, N);
            x = cache_[l].out.data();
        }
        ln_forward(x, P(lnfg_), P(lnfb_), hf_.data(), xhatf_.data(), rstdf_.data(), N, D);
        detail::mm(hf_.data(), P(wout_), logits_.data(), N, D, V, false);
        // softmax + entropía cruzada
        T loss = 0;
        count_ = 0;
        mask_.assign(N, 1);
        if (mask) std::copy(mask, mask + N, mask_.begin());
        targets_.assign(N, 0);
        for (int n = 0; n < N; ++n) {
            T* lg = &logits_[static_cast<std::size_t>(n) * V];
            T* pr = &probs_[static_cast<std::size_t>(n) * V];
            T mx = *std::max_element(lg, lg + V), s = 0;
            for (int v = 0; v < V; ++v) { pr[v] = std::exp(lg[v] - mx); s += pr[v]; }
            for (int v = 0; v < V; ++v) pr[v] /= s;
            if (targets && mask_[n]) {
                const int y = targets[n];
                if (y < 0 || y >= V) throw std::out_of_range("TinyGPT: objetivo fuera del vocabulario");
                targets_[n] = y;
                loss -= std::log(std::max(pr[y], std::numeric_limits<T>::min()));
                ++count_;
            }
        }
        has_targets_ = targets != nullptr;
        return count_ ? loss / T(count_) : T(0);
    }

    // Acumula gradientes de la última llamada a forward (con objetivos) en grads().
    void backward() {
        if (!has_targets_) throw std::logic_error("TinyGPT::backward sin objetivos");
        const int N = B_ * T_, D = cfg_.d_model, V = cfg_.vocab;
        std::vector<T> dlog(static_cast<std::size_t>(N) * V, T(0));
        const T inv = count_ ? T(1) / T(count_) : T(0);
        for (int n = 0; n < N; ++n) {
            if (!mask_[n]) continue;
            for (int v = 0; v < V; ++v) dlog[n * V + v] = probs_[n * V + v] * inv;
            dlog[n * V + targets_[n]] -= inv;
        }
        std::vector<T> dhf(static_cast<std::size_t>(N) * D, T(0)), dx(static_cast<std::size_t>(N) * D, T(0));
        detail::mm_tn(hf_.data(), dlog.data(), G(wout_), N, D, V);
        detail::mm_nt(dlog.data(), P(wout_), dhf.data(), N, D, V);
        ln_backward(dhf.data(), xhatf_.data(), rstdf_.data(), P(lnfg_), G(lnfg_), G(lnfb_), dx.data(), N, D);
        for (std::size_t l = layers_.size(); l-- > 0;) layer_backward(l, dx, N);
        for (int n = 0; n < N; ++n) {
            const int id = tokens_[n], t = n % T_;
            for (int d = 0; d < D; ++d) {
                G(tok_)[id * D + d] += dx[n * D + d];
                G(pos_)[t * D + d] += dx[n * D + d];
            }
        }
    }

    // Logits de la última llamada a forward: [B*Tn, vocab].
    const std::vector<T>& logits() const { return logits_; }
    const std::vector<T>& probs() const { return probs_; }

    // ----- generación con caché KV -----
    struct KVCache {
        std::vector<std::vector<T>> k, v;  // por capa: [max_seq, D]
        int len = 0;
    };
    KVCache make_cache() const {
        KVCache c;
        c.k.assign(layers_.size(), std::vector<T>(static_cast<std::size_t>(cfg_.max_seq) * cfg_.d_model, T(0)));
        c.v = c.k;
        return c;
    }
    // Procesa un token en la posición cache.len y devuelve los logits del siguiente.
    std::vector<T> step(KVCache& cache, int token) const {
        const int D = cfg_.d_model, H = cfg_.n_heads, hd = D / H, F = cfg_.d_ff, V = cfg_.vocab, t = cache.len;
        if (t >= cfg_.max_seq) throw std::out_of_range("TinyGPT::step: caché llena (max_seq)");
        if (token < 0 || token >= V) throw std::out_of_range("TinyGPT::step: token fuera del vocabulario");
        std::vector<T> x(D), h(D), xh(D), q(D), a(D), tmp(D), u(F);
        T rs;
        for (int d = 0; d < D; ++d) x[d] = P(tok_)[token * D + d] + P(pos_)[t * D + d];
        const T scale = T(1) / std::sqrt(T(hd));
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            ln_forward(x.data(), P(L.ln1g), P(L.ln1b), h.data(), xh.data(), &rs, 1, D);
            detail::mm(h.data(), P(L.wq), q.data(), 1, D, D, false);
            detail::mm(h.data(), P(L.wk), &cache.k[l][static_cast<std::size_t>(t) * D], 1, D, D, false);
            detail::mm(h.data(), P(L.wv), &cache.v[l][static_cast<std::size_t>(t) * D], 1, D, D, false);
            std::fill(a.begin(), a.end(), T(0));
            std::vector<T> sc(t + 1);
            for (int hh = 0; hh < H; ++hh) {
                T mx = -std::numeric_limits<T>::infinity();
                for (int s = 0; s <= t; ++s) {
                    T z = 0;
                    for (int e = 0; e < hd; ++e) z += q[hh * hd + e] * cache.k[l][s * D + hh * hd + e];
                    sc[s] = z * scale;
                    mx = std::max(mx, sc[s]);
                }
                T sum = 0;
                for (int s = 0; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                for (int s = 0; s <= t; ++s)
                    for (int e = 0; e < hd; ++e) a[hh * hd + e] += sc[s] / sum * cache.v[l][s * D + hh * hd + e];
            }
            detail::mm(a.data(), P(L.wo), tmp.data(), 1, D, D, false);
            for (int d = 0; d < D; ++d) x[d] += tmp[d];
            ln_forward(x.data(), P(L.ln2g), P(L.ln2b), h.data(), xh.data(), &rs, 1, D);
            detail::mm(h.data(), P(L.w1), u.data(), 1, D, F, false);
            for (int f = 0; f < F; ++f) u[f] = detail::gelu(u[f] + P(L.b1)[f]);
            detail::mm(u.data(), P(L.w2), tmp.data(), 1, F, D, false);
            for (int d = 0; d < D; ++d) x[d] += tmp[d] + P(L.b2)[d];
        }
        ln_forward(x.data(), P(lnfg_), P(lnfb_), h.data(), xh.data(), &rs, 1, D);
        std::vector<T> lg(V);
        detail::mm(h.data(), P(wout_), lg.data(), 1, D, V, false);
        ++cache.len;
        return lg;
    }

    // ----- guardado (siempre float32 en disco) -----
    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("No se pudo escribir " + path);
        const char magic[4] = {'D', 'R', 'T', 'F'};
        const std::uint32_t version = 1;
        const std::int32_t h[6] = {cfg_.vocab, cfg_.d_model, cfg_.n_heads, cfg_.n_layers, cfg_.d_ff, cfg_.max_seq};
        const std::uint64_t n = total_;
        f.write(magic, 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(h), sizeof(h));
        f.write(reinterpret_cast<const char*>(&n), 8);
        for (const T p : params_) { const float v = static_cast<float>(p); f.write(reinterpret_cast<const char*>(&v), 4); }
        if (!f) throw std::runtime_error("Error escribiendo " + path);
    }
    static TinyGPT load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("No se pudo abrir " + path);
        char magic[4];
        std::uint32_t version = 0;
        std::int32_t h[6];
        std::uint64_t n = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        if (!f || std::memcmp(magic, "DRTF", 4) != 0 || version != 1)
            throw std::runtime_error("Archivo de modelo no válido: " + path);
        f.read(reinterpret_cast<char*>(h), sizeof(h));
        f.read(reinterpret_cast<char*>(&n), 8);
        Config c{h[0], h[1], h[2], h[3], h[4], h[5], 0};
        TinyGPT m(c);
        if (n != m.total_) throw std::runtime_error("El tamaño de parámetros no coincide en " + path);
        for (auto& p : m.params_) {
            float v;
            f.read(reinterpret_cast<char*>(&v), 4);
            p = static_cast<T>(v);
        }
        if (!f) throw std::runtime_error("Archivo truncado: " + path);
        return m;
    }

private:
    struct LayerCache {
        std::vector<T> h, xh1, rs1, q, k, v, att, a, mid, h2, xh2, rs2, u, g, out;
    };

    std::size_t add(const std::string& name, std::size_t n, bool decay) {
        regions_.push_back({name, total_, n, decay});
        total_ += n;
        return total_ - n;
    }
    T* P(std::size_t o) { return params_.data() + o; }
    const T* P(std::size_t o) const { return params_.data() + o; }
    T* G(std::size_t o) { return grads_.data() + o; }

    void init(std::uint64_t seed) {
        Rng r(seed ^ 0xD2A1E6F00D5EEDULL);
        const T res_scale = T(1) / std::sqrt(T(2 * std::max(1, cfg_.n_layers)));
        for (const auto& reg : regions_) {
            const bool is_gain = reg.name.size() >= 2 && reg.name.substr(reg.name.size() - 2) == ".g";
            const bool is_bias = reg.name.size() >= 2 && (reg.name.substr(reg.name.size() - 2) == ".b" ||
                                                          reg.name.substr(reg.name.size() - 3) == ".b1" ||
                                                          reg.name.substr(reg.name.size() - 3) == ".b2");
            const bool residual = reg.name.find("wo") != std::string::npos || reg.name.find("w2") != std::string::npos;
            for (std::size_t i = 0; i < reg.size; ++i) {
                T v;
                if (is_gain) v = T(1);
                else if (is_bias) v = T(0);
                else v = static_cast<T>(r.normal() * 0.02) * (residual ? res_scale : T(1));
                params_[reg.offset + i] = v;
            }
        }
    }

    void resize_cache(int N) {
        const std::size_t D = cfg_.d_model, F = cfg_.d_ff, V = cfg_.vocab;
        x0_.assign(N * D, T(0));
        cache_.resize(layers_.size());
        for (auto& c : cache_) {
            c.h.assign(N * D, 0); c.xh1.assign(N * D, 0); c.rs1.assign(N, 0);
            c.q.assign(N * D, 0); c.k.assign(N * D, 0); c.v.assign(N * D, 0);
            c.att.assign(static_cast<std::size_t>(B_) * cfg_.n_heads * T_ * T_, 0);
            c.a.assign(N * D, 0); c.mid.assign(N * D, 0); c.h2.assign(N * D, 0); c.xh2.assign(N * D, 0);
            c.rs2.assign(N, 0); c.u.assign(N * F, 0); c.g.assign(N * F, 0); c.out.assign(N * D, 0);
        }
        hf_.assign(N * D, 0); xhatf_.assign(N * D, 0); rstdf_.assign(N, 0);
        logits_.assign(N * V, 0); probs_.assign(N * V, 0);
    }

    static void ln_forward(const T* x, const T* g, const T* b, T* y, T* xhat, T* rstd, int N, int D) {
        for (int n = 0; n < N; ++n) {
            const T* xr = x + static_cast<std::size_t>(n) * D;
            T mean = 0, var = 0;
            for (int d = 0; d < D; ++d) mean += xr[d];
            mean /= T(D);
            for (int d = 0; d < D; ++d) var += (xr[d] - mean) * (xr[d] - mean);
            var /= T(D);
            const T rs = T(1) / std::sqrt(var + T(1e-5));
            rstd[n] = rs;
            for (int d = 0; d < D; ++d) {
                const T xh = (xr[d] - mean) * rs;
                xhat[static_cast<std::size_t>(n) * D + d] = xh;
                y[static_cast<std::size_t>(n) * D + d] = xh * g[d] + b[d];
            }
        }
    }
    // dx += LN'(dy)
    static void ln_backward(const T* dy, const T* xhat, const T* rstd, const T* g, T* dg, T* db, T* dx, int N, int D) {
        for (int n = 0; n < N; ++n) {
            const T* dyr = dy + static_cast<std::size_t>(n) * D;
            const T* xh = xhat + static_cast<std::size_t>(n) * D;
            T s1 = 0, s2 = 0;
            for (int d = 0; d < D; ++d) {
                const T dxh = dyr[d] * g[d];
                s1 += dxh;
                s2 += dxh * xh[d];
                dg[d] += dyr[d] * xh[d];
                db[d] += dyr[d];
            }
            for (int d = 0; d < D; ++d) {
                const T dxh = dyr[d] * g[d];
                dx[static_cast<std::size_t>(n) * D + d] += rstd[n] / T(D) * (T(D) * dxh - s1 - xh[d] * s2);
            }
        }
    }

    void layer_forward(std::size_t l, const T* x, int N) {
        const Layer& L = layers_[l];
        LayerCache& c = cache_[l];
        const int D = cfg_.d_model, F = cfg_.d_ff, H = cfg_.n_heads, hd = D / H, Tn = T_;
        ln_forward(x, P(L.ln1g), P(L.ln1b), c.h.data(), c.xh1.data(), c.rs1.data(), N, D);
        detail::mm(c.h.data(), P(L.wq), c.q.data(), N, D, D, false);
        detail::mm(c.h.data(), P(L.wk), c.k.data(), N, D, D, false);
        detail::mm(c.h.data(), P(L.wv), c.v.data(), N, D, D, false);
        std::fill(c.a.begin(), c.a.end(), T(0));
        const T scale = T(1) / std::sqrt(T(hd));
        for (int b = 0; b < B_; ++b)
            for (int hh = 0; hh < H; ++hh)
                for (int t = 0; t < Tn; ++t) {
                    T* p = &c.att[((static_cast<std::size_t>(b) * H + hh) * Tn + t) * Tn];
                    const T* q = &c.q[(static_cast<std::size_t>(b) * Tn + t) * D + hh * hd];
                    T mx = -std::numeric_limits<T>::infinity();
                    for (int s = 0; s <= t; ++s) {
                        const T* k = &c.k[(static_cast<std::size_t>(b) * Tn + s) * D + hh * hd];
                        T z = 0;
                        for (int e = 0; e < hd; ++e) z += q[e] * k[e];
                        p[s] = z * scale;
                        mx = std::max(mx, p[s]);
                    }
                    T sum = 0;
                    for (int s = 0; s <= t; ++s) { p[s] = std::exp(p[s] - mx); sum += p[s]; }
                    T* a = &c.a[(static_cast<std::size_t>(b) * Tn + t) * D + hh * hd];
                    for (int s = 0; s <= t; ++s) {
                        p[s] /= sum;
                        const T* v = &c.v[(static_cast<std::size_t>(b) * Tn + s) * D + hh * hd];
                        for (int e = 0; e < hd; ++e) a[e] += p[s] * v[e];
                    }
                    for (int s = t + 1; s < Tn; ++s) p[s] = 0;
                }
        detail::mm(c.a.data(), P(L.wo), c.mid.data(), N, D, D, false);
        for (std::size_t i = 0; i < c.mid.size(); ++i) c.mid[i] += x[i];
        ln_forward(c.mid.data(), P(L.ln2g), P(L.ln2b), c.h2.data(), c.xh2.data(), c.rs2.data(), N, D);
        detail::mm(c.h2.data(), P(L.w1), c.u.data(), N, D, F, false);
        for (int n = 0; n < N; ++n)
            for (int f = 0; f < F; ++f) {
                T& u = c.u[static_cast<std::size_t>(n) * F + f];
                u += P(L.b1)[f];
                c.g[static_cast<std::size_t>(n) * F + f] = detail::gelu(u);
            }
        detail::mm(c.g.data(), P(L.w2), c.out.data(), N, F, D, false);
        for (int n = 0; n < N; ++n)
            for (int d = 0; d < D; ++d) c.out[n * D + d] += c.mid[n * D + d] + P(L.b2)[d];
    }

    // dx entra como gradiente respecto a la salida de la capa y sale como gradiente respecto a su entrada.
    void layer_backward(std::size_t l, std::vector<T>& dx, int N) {
        const Layer& L = layers_[l];
        LayerCache& c = cache_[l];
        const int D = cfg_.d_model, F = cfg_.d_ff, H = cfg_.n_heads, hd = D / H, Tn = T_;
        const std::size_t ND = static_cast<std::size_t>(N) * D;
        // MLP: out = mid + gelu(h2 W1 + b1) W2 + b2
        std::vector<T> dg(static_cast<std::size_t>(N) * F, T(0)), dh2(ND, T(0));
        detail::mm_tn(c.g.data(), dx.data(), G(L.w2), N, F, D);
        for (int n = 0; n < N; ++n)
            for (int d = 0; d < D; ++d) G(L.b2)[d] += dx[n * D + d];
        detail::mm_nt(dx.data(), P(L.w2), dg.data(), N, F, D);
        for (std::size_t i = 0; i < dg.size(); ++i) dg[i] *= detail::gelu_grad(c.u[i]);
        detail::mm_tn(c.h2.data(), dg.data(), G(L.w1), N, D, F);
        for (int n = 0; n < N; ++n)
            for (int f = 0; f < F; ++f) G(L.b1)[f] += dg[static_cast<std::size_t>(n) * F + f];
        detail::mm_nt(dg.data(), P(L.w1), dh2.data(), N, D, F);
        std::vector<T> dmid(dx);  // residual
        ln_backward(dh2.data(), c.xh2.data(), c.rs2.data(), P(L.ln2g), G(L.ln2g), G(L.ln2b), dmid.data(), N, D);
        // Atención: mid = x + a Wo
        std::vector<T> da(ND, T(0)), dq(ND, T(0)), dk(ND, T(0)), dv(ND, T(0)), dh(ND, T(0));
        detail::mm_tn(c.a.data(), dmid.data(), G(L.wo), N, D, D);
        detail::mm_nt(dmid.data(), P(L.wo), da.data(), N, D, D);
        const T scale = T(1) / std::sqrt(T(hd));
        std::vector<T> dp(Tn);
        for (int b = 0; b < B_; ++b)
            for (int hh = 0; hh < H; ++hh)
                for (int t = 0; t < Tn; ++t) {
                    const T* p = &c.att[((static_cast<std::size_t>(b) * H + hh) * Tn + t) * Tn];
                    const std::size_t qo = (static_cast<std::size_t>(b) * Tn + t) * D + hh * hd;
                    T dot = 0;
                    for (int s = 0; s <= t; ++s) {
                        const std::size_t so = (static_cast<std::size_t>(b) * Tn + s) * D + hh * hd;
                        T z = 0;
                        for (int e = 0; e < hd; ++e) {
                            z += da[qo + e] * c.v[so + e];
                            dv[so + e] += p[s] * da[qo + e];
                        }
                        dp[s] = z;
                        dot += p[s] * z;
                    }
                    for (int s = 0; s <= t; ++s) {
                        const std::size_t so = (static_cast<std::size_t>(b) * Tn + s) * D + hh * hd;
                        const T ds = p[s] * (dp[s] - dot) * scale;
                        for (int e = 0; e < hd; ++e) {
                            dq[qo + e] += ds * c.k[so + e];
                            dk[so + e] += ds * c.q[qo + e];
                        }
                    }
                }
        detail::mm_tn(c.h.data(), dq.data(), G(L.wq), N, D, D);
        detail::mm_tn(c.h.data(), dk.data(), G(L.wk), N, D, D);
        detail::mm_tn(c.h.data(), dv.data(), G(L.wv), N, D, D);
        detail::mm_nt(dq.data(), P(L.wq), dh.data(), N, D, D);
        detail::mm_nt(dk.data(), P(L.wk), dh.data(), N, D, D);
        detail::mm_nt(dv.data(), P(L.wv), dh.data(), N, D, D);
        dx = dmid;
        ln_backward(dh.data(), c.xh1.data(), c.rs1.data(), P(L.ln1g), G(L.ln1g), G(L.ln1b), dx.data(), N, D);
    }

    Config cfg_;
    std::vector<Region> regions_;
    std::vector<Layer> layers_;
    std::size_t total_ = 0, tok_ = 0, pos_ = 0, lnfg_ = 0, lnfb_ = 0, wout_ = 0;
    std::vector<T> params_, grads_;
    // caché del último forward
    int B_ = 0, T_ = 0, count_ = 0;
    bool has_targets_ = false;
    std::vector<int> tokens_, targets_;
    std::vector<std::uint8_t> mask_;
    std::vector<T> x0_, hf_, xhatf_, rstdf_, logits_, probs_;
    std::vector<LayerCache> cache_;
};

// AdamW con recorte de gradiente global y protección ante NaN/Inf (el paso se salta, no corrompe pesos).
template <class T>
class AdamW {
public:
    struct Stats {
        double grad_norm = 0.0;
        bool skipped = false;   // gradiente no finito
        bool clipped = false;
    };
    double lr = 3e-3, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weight_decay = 0.01, clip = 1.0;

    // Sirve para cualquier modelo con params(), grads() y regions() (TinyGPT, MLP, GRU).
    template <class Model>
    Stats step(Model& m) {
        auto& p = m.params();
        auto& g = m.grads();
        if (mom1_.size() != p.size()) { mom1_.assign(p.size(), 0.0); mom2_.assign(p.size(), 0.0); }
        Stats s;
        double sq = 0.0;
        for (const T x : g) sq += static_cast<double>(x) * static_cast<double>(x);
        s.grad_norm = std::sqrt(sq);
        if (!std::isfinite(s.grad_norm)) { s.skipped = true; ++skipped_; return s; }
        double f = 1.0;
        if (clip > 0 && s.grad_norm > clip) { f = clip / s.grad_norm; s.clipped = true; }
        ++t_;
        const double c1 = 1.0 - std::pow(beta1, t_), c2 = 1.0 - std::pow(beta2, t_);
        for (const auto& r : m.regions()) {
            const double wd = r.decay ? weight_decay : 0.0;
            for (std::size_t i = r.offset; i < r.offset + r.size; ++i) {
                const double gi = static_cast<double>(g[i]) * f;
                mom1_[i] = beta1 * mom1_[i] + (1 - beta1) * gi;
                mom2_[i] = beta2 * mom2_[i] + (1 - beta2) * gi * gi;
                const double upd = (mom1_[i] / c1) / (std::sqrt(mom2_[i] / c2) + eps);
                p[i] = static_cast<T>(static_cast<double>(p[i]) * (1.0 - lr * wd) - lr * upd);
            }
        }
        return s;
    }
    long steps() const { return t_; }
    long skipped() const { return skipped_; }

private:
    std::vector<double> mom1_, mom2_;
    long t_ = 0, skipped_ = 0;
};

}  // namespace drhen::tf
