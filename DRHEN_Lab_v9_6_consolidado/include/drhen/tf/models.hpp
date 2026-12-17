// MLP y GRU con la misma interfaz que TinyGPT (bloque plano de parámetros, forward con máscara, backward manual).
// Se usan como arquitecturas comparadas en la batería secuencial v8.2.
#pragma once

#include "drhen/tf/tiny_gpt.hpp"

namespace drhen::tf {

struct SeqConfig {
    int vocab = 27;
    int embed = 16;
    int hidden = 64;
    int context = 16;  // MLP: nº de símbolos que ve (ventana fija). GRU: sin límite propio.
    std::uint64_t seed = 1;
};

namespace detail {
template <class T> T sigm(T x) { return T(1) / (T(1) + std::exp(-x)); }

// Infraestructura común: regiones, parámetros, softmax + entropía cruzada con máscara.
template <class T> class SeqBase {
public:
    std::vector<T>& params() { return params_; }
    const std::vector<T>& params() const { return params_; }
    std::vector<T>& grads() { return grads_; }
    const std::vector<Region>& regions() const { return regions_; }
    std::size_t parameter_count() const { return total_; }
    void zero_grad() { std::fill(grads_.begin(), grads_.end(), T(0)); }
    const std::vector<T>& probs() const { return probs_; }
    const std::vector<T>& logits() const { return logits_; }

protected:
    std::size_t add(const std::string& n, std::size_t sz, bool decay) {
        regions_.push_back({n, total_, sz, decay});
        total_ += sz;
        return total_ - sz;
    }
    void alloc() { params_.assign(total_, T(0)); grads_.assign(total_, T(0)); }
    T* P(std::size_t o) { return params_.data() + o; }
    const T* P(std::size_t o) const { return params_.data() + o; }
    T* G(std::size_t o) { return grads_.data() + o; }
    void fill_normal(std::size_t o, std::size_t n, double sd, Rng& r) {
        for (std::size_t i = 0; i < n; ++i) params_[o + i] = static_cast<T>(r.normal() * sd);
    }
    // logits_ ya calculados en [N,V]: aplica softmax, pérdida y prepara dlogits_.
    T loss_from_logits(const int* targets, int N, int V, const std::uint8_t* mask) {
        probs_.assign(static_cast<std::size_t>(N) * V, T(0));
        dlogits_.assign(static_cast<std::size_t>(N) * V, T(0));
        T loss = 0;
        int cnt = 0;
        for (int n = 0; n < N; ++n) {
            T* lg = &logits_[static_cast<std::size_t>(n) * V];
            T* pr = &probs_[static_cast<std::size_t>(n) * V];
            const T mx = *std::max_element(lg, lg + V);
            T s = 0;
            for (int v = 0; v < V; ++v) { pr[v] = std::exp(lg[v] - mx); s += pr[v]; }
            for (int v = 0; v < V; ++v) pr[v] /= s;
            if (targets && (!mask || mask[n])) {
                if (targets[n] < 0 || targets[n] >= V) throw std::out_of_range("objetivo fuera del vocabulario");
                loss -= std::log(std::max(pr[targets[n]], std::numeric_limits<T>::min()));
                ++cnt;
            }
        }
        if (targets && cnt) {
            const T inv = T(1) / T(cnt);
            for (int n = 0; n < N; ++n) {
                if (mask && !mask[n]) continue;
                for (int v = 0; v < V; ++v) dlogits_[static_cast<std::size_t>(n) * V + v] = probs_[static_cast<std::size_t>(n) * V + v] * inv;
                dlogits_[static_cast<std::size_t>(n) * V + targets[n]] -= inv;
            }
        }
        has_targets_ = targets != nullptr;
        return cnt ? loss / T(cnt) : T(0);
    }

    std::vector<Region> regions_;
    std::size_t total_ = 0;
    std::vector<T> params_, grads_, logits_, probs_, dlogits_;
    bool has_targets_ = false;
};
}  // namespace detail

// MLP de ventana fija: en cada posición t concatena los embeddings de los últimos `context` símbolos
// (relleno con un símbolo especial antes del inicio), capa oculta GELU y salida lineal.
template <class T>
class MLPLM : public detail::SeqBase<T> {
    using B = detail::SeqBase<T>;
public:
    explicit MLPLM(const SeqConfig& c) : c_(c) {
        if (c.vocab < 2 || c.embed < 1 || c.hidden < 1 || c.context < 1) throw std::invalid_argument("MLPLM: configuración no válida");
        const std::size_t E = c.embed, H = c.hidden, V = c.vocab, K = c.context;
        emb_ = B::add("emb", (V + 1) * E, false);
        w1_ = B::add("w1", K * E * H, true); b1_ = B::add("b1", H, false);
        w2_ = B::add("w2", H * V, true); b2_ = B::add("b2", V, false);
        B::alloc();
        Rng r(c.seed ^ 0x11AA22BB33CC44DDULL);
        B::fill_normal(emb_, (V + 1) * E, 0.1, r);
        B::fill_normal(w1_, K * E * H, 1.0 / std::sqrt(double(K * E)), r);
        B::fill_normal(w2_, H * V, 1.0 / std::sqrt(double(H)), r);
    }
    const SeqConfig& config() const { return c_; }
    // Activaciones de la capa oculta del último forward: [B*T, hidden]. Sirve como representación aprendida.
    const std::vector<T>& hidden() const { return h_; }

    T forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask = nullptr) {
        const int E = c_.embed, H = c_.hidden, V = c_.vocab, K = c_.context, N = Bn * Tn, IN = K * E;
        Bn_ = Bn; Tn_ = Tn;
        in_.assign(static_cast<std::size_t>(N) * IN, T(0));
        ids_.assign(static_cast<std::size_t>(N) * K, V);
        for (int b = 0; b < Bn; ++b)
            for (int t = 0; t < Tn; ++t) {
                const int n = b * Tn + t;
                for (int j = 0; j < K; ++j) {
                    const int src = t - (K - 1) + j;
                    int id = V;  // relleno
                    if (src >= 0) {
                        id = tok[b * Tn + src];
                        if (id < 0 || id >= V) throw std::out_of_range("MLPLM: token fuera del vocabulario");
                    }
                    ids_[static_cast<std::size_t>(n) * K + j] = id;
                    for (int e = 0; e < E; ++e) in_[static_cast<std::size_t>(n) * IN + j * E + e] = B::P(emb_)[id * E + e];
                }
            }
        u_.assign(static_cast<std::size_t>(N) * H, T(0));
        detail::mm(in_.data(), B::P(w1_), u_.data(), N, IN, H, false);
        h_.assign(u_.size(), T(0));
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < H; ++k) {
                T& u = u_[static_cast<std::size_t>(n) * H + k];
                u += B::P(b1_)[k];
                h_[static_cast<std::size_t>(n) * H + k] = detail::gelu(u);
            }
        B::logits_.assign(static_cast<std::size_t>(N) * V, T(0));
        detail::mm(h_.data(), B::P(w2_), B::logits_.data(), N, H, V, false);
        for (int n = 0; n < N; ++n)
            for (int v = 0; v < V; ++v) B::logits_[static_cast<std::size_t>(n) * V + v] += B::P(b2_)[v];
        return B::loss_from_logits(tgt, N, V, mask);
    }

    void backward() {
        if (!B::has_targets_) throw std::logic_error("MLPLM::backward sin objetivos");
        const int E = c_.embed, H = c_.hidden, V = c_.vocab, K = c_.context, N = Bn_ * Tn_, IN = K * E;
        const auto& dl = B::dlogits_;
        detail::mm_tn(h_.data(), dl.data(), B::G(w2_), N, H, V);
        for (int n = 0; n < N; ++n)
            for (int v = 0; v < V; ++v) B::G(b2_)[v] += dl[static_cast<std::size_t>(n) * V + v];
        std::vector<T> du(static_cast<std::size_t>(N) * H, T(0)), din(static_cast<std::size_t>(N) * IN, T(0));
        detail::mm_nt(dl.data(), B::P(w2_), du.data(), N, H, V);
        for (std::size_t i = 0; i < du.size(); ++i) du[i] *= detail::gelu_grad(u_[i]);
        detail::mm_tn(in_.data(), du.data(), B::G(w1_), N, IN, H);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < H; ++k) B::G(b1_)[k] += du[static_cast<std::size_t>(n) * H + k];
        detail::mm_nt(du.data(), B::P(w1_), din.data(), N, IN, H);
        for (int n = 0; n < N; ++n)
            for (int j = 0; j < K; ++j) {
                const int id = ids_[static_cast<std::size_t>(n) * K + j];
                for (int e = 0; e < E; ++e) B::G(emb_)[id * E + e] += din[static_cast<std::size_t>(n) * IN + j * E + e];
            }
    }

private:
    SeqConfig c_;
    std::size_t emb_ = 0, w1_ = 0, b1_ = 0, w2_ = 0, b2_ = 0;
    int Bn_ = 0, Tn_ = 0;
    std::vector<int> ids_;
    std::vector<T> in_, u_, h_;
};

// GRU de una capa (variante con la puerta de reinicio aplicada tras U_n) y salida lineal en cada paso.
template <class T>
class GRULM : public detail::SeqBase<T> {
    using B = detail::SeqBase<T>;
public:
    explicit GRULM(const SeqConfig& c) : c_(c) {
        if (c.vocab < 2 || c.embed < 1 || c.hidden < 1) throw std::invalid_argument("GRULM: configuración no válida");
        const std::size_t E = c.embed, H = c.hidden, V = c.vocab;
        emb_ = B::add("emb", V * E, false);
        for (int g = 0; g < 3; ++g) {
            const std::string n = g == 0 ? "z" : g == 1 ? "r" : "n";
            W_[g] = B::add("W" + n, E * H, true);
            U_[g] = B::add("U" + n, H * H, true);
            bw_[g] = B::add("b" + n, H, false);
        }
        bun_ = B::add("bUn", H, false);
        wo_ = B::add("wo", H * V, true); bo_ = B::add("bo", V, false);
        B::alloc();
        Rng r(c.seed ^ 0x5566778899AABBCCULL);
        B::fill_normal(emb_, V * E, 0.1, r);
        const double s = 1.0 / std::sqrt(double(H));
        for (int g = 0; g < 3; ++g) { B::fill_normal(W_[g], E * H, 1.0 / std::sqrt(double(E)), r); B::fill_normal(U_[g], H * H, s, r); }
        B::fill_normal(wo_, H * V, s, r);
        for (int k = 0; k < c.hidden; ++k) B::params_[bw_[0] + k] = T(1);  // sesgo de la puerta z: recordar por defecto
    }
    const SeqConfig& config() const { return c_; }

    T forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask = nullptr) {
        const int E = c_.embed, H = c_.hidden, V = c_.vocab, N = Bn * Tn;
        Bn_ = Bn; Tn_ = Tn;
        const std::size_t BH = static_cast<std::size_t>(Bn) * H;
        x_.assign(static_cast<std::size_t>(Tn) * Bn * E, T(0));
        hp_.assign(Tn * BH, T(0)); z_.assign(Tn * BH, T(0)); r_.assign(Tn * BH, T(0));
        nn_.assign(Tn * BH, T(0)); hn_.assign(Tn * BH, T(0)); hs_.assign(Tn * BH, T(0));
        ids_.assign(tok, tok + N);
        std::vector<T> h(BH, T(0)), az(BH), ar(BH), an(BH), uz(BH), ur(BH), un(BH);
        for (int t = 0; t < Tn; ++t) {
            T* x = &x_[static_cast<std::size_t>(t) * Bn * E];
            for (int b = 0; b < Bn; ++b) {
                const int id = tok[b * Tn + t];
                if (id < 0 || id >= V) throw std::out_of_range("GRULM: token fuera del vocabulario");
                for (int e = 0; e < E; ++e) x[b * E + e] = B::P(emb_)[id * E + e];
            }
            std::copy(h.begin(), h.end(), hp_.begin() + t * BH);
            detail::mm(x, B::P(W_[0]), az.data(), Bn, E, H, false);
            detail::mm(x, B::P(W_[1]), ar.data(), Bn, E, H, false);
            detail::mm(x, B::P(W_[2]), an.data(), Bn, E, H, false);
            detail::mm(h.data(), B::P(U_[0]), uz.data(), Bn, H, H, false);
            detail::mm(h.data(), B::P(U_[1]), ur.data(), Bn, H, H, false);
            detail::mm(h.data(), B::P(U_[2]), un.data(), Bn, H, H, false);
            for (int b = 0; b < Bn; ++b)
                for (int k = 0; k < H; ++k) {
                    const std::size_t i = static_cast<std::size_t>(b) * H + k, o = t * BH + i;
                    const T z = detail::sigm(az[i] + uz[i] + B::P(bw_[0])[k]);
                    const T r = detail::sigm(ar[i] + ur[i] + B::P(bw_[1])[k]);
                    const T hn = un[i] + B::P(bun_)[k];
                    const T n = std::tanh(an[i] + B::P(bw_[2])[k] + r * hn);
                    z_[o] = z; r_[o] = r; hn_[o] = hn; nn_[o] = n;
                    h[i] = (T(1) - z) * n + z * h[i];
                    hs_[o] = h[i];
                }
        }
        // salida: reordenar a [b,t]
        hbt_.assign(static_cast<std::size_t>(N) * H, T(0));
        for (int t = 0; t < Tn; ++t)
            for (int b = 0; b < Bn; ++b)
                std::copy(&hs_[t * BH + static_cast<std::size_t>(b) * H], &hs_[t * BH + static_cast<std::size_t>(b) * H] + H,
                          &hbt_[(static_cast<std::size_t>(b) * Tn + t) * H]);
        B::logits_.assign(static_cast<std::size_t>(N) * V, T(0));
        detail::mm(hbt_.data(), B::P(wo_), B::logits_.data(), N, H, V, false);
        for (int n = 0; n < N; ++n)
            for (int v = 0; v < V; ++v) B::logits_[static_cast<std::size_t>(n) * V + v] += B::P(bo_)[v];
        return B::loss_from_logits(tgt, N, V, mask);
    }

    void backward() {
        if (!B::has_targets_) throw std::logic_error("GRULM::backward sin objetivos");
        const int E = c_.embed, H = c_.hidden, V = c_.vocab, Bn = Bn_, Tn = Tn_, N = Bn * Tn;
        const std::size_t BH = static_cast<std::size_t>(Bn) * H;
        const auto& dl = B::dlogits_;
        detail::mm_tn(hbt_.data(), dl.data(), B::G(wo_), N, H, V);
        for (int n = 0; n < N; ++n)
            for (int v = 0; v < V; ++v) B::G(bo_)[v] += dl[static_cast<std::size_t>(n) * V + v];
        std::vector<T> dhbt(static_cast<std::size_t>(N) * H, T(0));
        detail::mm_nt(dl.data(), B::P(wo_), dhbt.data(), N, H, V);
        std::vector<T> dh(BH, T(0)), dzp(BH), drp(BH), dnp(BH), dhn(BH), dprev(BH), dx(static_cast<std::size_t>(Bn) * E);
        for (int t = Tn - 1; t >= 0; --t) {
            for (int b = 0; b < Bn; ++b)
                for (int k = 0; k < H; ++k) dh[static_cast<std::size_t>(b) * H + k] += dhbt[(static_cast<std::size_t>(b) * Tn + t) * H + k];
            const T* hp = &hp_[t * BH];
            for (std::size_t i = 0; i < BH; ++i) {
                const std::size_t o = t * BH + i;
                const T z = z_[o], r = r_[o], n = nn_[o], hn = hn_[o];
                const T dn = dh[i] * (T(1) - z);
                const T dz = dh[i] * (hp[i] - n);
                dprev[i] = dh[i] * z;
                dnp[i] = dn * (T(1) - n * n);
                const T dr = dnp[i] * hn;
                dhn[i] = dnp[i] * r;
                dzp[i] = dz * z * (T(1) - z);
                drp[i] = dr * r * (T(1) - r);
            }
            const T* x = &x_[static_cast<std::size_t>(t) * Bn * E];
            const T* dg[3] = {dzp.data(), drp.data(), dnp.data()};
            std::fill(dx.begin(), dx.end(), T(0));
            for (int g = 0; g < 3; ++g) {
                detail::mm_tn(x, dg[g], B::G(W_[g]), Bn, E, H);
                detail::mm_nt(dg[g], B::P(W_[g]), dx.data(), Bn, E, H);
                for (int b = 0; b < Bn; ++b)
                    for (int k = 0; k < H; ++k) B::G(bw_[g])[k] += dg[g][static_cast<std::size_t>(b) * H + k];
            }
            const T* du[3] = {dzp.data(), drp.data(), dhn.data()};
            for (int g = 0; g < 3; ++g) {
                detail::mm_tn(hp, du[g], B::G(U_[g]), Bn, H, H);
                detail::mm_nt(du[g], B::P(U_[g]), dprev.data(), Bn, H, H);
            }
            for (int b = 0; b < Bn; ++b)
                for (int k = 0; k < H; ++k) B::G(bun_)[k] += dhn[static_cast<std::size_t>(b) * H + k];
            for (int b = 0; b < Bn; ++b) {
                const int id = ids_[b * Tn + t];
                for (int e = 0; e < E; ++e) B::G(emb_)[id * E + e] += dx[static_cast<std::size_t>(b) * E + e];
            }
            dh = dprev;
        }
    }

private:
    SeqConfig c_;
    std::size_t emb_ = 0, W_[3] = {}, U_[3] = {}, bw_[3] = {}, bun_ = 0, wo_ = 0, bo_ = 0;
    int Bn_ = 0, Tn_ = 0;
    std::vector<int> ids_;
    std::vector<T> x_, hp_, z_, r_, nn_, hn_, hs_, hbt_;
};

}  // namespace drhen::tf
