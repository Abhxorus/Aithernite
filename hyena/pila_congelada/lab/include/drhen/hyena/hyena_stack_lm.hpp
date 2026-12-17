#pragma once

// [VARIANTE EXPERIMENTAL "PILA CONGELADA"] Hyena con profundidad activa variable y varias cabezas de salida.
// Copia independiente de hyena_lm.hpp (no se toca el modelo original). Añade:
//   - set_active(capas, cabeza): el forward/backward usan solo las primeras `capas` capas y la cabeza (norm_f + W_head) elegida;
//   - out_heads cabezas de salida independientes.
// Modelo de lenguaje Hyena (Poli et al., 2023) para el laboratorio D.R.H.E.N.
//
// Misma interfaz que SSMLM / TinyGPT / GRULM (forward con máscara, backward sin argumentos,
// params()/grads()/regions()), para que AdamW y los bucles de entrenamiento sean los mismos.
//
// Estructura por capa (prenorma + residual):
//   u   = RMSNorm(x)
//   p   = u W_in                      -> (O+1)*D canales: v, x^1..x^O
//   q   = conv causal corta depthwise (K taps) sobre cada canal de p
//   z^0 = v ;  z^{n+1} = x^{n+1} ⊙ ( h^n * z^n + B^n ⊙ z^n )     n = 0..O-1   (* = convolución causal larga)
//   x   = x + z^O W_out
// Los filtros largos son implícitos: h^n_t[c] = win_c(t) · FFN(PE(t))[n*D+c], con FFN de activación seno
// y ventana exponencial fija por canal (constantes de tiempo repartidas en escala geométrica).
// La convolución larga se evalúa de forma directa, O(T^2 D) por capa; para T <= unos cientos es más barata
// que una FFT. El backward es manual y se comprueba contra diferencias finitas en tests/hyena_tests.cpp.

#include "drhen/hyena/hyena_lm.hpp"
#include "drhen/tf/models.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace drhen::hyena {


struct StackConfig : LMConfig { int out_heads = 1; };

template <class T>
class HyenaStackLM : public drhen::tf::detail::SeqBase<T> {
    using B = drhen::tf::detail::SeqBase<T>;

public:
    explicit HyenaStackLM(const StackConfig& c);
    const StackConfig& config() const { return c_; }
    void set_active(int layers, int head) {
        if (layers < 1 || layers > c_.layers || head < 0 || head >= c_.out_heads) throw std::invalid_argument("set_active fuera de rango");
        act_layers_ = layers; act_head_ = head;
    }
    int active_layers() const { return act_layers_; }
    // Flujo residual tras las capas activas del último forward, [Bn*Tn][d_model] (antes de la norma final): "representación interna".
    const std::vector<T>& hidden() const { return stream_; }
    std::size_t emb_offset() const { return emb_; }
    T forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask = nullptr);
    void backward();

    // Filtros largos de la capa l (O x Tn x D) generados para la última longitud usada; útil para inspección.
    const std::vector<T>& filters(int l) const { return cache_[l].h; }

private:
    static constexpr T kEps = T(1e-6);

    struct LayerOff {
        std::size_t norm2, Wu, bu, Wd, bd, norm, W_in, sw, sb, W1, b1, W2, b2, W3, b3, skip, W_out;
    };
    struct Cache {
        std::vector<T> in2, u2, s2m, hp, ha;       // bloque MLP
        std::vector<T> in, u, s, p, q;          // entrada de la capa, prenorma, 1/RMS, proyección, tras conv corta
        std::vector<T> z, a;                    // z[n]: (O+1) x N x D ; a[n]: O x N x D
        std::vector<T> h;                       // O x Tn x D
        std::vector<T> f1, s1, f2, s2;          // FFN: preactivaciones y activaciones (Tn x Wf)
    };

    static void rms_fwd(const T* x, const T* gain, int D, T* y, T& s) {
        T ms = T(0);
        for (int i = 0; i < D; ++i) ms += x[i] * x[i];
        s = T(1) / std::sqrt(ms / T(D) + kEps);
        for (int i = 0; i < D; ++i) y[i] = gain[i] * x[i] * s;
    }
    static void rms_bwd(const T* x, const T* gain, T s, int D, const T* dy, T* dx, T* dgain) {
        T sum = T(0);
        for (int i = 0; i < D; ++i) sum += dy[i] * gain[i] * x[i];
        const T s3 = s * s * s / T(D);
        for (int i = 0; i < D; ++i) {
            dgain[i] += dy[i] * x[i] * s;
            dx[i] += gain[i] * dy[i] * s - s3 * x[i] * sum;
        }
    }

    T win_scale(int ch) const { return c_.window_norm ? std::sqrt(T(2) * alpha_[ch]) : T(1); }
    void make_filters(int l, int Tn);
    void pos_enc(int Tn);

    StackConfig c_;
    int act_layers_ = 0, act_head_ = 0;
    int D_ = 0, O_ = 0, K_ = 0, Wf_ = 0, E_ = 0, PD_ = 0;
    std::size_t emb_ = 0;
    std::vector<std::size_t> normf_v_, head_v_;
    std::vector<LayerOff> off_;
    std::vector<T> win_;     // D x ? se evalúa al vuelo: win(c,t) = sqrt(2 a_c) exp(-a_c t)
    std::vector<T> alpha_;   // D
    std::vector<T> pe_;      // Tn x E

    int Bn_ = 0, Tn_ = 0;
    std::vector<int> ids_;
    std::vector<Cache> cache_;
    std::vector<T> stream_, normf_s_, hf_;
};

template <class T>
HyenaStackLM<T>::HyenaStackLM(const StackConfig& c) : c_(c) {
    if (c.vocab < 2 || c.d_model < 1 || c.layers < 1 || c.order < 1 || c.short_conv < 1 || c.filter_width < 1 ||
        c.pos_freqs < 0 || c.pos_len < 1 || !(c.decay_fast > 0) || !(c.decay_slow > 0))
        throw std::invalid_argument("HyenaLM: configuración no válida");
    D_ = c.d_model; O_ = c.order; K_ = c.short_conv; Wf_ = c.filter_width; E_ = 2 * c.pos_freqs + 1;
    PD_ = (O_ + 1) * D_;
    const int V = c.vocab;

    emb_ = B::add("emb", std::size_t(V) * D_, false);
    off_.resize(c.layers);
    for (int l = 0; l < c.layers; ++l) {
        const std::string p = "l" + std::to_string(l) + ".";
        LayerOff& o = off_[l];
        o.norm = B::add(p + "norm", D_, false);
        o.W_in = B::add(p + "W_in", std::size_t(D_) * PD_, true);
        o.sw = B::add(p + "short_w", std::size_t(PD_) * K_, false);
        o.sb = B::add(p + "short_b", PD_, false);
        o.W1 = B::add(p + "filt_W1", std::size_t(E_) * Wf_, c.filter_wd);
        o.b1 = B::add(p + "filt_b1", Wf_, false);
        o.W2 = B::add(p + "filt_W2", std::size_t(Wf_) * Wf_, c.filter_wd);
        o.b2 = B::add(p + "filt_b2", Wf_, false);
        o.W3 = B::add(p + "filt_W3", std::size_t(Wf_) * O_ * D_, c.filter_wd);
        o.b3 = B::add(p + "filt_b3", std::size_t(O_) * D_, false);
        o.skip = B::add(p + "skip", std::size_t(O_) * D_, false);
        o.W_out = B::add(p + "W_out", std::size_t(D_) * D_, true);
        if (c.mlp_mult > 0) {
            const std::size_t H = std::size_t(c.mlp_mult) * D_;
            o.norm2 = B::add(p + "norm2", D_, false);
            o.Wu = B::add(p + "mlp_up", D_ * H, true);
            o.bu = B::add(p + "mlp_up_b", H, false);
            o.Wd = B::add(p + "mlp_down", H * D_, true);
            o.bd = B::add(p + "mlp_down_b", D_, false);
        }
    }
    for (int h = 0; h < c.out_heads; ++h) {
        normf_v_.push_back(B::add("norm_f." + std::to_string(h), D_, false));
        head_v_.push_back(B::add("W_head." + std::to_string(h), std::size_t(D_) * V, true));
    }
    B::alloc();
    act_layers_ = c.layers; act_head_ = 0;

    drhen::tf::Rng r(c.seed ^ 0x4879656E61ULL);
    auto P = [&](std::size_t o) { return &B::params()[o]; };
    for (std::size_t i = 0; i < std::size_t(V) * D_; ++i) P(emb_)[i] = T(r.normal());
    for (int h = 0; h < c.out_heads; ++h) {
        for (int i = 0; i < D_; ++i) P(normf_v_[h])[i] = T(1);
        for (std::size_t i = 0; i < std::size_t(D_) * V; ++i) P(head_v_[h])[i] = T(r.normal() / std::sqrt(double(D_)));
    }
    for (int l = 0; l < c.layers; ++l) {
        LayerOff& o = off_[l];
        for (int i = 0; i < D_; ++i) P(o.norm)[i] = T(1);
        for (std::size_t i = 0; i < std::size_t(D_) * PD_; ++i) P(o.W_in)[i] = T(r.normal() / std::sqrt(double(D_)));
        for (int j = 0; j < PD_; ++j)
            for (int k = 0; k < K_; ++k)
                P(o.sw)[std::size_t(j) * K_ + k] = (k == K_ - 1) ? T(1) : T(0.1 * r.normal());
        for (std::size_t i = 0; i < std::size_t(E_) * Wf_; ++i) P(o.W1)[i] = T(r.normal() / std::sqrt(double(E_)));
        for (std::size_t i = 0; i < std::size_t(Wf_) * Wf_; ++i) P(o.W2)[i] = T(r.normal() / std::sqrt(double(Wf_)));
        for (std::size_t i = 0; i < std::size_t(Wf_) * O_ * D_; ++i) P(o.W3)[i] = T(r.normal() / std::sqrt(double(Wf_)));
        for (std::size_t i = 0; i < std::size_t(D_) * D_; ++i) P(o.W_out)[i] = T(r.normal() / std::sqrt(double(D_)));
        if (c.mlp_mult > 0) {
            const std::size_t H = std::size_t(c.mlp_mult) * D_;
            for (int i = 0; i < D_; ++i) P(o.norm2)[i] = T(1);
            for (std::size_t i = 0; i < D_ * H; ++i) P(o.Wu)[i] = T(r.normal() / std::sqrt(double(D_)));
            for (std::size_t i = 0; i < H * D_; ++i) P(o.Wd)[i] = T(r.normal() / std::sqrt(double(H)));
        }
    }
    alpha_.resize(D_);
    for (int ch = 0; ch < D_; ++ch) {
        const double f = D_ > 1 ? double(ch) / (D_ - 1) : 0.0;
        alpha_[ch] = T(c.decay_fast * std::pow(c.decay_slow / c.decay_fast, f));
    }
    cache_.resize(c.layers);
}

template <class T>
void HyenaStackLM<T>::pos_enc(int Tn) {
    pe_.assign(std::size_t(Tn) * E_, T(0));
    const double two_pi = 6.283185307179586;
    for (int t = 0; t < Tn; ++t) {
        T* row = &pe_[std::size_t(t) * E_];
        row[0] = T(double(t) / c_.pos_len);
        for (int k = 1; k <= c_.pos_freqs; ++k) {
            const double ang = two_pi * k * t / c_.pos_len;
            row[2 * k - 1] = T(std::cos(ang));
            row[2 * k] = T(std::sin(ang));
        }
    }
}

template <class T>
void HyenaStackLM<T>::make_filters(int l, int Tn) {
    const LayerOff& o = off_[l];
    Cache& ca = cache_[l];
    const T w = T(c_.filter_freq);
    ca.f1.assign(std::size_t(Tn) * Wf_, T(0));
    ca.s1.assign(std::size_t(Tn) * Wf_, T(0));
    ca.f2.assign(std::size_t(Tn) * Wf_, T(0));
    ca.s2.assign(std::size_t(Tn) * Wf_, T(0));
    for (int t = 0; t < Tn; ++t)
        for (int j = 0; j < Wf_; ++j) ca.f1[std::size_t(t) * Wf_ + j] = B::params()[o.b1 + j];
    drhen::tf::detail::mm(pe_.data(), &B::params()[o.W1], ca.f1.data(), Tn, E_, Wf_, true);
    for (std::size_t i = 0; i < ca.f1.size(); ++i) ca.s1[i] = std::sin(w * ca.f1[i]);
    for (int t = 0; t < Tn; ++t)
        for (int j = 0; j < Wf_; ++j) ca.f2[std::size_t(t) * Wf_ + j] = B::params()[o.b2 + j];
    drhen::tf::detail::mm(ca.s1.data(), &B::params()[o.W2], ca.f2.data(), Tn, Wf_, Wf_, true);
    for (std::size_t i = 0; i < ca.f2.size(); ++i) ca.s2[i] = std::sin(w * ca.f2[i]);
    const int OD = O_ * D_;
    ca.h.assign(std::size_t(Tn) * OD, T(0));  // [t][n*D+c]
    for (int t = 0; t < Tn; ++t)
        for (int j = 0; j < OD; ++j) ca.h[std::size_t(t) * OD + j] = B::params()[o.b3 + j];
    drhen::tf::detail::mm(ca.s2.data(), &B::params()[o.W3], ca.h.data(), Tn, Wf_, OD, true);
    for (int t = 0; t < Tn; ++t)
        for (int n = 0; n < O_; ++n)
            for (int ch = 0; ch < D_; ++ch) {
                const T a = alpha_[ch];
                ca.h[std::size_t(t) * OD + n * D_ + ch] *= win_scale(ch) * std::exp(-a * T(t));
            }
}

template <class T>
T HyenaStackLM<T>::forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask) {
    if (Bn < 1 || Tn < 1) throw std::invalid_argument("HyenaLM::forward: lote o secuencia vacíos");
    const int N = Bn * Tn, D = D_, V = c_.vocab, L = act_layers_, O = O_, OD = O_ * D_;
    Bn_ = Bn; Tn_ = Tn;
    ids_.assign(tok, tok + N);
    for (int n = 0; n < N; ++n)
        if (ids_[n] < 0 || ids_[n] >= V) throw std::out_of_range("HyenaLM: token fuera del vocabulario");
    pos_enc(Tn);

    stream_.assign(std::size_t(N) * D, T(0));
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < D; ++i) stream_[std::size_t(n) * D + i] = B::params()[emb_ + std::size_t(ids_[n]) * D + i];

    std::vector<T> mix(std::size_t(N) * D);
    for (int l = 0; l < L; ++l) {
        const LayerOff& o = off_[l];
        Cache& ca = cache_[l];
        ca.in = stream_;
        ca.u.assign(std::size_t(N) * D, T(0));
        ca.s.assign(N, T(0));
        for (int n = 0; n < N; ++n)
            rms_fwd(&ca.in[std::size_t(n) * D], &B::params()[o.norm], D, &ca.u[std::size_t(n) * D], ca.s[n]);
        ca.p.assign(std::size_t(N) * PD_, T(0));
        drhen::tf::detail::mm(ca.u.data(), &B::params()[o.W_in], ca.p.data(), N, D, PD_, false);
        // convolución corta causal depthwise
        ca.q.assign(std::size_t(N) * PD_, T(0));
        for (int b = 0; b < Bn; ++b)
            for (int t = 0; t < Tn; ++t) {
                T* qr = &ca.q[std::size_t(b * Tn + t) * PD_];
                for (int j = 0; j < PD_; ++j) {
                    T acc = B::params()[o.sb + j];
                    for (int k = 0; k < K_; ++k) {
                        const int tt = t - (K_ - 1) + k;
                        if (tt >= 0) acc += B::params()[o.sw + std::size_t(j) * K_ + k] * ca.p[std::size_t(b * Tn + tt) * PD_ + j];
                    }
                    qr[j] = acc;
                }
            }
        make_filters(l, Tn);
        // z[0] = v ; z[n+1] = x_n * (h_n * z_n + skip_n z_n)
        const std::size_t ND = std::size_t(N) * D;
        ca.z.assign(std::size_t(O + 1) * ND, T(0));
        ca.a.assign(std::size_t(O) * ND, T(0));
        for (int n = 0; n < N; ++n)
            for (int i = 0; i < D; ++i) ca.z[std::size_t(n) * D + i] = ca.q[std::size_t(n) * PD_ + i];
        for (int k = 0; k < O; ++k) {
            const T* zin = &ca.z[std::size_t(k) * ND];
            T* a = &ca.a[std::size_t(k) * ND];
            T* zout = &ca.z[std::size_t(k + 1) * ND];
            for (int b = 0; b < Bn; ++b)
                for (int t = 0; t < Tn; ++t) {
                    const std::size_t row = std::size_t(b * Tn + t) * D;
                    for (int ch = 0; ch < D; ++ch) a[row + ch] = B::params()[o.skip + k * D + ch] * zin[row + ch];
                    for (int tau = 0; tau <= t; ++tau) {
                        const T* hr = &ca.h[std::size_t(tau) * OD + k * D];
                        const T* zr = &zin[std::size_t(b * Tn + t - tau) * D];
                        for (int ch = 0; ch < D; ++ch) a[row + ch] += hr[ch] * zr[ch];
                    }
                    for (int ch = 0; ch < D; ++ch)
                        zout[row + ch] = ca.q[std::size_t(b * Tn + t) * PD_ + (k + 1) * D + ch] * a[row + ch];
                }
        }
        drhen::tf::detail::mm(&ca.z[std::size_t(O) * ND], &B::params()[o.W_out], mix.data(), N, D, D, false);
        for (std::size_t i = 0; i < ND; ++i) stream_[i] += mix[i];
        if (c_.mlp_mult > 0) {
            const int H = c_.mlp_mult * D;
            ca.in2 = stream_;
            ca.u2.assign(ND, T(0));
            ca.s2m.assign(N, T(0));
            for (int n = 0; n < N; ++n)
                rms_fwd(&ca.in2[std::size_t(n) * D], &B::params()[o.norm2], D, &ca.u2[std::size_t(n) * D], ca.s2m[n]);
            ca.hp.assign(std::size_t(N) * H, T(0));
            for (int n = 0; n < N; ++n)
                for (int j = 0; j < H; ++j) ca.hp[std::size_t(n) * H + j] = B::params()[o.bu + j];
            drhen::tf::detail::mm(ca.u2.data(), &B::params()[o.Wu], ca.hp.data(), N, D, H, true);
            ca.ha.assign(ca.hp.size(), T(0));
            for (std::size_t i = 0; i < ca.hp.size(); ++i) ca.ha[i] = ca.hp[i] / (T(1) + std::exp(-ca.hp[i]));
            std::vector<T> mo(ND);
            for (int n = 0; n < N; ++n)
                for (int i = 0; i < D; ++i) mo[std::size_t(n) * D + i] = B::params()[o.bd + i];
            drhen::tf::detail::mm(ca.ha.data(), &B::params()[o.Wd], mo.data(), N, H, D, true);
            for (std::size_t i = 0; i < ND; ++i) stream_[i] += mo[i];
        }
    }
    normf_s_.assign(N, T(0));
    hf_.assign(std::size_t(N) * D, T(0));
    for (int n = 0; n < N; ++n)
        rms_fwd(&stream_[std::size_t(n) * D], &B::params()[normf_v_[act_head_]], D, &hf_[std::size_t(n) * D], normf_s_[n]);
    B::logits_.assign(std::size_t(N) * V, T(0));
    drhen::tf::detail::mm(hf_.data(), &B::params()[head_v_[act_head_]], B::logits_.data(), N, D, V, false);
    return B::loss_from_logits(tgt, N, V, mask);
}

template <class T>
void HyenaStackLM<T>::backward() {
    if (!B::has_targets_) throw std::logic_error("HyenaLM::backward sin objetivos");
    const int N = Bn_ * Tn_, D = D_, V = c_.vocab, L = act_layers_, O = O_, OD = O_ * D_, Bn = Bn_, Tn = Tn_;
    const std::size_t ND = std::size_t(N) * D;
    drhen::tf::detail::mm_tn(hf_.data(), B::dlogits_.data(), &B::grads()[head_v_[act_head_]], N, D, V);
    std::vector<T> dhf(ND, T(0));
    drhen::tf::detail::mm_nt(B::dlogits_.data(), &B::params()[head_v_[act_head_]], dhf.data(), N, D, V);
    std::vector<T> ds(ND, T(0));
    for (int n = 0; n < N; ++n)
        rms_bwd(&stream_[std::size_t(n) * D], &B::params()[normf_v_[act_head_]], normf_s_[n], D, &dhf[std::size_t(n) * D],
                &ds[std::size_t(n) * D], &B::grads()[normf_v_[act_head_]]);

    std::vector<T> dy(ND), dz(std::size_t(O + 1) * ND), da(ND), dq, dp, du(ND), dh;
    for (int l = L - 1; l >= 0; --l) {
        const LayerOff& o = off_[l];
        Cache& ca = cache_[l];
        if (c_.mlp_mult > 0) {
            const int H = c_.mlp_mult * D;
            for (int n = 0; n < N; ++n)
                for (int i = 0; i < D; ++i) B::grads()[o.bd + i] += ds[std::size_t(n) * D + i];
            drhen::tf::detail::mm_tn(ca.ha.data(), ds.data(), &B::grads()[o.Wd], N, H, D);
            std::vector<T> dha(std::size_t(N) * H, T(0));
            drhen::tf::detail::mm_nt(ds.data(), &B::params()[o.Wd], dha.data(), N, H, D);
            for (std::size_t i = 0; i < dha.size(); ++i) {
                const T sg = T(1) / (T(1) + std::exp(-ca.hp[i]));
                dha[i] *= sg * (T(1) + ca.hp[i] * (T(1) - sg));
            }
            for (int n = 0; n < N; ++n)
                for (int j = 0; j < H; ++j) B::grads()[o.bu + j] += dha[std::size_t(n) * H + j];
            drhen::tf::detail::mm_tn(ca.u2.data(), dha.data(), &B::grads()[o.Wu], N, D, H);
            std::vector<T> du2(ND, T(0));
            drhen::tf::detail::mm_nt(dha.data(), &B::params()[o.Wu], du2.data(), N, D, H);
            for (int n = 0; n < N; ++n)
                rms_bwd(&ca.in2[std::size_t(n) * D], &B::params()[o.norm2], ca.s2m[n], D, &du2[std::size_t(n) * D],
                        &ds[std::size_t(n) * D], &B::grads()[o.norm2]);
        }
        // mix = z^O W_out
        drhen::tf::detail::mm_tn(&ca.z[std::size_t(O) * ND], ds.data(), &B::grads()[o.W_out], N, D, D);
        std::fill(dy.begin(), dy.end(), T(0));
        drhen::tf::detail::mm_nt(ds.data(), &B::params()[o.W_out], dy.data(), N, D, D);
        std::fill(dz.begin(), dz.end(), T(0));
        std::copy(dy.begin(), dy.end(), dz.begin() + std::size_t(O) * ND);
        dq.assign(std::size_t(N) * PD_, T(0));
        dh.assign(std::size_t(Tn) * OD, T(0));
        for (int k = O - 1; k >= 0; --k) {
            const T* dzo = &dz[std::size_t(k + 1) * ND];
            const T* a = &ca.a[std::size_t(k) * ND];
            const T* zin = &ca.z[std::size_t(k) * ND];
            T* dzi = &dz[std::size_t(k) * ND];
            for (int n = 0; n < N; ++n)
                for (int ch = 0; ch < D; ++ch) {
                    const std::size_t i = std::size_t(n) * D + ch;
                    dq[std::size_t(n) * PD_ + (k + 1) * D + ch] += dzo[i] * a[i];   // dx_k
                    da[i] = dzo[i] * ca.q[std::size_t(n) * PD_ + (k + 1) * D + ch];
                }
            for (int b = 0; b < Bn; ++b)
                for (int t = 0; t < Tn; ++t) {
                    const std::size_t row = std::size_t(b * Tn + t) * D;
                    for (int ch = 0; ch < D; ++ch) {
                        B::grads()[o.skip + k * D + ch] += da[row + ch] * zin[row + ch];
                        dzi[row + ch] += B::params()[o.skip + k * D + ch] * da[row + ch];
                    }
                    for (int tau = 0; tau <= t; ++tau) {
                        const T* hr = &ca.h[std::size_t(tau) * OD + k * D];
                        T* dhr = &dh[std::size_t(tau) * OD + k * D];
                        const std::size_t src = std::size_t(b * Tn + t - tau) * D;
                        for (int ch = 0; ch < D; ++ch) {
                            dhr[ch] += da[row + ch] * zin[src + ch];
                            dzi[src + ch] += da[row + ch] * hr[ch];
                        }
                    }
                }
        }
        for (int n = 0; n < N; ++n)
            for (int i = 0; i < D; ++i) dq[std::size_t(n) * PD_ + i] += dz[std::size_t(n) * D + i];  // dv

        // filtros: h = win * hraw
        {
            const T w = T(c_.filter_freq);
            std::vector<T> dhr(std::size_t(Tn) * OD);
            for (int t = 0; t < Tn; ++t)
                for (int n = 0; n < O; ++n)
                    for (int ch = 0; ch < D; ++ch) {
                        const T a = alpha_[ch];
                        dhr[std::size_t(t) * OD + n * D + ch] = dh[std::size_t(t) * OD + n * D + ch] * win_scale(ch) * std::exp(-a * T(t));
                    }
            for (int t = 0; t < Tn; ++t)
                for (int j = 0; j < OD; ++j) B::grads()[o.b3 + j] += dhr[std::size_t(t) * OD + j];
            drhen::tf::detail::mm_tn(ca.s2.data(), dhr.data(), &B::grads()[o.W3], Tn, Wf_, OD);
            std::vector<T> ds2(std::size_t(Tn) * Wf_, T(0));
            drhen::tf::detail::mm_nt(dhr.data(), &B::params()[o.W3], ds2.data(), Tn, Wf_, OD);
            for (std::size_t i = 0; i < ds2.size(); ++i) ds2[i] *= w * std::cos(w * ca.f2[i]);  // -> df2
            for (int t = 0; t < Tn; ++t)
                for (int j = 0; j < Wf_; ++j) B::grads()[o.b2 + j] += ds2[std::size_t(t) * Wf_ + j];
            drhen::tf::detail::mm_tn(ca.s1.data(), ds2.data(), &B::grads()[o.W2], Tn, Wf_, Wf_);
            std::vector<T> ds1(std::size_t(Tn) * Wf_, T(0));
            drhen::tf::detail::mm_nt(ds2.data(), &B::params()[o.W2], ds1.data(), Tn, Wf_, Wf_);
            for (std::size_t i = 0; i < ds1.size(); ++i) ds1[i] *= w * std::cos(w * ca.f1[i]);  // -> df1
            for (int t = 0; t < Tn; ++t)
                for (int j = 0; j < Wf_; ++j) B::grads()[o.b1 + j] += ds1[std::size_t(t) * Wf_ + j];
            drhen::tf::detail::mm_tn(pe_.data(), ds1.data(), &B::grads()[o.W1], Tn, E_, Wf_);
        }

        // conv corta
        dp.assign(std::size_t(N) * PD_, T(0));
        for (int b = 0; b < Bn; ++b)
            for (int t = 0; t < Tn; ++t) {
                const T* dqr = &dq[std::size_t(b * Tn + t) * PD_];
                for (int j = 0; j < PD_; ++j) {
                    B::grads()[o.sb + j] += dqr[j];
                    for (int k = 0; k < K_; ++k) {
                        const int tt = t - (K_ - 1) + k;
                        if (tt < 0) continue;
                        const std::size_t pi = std::size_t(b * Tn + tt) * PD_ + j;
                        B::grads()[o.sw + std::size_t(j) * K_ + k] += dqr[j] * ca.p[pi];
                        dp[pi] += dqr[j] * B::params()[o.sw + std::size_t(j) * K_ + k];
                    }
                }
            }
        drhen::tf::detail::mm_tn(ca.u.data(), dp.data(), &B::grads()[o.W_in], N, D, PD_);
        std::fill(du.begin(), du.end(), T(0));
        drhen::tf::detail::mm_nt(dp.data(), &B::params()[o.W_in], du.data(), N, D, PD_);
        for (int n = 0; n < N; ++n)
            rms_bwd(&ca.in[std::size_t(n) * D], &B::params()[o.norm], ca.s[n], D, &du[std::size_t(n) * D],
                    &ds[std::size_t(n) * D], &B::grads()[o.norm]);
    }
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < D; ++i) B::grads()[emb_ + std::size_t(ids_[n]) * D + i] += ds[std::size_t(n) * D + i];
}

}  // namespace drhen::hyena
