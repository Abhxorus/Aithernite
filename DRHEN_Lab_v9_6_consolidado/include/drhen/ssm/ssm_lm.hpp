#pragma once

// Modelo de lenguaje con bloques SSM selectivos (D.R.H.E.N., paso 2 de la rama SSM).
//
// Misma interfaz que TinyGPT, MLPLM y GRULM (forward con máscara, backward sin argumentos,
// params()/grads()/regions()), para que AdamW y los bucles de entrenamiento sean los mismos.
//
// Estructura:
//   x0 = emb[token]
//   por capa l:  x = x + SSM_l( RMSNorm_l(x) )          (residual, prenorm)
//   x = RMSNorm_f(x);  logits = x W_head
//
// Los parámetros viven en un vector plano (regiones con nombre). Cada bloque SSM guarda sus
// propios vectores, así que se sincronizan con el plano antes de cada forward y sus gradientes
// se copian de vuelta después de cada backward.

#include "drhen/ssm/selective_ssm.hpp"
#include "drhen/tf/models.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <exception>
#include <vector>

namespace drhen::ssm {

struct LMConfig {
    int vocab = 27;
    int d_model = 32;
    int layers = 2;
    int heads = 4;
    int head_dim = 4;   // d_inner = heads * head_dim
    int state = 8;      // N
    int conv = 3;       // K
    double emb_std = 1.0;      // desviación estándar de los embeddings (Mamba: 0.02)
    bool out_rescale = false;  // escalar W_out de cada capa por 1/sqrt(capas) (GPT-2/Mamba)
    int checkpoint_stride = 0; // 0 = guardar todos los estados; >0 = checkpointing para backward
    int ssd_chunk_size = 0;    // 0/1 = scan secuencial; >1 = forma dual SSD dentro de chunks
    int batch_threads = 1;  // paralelismo opcional entre secuencias del lote
    int temporal_scale_init = 0; // 0 = base; 1 = multiescala + atenuación dr; 2 = multiescala sin atenuación dr
    std::uint64_t seed = 1;
};

template <class T>
class SSMLM : public drhen::tf::detail::SeqBase<T> {
    using B = drhen::tf::detail::SeqBase<T>;

public:
    explicit SSMLM(const LMConfig& c);

    const LMConfig& config() const { return c_; }

    T forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask = nullptr);

    // Inferencia incremental: memoria y coste por token constantes, sin recalcular el prefijo.
    // Los parámetros deben estar fijos mientras se usa el estado (new_state() los sincroniza una vez).
    struct State {
        std::vector<typename SelectiveSSM<T>::State> blk;
        std::vector<T> x, u, mix, h;
        std::size_t floats() const {
            std::size_t n = 0;
            for (const auto& b : blk) n += b.S.size() + b.hist.size();
            return n;
        }
    };
    State new_state() {
        sync_to_blocks();
        State st;
        for (auto& b : blocks_) st.blk.push_back(b.make_state());
        st.x.assign(D_, T(0)); st.u.assign(D_, T(0)); st.mix.assign(D_, T(0)); st.h.assign(D_, T(0));
        return st;
    }
    // Consume un token y escribe los logits (vocab) del siguiente.
    void step(int token, State& st, T* logits);
    void backward();

    // Memoria aproximada retenida por las activaciones del último forward (no incluye parámetros,
    // gradientes ni temporales que se crean dentro de backward()).
    std::size_t training_cache_bytes() const {
        std::size_t bytes = 0;
        auto add_t = [&](const auto& v) { bytes += v.capacity() * sizeof(T); };
        for (const auto& v : layer_in_) add_t(v);
        for (const auto& v : norm_s_) add_t(v);
        for (const auto& layer : caches_) for (const auto& c : layer) bytes += c.bytes();
        add_t(stream_out_); add_t(normf_s_); add_t(hf_);
        return bytes;
    }

    std::size_t recurrent_state_cache_bytes() const {
        std::size_t bytes = 0;
        for (const auto& layer : caches_) for (const auto& c : layer)
            bytes += (c.S.capacity() + c.state_checkpoints.capacity()) * sizeof(T);
        return bytes;
    }

private:
    static constexpr T kEps = T(1e-6);

    // Orden fijo de los parámetros de cada bloque SSM (igual que SelectiveSSM::param_groups()).
    static constexpr int kBlockGroups = 8;
    struct LayerOff {
        std::size_t norm = 0;
        std::array<std::size_t, kBlockGroups> blk{};  // W_in, conv_w, conv_b, dt_bias, A_log, D, gamma, W_out
    };

    // y = gain * x / RMS(x). Devuelve 1/RMS en s.
    static void rms_fwd(const T* x, const T* gain, int D, T* y, T& s);
    // Acumula en dx el gradiente de x y en dgain el de la ganancia.
    static void rms_bwd(const T* x, const T* gain, T s, int D, const T* dy, T* dx, T* dgain);

    void sync_to_blocks();
    void sync_from_blocks();

    LMConfig c_;
    int D_ = 0, di_ = 0, dc_ = 0, dp_ = 0;
    std::size_t emb_ = 0, normf_ = 0, head_ = 0;
    std::vector<LayerOff> off_;
    std::vector<SelectiveSSM<T>> blocks_;

    // Estado del último forward (necesario para el backward).
    int Bn_ = 0, Tn_ = 0;
    std::vector<int> ids_;
    std::vector<std::vector<T>> layer_in_;   // por capa: N x D, entrada de la capa
    std::vector<std::vector<T>> norm_s_;     // por capa: N, 1/RMS de la prenorma
    std::vector<std::vector<typename SelectiveSSM<T>::Cache>> caches_;  // [capa][lote]
    std::vector<T> stream_out_;              // N x D, entrada/salida reutilizable; salida final para backward
    std::vector<T> normf_s_;                 // N
    std::vector<T> hf_;                      // N x D, salida de la norma final

    // Buffers de trabajo persistentes: evitan construir vectores temporales en cada
    // actualización de entrenamiento.
    std::vector<T> norm_work_, mix_work_;
    std::vector<T> dhf_work_, dstream_work_, dout_work_, du_work_;
    int batch_threads_ = 1;
    std::vector<std::vector<SelectiveSSM<T>>> parallel_blocks_;
    std::vector<std::vector<std::vector<T>>> worker_du_, worker_norm_grad_;
    std::vector<std::vector<std::vector<T>>> worker_norm_work_, worker_mix_work_;
};

template <class T>
SSMLM<T>::SSMLM(const LMConfig& c) : c_(c) {
    if (c.vocab < 2 || c.d_model < 1 || c.layers < 1 || c.heads < 1 || c.head_dim < 1 || c.state < 1 || c.conv < 1 ||
        c.checkpoint_stride < 0 || c.ssd_chunk_size < 0 || c.batch_threads < 1 ||
        c.temporal_scale_init < 0 || c.temporal_scale_init > 2)
        throw std::invalid_argument("SSMLM: configuración no válida");
    D_ = c.d_model;
    di_ = c.heads * c.head_dim;
    dc_ = di_ + 2 * c.state;
    dp_ = 2 * di_ + 2 * c.state + c.heads;
    const int V = c.vocab;

    emb_ = B::add("emb", std::size_t(V) * D_, false);
    off_.resize(c.layers);
    for (int l = 0; l < c.layers; ++l) {
        const std::string p = "l" + std::to_string(l) + ".";
        LayerOff& o = off_[l];
        o.norm = B::add(p + "norm", D_, false);
        o.blk[0] = B::add(p + "W_in", std::size_t(D_) * dp_, true);
        o.blk[1] = B::add(p + "conv_w", std::size_t(dc_) * c.conv, false);
        o.blk[2] = B::add(p + "conv_b", dc_, false);
        o.blk[3] = B::add(p + "dt_bias", c.heads, false);
        o.blk[4] = B::add(p + "A_log", c.heads, false);
        o.blk[5] = B::add(p + "D", c.heads, false);
        o.blk[6] = B::add(p + "gamma", di_, false);
        o.blk[7] = B::add(p + "W_out", std::size_t(di_) * D_, true);
    }
    normf_ = B::add("norm_f", D_, false);
    head_ = B::add("W_head", std::size_t(D_) * V, true);
    B::alloc();

    drhen::tf::Rng r(c.seed ^ 0x7E57C0DE5EEDULL);
    for (std::size_t i = 0; i < std::size_t(V) * D_; ++i) B::params()[emb_ + i] = T(r.normal() * c.emb_std);
    for (std::size_t i = 0; i < std::size_t(D_); ++i) B::params()[normf_ + i] = T(1);
    for (std::size_t i = 0; i < std::size_t(D_) * V; ++i) B::params()[head_ + i] = T(r.normal() / std::sqrt(double(D_)));

    blocks_.reserve(c.layers);
    for (int l = 0; l < c.layers; ++l) {
        Config bc{D_, c.heads, c.head_dim, c.state, c.conv, c.seed * 131 + std::uint64_t(l) + 1,
                  c.temporal_scale_init};
        blocks_.emplace_back(bc);
        B::params()[off_[l].norm + 0] = T(1);
        for (std::size_t i = 1; i < std::size_t(D_); ++i) B::params()[off_[l].norm + i] = T(1);
    }
    sync_from_blocks();
    if (c.out_rescale) {
        const T f = T(1.0 / std::sqrt(double(c.layers)));
        for (int l = 0; l < c.layers; ++l)
            for (std::size_t i = 0; i < std::size_t(di_) * D_; ++i) B::params()[off_[l].blk[7] + i] *= f;
    }
    //   (original) los bloques crearon sus parámetros; el vector plano pasa a ser la fuente
    sync_to_blocks();

    // Copias privadas por worker: cada una tiene sus gradientes y scratch propios,
    // pero recibe los mismos parámetros que el bloque usado en forward().
    batch_threads_ = c.batch_threads;
    if (batch_threads_ > 1) {
        parallel_blocks_.resize(c.layers);
        worker_du_.resize(c.layers);
        worker_norm_grad_.resize(c.layers);
        worker_norm_work_.resize(c.layers);
        worker_mix_work_.resize(c.layers);
        for (int l = 0; l < c.layers; ++l) {
            parallel_blocks_[l].reserve(batch_threads_);
            worker_du_[l].resize(batch_threads_);
            worker_norm_grad_[l].resize(batch_threads_);
            worker_norm_work_[l].resize(batch_threads_);
            worker_mix_work_[l].resize(batch_threads_);
            for (int w = 0; w < batch_threads_; ++w) parallel_blocks_[l].push_back(blocks_[l]);
        }
    }
}

template <class T>
void SSMLM<T>::rms_fwd(const T* x, const T* gain, int D, T* y, T& s) {
    T ms = T(0);
    for (int i = 0; i < D; ++i) ms += x[i] * x[i];
    ms = ms / T(D) + kEps;
    s = T(1) / std::sqrt(ms);
    for (int i = 0; i < D; ++i) y[i] = gain[i] * x[i] * s;
}

template <class T>
void SSMLM<T>::rms_bwd(const T* x, const T* gain, T s, int D, const T* dy, T* dx, T* dgain) {
    T sum = T(0);
    for (int i = 0; i < D; ++i) sum += dy[i] * gain[i] * x[i];
    const T s3 = s * s * s / T(D);
    for (int i = 0; i < D; ++i) {
        dgain[i] += dy[i] * x[i] * s;
        dx[i] += gain[i] * dy[i] * s - s3 * x[i] * sum;
    }
}

template <class T>
void SSMLM<T>::sync_to_blocks() {
    for (int l = 0; l < c_.layers; ++l) {
        auto groups = blocks_[l].param_groups();
        for (int g = 0; g < kBlockGroups; ++g) {
            auto& dst = *groups[g].first;
            const std::size_t base = off_[l].blk[g];
            for (std::size_t i = 0; i < dst.size(); ++i) dst[i] = B::params()[base + i];
        }
        if (!parallel_blocks_.empty()) {
            for (auto& worker : parallel_blocks_[l]) {
                auto wg = worker.param_groups();
                for (int g = 0; g < kBlockGroups; ++g) {
                    const auto& src = *groups[g].first;
                    auto& dst = *wg[g].first;
                    std::copy(src.begin(), src.end(), dst.begin());
                }
            }
        }
    }
}

template <class T>
void SSMLM<T>::sync_from_blocks() {
    for (int l = 0; l < c_.layers; ++l) {
        auto groups = blocks_[l].param_groups();
        for (int g = 0; g < kBlockGroups; ++g) {
            const auto& src = *groups[g].first;
            const std::size_t base = off_[l].blk[g];
            for (std::size_t i = 0; i < src.size(); ++i) B::params()[base + i] = src[i];
        }
    }
}

template <class T>
T SSMLM<T>::forward(const int* tok, const int* tgt, int Bn, int Tn, const std::uint8_t* mask) {
    if (Bn < 1 || Tn < 1) throw std::invalid_argument("SSMLM::forward: lote o secuencia vacíos");
    const int N = Bn * Tn, D = D_, V = c_.vocab, L = c_.layers;
    const std::size_t ND = std::size_t(N) * D;
    Bn_ = Bn;
    Tn_ = Tn;
    sync_to_blocks();

    ids_.assign(tok, tok + N);
    for (int n = 0; n < N; ++n)
        if (ids_[n] < 0 || ids_[n] >= V) throw std::out_of_range("SSMLM: token fuera del vocabulario");

    stream_out_.assign(ND, T(0));
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < D; ++i) stream_out_[std::size_t(n) * D + i] = B::params()[emb_ + std::size_t(ids_[n]) * D + i];

    // resize() conserva las cachés y sus capacidades. assign(L,{}) destruía todas las
    // cachés internas en cada paso, forzando miles de asignaciones repetidas.
    layer_in_.resize(L);
    norm_s_.resize(L);
    caches_.resize(L);
    norm_work_.resize(std::size_t(Tn) * D);
    mix_work_.resize(std::size_t(Tn) * D);
    for (int l = 0; l < L; ++l) {
        layer_in_[l].assign(stream_out_.begin(), stream_out_.end());
        norm_s_[l].assign(N, T(0));
        caches_[l].resize(Bn);
        const T* gain = &B::params()[off_[l].norm];
        const int workers = std::min(batch_threads_, Bn_);
        if (workers <= 1) {
            for (int b = 0; b < Bn; ++b) {
                for (int t = 0; t < Tn; ++t) {
                    const int n = b * Tn + t;
                    rms_fwd(&layer_in_[l][std::size_t(n) * D], gain, D,
                            &norm_work_[std::size_t(t) * D], norm_s_[l][n]);
                }
                blocks_[l].forward(norm_work_.data(), Tn, mix_work_.data(), caches_[l][b],
                                   c_.checkpoint_stride, c_.ssd_chunk_size);
                for (int t = 0; t < Tn; ++t)
                    for (int i = 0; i < D; ++i)
                        stream_out_[std::size_t(b * Tn + t) * D + i] += mix_work_[std::size_t(t) * D + i];
            }
        } else {
            // Las secuencias del lote son independientes en el forward. Cada worker
            // tiene su bloque, caché y buffers propios; solo lee pesos y escribe su fila.
            std::vector<std::thread> threads;
            std::vector<std::exception_ptr> errors(workers);
            threads.reserve(workers);
            try {
                for (int w = 0; w < workers; ++w) {
                    threads.emplace_back([&, w] {
                        try {
                            auto& worker = parallel_blocks_[l][w];
                            auto& local_u = worker_norm_work_[l][w];
                            auto& local_mix = worker_mix_work_[l][w];
                            local_u.resize(std::size_t(Tn) * D);
                            local_mix.resize(std::size_t(Tn) * D);
                            for (int b = w; b < Bn_; b += workers) {
                                for (int t = 0; t < Tn_; ++t) {
                                    const int n = b * Tn_ + t;
                                    rms_fwd(&layer_in_[l][std::size_t(n) * D], gain, D,
                                            &local_u[std::size_t(t) * D], norm_s_[l][n]);
                                }
                                worker.forward(local_u.data(), Tn_, local_mix.data(), caches_[l][b],
                                               c_.checkpoint_stride, c_.ssd_chunk_size);
                                for (int t = 0; t < Tn_; ++t)
                                    for (int i = 0; i < D; ++i)
                                        stream_out_[std::size_t(b * Tn_ + t) * D + i] += local_mix[std::size_t(t) * D + i];
                            }
                        } catch (...) { errors[w] = std::current_exception(); }
                    });
                }
            } catch (...) {
                for (auto& th : threads) if (th.joinable()) th.join();
                throw;
            }
            for (auto& th : threads) th.join();
            for (const auto& e : errors) if (e) std::rethrow_exception(e);
        }
    }
    normf_s_.assign(N, T(0));
    hf_.assign(ND, T(0));
    const T* gf = &B::params()[normf_];
    for (int n = 0; n < N; ++n) rms_fwd(&stream_out_[std::size_t(n) * D], gf, D, &hf_[std::size_t(n) * D], normf_s_[n]);

    B::logits_.assign(std::size_t(N) * V, T(0));
    drhen::tf::detail::mm(hf_.data(), &B::params()[head_], B::logits_.data(), N, D, V, false);
    return B::loss_from_logits(tgt, N, V, mask);
}

template <class T>
void SSMLM<T>::backward() {
    if (!B::has_targets_) throw std::logic_error("SSMLM::backward sin objetivos");
    const int N = Bn_ * Tn_, D = D_, V = c_.vocab, L = c_.layers;
    const std::size_t ND = std::size_t(N) * D;

    // Cabeza: logits = hf W_head.
    drhen::tf::detail::mm_tn(hf_.data(), B::dlogits_.data(), &B::grads()[head_], N, D, V);
    auto& dhf = dhf_work_; dhf.assign(ND, T(0));
    drhen::tf::detail::mm_nt(B::dlogits_.data(), &B::params()[head_], dhf.data(), N, D, V);

    // Norma final.
    auto& dstream = dstream_work_; dstream.assign(ND, T(0));
    const T* gf = &B::params()[normf_];
    for (int n = 0; n < N; ++n)
        rms_bwd(&stream_out_[std::size_t(n) * D], gf, normf_s_[n], D, &dhf[std::size_t(n) * D], &dstream[std::size_t(n) * D],
                &B::grads()[normf_]);

    // Capas, de la última a la primera. Residual: x_{l+1} = x_l + SSM(norm(x_l)).
    auto& dout = dout_work_; dout.resize(std::size_t(Tn_) * D);
    auto& du = du_work_; du.resize(std::size_t(Tn_) * D);
    for (int l = L - 1; l >= 0; --l) {
        const T* gain = &B::params()[off_[l].norm];
        const int workers = std::min(batch_threads_, Bn_);
        if (workers <= 1) {
            blocks_[l].zero_grad();
            for (int b = 0; b < Bn_; ++b) {
                const T* drow = dstream.data() + std::size_t(b) * Tn_ * D;
                blocks_[l].backward(drow, du.data(), caches_[l][b]);
                for (int t = 0; t < Tn_; ++t) {
                    const int n = b * Tn_ + t;
                    rms_bwd(&layer_in_[l][std::size_t(n) * D], gain, norm_s_[l][n], D, &du[std::size_t(t) * D],
                            &dstream[std::size_t(n) * D], &B::grads()[off_[l].norm]);
                }
            }
            auto groups = blocks_[l].param_groups();
            for (int g = 0; g < kBlockGroups; ++g) {
                const auto& src = *groups[g].second;
                const std::size_t base = off_[l].blk[g];
                for (std::size_t i = 0; i < src.size(); ++i) B::grads()[base + i] = src[i];
            }
        } else {
            // Cada worker procesa secuencias independientes. Parámetros, cachés y
            // gradientes son privados por worker; dstream se particiona por batch.
            for (int w = 0; w < workers; ++w) {
                parallel_blocks_[l][w].zero_grad();
                worker_du_[l][w].resize(std::size_t(Tn_) * D);
                worker_norm_grad_[l][w].assign(D, T(0));
            }
            std::vector<std::thread> threads;
            std::vector<std::exception_ptr> errors(workers);
            threads.reserve(workers);
            try {
                for (int w = 0; w < workers; ++w) {
                    threads.emplace_back([&, w] {
                        try {
                            auto& worker = parallel_blocks_[l][w];
                            auto& local_du = worker_du_[l][w];
                            auto& local_dnorm = worker_norm_grad_[l][w];
                            for (int b = w; b < Bn_; b += workers) {
                                const T* drow = dstream.data() + std::size_t(b) * Tn_ * D;
                                worker.backward(drow, local_du.data(), caches_[l][b]);
                                for (int t = 0; t < Tn_; ++t) {
                                    const int n = b * Tn_ + t;
                                    rms_bwd(&layer_in_[l][std::size_t(n) * D], gain, norm_s_[l][n], D,
                                            &local_du[std::size_t(t) * D], &dstream[std::size_t(n) * D], local_dnorm.data());
                                }
                            }
                        } catch (...) { errors[w] = std::current_exception(); }
                    });
                }
            } catch (...) {
                for (auto& th : threads) if (th.joinable()) th.join();
                throw;
            }
            for (auto& th : threads) th.join();
            for (const auto& e : errors) if (e) std::rethrow_exception(e);

            for (int w = 0; w < workers; ++w) {
                for (int i = 0; i < D; ++i) B::grads()[off_[l].norm + i] += worker_norm_grad_[l][w][i];
                auto groups = parallel_blocks_[l][w].param_groups();
                for (int g = 0; g < kBlockGroups; ++g) {
                    const auto& src = *groups[g].second;
                    const std::size_t base = off_[l].blk[g];
                    for (std::size_t i = 0; i < src.size(); ++i) B::grads()[base + i] += src[i];
                }
            }
        }
    }

    // Embeddings.
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < D; ++i) B::grads()[emb_ + std::size_t(ids_[n]) * D + i] += dstream[std::size_t(n) * D + i];
}

template <class T>
void SSMLM<T>::step(int token, State& st, T* logits) {
    if (token < 0 || token >= c_.vocab) throw std::out_of_range("SSMLM::step: token fuera del vocabulario");
    const int D = D_, V = c_.vocab;
    T s = T(0);
    for (int i = 0; i < D; ++i) st.x[i] = B::params()[emb_ + std::size_t(token) * D + i];
    for (int l = 0; l < c_.layers; ++l) {
        rms_fwd(st.x.data(), &B::params()[off_[l].norm], D, st.u.data(), s);
        blocks_[l].step(st.u.data(), st.mix.data(), st.blk[l]);
        for (int i = 0; i < D; ++i) st.x[i] += st.mix[i];
    }
    rms_fwd(st.x.data(), &B::params()[normf_], D, st.h.data(), s);
    for (int v = 0; v < V; ++v) {
        T acc = T(0);
        for (int i = 0; i < D; ++i) acc += st.h[i] * B::params()[head_ + std::size_t(i) * V + v];
        logits[v] = acc;
    }
}

}  // namespace drhen::ssm
