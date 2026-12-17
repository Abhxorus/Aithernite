#pragma once

// SSM selectivo estilo Mamba-2 (D.R.H.E.N., paso 1 de la rama SSM).
//
// Alcance de este paso: forma secuencial (recurrencia token a token), forward y backward
// escritos a mano y verificables con diferencias finitas. NO hay todavía algoritmo por bloques
// (SSD, paso 3) ni atención, softmax ni caché KV: el contexto vive en un estado oculto
// de tamaño fijo por cabeza (P x N).
//
// Bloque, por token t:
//   p_t = u_t W_in                       -> z (compuerta), r (entrada de conv), dr (paso temporal crudo)
//   q_t = SiLU(conv1d_causal(r))         -> q = [x | B | C]
//   dt_t[h] = softplus(dr_t[h] + bias[h])
//   a_t[h]  = exp(dt_t[h] * A[h]),  A[h] = -exp(A_log[h]) < 0
//   S_t[h]  = a_t[h] * S_{t-1}[h] + dt_t[h] * x_t[h] (x) B_t          (P x N)
//   y_t[h]  = S_t[h] C_t + D[h] * x_t[h]
//   v_t     = y_t * SiLU(z_t)
//   o_t     = gamma * v_t / RMS(v_t)
//   out_t   = o_t W_out

#include "drhen/tf/tiny_gpt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace drhen::ssm {

struct Config {
    int d_model = 8;   // dimensión de entrada y salida
    int heads = 2;     // H
    int head_dim = 4;  // P; d_inner = H * P
    int state = 4;     // N; tamaño del estado por canal
    int conv = 3;      // K; kernel causal depthwise
    std::uint64_t seed = 1;
    // 0 = inicialización original; 1 = escalas temporales log-espaciadas por cabeza.
    int temporal_scale_init = 0;
};

namespace detail {
template <typename T> inline T sigmoid(T x) { return T(1) / (T(1) + std::exp(-x)); }
template <typename T> inline T silu(T x) { return x * sigmoid(x); }
template <typename T> inline T dsilu(T x) {
    const T s = sigmoid(x);
    return s * (T(1) + x * (T(1) - s));
}
template <typename T> inline T softplus(T x) { return x > T(20) ? x : std::log1p(std::exp(x)); }
}  // namespace detail

template <typename T>
class SelectiveSSM {
public:
    // Valores intermedios del último forward; el backward los usa y las pruebas los inspeccionan.
    struct Cache {
        int L = 0;
        std::vector<T> u;   // L x d_model
        std::vector<T> z;   // L x d_inner
        std::vector<T> r;   // L x d_conv   (entrada de la convolución)
        std::vector<T> c;   // L x d_conv   (salida de la convolución, antes de SiLU)
        std::vector<T> q;   // L x d_conv   (SiLU(c) = [x | B | C])
        std::vector<T> dr;  // L x H        (paso temporal crudo)
        std::vector<T> dt;  // L x H        (softplus(dr + bias))
        std::vector<T> a;   // L x H        (decaimiento exp(dt * A))
        std::vector<T> S;   // (L+1) x H x P x N en modo completo
        int checkpoint_stride = 0;
        std::vector<T> state_checkpoints; // estados S[0], S[stride], S[2*stride], ...
        std::vector<T> y;   // L x d_inner  (salida del SSM, antes de la compuerta)
        std::vector<T> v;   // L x d_inner  (y * SiLU(z))
        std::vector<T> s;   // L            (1 / RMS de v)
        std::vector<T> o;   // L x d_inner  (normalizado y escalado por gamma)

        std::size_t bytes() const {
            std::size_t n = 0;
            auto add = [&](const auto& v) { n += v.capacity() * sizeof(T); };
            add(u); add(z); add(r); add(c); add(q); add(dr); add(dt); add(a); add(S);
            add(state_checkpoints); add(y); add(v); add(s); add(o);
            return n;
        }
    };

    explicit SelectiveSSM(const Config& c);

    // Estado de inferencia incremental: tamaño fijo, independiente del número de tokens procesados.
    struct State {
        std::vector<T> S;     // H x P x N, estado recurrente
        std::vector<T> hist;  // (K-1) x d_conv: bloque j-1 guarda la entrada r_{t-j} de la convolución
        std::vector<T> p, q, y, o;  // espacio de trabajo
    };
    State make_state() const {
        State st;
        st.S.assign(std::size_t(H_) * P_ * N_, T(0));
        st.hist.assign(std::size_t(K_ - 1) * dc_, T(0));
        st.p.assign(dp_, T(0)); st.q.assign(dc_, T(0)); st.y.assign(di_, T(0)); st.o.assign(di_, T(0));
        return st;
    }
    // Procesa un solo token: u (d_model) -> out (d_model). Mismo resultado que forward() sobre la secuencia completa.
    void step(const T* u, T* out, State& st) const;

    // u: L x d_model, fila por token. out: L x d_model (debe tener espacio para ello).
    // La versión con Cache& permite varias secuencias en un lote: cada una guarda su propia caché.
    void forward(const T* u, int L, T* out) { forward(u, L, out, cache_, 0, 0); }
    void forward(const T* u, int L, T* out, Cache& c) { forward(u, L, out, c, 0, 0); }
    // checkpoint_stride>0 evita guardar todos los estados; ssd_chunk_size>1 usa la forma
    // dual por bloques dentro de cada chunk. Ambos valores son opcionales y no cambian el default.
    void forward(const T* u, int L, T* out, Cache& c, int checkpoint_stride, int ssd_chunk_size = 0);
    // dout: L x d_model respecto de la salida del forward asociado a la caché.
    // du: L x d_model (puede ser nullptr). Acumula gradientes de parámetros; llamar zero_grad() antes si hace falta.
    void backward(const T* dout, T* du) { backward(dout, du, cache_); }
    void backward(const T* dout, T* du, const Cache& c);
    void zero_grad();

    // Pares (parámetro, gradiente) para pruebas y para el futuro optimizador.
    std::vector<std::pair<std::vector<T>*, std::vector<T>*>> param_groups();

    const Cache& cache() const { return cache_; }
    int d_model() const { return dm_; }
    int d_inner() const { return di_; }
    int d_conv() const { return dc_; }

private:
    static constexpr T kEps = T(1e-6);

    int dm_, H_, P_, N_, K_;
    int di_, dc_, dp_;  // d_inner, canales de conv (= d_inner + 2N), ancho de la proyección de entrada

    std::vector<T> W_in_, conv_w_, conv_b_, dt_bias_, A_log_, D_, gamma_, W_out_;
    std::vector<T> gW_in_, gconv_w_, gconv_b_, gdt_bias_, gA_log_, gD_, ggamma_, gW_out_;

    // Scratch buffers are retained across training iterations. SSMLM invokes a block
    // once per sequence in a batch; keeping these buffers here avoids repeated heap
    // allocation in every forward/backward call.
    struct Scratch {
        std::vector<T> p, recurrent_state, log_prefix, bc;
        std::vector<T> dO, dv, dy, dz, dx, dC, G, Gnext, ddt, dB, daH;
        std::vector<T> recomputed, ddr, dcpre, dr_conv, dpre;
    } scratch_;

    Cache cache_;
};

template <typename T>
SelectiveSSM<T>::SelectiveSSM(const Config& c)
    : dm_(c.d_model), H_(c.heads), P_(c.head_dim), N_(c.state), K_(c.conv) {
    if (dm_ < 1 || H_ < 1 || P_ < 1 || N_ < 1 || K_ < 1 ||
        c.temporal_scale_init < 0 || c.temporal_scale_init > 2)
        throw std::invalid_argument("SelectiveSSM: configuración no válida");
    di_ = H_ * P_;
    dc_ = di_ + 2 * N_;
    dp_ = 2 * di_ + 2 * N_ + H_;

    drhen::tf::Rng rng(c.seed);
    W_in_.resize(std::size_t(dm_) * dp_);
    for (auto& w : W_in_) w = T(rng.normal() / std::sqrt(double(dm_)));

    conv_w_.resize(std::size_t(dc_) * K_);
    for (auto& w : conv_w_) w = T(rng.normal() / std::sqrt(double(K_)));
    conv_b_.assign(dc_, T(0));

    dt_bias_.resize(H_);
    A_log_.resize(H_);
    D_.assign(H_, T(1));
    for (int h = 0; h < H_; ++h) {
        // Paso temporal inicial log-uniforme en [0.001, 0.1]; bias = softplus^{-1}(dt).
        const double dt = std::exp(std::log(0.001) + rng.uniform() * (std::log(0.1) - std::log(0.001)));
        dt_bias_[h] = T(dt + std::log(-std::expm1(-dt)));
        // A en [-16, -1].
        A_log_[h] = T(std::log(1.0 + rng.uniform() * 15.0));
    }

    if (c.temporal_scale_init == 1 || c.temporal_scale_init == 2) {
        // Variantes experimentales: repartir las cabezas en escalas temporales log-espaciadas.
        // La recurrencia sigue siendo exactamente S_t = a_t*S_{t-1} + dt*x*B;
        // solo cambiamos el punto de partida de A, dt_bias y la proyección que produce dt.
        // Para dr=0, dt=0.05 y tau=1/(dt*|A|), por lo que el tiempo de decaimiento nominal
        // cubre de 4 a 64 tokens. El modo 1 atenúa los pesos que generan dr; el modo 2
        // conserva su escala original para aislar el efecto de la inicialización temporal.
        constexpr double kDtReference = 0.05;
        constexpr double kTauMin = 4.0;
        constexpr double kTauMax = 64.0;
        const double inv_softplus_dt = kDtReference + std::log(-std::expm1(-kDtReference));
        const int dr_offset = di_ + dc_;
        for (int h = 0; h < H_; ++h) {
            const double fraction = H_ == 1 ? 0.5 : double(h) / double(H_ - 1);
            const double tau = std::exp(std::log(kTauMin) + fraction * std::log(kTauMax / kTauMin));
            const double a_mag = 1.0 / (kDtReference * tau);
            dt_bias_[h] = T(inv_softplus_dt);
            A_log_[h] = T(std::log(a_mag));
            if (c.temporal_scale_init == 1) {
                for (int i = 0; i < dm_; ++i)
                    W_in_[std::size_t(i) * dp_ + dr_offset + h] *= T(0.1);
            }
        }
    }

    gamma_.assign(di_, T(1));
    W_out_.resize(std::size_t(di_) * dm_);
    for (auto& w : W_out_) w = T(rng.normal() / std::sqrt(double(di_)));

    gW_in_.assign(W_in_.size(), T(0));
    gconv_w_.assign(conv_w_.size(), T(0));
    gconv_b_.assign(conv_b_.size(), T(0));
    gdt_bias_.assign(dt_bias_.size(), T(0));
    gA_log_.assign(A_log_.size(), T(0));
    gD_.assign(D_.size(), T(0));
    ggamma_.assign(gamma_.size(), T(0));
    gW_out_.assign(W_out_.size(), T(0));
}

template <typename T>
void SelectiveSSM<T>::zero_grad() {
    for (auto& [p, g] : param_groups()) {
        (void)p;
        std::fill(g->begin(), g->end(), T(0));
    }
}

template <typename T>
std::vector<std::pair<std::vector<T>*, std::vector<T>*>> SelectiveSSM<T>::param_groups() {
    return {{&W_in_, &gW_in_},   {&conv_w_, &gconv_w_}, {&conv_b_, &gconv_b_}, {&dt_bias_, &gdt_bias_},
            {&A_log_, &gA_log_}, {&D_, &gD_},           {&gamma_, &ggamma_},   {&W_out_, &gW_out_}};
}

template <typename T>
void SelectiveSSM<T>::forward(const T* u, int L, T* out, Cache& c, int checkpoint_stride, int ssd_chunk_size) {
    if (L < 1) throw std::invalid_argument("SelectiveSSM::forward: secuencia vacía");
    if (checkpoint_stride < 0 || ssd_chunk_size < 0)
        throw std::invalid_argument("SelectiveSSM::forward: stride y chunk deben ser >= 0");
    Cache& k = c;
    const int HPN = H_ * P_ * N_;
    const std::size_t Ls = std::size_t(L);

    k.L = L;
    k.u.assign(u, u + Ls * dm_);
    k.z.assign(Ls * di_, T(0));
    k.r.assign(Ls * dc_, T(0));
    k.c.assign(Ls * dc_, T(0));
    k.q.assign(Ls * dc_, T(0));
    k.dr.assign(Ls * H_, T(0));
    k.dt.assign(Ls * H_, T(0));
    k.a.assign(Ls * H_, T(0));
    k.checkpoint_stride = checkpoint_stride;
    if (checkpoint_stride > 0) {
        k.S.clear();
        k.state_checkpoints.assign((std::size_t(L / checkpoint_stride) + 1) * HPN, T(0));
    } else {
        k.S.assign((Ls + 1) * HPN, T(0));
        k.state_checkpoints.clear();
    }
    k.y.assign(Ls * di_, T(0));
    k.v.assign(Ls * di_, T(0));
    k.s.assign(Ls, T(0));
    k.o.assign(Ls * di_, T(0));

    // 1) Proyección de entrada: p = u W_in, repartida en z | r | dr.
    auto& p = scratch_.p;
    p.resize(dp_);
    for (int t = 0; t < L; ++t) {
        std::fill(p.begin(), p.end(), T(0));
        for (int i = 0; i < dm_; ++i) {
            const T ui = u[t * dm_ + i];
            const T* w = &W_in_[std::size_t(i) * dp_];
            for (int j = 0; j < dp_; ++j) p[j] += ui * w[j];
        }
        for (int i = 0; i < di_; ++i) k.z[t * di_ + i] = p[i];
        for (int j = 0; j < dc_; ++j) k.r[t * dc_ + j] = p[di_ + j];
        for (int h = 0; h < H_; ++h) k.dr[t * H_ + h] = p[di_ + dc_ + h];
    }

    // 2) Convolución causal depthwise (ceros antes del inicio) y SiLU.
    for (int t = 0; t < L; ++t) {
        for (int kk = 0; kk < dc_; ++kk) {
            T acc = conv_b_[kk];
            for (int j = 0; j < K_ && j <= t; ++j) acc += conv_w_[kk * K_ + j] * k.r[(t - j) * dc_ + kk];
            k.c[t * dc_ + kk] = acc;
            k.q[t * dc_ + kk] = detail::silu(acc);
        }
    }

    // 3) Parámetros selectivos por token.
    for (int t = 0; t < L; ++t) {
        for (int h = 0; h < H_; ++h) {
            const T dt = detail::softplus(k.dr[t * H_ + h] + dt_bias_[h]);
            const T A = -std::exp(A_log_[h]);
            k.dt[t * H_ + h] = dt;
            k.a[t * H_ + h] = std::exp(dt * A);
        }
    }

    // Estado móvil. En modo checkpoint solo se conservan estados cada stride tokens.
    auto& recurrent_state = scratch_.recurrent_state;
    recurrent_state.assign(HPN, T(0));
    if (checkpoint_stride > 0) std::copy(recurrent_state.begin(), recurrent_state.end(), k.state_checkpoints.begin());
    else std::copy(recurrent_state.begin(), recurrent_state.end(), k.S.begin());

    if (ssd_chunk_size <= 1) {
        // Scan secuencial de referencia.
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < H_; ++h) {
                const T* Bt = &k.q[t * dc_ + di_];
                for (int pp = 0; pp < P_; ++pp) {
                    const int i = h * P_ + pp;
                    const T x = k.q[t * dc_ + i];
                    const T dt = k.dt[t * H_ + h];
                    const T a = k.a[t * H_ + h];
                    for (int n = 0; n < N_; ++n) {
                        const std::size_t idx = std::size_t(i) * N_ + n;
                        recurrent_state[idx] = a * recurrent_state[idx] + dt * x * Bt[n];
                    }
                }
            }
            if (checkpoint_stride > 0 && (t + 1) % checkpoint_stride == 0) {
                const std::size_t cp = std::size_t((t + 1) / checkpoint_stride) * HPN;
                std::copy(recurrent_state.begin(), recurrent_state.end(), k.state_checkpoints.begin() + cp);
            } else if (checkpoint_stride == 0) {
                std::copy(recurrent_state.begin(), recurrent_state.end(), k.S.begin() + std::size_t(t + 1) * HPN);
            }
            for (int h = 0; h < H_; ++h) {
                for (int pp = 0; pp < P_; ++pp) {
                    const int i = h * P_ + pp;
                    const T* Ct = &k.q[t * dc_ + di_ + N_];
                    T acc = D_[h] * k.q[t * dc_ + i];
                    const T* Si = &recurrent_state[std::size_t(i) * N_];
                    for (int n = 0; n < N_; ++n) acc += Si[n] * Ct[n];
                    k.y[t * di_ + i] = acc;
                }
            }
        }
    } else {
        // SSD-style chunk scan: dentro del bloque se usa la forma dual
        // y_t = D*x_t + decay(t,0)*S_0*C_t + sum_{s<=t} dt_s*decay(t,s+1)*x_s*(B_s.C_t).
        // Los estados de frontera se actualizan con la recurrencia exacta para el siguiente bloque.
        const int chunk = ssd_chunk_size;
        for (int begin = 0; begin < L; begin += chunk) {
            const int end = std::min(L, begin + chunk);
            const int len = end - begin;
            auto& log_prefix = scratch_.log_prefix;
            auto& bc = scratch_.bc;
            log_prefix.assign(std::size_t(len + 1) * H_, T(0));
            bc.assign(std::size_t(len) * len, T(0));
            for (int t = 0; t < len; ++t)
                for (int h = 0; h < H_; ++h)
                    log_prefix[std::size_t(t + 1) * H_ + h] = log_prefix[std::size_t(t) * H_ + h] + std::log(k.a[(begin + t) * H_ + h]);
            for (int t = 0; t < len; ++t) {
                const T* Ct = &k.q[(begin + t) * dc_ + di_ + N_];
                for (int s0 = 0; s0 <= t; ++s0) {
                    const T* Bs = &k.q[(begin + s0) * dc_ + di_];
                    T dot = T(0);
                    for (int n = 0; n < N_; ++n) dot += Bs[n] * Ct[n];
                    bc[std::size_t(t) * len + s0] = dot;
                }
            }
            for (int t = 0; t < len; ++t) {
                const int gt = begin + t;
                const T* Ct = &k.q[gt * dc_ + di_ + N_];
                for (int h = 0; h < H_; ++h) {
                    const T decay_from_boundary = std::exp(log_prefix[std::size_t(t + 1) * H_ + h]);
                    for (int pp = 0; pp < P_; ++pp) {
                        const int i = h * P_ + pp;
                        const T* Si = &recurrent_state[std::size_t(i) * N_];
                        T acc = D_[h] * k.q[gt * dc_ + i];
                        T boundary = T(0);
                        for (int n = 0; n < N_; ++n) boundary += Si[n] * Ct[n];
                        acc += decay_from_boundary * boundary;
                        for (int s0 = 0; s0 <= t; ++s0) {
                            const int gs = begin + s0;
                            const T coeff = k.dt[gs * H_ + h] *
                                std::exp(log_prefix[std::size_t(t + 1) * H_ + h] - log_prefix[std::size_t(s0 + 1) * H_ + h]);
                            acc += coeff * k.q[gs * dc_ + i] * bc[std::size_t(t) * len + s0];
                        }
                        k.y[gt * di_ + i] = acc;
                    }
                }
            }
            // Actualiza el estado frontera y guarda checkpoints/estados completos.
            for (int t = begin; t < end; ++t) {
                for (int h = 0; h < H_; ++h) {
                    const T* Bt = &k.q[t * dc_ + di_];
                    for (int pp = 0; pp < P_; ++pp) {
                        const int i = h * P_ + pp;
                        const T x = k.q[t * dc_ + i];
                        const T dt = k.dt[t * H_ + h];
                        const T a = k.a[t * H_ + h];
                        for (int n = 0; n < N_; ++n) {
                            const std::size_t idx = std::size_t(i) * N_ + n;
                            recurrent_state[idx] = a * recurrent_state[idx] + dt * x * Bt[n];
                        }
                    }
                }
                if (checkpoint_stride > 0 && (t + 1) % checkpoint_stride == 0) {
                    const std::size_t cp = std::size_t((t + 1) / checkpoint_stride) * HPN;
                    std::copy(recurrent_state.begin(), recurrent_state.end(), k.state_checkpoints.begin() + cp);
                } else if (checkpoint_stride == 0) {
                    std::copy(recurrent_state.begin(), recurrent_state.end(), k.S.begin() + std::size_t(t + 1) * HPN);
                }
            }
        }
    }

    // 4) Compuerta SiLU(z), RMSNorm con ganancia gamma y proyección de salida.
    for (int t = 0; t < L; ++t) {
        T ms = T(0);
        for (int i = 0; i < di_; ++i) {
            const T v = k.y[t * di_ + i] * detail::silu(k.z[t * di_ + i]);
            k.v[t * di_ + i] = v;
            ms += v * v;
        }
        ms = ms / T(di_) + kEps;
        const T s = T(1) / std::sqrt(ms);
        k.s[t] = s;
        for (int i = 0; i < di_; ++i) k.o[t * di_ + i] = gamma_[i] * k.v[t * di_ + i] * s;
    }
    for (int t = 0; t < L; ++t) {
        for (int m = 0; m < dm_; ++m) {
            T acc = T(0);
            for (int i = 0; i < di_; ++i) acc += k.o[t * di_ + i] * W_out_[std::size_t(i) * dm_ + m];
            out[t * dm_ + m] = acc;
        }
    }
}

template <typename T>
void SelectiveSSM<T>::backward(const T* dout, T* du, const Cache& c) {
    const Cache& k = c;
    if (k.L == 0) throw std::logic_error("SelectiveSSM::backward sin forward previo");
    const int L = k.L;
    const int HPN = H_ * P_ * N_;

    // 1) Proyección de salida: out = o W_out.
    auto& dO = scratch_.dO; dO.assign(std::size_t(L) * di_, T(0));
    for (int t = 0; t < L; ++t)
        for (int i = 0; i < di_; ++i) {
            T acc = T(0);
            for (int m = 0; m < dm_; ++m) acc += dout[t * dm_ + m] * W_out_[std::size_t(i) * dm_ + m];
            dO[t * di_ + i] = acc;
        }
    for (int t = 0; t < L; ++t)
        for (int i = 0; i < di_; ++i)
            for (int m = 0; m < dm_; ++m)
                gW_out_[std::size_t(i) * dm_ + m] += k.o[t * di_ + i] * dout[t * dm_ + m];

    // 2) RMSNorm: o = gamma * v * s, con s = (mean(v^2) + eps)^(-1/2).
    auto& dv = scratch_.dv; dv.assign(std::size_t(L) * di_, T(0));
    for (int t = 0; t < L; ++t) {
        const T s = k.s[t];
        const T s3 = s * s * s / T(di_);
        T sumterm = T(0);
        for (int i = 0; i < di_; ++i) sumterm += dO[t * di_ + i] * gamma_[i] * k.v[t * di_ + i];
        for (int i = 0; i < di_; ++i) {
            const T v = k.v[t * di_ + i];
            const T g = dO[t * di_ + i];
            ggamma_[i] += g * v * s;
            dv[t * di_ + i] = gamma_[i] * g * s - s3 * v * sumterm;
        }
    }

    // 3) Compuerta: v = y * SiLU(z).
    auto& dy = scratch_.dy; dy.assign(std::size_t(L) * di_, T(0));
    auto& dz = scratch_.dz; dz.assign(std::size_t(L) * di_, T(0));
    for (int t = 0; t < L; ++t)
        for (int i = 0; i < di_; ++i) {
            const T z = k.z[t * di_ + i];
            const T y = k.y[t * di_ + i];
            const T g = dv[t * di_ + i];
            dy[t * di_ + i] = g * detail::silu(z);
            dz[t * di_ + i] = g * y * detail::dsilu(z);
        }

    // 4-5) Salida y recurrencia hacia atrás. Si el forward guardó checkpoints,
    // recomputamos los estados de un chunk cada vez para evitar conservar S[t] para todo t.
    auto& dx = scratch_.dx; dx.assign(std::size_t(L) * di_, T(0));
    auto& dC = scratch_.dC; dC.assign(std::size_t(L) * N_, T(0));
    auto& G = scratch_.G; G.assign(HPN, T(0));
    auto& Gnext = scratch_.Gnext; Gnext.assign(HPN, T(0));
    auto& ddt = scratch_.ddt; ddt.assign(std::size_t(L) * H_, T(0));
    auto& dB = scratch_.dB; dB.assign(std::size_t(L) * N_, T(0));
    auto& daH = scratch_.daH; daH.assign(H_, T(0));

    const int stride = k.checkpoint_stride > 0 ? k.checkpoint_stride : L;
    const int last_begin = ((L - 1) / stride) * stride;
    for (int begin = last_begin; begin >= 0; begin -= stride) {
        const int end = std::min(L, begin + stride);
        const int len = end - begin;
        auto& recomputed = scratch_.recomputed;
        if (k.checkpoint_stride > 0) {
            recomputed.assign(std::size_t(len + 1) * HPN, T(0));
            const std::size_t cp = std::size_t(begin / stride) * HPN;
            std::copy(k.state_checkpoints.begin() + cp, k.state_checkpoints.begin() + cp + HPN, recomputed.begin());
            for (int t = begin; t < end; ++t) {
                const T* Bt = &k.q[t * dc_ + di_];
                const T* prev = recomputed.data() + std::size_t(t - begin) * HPN;
                T* cur = recomputed.data() + std::size_t(t - begin + 1) * HPN;
                for (int h = 0; h < H_; ++h)
                    for (int pp = 0; pp < P_; ++pp) {
                        const int i = h * P_ + pp;
                        const T x = k.q[t * dc_ + i], dt = k.dt[t * H_ + h], a = k.a[t * H_ + h];
                        for (int n = 0; n < N_; ++n) {
                            const std::size_t idx = std::size_t(i) * N_ + n;
                            cur[idx] = a * prev[idx] + dt * x * Bt[n];
                        }
                    }
            }
        }

        for (int t = end - 1; t >= begin; --t) {
            const T* state_prev = k.checkpoint_stride > 0
                ? recomputed.data() + std::size_t(t - begin) * HPN
                : k.S.data() + std::size_t(t) * HPN;
            const T* state_cur = k.checkpoint_stride > 0
                ? recomputed.data() + std::size_t(t - begin + 1) * HPN
                : k.S.data() + std::size_t(t + 1) * HPN;

            // dL/dy: términos directos de D*x y del estado actual proyectado por C.
            for (int h = 0; h < H_; ++h)
                for (int pp = 0; pp < P_; ++pp) {
                    const int i = h * P_ + pp;
                    const T g = dy[t * di_ + i];
                    gD_[h] += g * k.q[t * dc_ + i];
                    dx[t * di_ + i] += g * D_[h];
                    for (int n = 0; n < N_; ++n)
                        dC[t * N_ + n] += g * state_cur[std::size_t(i) * N_ + n];
                }

            // G_t = direct_t + a_{t+1} * G_{t+1}.
            std::fill(daH.begin(), daH.end(), T(0));
            for (int h = 0; h < H_; ++h)
                for (int pp = 0; pp < P_; ++pp) {
                    const int i = h * P_ + pp;
                    const T g = dy[t * di_ + i];
                    for (int n = 0; n < N_; ++n) {
                        const std::size_t idx = std::size_t(i) * N_ + n;
                        const T direct = g * k.q[t * dc_ + di_ + N_ + n];
                        const T carry = (t + 1 < L) ? k.a[(t + 1) * H_ + h] * Gnext[idx] : T(0);
                        G[idx] = direct + carry;

                        const T Sprev = state_prev[idx];
                        const T x = k.q[t * dc_ + i];
                        const T Bn = k.q[t * dc_ + di_ + n];
                        const T dt = k.dt[t * H_ + h];
                        daH[h] += G[idx] * Sprev;
                        ddt[t * H_ + h] += G[idx] * x * Bn;
                        dx[t * di_ + i] += dt * G[idx] * Bn;
                        dB[t * N_ + n] += G[idx] * dt * x;
                    }
                }
            for (int h = 0; h < H_; ++h) {
                const T a = k.a[t * H_ + h];
                const T dt = k.dt[t * H_ + h];
                const T A = -std::exp(A_log_[h]);
                ddt[t * H_ + h] += daH[h] * a * A;
                gA_log_[h] += daH[h] * a * dt * A;
            }
            std::swap(G, Gnext);
        }
    }

    // 6) dt = softplus(dr + bias).
    auto& ddr = scratch_.ddr; ddr.assign(std::size_t(L) * H_, T(0));
    for (int t = 0; t < L; ++t)
        for (int h = 0; h < H_; ++h) {
            const T d = ddt[t * H_ + h] * detail::sigmoid(k.dr[t * H_ + h] + dt_bias_[h]);
            ddr[t * H_ + h] = d;
            gdt_bias_[h] += d;
        }

    // 7) q = [x | B | C] -> gradiente de la pre-activación de la convolución.
    auto& dcpre = scratch_.dcpre; dcpre.assign(std::size_t(L) * dc_, T(0));
    auto& dr_conv = scratch_.dr_conv; dr_conv.assign(std::size_t(L) * dc_, T(0));
    for (int t = 0; t < L; ++t)
        for (int kk = 0; kk < dc_; ++kk) {
            T dq;
            if (kk < di_) dq = dx[t * di_ + kk];
            else if (kk < di_ + N_) dq = dB[t * N_ + (kk - di_)];
            else dq = dC[t * N_ + (kk - di_ - N_)];
            dcpre[t * dc_ + kk] = dq * detail::dsilu(k.c[t * dc_ + kk]);
        }

    // 8) Convolución causal: gradientes de pesos, sesgo y entrada.
    for (int t = 0; t < L; ++t)
        for (int kk = 0; kk < dc_; ++kk) {
            const T g = dcpre[t * dc_ + kk];
            gconv_b_[kk] += g;
            for (int j = 0; j < K_ && j <= t; ++j) {
                const int s = t - j;
                gconv_w_[kk * K_ + j] += g * k.r[s * dc_ + kk];
                dr_conv[s * dc_ + kk] += g * conv_w_[kk * K_ + j];
            }
        }

    // 9) Reensamblar la proyección de entrada y propagar a u.
    auto& dpre = scratch_.dpre; dpre.resize(dp_);
    for (int t = 0; t < L; ++t) {
        for (int j = 0; j < di_; ++j) dpre[j] = dz[t * di_ + j];
        for (int j = 0; j < dc_; ++j) dpre[di_ + j] = dr_conv[t * dc_ + j];
        for (int h = 0; h < H_; ++h) dpre[di_ + dc_ + h] = ddr[t * H_ + h];
        for (int i = 0; i < dm_; ++i) {
            const T ui = k.u[t * dm_ + i];
            for (int j = 0; j < dp_; ++j) gW_in_[std::size_t(i) * dp_ + j] += ui * dpre[j];
            if (du) {
                T acc = T(0);
                for (int j = 0; j < dp_; ++j) acc += dpre[j] * W_in_[std::size_t(i) * dp_ + j];
                du[t * dm_ + i] = acc;
            }
        }
    }
}

template <typename T>
void SelectiveSSM<T>::step(const T* u, T* out, State& st) const {
    T* p = st.p.data();
    std::fill(st.p.begin(), st.p.end(), T(0));
    for (int i = 0; i < dm_; ++i) {
        const T ui = u[i];
        const T* w = &W_in_[std::size_t(i) * dp_];
        for (int j = 0; j < dp_; ++j) p[j] += ui * w[j];
    }
    const T* z = p;
    const T* r = p + di_;
    const T* dr = p + di_ + dc_;

    // Convolución causal con la memoria de los K-1 pasos anteriores, luego SiLU.
    T* q = st.q.data();
    for (int kk = 0; kk < dc_; ++kk) {
        T acc = conv_b_[kk] + conv_w_[kk * K_] * r[kk];
        for (int j = 1; j < K_; ++j) acc += conv_w_[kk * K_ + j] * st.hist[std::size_t(j - 1) * dc_ + kk];
        q[kk] = detail::silu(acc);
    }
    for (int j = K_ - 1; j >= 2; --j)
        std::copy(st.hist.begin() + std::size_t(j - 2) * dc_, st.hist.begin() + std::size_t(j - 1) * dc_, st.hist.begin() + std::size_t(j - 1) * dc_);
    if (K_ >= 2) std::copy(r, r + dc_, st.hist.begin());

    // Recurrencia selectiva (una actualización del estado por cabeza).
    const T* Bt = q + di_;
    const T* Ct = q + di_ + N_;
    for (int h = 0; h < H_; ++h) {
        const T dt = detail::softplus(dr[h] + dt_bias_[h]);
        const T a = std::exp(dt * (-std::exp(A_log_[h])));
        for (int pp = 0; pp < P_; ++pp) {
            const int i = h * P_ + pp;
            const T x = q[i];
            T* S = &st.S[std::size_t(i) * N_];
            T acc = D_[h] * x;
            for (int n = 0; n < N_; ++n) {
                S[n] = a * S[n] + dt * x * Bt[n];
                acc += S[n] * Ct[n];
            }
            st.y[i] = acc;
        }
    }

    // Compuerta, RMSNorm y proyección de salida.
    T ms = T(0);
    for (int i = 0; i < di_; ++i) {
        const T v = st.y[i] * detail::silu(z[i]);
        st.y[i] = v;
        ms += v * v;
    }
    const T sc = T(1) / std::sqrt(ms / T(di_) + kEps);
    for (int i = 0; i < di_; ++i) st.o[i] = gamma_[i] * st.y[i] * sc;
    for (int m = 0; m < dm_; ++m) {
        T acc = T(0);
        for (int i = 0; i < di_; ++i) acc += st.o[i] * W_out_[std::size_t(i) * dm_ + m];
        out[m] = acc;
    }
}

}  // namespace drhen::ssm
