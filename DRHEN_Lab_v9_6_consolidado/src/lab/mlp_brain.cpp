#include "drhen/lab/mlp_brain.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace drhen::lab {

namespace {

constexpr float kLnEps = 1.0e-5F;
constexpr float kGeluC = 0.7978845608028654F;  // sqrt(2 / pi)
constexpr std::uint64_t kSampleSalt = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kNoiseSalt = 0x165667B19E3779F9ULL;

// GELU, aproximación tanh (la de GPT-2/BERT).
float gelu(float x) {
    const float t = std::tanh(kGeluC * (x + 0.044715F * x * x * x));
    return 0.5F * x * (1.0F + t);
}

float gelu_grad(float x) {
    const float t = std::tanh(kGeluC * (x + 0.044715F * x * x * x));
    return 0.5F * (1.0F + t) + 0.5F * x * (1.0F - t * t) * kGeluC * (1.0F + 3.0F * 0.044715F * x * x);
}

} // namespace

const char* mlp_features_name(MlpFeatures f) noexcept {
    return f == MlpFeatures::Counts ? "counts" : f == MlpFeatures::CountsAndRaster ? "counts_and_raster" : "counts_and_times";
}

MlpBrain::MlpBrain(std::string name, const MlpBrainConfig& config, std::uint64_t seed)
    : name_(std::move(name)), cfg_(config), rng_(seed ^ kSampleSalt), noise_rng_(seed ^ kNoiseSalt) {
    if (cfg_.n_inputs <= 0 || cfg_.n_actions <= 1 || cfg_.window_ticks <= 0 || cfg_.hidden <= 0) {
        throw std::invalid_argument("Configuración de MlpBrain inválida");
    }
    d_ = cfg_.n_inputs * (cfg_.features == MlpFeatures::Counts ? 1 : cfg_.features == MlpFeatures::CountsAndTimes ? 2 : 1 + cfg_.window_ticks);
    h_ = cfg_.hidden;
    a_ = cfg_.n_actions;
    const auto d = static_cast<std::size_t>(d_), h = static_cast<std::size_t>(h_), a = static_cast<std::size_t>(a_);
    o_gain_ = 0;
    o_bias_ = o_gain_ + d;
    o_w1_ = o_bias_ + d;
    o_b1_ = o_w1_ + h * d;
    o_w2_ = o_b1_ + h;
    o_b2_ = o_w2_ + a * h;
    o_wv_ = o_b2_ + a;
    o_bv_ = o_wv_ + h;
    theta_.assign(o_bv_ + 1, 0.0F);
    adam_m_.assign(theta_.size(), 0.0F);
    adam_v_.assign(theta_.size(), 0.0F);

    // Inicialización: LayerNorm identidad, W1 Xavier uniforme, salidas pequeñas
    // para empezar con una política casi uniforme.
    Rng init(seed ^ 0x27BB2EE687B0B0FDULL);
    for (std::size_t i = 0; i < d; ++i) theta_[o_gain_ + i] = 1.0F;
    const float limit1 = std::sqrt(6.0F / static_cast<float>(d_ + h_));
    for (std::size_t i = 0; i < h * d; ++i) theta_[o_w1_ + i] = init.uniform(-limit1, limit1);
    const float limit2 = 0.01F * std::sqrt(6.0F / static_cast<float>(h_ + a_));
    for (std::size_t i = 0; i < a * h; ++i) theta_[o_w2_ + i] = init.uniform(-limit2, limit2);
    for (std::size_t i = 0; i < h; ++i) theta_[o_wv_ + i] = init.uniform(-limit2, limit2);
}

void MlpBrain::build_features(const Stimulus& stimulus, std::vector<float>& out) {
    if (stimulus.intensities.size() != static_cast<std::size_t>(cfg_.n_inputs)) {
        throw std::invalid_argument("Tamaño de estímulo incorrecto para " + name_);
    }
    encode(cfg_.encoder, stimulus, cfg_.window_ticks, rng_, schedule_);
    apply_noise(noise_, static_cast<std::size_t>(cfg_.n_inputs), noise_rng_, schedule_);
    out.assign(static_cast<std::size_t>(d_), 0.0F);
    // Conteos normalizados: 1.0 = presupuesto esperado de un canal a intensidad máxima.
    const float expected = std::max(1.0F, static_cast<float>(cfg_.window_ticks) * cfg_.encoder.max_rate);
    const auto n = static_cast<std::size_t>(cfg_.n_inputs);
    std::uint32_t total = 0;
    for (std::size_t t = 0; t < schedule_.size(); ++t) {
        for (const auto c : schedule_[t]) {
            out[c] += 1.0F / expected;
            if (cfg_.features == MlpFeatures::CountsAndRaster) out[n + c * static_cast<std::size_t>(cfg_.window_ticks) + t] = 1.0F;
            if (cfg_.features == MlpFeatures::CountsAndTimes && out[n + c] == 0.0F)
                out[n + c] = static_cast<float>(t + 1) / static_cast<float>(cfg_.window_ticks);  // primer pulso del canal
            ++total;
        }
    }
    stats_.input_spikes = total;
}

std::vector<float> MlpBrain::features_of(const Stimulus& stimulus) {
    std::vector<float> x;
    build_features(stimulus, x);
    return x;
}

void MlpBrain::forward(const std::vector<float>& x, Forward& f) const {
    const auto d = static_cast<std::size_t>(d_), h = static_cast<std::size_t>(h_), a = static_cast<std::size_t>(a_);
    double mean = 0.0;
    for (const float v : x) mean += v;
    mean /= static_cast<double>(d);
    double var = 0.0;
    for (const float v : x) var += (v - mean) * (v - mean);
    var /= static_cast<double>(d);
    f.mean = static_cast<float>(mean);
    f.inv_std = 1.0F / std::sqrt(static_cast<float>(var) + kLnEps);
    f.xhat.resize(d);
    f.xn.resize(d);
    for (std::size_t i = 0; i < d; ++i) {
        f.xhat[i] = (x[i] - f.mean) * f.inv_std;
        f.xn[i] = theta_[o_gain_ + i] * f.xhat[i] + theta_[o_bias_ + i];
    }
    f.z1.resize(h);
    f.a1.resize(h);
    for (std::size_t j = 0; j < h; ++j) {
        const float* w = &theta_[o_w1_ + j * d];
        float z = theta_[o_b1_ + j];
        for (std::size_t i = 0; i < d; ++i) z += w[i] * f.xn[i];
        f.z1[j] = z;
        f.a1[j] = gelu(z);
    }
    f.logits.resize(a);
    float max_logit = -1.0e30F;
    for (std::size_t k = 0; k < a; ++k) {
        const float* w = &theta_[o_w2_ + k * h];
        float z = theta_[o_b2_ + k];
        for (std::size_t j = 0; j < h; ++j) z += w[j] * f.a1[j];
        f.logits[k] = z;
        max_logit = std::max(max_logit, z);
    }
    f.probs.resize(a);
    float sum = 0.0F;
    for (std::size_t k = 0; k < a; ++k) {
        f.probs[k] = std::exp(f.logits[k] - max_logit);
        sum += f.probs[k];
    }
    for (auto& p : f.probs) p /= sum;
    float v = theta_[o_bv_];
    for (std::size_t j = 0; j < h; ++j) v += theta_[o_wv_ + j] * f.a1[j];
    f.value = v;
}

std::uint64_t MlpBrain::macs_per_decision() const noexcept {
    const auto d = static_cast<std::uint64_t>(d_), h = static_cast<std::uint64_t>(h_), a = static_cast<std::uint64_t>(a_);
    return d + h * d + a * h;  // LayerNorm (afín) + capa oculta + salida (sin contar el crítico)
}

int MlpBrain::act(const Stimulus& stimulus) {
    stats_ = {};
    stats_.ticks = static_cast<std::uint32_t>(cfg_.window_ticks);
    std::vector<float> x;
    build_features(stimulus, x);
    Forward f;
    forward(x, f);
    stats_.dense_macs = macs_per_decision();
    last_probs_ = f.probs;
    int action = 0;
    if (learning_) {
        // Exploración: muestreo de la política.
        const float u = rng_.uniform(0.0F, 1.0F);
        float acc = 0.0F;
        action = a_ - 1;
        for (int k = 0; k < a_; ++k) {
            acc += f.probs[static_cast<std::size_t>(k)];
            if (u < acc) { action = k; break; }
        }
        episode_.push_back({std::move(x), action, 0.0F});
    } else {
        action = static_cast<int>(std::max_element(f.probs.begin(), f.probs.end()) - f.probs.begin());
    }
    return action;
}

void MlpBrain::reward(float r) {
    if (!learning_ || episode_.empty()) return;
    episode_.back().reward += r;
}

void MlpBrain::set_learning(bool enabled) {
    learning_ = enabled;
    episode_.clear();
}

void MlpBrain::accumulate_gradient(const std::vector<MlpTransition>& episode, std::vector<float>& grad,
                                   double* loss, const std::vector<float>* fixed_values) const {
    grad.assign(theta_.size(), 0.0F);
    if (loss != nullptr) *loss = 0.0;
    if (episode.empty()) return;
    const auto d = static_cast<std::size_t>(d_), h = static_cast<std::size_t>(h_), a = static_cast<std::size_t>(a_);
    const auto steps = episode.size();
    std::vector<float> returns(steps);
    float g = 0.0F;
    for (std::size_t t = steps; t-- > 0;) {
        g = episode[t].reward + cfg_.gamma * g;
        returns[t] = g;
    }
    const float scale = 1.0F / static_cast<float>(steps);
    Forward f;
    std::vector<float> dlogits(a), da1(h), dz1(h), dxn(d);
    for (std::size_t t = 0; t < steps; ++t) {
        forward(episode[t].features, f);
        const auto act = static_cast<std::size_t>(episode[t].action);
        // Ventaja para el actor: el valor actúa como constante (no recibe gradiente por aquí).
        const float baseline = fixed_values != nullptr ? (*fixed_values)[t] : f.value;
        const float advantage = returns[t] - baseline;
        const float td = returns[t] - f.value;  // error del crítico
        float entropy = 0.0F;
        for (const float p : f.probs) entropy -= p * std::log(std::max(p, 1.0e-12F));
        if (loss != nullptr) {
            const float logp = std::log(std::max(f.probs[act], 1.0e-12F));
            *loss += scale * (-advantage * logp + 0.5F * cfg_.value_coef * td * td -
                              cfg_.entropy_coef * entropy);
        }
        // d/dlogits de: -A log pi(a)  - beta H
        for (std::size_t k = 0; k < a; ++k) {
            const float p = f.probs[k];
            const float onehot = k == act ? 1.0F : 0.0F;
            const float logp = std::log(std::max(p, 1.0e-12F));
            dlogits[k] = scale * (-advantage * (onehot - p) + cfg_.entropy_coef * p * (logp + entropy));
        }
        const float dvalue = scale * cfg_.value_coef * (f.value - returns[t]);
        std::fill(da1.begin(), da1.end(), 0.0F);
        for (std::size_t k = 0; k < a; ++k) {
            grad[o_b2_ + k] += dlogits[k];
            float* gw = &grad[o_w2_ + k * h];
            const float* w = &theta_[o_w2_ + k * h];
            for (std::size_t j = 0; j < h; ++j) {
                gw[j] += dlogits[k] * f.a1[j];
                da1[j] += dlogits[k] * w[j];
            }
        }
        grad[o_bv_] += dvalue;
        for (std::size_t j = 0; j < h; ++j) {
            grad[o_wv_ + j] += dvalue * f.a1[j];
            da1[j] += dvalue * theta_[o_wv_ + j];
            dz1[j] = da1[j] * gelu_grad(f.z1[j]);
        }
        std::fill(dxn.begin(), dxn.end(), 0.0F);
        for (std::size_t j = 0; j < h; ++j) {
            if (dz1[j] == 0.0F) continue;
            grad[o_b1_ + j] += dz1[j];
            float* gw = &grad[o_w1_ + j * d];
            const float* w = &theta_[o_w1_ + j * d];
            for (std::size_t i = 0; i < d; ++i) {
                gw[i] += dz1[j] * f.xn[i];
                dxn[i] += dz1[j] * w[i];
            }
        }
        for (std::size_t i = 0; i < d; ++i) {
            grad[o_gain_ + i] += dxn[i] * f.xhat[i];
            grad[o_bias_ + i] += dxn[i];
        }
    }
}

double MlpBrain::episode_loss(const std::vector<MlpTransition>& episode, const std::vector<float>* fixed_values) const {
    std::vector<float> grad;
    double loss = 0.0;
    accumulate_gradient(episode, grad, &loss, fixed_values);
    return loss;
}

std::vector<float> MlpBrain::episode_values(const std::vector<MlpTransition>& episode) const {
    std::vector<float> values;
    Forward f;
    for (const auto& step : episode) {
        forward(step.features, f);
        values.push_back(f.value);
    }
    return values;
}

std::vector<float> MlpBrain::episode_gradient(const std::vector<MlpTransition>& episode) const {
    std::vector<float> grad;
    accumulate_gradient(episode, grad, nullptr);
    return grad;
}

void MlpBrain::adam_step(std::vector<float>& grad) {
    double norm = 0.0;
    for (const float g : grad) norm += static_cast<double>(g) * g;
    norm = std::sqrt(norm);
    if (norm > cfg_.grad_clip && norm > 0.0) {
        const auto k = static_cast<float>(cfg_.grad_clip / norm);
        for (auto& g : grad) g *= k;
    }
    ++adam_t_;
    const float bc1 = 1.0F - std::pow(cfg_.beta1, static_cast<float>(adam_t_));
    const float bc2 = 1.0F - std::pow(cfg_.beta2, static_cast<float>(adam_t_));
    for (std::size_t i = 0; i < theta_.size(); ++i) {
        adam_m_[i] = cfg_.beta1 * adam_m_[i] + (1.0F - cfg_.beta1) * grad[i];
        adam_v_[i] = cfg_.beta2 * adam_v_[i] + (1.0F - cfg_.beta2) * grad[i] * grad[i];
        const float mhat = adam_m_[i] / bc1;
        const float vhat = adam_v_[i] / bc2;
        theta_[i] -= cfg_.learning_rate * mhat / (std::sqrt(vhat) + cfg_.adam_eps);
    }
}

void MlpBrain::end_episode(bool) {
    if (!learning_ || episode_.empty()) {
        episode_.clear();
        return;
    }
    std::vector<float> grad;
    accumulate_gradient(episode_, grad, nullptr);
    adam_step(grad);
    episode_.clear();
}

ResourceSnapshot MlpBrain::resources() const {
    ResourceSnapshot r;
    r.neurons = static_cast<std::uint64_t>(h_ + a_ + 1);
    r.synapses = theta_.size();                 // parámetros (pesos y sesgos)
    r.plastic_synapses = theta_.size();
    r.memory_bytes = static_cast<std::uint64_t>(sizeof(float)) * theta_.size() * 3U;  // parámetros + Adam (m, v)
    r.max_delay = 0;
    return r;
}

} // namespace drhen::lab
