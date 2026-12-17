#include "drhen/lab/brain.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace drhen::lab {

namespace {
constexpr std::uint64_t kAgentRngSalt = 0xA0761D6478BD642FULL;  // igual que Agent
constexpr std::uint64_t kNoiseRngSalt = 0x5851F42D4C957F2DULL;
} // namespace

ResourceSnapshot snapshot_of(const Network& network) {
    ResourceSnapshot r;
    r.neurons = network.active_neuron_count();
    r.synapses = network.synapse_count();
    for (const Synapse& s : network.synapses()) {
        if (s.alive != 0 && s.plastic != 0) ++r.plastic_synapses;
    }
    r.memory_bytes = network.memory_breakdown().total_reserved_bytes;
    r.max_delay = network.max_synaptic_delay();
    return r;
}

// ---------------------------------------------------------------------------
// SpikingBrain
// ---------------------------------------------------------------------------

SpikingBrain::SpikingBrain(std::string name, const SpikingBrainConfig& config, std::uint64_t seed)
    : SpikingBrain(std::move(name), config, build_network(config.agent.params, config.agent.topology, seed), seed) {}

SpikingBrain::SpikingBrain(std::string name, const SpikingBrainConfig& config, Network network, std::uint64_t seed)
    : name_(std::move(name)),
      cfg_(config),
      layout_(make_layout(config.agent.topology)),
      net_(std::move(network)),
      rng_(seed ^ kAgentRngSalt),
      noise_rng_(seed ^ kNoiseRngSalt),
      decoder_(config.decoder, layout_.n_actions),
      action_credit_(layout_.total(), 0.0F) {
    if (net_.neuron_count() < layout_.total()) {
        throw std::invalid_argument("La red no contiene todos los puertos requeridos por la topología");
    }
    if (cfg_.agent.window_ticks <= 0) throw std::invalid_argument("La ventana de decisión debe ser positiva");
    if (cfg_.readout) {
        if (cfg_.readout_bins < 1 || cfg_.readout_bins > cfg_.agent.window_ticks)
            throw std::invalid_argument("readout_bins debe estar entre 1 y la ventana de decisión");
        readout_b_.assign(layout_.n_actions, 0.0F);
    }
    if (cfg_.network_rule == NetworkRule::Eprop) {
        if (!cfg_.readout) throw std::invalid_argument("e-prop requiere la capa de lectura entrenada");
        if (cfg_.eprop_feedback == EpropFeedback::Random) {
            Rng feedback(seed ^ 0x61C8864680B583EBULL);
            eprop_feedback_.resize(net_.neuron_count() * static_cast<std::size_t>(cfg_.readout_bins) * layout_.n_actions);
            for (auto& b : eprop_feedback_) b = feedback.uniform(-1.0F, 1.0F);
        }
    }
}

namespace {
constexpr std::size_t kEpropSlots = 256;  // > retardo sináptico máximo
} // namespace

void SpikingBrain::eprop_prepare() {
    const std::size_t n = net_.neuron_count();
    if (eprop_neurons_ != n) {
        eprop_trace_.resize(n, 0.0F);
        eprop_history_.resize(kEpropSlots * n, 0.0F);
        eprop_psi_.resize(n, 0.0F);
        eprop_neurons_ = n;
    }
    eprop_e_.assign(net_.synapses().size() * static_cast<std::size_t>(cfg_.readout_bins), 0.0F);
}

void SpikingBrain::eprop_tick(int tick_in_window) {
    const std::size_t n = eprop_neurons_;
    const float alpha = std::exp(-1.0F / cfg_.agent.params.tau_m);
    const std::uint64_t now = net_.now();
    std::fill(eprop_psi_.begin(), eprop_psi_.end(), 0.0F);
    for (const std::uint32_t id : net_.last_spikes()) {
        if (id < n) eprop_psi_[id] = -1.0F;  // marca: disparó en este tick
    }
    for (std::size_t i = 0; i < n; ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        eprop_trace_[i] = alpha * eprop_trace_[i] + (eprop_psi_[i] < 0.0F ? 1.0F : 0.0F);
        eprop_history_[(now % kEpropSlots) * n + i] = eprop_trace_[i];
        if (!net_.neuron_alive(id) || net_.role(id) == Role::Input) { eprop_psi_[i] = 0.0F; continue; }
        if (eprop_psi_[i] < 0.0F) { eprop_psi_[i] = cfg_.eprop_gamma; continue; }
        const float thr = std::max(net_.effective_threshold(id), 0.1F);
        eprop_psi_[i] = cfg_.eprop_gamma * std::max(0.0F, 1.0F - std::fabs(net_.potential(id) - thr) / thr);
    }
    const auto& syn = net_.synapses();
    const auto bins = static_cast<std::size_t>(cfg_.readout_bins);
    const std::size_t bin = static_cast<std::size_t>(tick_in_window) * bins / static_cast<std::size_t>(cfg_.agent.window_ticks);
    for (std::size_t j = 0; j < n; ++j) {
        const float psi = eprop_psi_[j];
        if (psi <= 0.0F) continue;
        for (const std::uint32_t sid : net_.incoming(static_cast<std::uint32_t>(j))) {
            const Synapse& s = syn[sid];
            const std::size_t e = static_cast<std::size_t>(sid) * bins + bin;
            if (s.alive == 0 || s.plastic == 0 || e >= eprop_e_.size()) continue;
            // La membrana de j en `now` refleja los pulsos de i emitidos en now - delay.
            const std::uint64_t slot = (now + kEpropSlots - s.delay) % kEpropSlots;
            eprop_e_[e] += psi * eprop_history_[slot * n + s.pre];
        }
    }
}

void SpikingBrain::eprop_learn(float rpe, int target) {
    if (readout_pi_.empty() || last_action_ < 0 || eprop_e_.empty()) return;
    const std::size_t n = eprop_neurons_;
    const std::size_t actions = layout_.n_actions;
    const auto bins = static_cast<std::size_t>(cfg_.readout_bins);
    // Señal de aprendizaje por neurona y tramo, con los pesos de la lectura antes de actualizarlos.
    std::vector<float> learning(n * bins, 0.0F);
    for (std::size_t c = 0; c < n * bins; ++c) {
        float l = 0.0F;
        for (std::size_t k = 0; k < actions; ++k) {
            const int hot = target >= 0 ? target : last_action_;
            const float error = (static_cast<int>(k) == hot ? 1.0F : 0.0F) - readout_pi_[k];
            float b = 0.0F;
            if (cfg_.eprop_feedback == EpropFeedback::Symmetric) {
                if (c < readout_cols_) b = readout_w_[k * readout_cols_ + c];
            } else if (c * actions + k < eprop_feedback_.size()) {
                b = eprop_feedback_[c * actions + k];
            }
            l += b * error;
        }
        learning[c] = l;
    }
    // Gradiente de ascenso por sinapsis: sum_b L_post[b] * E[b].
    const auto& syn_ref = net_.synapses();
    std::vector<float> grad(syn_ref.size(), 0.0F);
    for (std::size_t sid = 0; sid < syn_ref.size(); ++sid) {
        if (syn_ref[sid].alive == 0 || syn_ref[sid].plastic == 0) continue;
        const std::size_t post = syn_ref[sid].post;
        float g = 0.0F;
        for (std::size_t b = 0; b < bins; ++b) {
            const std::size_t e = sid * bins + b;
            if (e < eprop_e_.size()) g += learning[post * bins + b] * eprop_e_[e];
        }
        grad[sid] = g;
    }
    // Supervisado: el error ya lleva el signo correcto, no se multiplica por RPE.
    const float scale = target >= 0 ? 1.0F : rpe;
    float lr = cfg_.eprop_lr;
    if (cfg_.network_anneal > 0.0F) lr /= 1.0F + static_cast<float>(learned_decisions_) / cfg_.network_anneal;
    const auto& syn = net_.synapses();
    bool changed = false;
    if (cfg_.eprop_adam) {
        constexpr float b1 = 0.9F, b2 = 0.999F, eps = 1.0e-8F;
        if (eprop_m_.size() != syn.size()) { eprop_m_.resize(syn.size(), 0.0F); eprop_v_.resize(syn.size(), 0.0F); }
        ++eprop_steps_;
        const float c1 = 1.0F - std::pow(b1, static_cast<float>(eprop_steps_));
        const float c2 = 1.0F - std::pow(b2, static_cast<float>(eprop_steps_));
        for (std::size_t sid = 0; sid < syn.size(); ++sid) {
            if (syn[sid].alive == 0 || syn[sid].plastic == 0) continue;
            const float g = scale * grad[sid];  // dirección de ascenso
            eprop_m_[sid] = b1 * eprop_m_[sid] + (1.0F - b1) * g;
            eprop_v_[sid] = b2 * eprop_v_[sid] + (1.0F - b2) * g * g;
            const float delta = lr * (eprop_m_[sid] / c1) / (std::sqrt(eprop_v_[sid] / c2) + eps);
            if (delta != 0.0F) changed = net_.adjust_weight(static_cast<std::uint32_t>(sid), delta) != 0.0F || changed;
        }
    } else {
        for (std::size_t sid = 0; sid < syn.size(); ++sid) {
            if (grad[sid] == 0.0F) continue;
            const float delta = lr * scale * grad[sid];
            if (delta != 0.0F) changed = net_.adjust_weight(static_cast<std::uint32_t>(sid), delta) != 0.0F || changed;
        }
    }
    if (changed) net_.normalize_plastic_inputs();
}

int SpikingBrain::readout_decide() {
    // Características: pulsos por neurona no-entrada, normalizados por los que
    // emitiría una neurona a la tasa objetivo durante la ventana.
    const auto bins = static_cast<std::size_t>(cfg_.readout_bins);
    const std::size_t cols = net_.neuron_count() * bins;
    if (readout_cols_ != cols) {
        // Neuronas nuevas (crecimiento estructural) empiezan con peso cero; las
        // columnas de cada neurona [j * bins, j * bins + bins) conservan su posición.
        std::vector<float> resized(static_cast<std::size_t>(layout_.n_actions) * cols, 0.0F);
        for (std::size_t k = 0; k < layout_.n_actions; ++k)
            for (std::size_t c = 0; c < std::min(cols, readout_cols_); ++c)
                resized[k * cols + c] = readout_w_[k * readout_cols_ + c];
        readout_w_.swap(resized);
        readout_cols_ = cols;
    }
    // Normalización: pulsos que emitiría una neurona a la tasa objetivo en un tramo.
    const float expected = std::max(1.0F, static_cast<float>(cfg_.agent.window_ticks) *
                                              cfg_.agent.params.target_hz_hidden / 1000.0F /
                                              static_cast<float>(bins));
    readout_x_.assign(cols, 0.0F);
    for (std::size_t c = 0; c < cols; ++c) {
        if (net_.role(static_cast<std::uint32_t>(c / bins)) == Role::Input) continue;
        readout_x_[c] = static_cast<float>(window_counts_[c]) / expected;
    }
    const std::size_t n = cols;
    const std::size_t actions = layout_.n_actions;
    readout_pi_.assign(actions, 0.0F);
    float max_logit = -1.0e30F;
    for (std::size_t k = 0; k < actions; ++k) {
        float z = readout_b_[k];
        const float* w = &readout_w_[k * n];
        for (std::size_t j = 0; j < n; ++j) z += w[j] * readout_x_[j];
        readout_pi_[k] = z;
        max_logit = std::max(max_logit, z);
    }
    float sum = 0.0F;
    for (auto& p : readout_pi_) { p = std::exp(p - max_logit); sum += p; }
    for (auto& p : readout_pi_) p /= sum;
    stats_.dense_macs = static_cast<std::uint64_t>(actions) * n;
    if (learning_) {
        const float u = rng_.uniform(0.0F, 1.0F);
        float acc = 0.0F;
        for (std::size_t k = 0; k < actions; ++k) {
            acc += readout_pi_[k];
            if (u < acc) return static_cast<int>(k);
        }
        return static_cast<int>(actions) - 1;
    }
    return static_cast<int>(std::max_element(readout_pi_.begin(), readout_pi_.end()) - readout_pi_.begin());
}

void SpikingBrain::readout_learn(float rpe) {
    if (readout_pi_.empty() || last_action_ < 0) return;
    const std::size_t n = readout_cols_;
    const float t = static_cast<float>(learned_decisions_);
    const float lr = cfg_.readout_lr_decay > 0.0F ? cfg_.readout_lr / (1.0F + t / cfg_.readout_lr_decay)
                                                  : cfg_.readout_lr;
    float entropy = 0.0F;
    if (cfg_.readout_entropy > 0.0F)
        for (const float p : readout_pi_) entropy -= p * std::log(std::max(p, 1.0e-12F));
    for (std::size_t k = 0; k < readout_pi_.size(); ++k) {
        const float p = readout_pi_[k];
        const float error = (static_cast<int>(k) == last_action_ ? 1.0F : 0.0F) - p;
        // Mismo orden de operaciones que el paso 2 ((lr * rpe) * error): con los
        // mecanismos en cero el resultado es idéntico bit a bit.
        float g = lr * rpe * error;
        if (cfg_.readout_entropy > 0.0F)
            g -= lr * cfg_.readout_entropy * p * (std::log(std::max(p, 1.0e-12F)) + entropy);
        readout_b_[k] += g;
        float* w = &readout_w_[k * n];
        for (std::size_t j = 0; j < n; ++j) w[j] += g * readout_x_[j];
    }
}

int SpikingBrain::act(const Stimulus& stimulus) {
    if (stimulus.intensities.size() != layout_.n_inputs) {
        throw std::invalid_argument("Tamaño de estímulo incorrecto para " + name_);
    }
    encode(cfg_.encoder, stimulus, cfg_.agent.window_ticks, rng_, schedule_);
    apply_noise(noise_, layout_.n_inputs, noise_rng_, schedule_);

    decoder_.reset();
    stats_ = {};
    stats_.ticks = static_cast<std::uint32_t>(cfg_.agent.window_ticks);
    if (cfg_.readout) window_counts_.assign(net_.neuron_count() * static_cast<std::size_t>(cfg_.readout_bins), 0U);
    const bool plastic_network = learning_ && !cfg_.freeze_network;
    if (cfg_.event_driven && cfg_.readout && !learning_) {
        if (!fast_) fast_.emplace(net_);
        if (fast_->supported()) return act_event_driven();
    }
    const bool eprop = plastic_network && cfg_.network_rule == NetworkRule::Eprop;
    if (eprop) eprop_prepare();
    std::vector<std::uint32_t> inputs;
    const std::uint32_t first_out = layout_.first_output;
    const std::uint32_t last_out = first_out + layout_.output_count();
    for (int t = 0; t < cfg_.agent.window_ticks; ++t) {
        inputs.clear();
        for (const auto channel : schedule_[static_cast<std::size_t>(t)]) {
            inputs.push_back(layout_.first_input + channel);
        }
        net_.tick(inputs, plastic_network);
        if (eprop) eprop_tick(t);
        for (const std::uint32_t id : net_.last_spikes()) {
            stats_.synaptic_events += net_.outgoing(id).size();
            if (cfg_.readout) {
                const auto bins = static_cast<std::size_t>(cfg_.readout_bins);
                const std::size_t bin = static_cast<std::size_t>(t) * bins / static_cast<std::size_t>(cfg_.agent.window_ticks);
                const std::size_t c = static_cast<std::size_t>(id) * bins + bin;
                if (c < window_counts_.size()) ++window_counts_[c];
            }
            if (net_.role(id) == Role::Input) {
                ++stats_.input_spikes;
                continue;
            }
            ++stats_.network_spikes;
            if (net_.layer(id) == Layer::Output && id >= first_out && id < last_out) {
                ++stats_.output_spikes;
                decoder_.observe(t, (id - first_out) / layout_.group_size);
            }
        }
    }
    stats_.first_output_tick = decoder_.first_spike_tick();
    last_action_ = cfg_.readout ? readout_decide() : decoder_.decide(rng_);
    return last_action_;
}

int SpikingBrain::act_event_driven() {
    // Mismo recorrido que act() pero con la red por eventos. La lectura suma, por cada pulso de una
    // neurona no-entrada, la columna de pesos de (neurona, tramo) a los logits.
    const auto bins = static_cast<std::size_t>(cfg_.readout_bins);
    const std::size_t cols = net_.neuron_count() * bins;
    const bool sparse = readout_cols_ == cols && !readout_w_.empty();
    const std::size_t actions = layout_.n_actions;
    const float expected = std::max(1.0F, static_cast<float>(cfg_.agent.window_ticks) *
                                              cfg_.agent.params.target_hz_hidden / 1000.0F / static_cast<float>(bins));
    sparse_logits_.assign(actions, 0.0F);
    sparse_adds_ = 0;
    std::vector<std::uint32_t> inputs;
    const std::uint32_t first_out = layout_.first_output;
    const std::uint32_t last_out = first_out + layout_.output_count();
    for (int t = 0; t < cfg_.agent.window_ticks; ++t) {
        inputs.clear();
        for (const auto channel : schedule_[static_cast<std::size_t>(t)]) inputs.push_back(layout_.first_input + channel);
        const auto spikes = fast_->tick(inputs);
        const std::size_t bin = static_cast<std::size_t>(t) * bins / static_cast<std::size_t>(cfg_.agent.window_ticks);
        for (const std::uint32_t id : spikes) {
            stats_.synaptic_events += fast_->fan_out(id);
            const std::size_t c = static_cast<std::size_t>(id) * bins + bin;
            if (net_.role(id) == Role::Input) {
                ++stats_.input_spikes;
                if (!sparse && c < window_counts_.size()) ++window_counts_[c];
                continue;
            }
            if (sparse) {
                for (std::size_t k = 0; k < actions; ++k) sparse_logits_[k] += readout_w_[k * cols + c] / expected;
                sparse_adds_ += actions;
            } else if (c < window_counts_.size()) {
                ++window_counts_[c];
            }
            ++stats_.network_spikes;
            if (net_.layer(id) == Layer::Output && id >= first_out && id < last_out) {
                ++stats_.output_spikes;
                decoder_.observe(t, (id - first_out) / layout_.group_size);
            }
        }
    }
    stats_.first_output_tick = decoder_.first_spike_tick();
    if (!sparse) {
        last_action_ = readout_decide();
        return last_action_;
    }
    last_action_ = readout_decide_sparse();
    return last_action_;
}

int SpikingBrain::readout_decide_sparse() {
    const std::size_t actions = layout_.n_actions;
    readout_pi_.assign(actions, 0.0F);
    float max_logit = -1.0e30F;
    for (std::size_t k = 0; k < actions; ++k) {
        readout_pi_[k] = readout_b_[k] + sparse_logits_[k];
        max_logit = std::max(max_logit, readout_pi_[k]);
    }
    float sum = 0.0F;
    for (auto& p : readout_pi_) { p = std::exp(p - max_logit); sum += p; }
    for (auto& p : readout_pi_) p /= sum;
    stats_.dense_macs = 0;                    // sin producto matriz-vector
    stats_.synaptic_events += sparse_adds_;   // las sumas de la lectura cuentan como eventos
    return static_cast<int>(std::max_element(readout_pi_.begin(), readout_pi_.end()) - readout_pi_.begin());
}

void SpikingBrain::build_action_credit(int action) {
    // Copia de Agent::build_action_credit (crédito enrutado por acción).
    action_credit_.assign(net_.neuron_count(), 0.0F);
    if (action < 0 || static_cast<std::uint32_t>(action) >= layout_.n_actions) return;
    for (std::uint32_t o = 0; o < layout_.output_count(); ++o) {
        const std::uint32_t id = layout_.first_output + o;
        action_credit_[id] = (o / layout_.group_size == static_cast<std::uint32_t>(action)) ? 1.0F : 0.0F;
    }
    for (std::uint32_t h = 0; h < net_.neuron_count(); ++h) {
        if (!net_.neuron_alive(h) || net_.layer(h) != Layer::Hidden || net_.role(h) != Role::Excitatory) continue;
        double total = 0.0, selected = 0.0;
        for (const std::uint32_t sid : net_.outgoing(h)) {
            const Synapse& syn = net_.synapses()[sid];
            if (syn.alive == 0 || syn.weight <= 0.0F || net_.layer(syn.post) != Layer::Output ||
                net_.role(syn.post) != Role::Excitatory || syn.post < layout_.first_output ||
                syn.post >= layout_.first_output + layout_.output_count()) continue;
            total += syn.weight;
            if ((syn.post - layout_.first_output) / layout_.group_size == static_cast<std::uint32_t>(action))
                selected += syn.weight;
        }
        action_credit_[h] = total > 1.0e-12 ? static_cast<float>(selected / total) : 0.0F;
    }
}

void SpikingBrain::reward(float r) {
    // Copia de Agent::reward: RPE, normalización de dopamina y crédito.
    if (!learning_) return;
    const float rpe = r - expected_;
    expected_ += cfg_.agent.baseline_rate * rpe;
    if (cfg_.network_rule == NetworkRule::Eprop && !cfg_.freeze_network) {
        int target = -1;
        if (cfg_.eprop_supervised && layout_.n_actions == 2 && last_action_ >= 0)
            target = r > 0.0F ? last_action_ : 1 - last_action_;
        eprop_learn(rpe, target);   // usa la lectura antes de actualizarla
        readout_learn(rpe);
        ++learned_decisions_;
        return;             // sin STDP con dopamina ni pasos estructurales
    }
    if (cfg_.readout) {
        readout_learn(rpe);
        if (cfg_.freeze_network) { ++learned_decisions_; return; }  // reservorio fijo: solo aprende la lectura
    }
    float dopamine = rpe;
    if (cfg_.agent.normalize_dopamine) {
        scale_var_ = scale_var_ < 0.0F ? rpe * rpe + 1.0e-12F
                                       : scale_var_ + cfg_.agent.scale_rate * (rpe * rpe - scale_var_);
        const float scale = std::max(std::sqrt(scale_var_), 1.0e-6F);
        dopamine = std::clamp(rpe / scale, -cfg_.agent.dopamine_clip, cfg_.agent.dopamine_clip);
    }
    if (cfg_.network_anneal > 0.0F) {
        dopamine /= 1.0F + static_cast<float>(learned_decisions_) / cfg_.network_anneal;
    }
    ++learned_decisions_;
    if (cfg_.agent.action_specific_credit) {
        build_action_credit(last_action_);
        net_.apply_modulation(dopamine, action_credit_, true);
    } else if (cfg_.agent.clear_eligibility_after_reward) {
        net_.apply_modulation(dopamine, {}, true);
    } else {
        net_.apply_modulation(dopamine);
    }
    net_.structural_step(dopamine);
}

std::unique_ptr<IBrain> SpikingBrain::clone() const { return std::make_unique<SpikingBrain>(*this); }

ResourceSnapshot SpikingBrain::resources() const { return snapshot_of(net_); }

// ---------------------------------------------------------------------------
// LegacyAgentBrain
// ---------------------------------------------------------------------------

LegacyAgentBrain::LegacyAgentBrain(std::string name, const AgentConfig& config, std::uint64_t seed)
    : name_(std::move(name)), agent_(config, seed) {}

int LegacyAgentBrain::act(const Stimulus& stimulus) {
    const Network& net = agent_.network();
    std::vector<std::uint32_t> before(net.spike_totals().begin(), net.spike_totals().end());
    const int action = agent_.act(stimulus.intensities);
    stats_ = {};
    stats_.ticks = static_cast<std::uint32_t>(agent_.config().window_ticks);
    const auto totals = net.spike_totals();
    for (std::uint32_t id = 0; id < totals.size(); ++id) {
        const std::uint32_t prior = id < before.size() ? before[id] : 0U;
        const std::uint32_t fired = totals[id] - prior;
        if (fired == 0) continue;
        stats_.synaptic_events += static_cast<std::uint64_t>(fired) * net.outgoing(id).size();
        if (net.role(id) == Role::Input) stats_.input_spikes += fired;
        else stats_.network_spikes += fired;
    }
    for (const int c : agent_.last_counts()) stats_.output_spikes += static_cast<std::uint32_t>(c);
    return action;  // first_output_tick no es observable sin modificar Agent
}

std::unique_ptr<IBrain> LegacyAgentBrain::clone() const { return std::make_unique<LegacyAgentBrain>(*this); }

ResourceSnapshot LegacyAgentBrain::resources() const { return snapshot_of(agent_.network()); }

} // namespace drhen::lab
