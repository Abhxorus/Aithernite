#include "drhen/agent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace drhen {

Agent::Agent(const AgentConfig& config, std::uint64_t seed)
    : cfg_(config),
      layout_(make_layout(config.topology)),
      net_(build_network(config.params, config.topology, seed)),
      rng_(seed ^ 0xA0761D6478BD642FULL),
      counts_(static_cast<std::size_t>(layout_.n_actions), 0),
      action_credit_(layout_.total(), 0.0F) {}

Agent::Agent(const AgentConfig& config, Network network, std::uint64_t seed)
    : cfg_(config),
      layout_(make_layout(config.topology)),
      net_(std::move(network)),
      rng_(seed ^ 0xA0761D6478BD642FULL),
      counts_(static_cast<std::size_t>(layout_.n_actions), 0),
      action_credit_(layout_.total(), 0.0F) {
    if (net_.neuron_count() < layout_.total()) {
        throw std::invalid_argument("El cerebro cargado no contiene todos los puertos requeridos por el agente");
    }
}

int Agent::act(const std::vector<float>& observation) {
    if (observation.size() != layout_.n_inputs) {
        throw std::invalid_argument("Tamaño de observación incorrecto");
    }
    std::fill(counts_.begin(), counts_.end(), 0);
    for (int t = 0; t < cfg_.window_ticks; ++t) {
        inputs_.clear();
        for (std::uint32_t i = 0; i < layout_.n_inputs; ++i) {
            const float intensity = observation[i];
            if (intensity > 0.0F && rng_.chance(intensity * cfg_.max_rate)) {
                inputs_.push_back(layout_.first_input + i);
            }
        }
        net_.tick(inputs_, learning_);
        for (const std::uint32_t id : net_.last_spikes()) {
            if (net_.layer(id) == Layer::Output && id >= layout_.first_output &&
                id < layout_.first_output + layout_.output_count()) {
                ++counts_[(id - layout_.first_output) / layout_.group_size];
            }
        }
    }
    // Acción = grupo de salida con más spikes; empates al azar.
    int best = -1;
    int ties = 0;
    for (std::size_t a = 0; a < counts_.size(); ++a) {
        if (best < 0 || counts_[a] > counts_[static_cast<std::size_t>(best)]) {
            best = static_cast<int>(a);
            ties = 1;
        } else if (counts_[a] == counts_[static_cast<std::size_t>(best)]) {
            ++ties;
            if (rng_.below(static_cast<std::uint32_t>(ties)) == 0) {
                best = static_cast<int>(a);
            }
        }
    }
    last_action_ = best;
    return best;
}

void Agent::build_action_credit(int action) {
    // La neurogénesis puede añadir neuronas después de las salidas originales.
    // El vector de crédito se dimensiona dinámicamente para la red actual.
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
    double sum = 0.0;
    std::size_t count = 0;
    for (const Synapse& syn : net_.synapses()) {
        if (syn.alive != 0 && syn.plastic != 0 && syn.post < action_credit_.size() && action_credit_[syn.post] > 0.0F) {
            sum += action_credit_[syn.post]; ++count;
        }
    }
    last_credit_mean_ = count == 0 ? 0.0F : static_cast<float>(sum / static_cast<double>(count));
}

void Agent::reward(float r) {
    // Una evaluación congelada no debe cambiar ni el cerebro ni el estado del
    // predictor de recompensa del agente.
    if (!learning_) return;

    const float rpe = r - expected_;  // error de predicción de recompensa
    expected_ += cfg_.baseline_rate * rpe;
    float dopamine = rpe;
    if (cfg_.normalize_dopamine) {
        scale_var_ = scale_var_ < 0.0F ? rpe * rpe + 1.0e-12F
                                       : scale_var_ + cfg_.scale_rate * (rpe * rpe - scale_var_);
        const float scale = std::max(std::sqrt(scale_var_), 1.0e-6F);
        dopamine = std::clamp(rpe / scale, -cfg_.dopamine_clip, cfg_.dopamine_clip);
    }
    if (cfg_.action_specific_credit) {
        build_action_credit(last_action_);
        net_.apply_modulation(dopamine, action_credit_, true);
    } else {
        if (cfg_.clear_eligibility_after_reward) {
            net_.apply_modulation(dopamine, {}, true);
        } else {
            net_.apply_modulation(dopamine);
        }
        last_credit_mean_ = 1.0F;
    }
    net_.structural_step(dopamine);
}

}  // namespace drhen
