#pragma once

#include "drhen/network.hpp"
#include "drhen/topology.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace drhen {

struct AgentConfig {
    Params params;
    TopologySpec topology;
    int window_ticks = 40;       // ticks de simulación por decisión
    float max_rate = 0.25F;      // prob. de spike por tick de un detector activo
    float baseline_rate = 0.05F; // velocidad de la recompensa esperada (media móvil)

    // Autocalibración de la escala de recompensa: la dopamina se divide por la
    // desviación típica móvil del error de predicción, de modo que el sistema
    // aprende igual con recompensas de magnitud 0.1, 1 o 10.
    bool normalize_dopamine = true;
    float scale_rate = 0.01F;
    float dopamine_clip = 5.0F;

    // El modo enrutado pondera el crédito por la proyección hacia la acción elegida.
    // false recupera el modulador global histórico para pruebas de comparación.
    bool action_specific_credit = true;
    bool clear_eligibility_after_reward = false;
};

// Envuelve el cerebro: observación -> spikes de entrada -> acción, y
// recompensa -> dopamina. El aprendizaje está siempre activo (salvo que se
// congele a propósito para medir).
class Agent {
public:
    Agent(const AgentConfig& config, std::uint64_t seed);
    Agent(const AgentConfig& config, Network network, std::uint64_t seed);

    // Presenta la observación durante una ventana y devuelve la acción elegida.
    int act(const std::vector<float>& observation);
    // Entrega la recompensa de la última acción (dopamina = r - esperada).
    void reward(float r);

    void set_learning(bool enabled) noexcept { learning_ = enabled; }
    [[nodiscard]] bool learning() const noexcept { return learning_; }
    [[nodiscard]] float expected_reward() const noexcept { return expected_; }
    [[nodiscard]] float reward_scale() const noexcept { return scale_var_ > 0.0F ? std::sqrt(scale_var_) : 0.0F; }
    [[nodiscard]] const std::vector<int>& last_counts() const noexcept { return counts_; }

    [[nodiscard]] Network& network() noexcept { return net_; }
    [[nodiscard]] const Network& network() const noexcept { return net_; }
    [[nodiscard]] const Layout& layout() const noexcept { return layout_; }
    [[nodiscard]] const AgentConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] float last_credit_mean() const noexcept { return last_credit_mean_; }

private:
    AgentConfig cfg_;
    Layout layout_;
    Network net_;
    Rng rng_;
    bool learning_ = true;
    float expected_ = 0.0F;
    float scale_var_ = -1.0F;  // < 0: aún sin estimar
    std::vector<int> counts_;
    std::vector<std::uint32_t> inputs_;
    std::vector<float> action_credit_;
    int last_action_ = -1;
    float last_credit_mean_ = 0.0F;

    void build_action_credit(int action);
};

}  // namespace drhen
