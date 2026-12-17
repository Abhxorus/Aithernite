#pragma once

#include "drhen/rng.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace drhen {

// Acciones: 0 = arriba, 1 = abajo, 2 = izquierda, 3 = derecha.
// "Estaciones": cambian las reglas del mundo sin avisar, para comprobar que
// el agente sigue aprendiendo en lugar de congelarse.
enum class Season {
    Normal,           // A da recompensa, B castiga
    MirroredActions,  // los motores están invertidos (arriba<->abajo, izquierda<->derecha)
    SwappedValence,   // B da recompensa, A castiga
};

struct GridConfig {
    int width = 8;
    int height = 8;
    int max_steps = 30;
    float good_reward = 1.0F;
    float bad_reward = -1.0F;
    float step_cost = -0.01F;
    // Moldeado de recompensa por potencial (Ng et al., 1999): premia acercarse
    // al objeto que ahora mismo da recompensa. 0 = recompensa dispersa.
    float shaping = 0.10F;
    // Señal de contexto: 3 entradas extra (una por estación). Permite que la red
    // asocie cada regla con su propia señal en vez de reaprender sin avisar.
    bool context_cue = false;
};

struct StepResult {
    float reward = 0.0F;
    bool done = false;
    bool good = false;     // alcanzó el objeto que da recompensa
    bool bad = false;      // alcanzó el objeto que castiga
    bool timeout = false;
};

class GridWorld {
public:
    static constexpr int kActions = 4;
    static constexpr int kObservations = 8;  // 4 direcciones x 2 tipos de objeto
    static constexpr int kCueInputs = 3;     // one-hot de la estación (si context_cue)

    GridWorld(const GridConfig& config, std::uint64_t seed);

    void reset();
    StepResult step(int action);

    // Detectores de dirección: [A arriba, A abajo, A izq, A der, B arriba, ...] en {0,1}.
    [[nodiscard]] std::vector<float> observe() const;
    [[nodiscard]] int observation_size() const noexcept {
        return kObservations + (cfg_.context_cue ? kCueInputs : 0);
    }

    void set_season(Season season) noexcept { season_ = season; }
    [[nodiscard]] Season season() const noexcept { return season_; }
    [[nodiscard]] const GridConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] int steps() const noexcept { return steps_; }
    [[nodiscard]] int agent_x() const noexcept { return ax_; }
    [[nodiscard]] int agent_y() const noexcept { return ay_; }
    [[nodiscard]] int a_x() const noexcept { return a_x_; }
    [[nodiscard]] int a_y() const noexcept { return a_y_; }
    [[nodiscard]] int b_x() const noexcept { return b_x_; }
    [[nodiscard]] int b_y() const noexcept { return b_y_; }
    // Para pruebas: coloca todo manualmente.
    void place(int agent_x, int agent_y, int a_x, int a_y, int b_x, int b_y);

    [[nodiscard]] std::string render() const;

private:
    [[nodiscard]] int distance_to_rewarding() const;

    GridConfig cfg_;
    Rng rng_;
    Season season_ = Season::Normal;
    int ax_ = 0, ay_ = 0, a_x_ = 0, a_y_ = 0, b_x_ = 0, b_y_ = 0;
    int steps_ = 0;
};

[[nodiscard]] const char* season_name(Season season) noexcept;
// Acepta "normal", "mirrored", "swapped". Lanza std::invalid_argument si no.
[[nodiscard]] Season parse_season(const std::string& name);

}  // namespace drhen
