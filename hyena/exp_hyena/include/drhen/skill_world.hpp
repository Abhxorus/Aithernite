#pragma once

#include "drhen/rng.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace drhen {

// Tareas de la primera caja de arena de habilidades.
enum class SkillTask {
    Navigate,       // alcanzar un objetivo
    AvoidHazard,    // alcanzar el objetivo evitando un peligro estático
    CollectReturn,  // recoger el objetivo y regresar al punto inicial
    MovingHazard    // alcanzar el objetivo evitando un peligro móvil
};

struct SkillWorldConfig {
    int width = 8;
    int height = 8;
    int max_steps = 60;
    int hazard_move_every = 2;
    float step_cost = -0.01F;
    float goal_reward = 1.0F;
    float hazard_penalty = -1.0F;
    float shaping = 0.10F;
    float collect_reward = 0.25F;
};

struct SkillStepResult {
    float reward = 0.0F;
    bool done = false;
    bool success = false;
    bool hazard_hit = false;
    bool collected = false; // se activa en el paso donde se recoge el objetivo
    bool timeout = false;
};

class SkillWorld {
public:
    static constexpr int kActions = 4;
    static constexpr int kObservations = 8;

    SkillWorld(SkillTask task, const SkillWorldConfig& config, std::uint64_t seed);

    void reset();
    SkillStepResult step(int action);
    [[nodiscard]] std::vector<float> observe() const;
    [[nodiscard]] std::string render() const;

    [[nodiscard]] SkillTask task() const noexcept { return task_; }
    [[nodiscard]] int steps() const noexcept { return steps_; }
    [[nodiscard]] bool has_hazard() const noexcept { return hazard_active_; }
    [[nodiscard]] bool has_collected() const noexcept { return collected_; }
    [[nodiscard]] int agent_x() const noexcept { return ax_; }
    [[nodiscard]] int agent_y() const noexcept { return ay_; }
    [[nodiscard]] int goal_x() const noexcept { return gx_; }
    [[nodiscard]] int goal_y() const noexcept { return gy_; }
    [[nodiscard]] int hazard_x() const noexcept { return hx_; }
    [[nodiscard]] int hazard_y() const noexcept { return hy_; }
    [[nodiscard]] int home_x() const noexcept { return home_x_; }
    [[nodiscard]] int home_y() const noexcept { return home_y_; }

    // Colocación determinista para pruebas de entorno.
    void place(int agent_x, int agent_y, int goal_x, int goal_y, int hazard_x = -1, int hazard_y = -1);

private:
    [[nodiscard]] int goal_distance() const noexcept;
    [[nodiscard]] bool is_goal(int x, int y) const noexcept;
    [[nodiscard]] bool is_hazard(int x, int y) const noexcept;
    void move_hazard();

    SkillTask task_;
    SkillWorldConfig cfg_;
    Rng rng_;
    int ax_ = 0, ay_ = 0;
    int home_x_ = 0, home_y_ = 0;
    int gx_ = 0, gy_ = 0;
    int hx_ = -1, hy_ = -1;
    int steps_ = 0;
    bool hazard_active_ = false;
    bool collected_ = false;
};

[[nodiscard]] const char* skill_task_name(SkillTask task) noexcept;
[[nodiscard]] SkillTask parse_skill_task(const std::string& name);

}  // namespace drhen
