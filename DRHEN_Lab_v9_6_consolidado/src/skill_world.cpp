#include "drhen/skill_world.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace drhen {

SkillWorld::SkillWorld(SkillTask task, const SkillWorldConfig& config, std::uint64_t seed)
    : task_(task), cfg_(config), rng_(seed) {
    if (cfg_.width < 3 || cfg_.height < 3 || cfg_.max_steps < 1 || cfg_.hazard_move_every < 1) {
        throw std::invalid_argument("Configuración de SkillWorld inválida");
    }
    hazard_active_ = task_ != SkillTask::Navigate;
    reset();
}

void SkillWorld::reset() {
    steps_ = 0;
    collected_ = false;
    hazard_active_ = task_ != SkillTask::Navigate;

    const auto w = static_cast<std::uint32_t>(cfg_.width);
    const auto h = static_cast<std::uint32_t>(cfg_.height);
    auto pick = [&](int& x, int& y) {
        x = static_cast<int>(rng_.below(w));
        y = static_cast<int>(rng_.below(h));
    };

    pick(ax_, ay_);
    home_x_ = ax_;
    home_y_ = ay_;
    do { pick(gx_, gy_); } while (gx_ == ax_ && gy_ == ay_);

    if (hazard_active_) {
        do { pick(hx_, hy_); }
        while ((hx_ == ax_ && hy_ == ay_) || (hx_ == gx_ && hy_ == gy_));
    } else {
        hx_ = -1;
        hy_ = -1;
    }
}

void SkillWorld::place(int agent_x, int agent_y, int goal_x, int goal_y, int hazard_x, int hazard_y) {
    const auto inside = [&](int x, int y) {
        return x >= 0 && x < cfg_.width && y >= 0 && y < cfg_.height;
    };
    if (!inside(agent_x, agent_y) || !inside(goal_x, goal_y) ||
        (agent_x == goal_x && agent_y == goal_y)) {
        throw std::invalid_argument("Posiciones de agente/objetivo inválidas");
    }
    if (hazard_active_ && (!inside(hazard_x, hazard_y) ||
        (hazard_x == agent_x && hazard_y == agent_y) ||
        (hazard_x == goal_x && hazard_y == goal_y))) {
        throw std::invalid_argument("Posición del peligro inválida");
    }
    ax_ = agent_x;
    ay_ = agent_y;
    home_x_ = agent_x;
    home_y_ = agent_y;
    gx_ = goal_x;
    gy_ = goal_y;
    hx_ = hazard_active_ ? hazard_x : -1;
    hy_ = hazard_active_ ? hazard_y : -1;
    steps_ = 0;
    collected_ = false;
}

int SkillWorld::goal_distance() const noexcept {
    return std::abs(gx_ - ax_) + std::abs(gy_ - ay_);
}

bool SkillWorld::is_goal(int x, int y) const noexcept { return x == gx_ && y == gy_; }
bool SkillWorld::is_hazard(int x, int y) const noexcept {
    return hazard_active_ && x == hx_ && y == hy_;
}

void SkillWorld::move_hazard() {
    if (task_ != SkillTask::MovingHazard || steps_ % cfg_.hazard_move_every != 0) return;

    // El peligro intenta moverse a una celda vecina; si no hay una opción válida,
    // permanece en su sitio. No puede aparecer encima del objetivo.
    constexpr int dx[4] = {0, 0, -1, 1};
    constexpr int dy[4] = {-1, 1, 0, 0};
    const int first = static_cast<int>(rng_.below(4));
    for (int k = 0; k < 4; ++k) {
        const int dir = (first + k) % 4;
        const int nx = hx_ + dx[dir];
        const int ny = hy_ + dy[dir];
        if (nx < 0 || nx >= cfg_.width || ny < 0 || ny >= cfg_.height) continue;
        if ((nx == gx_ && ny == gy_) || (nx == ax_ && ny == ay_)) continue;
        hx_ = nx;
        hy_ = ny;
        return;
    }
}

SkillStepResult SkillWorld::step(int action) {
    if (action < 0 || action >= kActions) throw std::out_of_range("Acción inválida en SkillWorld");

    const int before = goal_distance();
    switch (action) {
        case 0: ay_ = std::max(0, ay_ - 1); break;
        case 1: ay_ = std::min(cfg_.height - 1, ay_ + 1); break;
        case 2: ax_ = std::max(0, ax_ - 1); break;
        case 3: ax_ = std::min(cfg_.width - 1, ax_ + 1); break;
        default: break;
    }
    ++steps_;

    SkillStepResult result;
    result.reward = cfg_.step_cost;

    if (is_hazard(ax_, ay_)) {
        result.reward += cfg_.hazard_penalty;
        result.hazard_hit = true;
        result.done = true;
        return result;
    }

    if (is_goal(ax_, ay_)) {
        if (task_ == SkillTask::CollectReturn && !collected_) {
            collected_ = true;
            gx_ = home_x_;
            gy_ = home_y_;
            result.reward += cfg_.collect_reward;
            result.collected = true;
        } else {
            result.reward += cfg_.goal_reward;
            result.success = true;
            result.done = true;
            return result;
        }
    } else {
        const int after = goal_distance();
        result.reward += cfg_.shaping * static_cast<float>(before - after);
    }

    move_hazard();
    if (is_hazard(ax_, ay_)) {
        result.reward += cfg_.hazard_penalty;
        result.hazard_hit = true;
        result.done = true;
        return result;
    }

    if (steps_ >= cfg_.max_steps) {
        result.done = true;
        result.timeout = true;
    }
    return result;
}

std::vector<float> SkillWorld::observe() const {
    std::vector<float> obs(kObservations, 0.0F);
    auto direction = [&](int base, int tx, int ty) {
        obs[static_cast<std::size_t>(base + 0)] = ty < ay_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 1)] = ty > ay_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 2)] = tx < ax_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 3)] = tx > ax_ ? 1.0F : 0.0F;
    };
    direction(0, gx_, gy_);
    if (hazard_active_) direction(4, hx_, hy_);
    return obs;
}

std::string SkillWorld::render() const {
    std::string out;
    for (int y = 0; y < cfg_.height; ++y) {
        for (int x = 0; x < cfg_.width; ++x) {
            char c = '.';
            if (x == gx_ && y == gy_) c = collected_ ? 'H' : 'G';
            if (is_hazard(x, y)) c = 'X';
            if (x == home_x_ && y == home_y_ && task_ == SkillTask::CollectReturn && collected_) c = 'H';
            if (x == ax_ && y == ay_) c = '@';
            out += c;
            out += ' ';
        }
        out += '\n';
    }
    return out;
}

const char* skill_task_name(SkillTask task) noexcept {
    switch (task) {
        case SkillTask::Navigate: return "navigate";
        case SkillTask::AvoidHazard: return "avoid";
        case SkillTask::CollectReturn: return "collect_return";
        case SkillTask::MovingHazard: return "moving_hazard";
    }
    return "unknown";
}

SkillTask parse_skill_task(const std::string& name) {
    if (name == "navigate") return SkillTask::Navigate;
    if (name == "avoid") return SkillTask::AvoidHazard;
    if (name == "collect_return") return SkillTask::CollectReturn;
    if (name == "moving_hazard") return SkillTask::MovingHazard;
    throw std::invalid_argument("Tarea desconocida: " + name);
}

}  // namespace drhen
