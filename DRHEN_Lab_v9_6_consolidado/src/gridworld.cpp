#include "drhen/gridworld.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace drhen {

GridWorld::GridWorld(const GridConfig& config, std::uint64_t seed) : cfg_(config), rng_(seed) {
    if (cfg_.width < 2 || cfg_.height < 2 || cfg_.max_steps < 1) {
        throw std::invalid_argument("Configuración de gridworld inválida");
    }
    reset();
}

void GridWorld::reset() {
    steps_ = 0;
    const auto w = static_cast<std::uint32_t>(cfg_.width);
    const auto h = static_cast<std::uint32_t>(cfg_.height);
    auto pick = [&](int& x, int& y) {
        x = static_cast<int>(rng_.below(w));
        y = static_cast<int>(rng_.below(h));
    };
    pick(ax_, ay_);
    do {
        pick(a_x_, a_y_);
    } while (a_x_ == ax_ && a_y_ == ay_);
    do {
        pick(b_x_, b_y_);
    } while ((b_x_ == ax_ && b_y_ == ay_) || (b_x_ == a_x_ && b_y_ == a_y_));
}

void GridWorld::place(int agent_x, int agent_y, int a_x, int a_y, int b_x, int b_y) {
    ax_ = agent_x;
    ay_ = agent_y;
    a_x_ = a_x;
    a_y_ = a_y;
    b_x_ = b_x;
    b_y_ = b_y;
    steps_ = 0;
}

int GridWorld::distance_to_rewarding() const {
    const bool swapped = season_ == Season::SwappedValence;
    const int tx = swapped ? b_x_ : a_x_;
    const int ty = swapped ? b_y_ : a_y_;
    return std::abs(tx - ax_) + std::abs(ty - ay_);
}

StepResult GridWorld::step(int action) {
    if (action < 0 || action >= kActions) {
        throw std::out_of_range("Acción inválida");
    }
    const int before = distance_to_rewarding();
    const int effective = (season_ == Season::MirroredActions) ? (action ^ 1) : action;
    switch (effective) {
        case 0: ay_ = std::max(0, ay_ - 1); break;
        case 1: ay_ = std::min(cfg_.height - 1, ay_ + 1); break;
        case 2: ax_ = std::max(0, ax_ - 1); break;
        default: ax_ = std::min(cfg_.width - 1, ax_ + 1); break;
    }
    ++steps_;

    StepResult r;
    r.reward = cfg_.step_cost + cfg_.shaping * static_cast<float>(before - distance_to_rewarding());

    const bool swapped = season_ == Season::SwappedValence;
    const bool on_a = (ax_ == a_x_ && ay_ == a_y_);
    const bool on_b = (ax_ == b_x_ && ay_ == b_y_);
    if (on_a || on_b) {
        const bool good = (on_a && !swapped) || (on_b && swapped);
        r.reward += good ? cfg_.good_reward : cfg_.bad_reward;
        r.good = good;
        r.bad = !good;
        r.done = true;
    } else if (steps_ >= cfg_.max_steps) {
        r.timeout = true;
        r.done = true;
    }
    return r;
}

std::vector<float> GridWorld::observe() const {
    std::vector<float> obs(kObservations, 0.0F);
    auto fill = [&](int base, int ox, int oy) {
        obs[static_cast<std::size_t>(base + 0)] = oy < ay_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 1)] = oy > ay_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 2)] = ox < ax_ ? 1.0F : 0.0F;
        obs[static_cast<std::size_t>(base + 3)] = ox > ax_ ? 1.0F : 0.0F;
    };
    fill(0, a_x_, a_y_);
    fill(4, b_x_, b_y_);
    if (cfg_.context_cue) {
        obs.resize(static_cast<std::size_t>(kObservations + kCueInputs), 0.0F);
        obs[static_cast<std::size_t>(kObservations + static_cast<int>(season_))] = 1.0F;
    }
    return obs;
}

std::string GridWorld::render() const {
    std::string out;
    for (int y = 0; y < cfg_.height; ++y) {
        for (int x = 0; x < cfg_.width; ++x) {
            char c = '.';
            if (x == a_x_ && y == a_y_) c = 'A';
            if (x == b_x_ && y == b_y_) c = 'B';
            if (x == ax_ && y == ay_) c = '@';
            out += c;
            out += ' ';
        }
        out += '\n';
    }
    return out;
}

const char* season_name(Season season) noexcept {
    switch (season) {
        case Season::Normal: return "normal";
        case Season::MirroredActions: return "mirrored";
        case Season::SwappedValence: return "swapped";
    }
    return "?";
}

Season parse_season(const std::string& name) {
    if (name == "normal") return Season::Normal;
    if (name == "mirrored") return Season::MirroredActions;
    if (name == "swapped") return Season::SwappedValence;
    throw std::invalid_argument("Estación desconocida: " + name);
}

}  // namespace drhen
