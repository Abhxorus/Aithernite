#pragma once

// Opciones del agente compartidas por drhen_train y drhen_bench.
#include "drhen/agent.hpp"

#include <functional>
#include <string>

namespace drhen {

// Devuelve true si `flag` es una opción del agente (y consume su valor con `next`).
inline bool parse_agent_flag(const std::string& flag, const std::function<std::string()>& next, AgentConfig& cfg) {
    if (flag == "--lr") cfg.params.lr = std::stof(next());
    else if (flag == "--tau-elig") cfg.params.tau_elig = std::stof(next());
    else if (flag == "--window") cfg.window_ticks = std::stoi(next());
    else if (flag == "--max-rate") cfg.max_rate = std::stof(next());
    else if (flag == "--hidden") cfg.topology.n_hidden_e = std::stoi(next());
    else if (flag == "--homeo-mode") cfg.params.homeo_mode = std::stoi(next());
    else if (flag == "--rate-target") cfg.params.rate_target = std::stof(next());
    else if (flag == "--rate-tau") cfg.params.rate_tau = std::stof(next());
    else if (flag == "--bias-lr") cfg.params.bias_lr = std::stof(next());
    else if (flag == "--theta-max") cfg.params.theta_max = std::stof(next());
    else if (flag == "--theta-min") cfg.params.theta_min = std::stof(next());
    else if (flag == "--target-hidden") cfg.params.target_hz_hidden = std::stof(next());
    else if (flag == "--target-output") cfg.params.target_hz_output = std::stof(next());
    else if (flag == "--no-dopamine-norm") cfg.normalize_dopamine = false;
    else if (flag == "--credit") {
        const std::string mode = next();
        if (mode == "global") cfg.action_specific_credit = false;
        else if (mode == "routed") cfg.action_specific_credit = true;
        else throw std::invalid_argument("--credit acepta global o routed");
    }
    else if (flag == "--clear-eligibility") cfg.clear_eligibility_after_reward = true;
    else if (flag == "--structural") cfg.params.structural = std::stoi(next());
    else if (flag == "--prune-after") cfg.params.prune_after = std::stoi(next());
    else if (flag == "--prune-below") cfg.params.prune_below = std::stof(next());
    else if (flag == "--grow-prob") cfg.params.grow_prob = std::stof(next());
    else if (flag == "--grow-weight") cfg.params.grow_weight = std::stof(next());
    else if (flag == "--max-in") cfg.params.max_in = std::stoi(next());
    else if (flag == "--starve-prob") cfg.params.starve_prob = std::stof(next());
    else if (flag == "--replace-below") cfg.params.replace_below = std::stof(next());
    else if (flag == "--consolidate") cfg.params.consolidate_above = std::stof(next());
    else if (flag == "--no-normalize") cfg.params.normalize = 0;
    else if (flag == "--p-in-out") cfg.topology.p_in_out = std::stof(next());
    else if (flag == "--p-in-hid") cfg.topology.p_in_hid = std::stof(next());
    else if (flag == "--p-hid-out") cfg.topology.p_hid_out = std::stof(next());
    else if (flag == "--p-hid-hid") cfg.topology.p_hid_hid = std::stof(next());
    else if (flag == "--w-i-to-e") cfg.topology.w_i_to_e = std::stof(next());
    else if (flag == "--hidden-i") cfg.topology.n_hidden_i = std::stoi(next());
    else if (flag == "--w-in-hid") cfg.topology.w_in_hid = std::stof(next());
    else return false;
    return true;
}

}  // namespace drhen
