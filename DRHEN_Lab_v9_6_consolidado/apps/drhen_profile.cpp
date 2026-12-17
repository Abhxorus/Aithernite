#include "drhen/agent.hpp"
#include "drhen/network.hpp"
#include "drhen/topology.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t process_working_set_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        return 0;
    return static_cast<std::uint64_t>(pmc.WorkingSetSize);
#else
    std::ifstream statm("/proc/self/statm");
    std::uint64_t total_pages = 0, resident_pages = 0;
    if (!(statm >> total_pages >> resident_pages)) return 0;
    (void)total_pages;
    return resident_pages * static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
#endif
}

std::uint64_t process_peak_working_set_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        return 0;
    return static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
#else
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        if (key == "VmHWM:") {
            std::uint64_t kb = 0;
            std::string unit;
            status >> kb >> unit;
            return kb * 1024ULL;
        }
        std::string rest;
        std::getline(status, rest);
    }
    return 0;
#endif
}

struct Distribution {
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
};

struct ActivityMetrics {
    std::uint64_t total_spikes = 0;
    std::uint64_t input_spikes = 0;
    std::uint64_t hidden_excitatory_spikes = 0;
    std::uint64_t hidden_inhibitory_spikes = 0;
    std::uint64_t output_spikes = 0;
    std::uint64_t synapse_delivery_visits = 0;
    std::uint64_t stdp_trace_visits = 0;
    double spikes_per_decision = 0.0;
    double synapse_visits_per_decision = 0.0;
    double stdp_trace_visits_per_decision = 0.0;
    bool topology_unchanged = false;
};

using SpikeSnapshot = std::vector<std::uint32_t>;

SpikeSnapshot snapshot_spike_totals(const drhen::Network& network) {
    const auto totals = network.spike_totals();
    return SpikeSnapshot(totals.begin(), totals.end());
}

ActivityMetrics measure_activity(const drhen::Network& network,
                                 const SpikeSnapshot& before,
                                 std::uint64_t decisions,
                                 bool plasticity_enabled,
                                 bool topology_unchanged) {
    ActivityMetrics result;
    result.topology_unchanged = topology_unchanged;
    const auto after = network.spike_totals();
    const auto& synapses = network.synapses();

    for (std::size_t neuron = 0; neuron < after.size(); ++neuron) {
        const std::uint64_t prior = neuron < before.size() ? before[neuron] : 0U;
        const std::uint64_t current = after[neuron];
        const std::uint64_t spikes = current >= prior ? current - prior : 0U;
        if (spikes == 0) continue;

        result.total_spikes += spikes;
        const auto role = network.role(static_cast<std::uint32_t>(neuron));
        const auto layer = network.layer(static_cast<std::uint32_t>(neuron));
        if (layer == drhen::Layer::Input) {
            result.input_spikes += spikes;
        } else if (layer == drhen::Layer::Hidden && role == drhen::Role::Excitatory) {
            result.hidden_excitatory_spikes += spikes;
        } else if (layer == drhen::Layer::Hidden && role == drhen::Role::Inhibitory) {
            result.hidden_inhibitory_spikes += spikes;
        } else if (layer == drhen::Layer::Output) {
            result.output_spikes += spikes;
        }

        std::uint64_t outgoing_visits_per_spike = 0;
        std::uint64_t plastic_out = 0;
        for (const std::uint32_t sid : network.outgoing(static_cast<std::uint32_t>(neuron))) {
            if (sid < synapses.size() && synapses[sid].alive != 0) {
                ++outgoing_visits_per_spike;
                if (synapses[sid].plastic != 0) ++plastic_out;
            }
        }
        result.synapse_delivery_visits += spikes * outgoing_visits_per_spike;

        if (plasticity_enabled) {
            std::uint64_t plastic_in = 0;
            for (const std::uint32_t sid : network.incoming(static_cast<std::uint32_t>(neuron))) {
                if (sid < synapses.size() && synapses[sid].alive != 0 && synapses[sid].plastic != 0) {
                    ++plastic_in;
                }
            }
            // En Network::tick, un spike postsináptico recorre las entradas
            // plásticas y un spike presináptico recorre las salidas plásticas.
            result.stdp_trace_visits += spikes * (plastic_in + plastic_out);
        }
    }

    if (decisions > 0) {
        result.spikes_per_decision = static_cast<double>(result.total_spikes) / static_cast<double>(decisions);
        result.synapse_visits_per_decision = static_cast<double>(result.synapse_delivery_visits) / static_cast<double>(decisions);
        result.stdp_trace_visits_per_decision = static_cast<double>(result.stdp_trace_visits) / static_cast<double>(decisions);
    }
    return result;
}

Distribution summarize(std::vector<double> values) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    auto percentile = [&](double p) {
        const auto raw = static_cast<std::size_t>(std::ceil(p * static_cast<double>(values.size())));
        const auto index = std::clamp<std::size_t>(raw == 0 ? 0 : raw - 1, 0, values.size() - 1);
        return values[index];
    };
    return {sum / static_cast<double>(values.size()), percentile(0.50), percentile(0.95), percentile(0.99),
            values.front(), values.back()};
}

struct AgentBenchmark {
    std::uint64_t decisions = 0;
    std::uint64_t warmup_decisions = 100;
    std::uint64_t seed = 20261110;
    std::uint32_t window_ticks = 40;
    std::uint32_t input_count = 8;
    std::uint32_t output_actions = 4;
    std::uint32_t group_size = 5;
    double max_rate = 0.25;
    double baseline_rate = 0.05;
    bool normalize_dopamine = true;
    bool action_specific_credit = true;
    bool clear_eligibility_after_reward = false;
    std::uint32_t evolution_policy = 0;
    bool structural_enabled = false;
    std::uint64_t inference_synapses = 0;
    std::uint64_t training_neurons_start = 0;
    std::uint64_t training_neurons_end = 0;
    std::uint64_t neurons_born_during_training = 0;
    std::uint64_t neurons_pruned_during_training = 0;
    std::uint64_t training_synapses_start = 0;
    std::uint64_t training_synapses_end = 0;
    std::uint64_t grown_during_training = 0;
    std::uint64_t pruned_during_training = 0;
    std::array<std::uint64_t, 4> inference_actions{};
    std::array<std::uint64_t, 4> training_actions{};
    Distribution inference_us;
    Distribution training_act_us;
    Distribution reward_us;
    Distribution profiler_accounting_us;
    Distribution training_total_us;
    ActivityMetrics inference_activity;
    ActivityMetrics training_activity;
};

std::vector<float> benchmark_observation(std::uint64_t decision, std::uint32_t input_count) {
    // Ocho patrones sensoriales deterministas, uno por entrada. La codificación
    // de spikes continúa siendo la del Agent, con su RNG y max_rate habituales.
    std::vector<float> observation(input_count, 0.0F);
    if (input_count > 0) observation[static_cast<std::size_t>(decision % input_count)] = 1.0F;
    return observation;
}

void add_activity(ActivityMetrics& target, const ActivityMetrics& sample) {
    target.total_spikes += sample.total_spikes;
    target.input_spikes += sample.input_spikes;
    target.hidden_excitatory_spikes += sample.hidden_excitatory_spikes;
    target.hidden_inhibitory_spikes += sample.hidden_inhibitory_spikes;
    target.output_spikes += sample.output_spikes;
    target.synapse_delivery_visits += sample.synapse_delivery_visits;
    target.stdp_trace_visits += sample.stdp_trace_visits;
    target.topology_unchanged = target.topology_unchanged && sample.topology_unchanged;
}

void finalize_activity(ActivityMetrics& metrics, std::uint64_t decisions) {
    if (decisions == 0) return;
    const double denominator = static_cast<double>(decisions);
    metrics.spikes_per_decision = static_cast<double>(metrics.total_spikes) / denominator;
    metrics.synapse_visits_per_decision = static_cast<double>(metrics.synapse_delivery_visits) / denominator;
    metrics.stdp_trace_visits_per_decision = static_cast<double>(metrics.stdp_trace_visits) / denominator;
}

AgentBenchmark run_agent_benchmark(const std::filesystem::path& model, std::uint64_t decisions) {
    if (decisions == 0) throw std::invalid_argument("--agent-decisions debe ser mayor que cero");

    constexpr std::uint64_t kSeed = 20261110;
    constexpr std::uint64_t kWarmup = 100;

    drhen::Network topology_network = drhen::Network::load(model);
    const drhen::TopologySpec topology = drhen::infer_skill_topology(topology_network);
    drhen::AgentConfig cfg;
    cfg.params = topology_network.params();
    cfg.topology = topology;

    AgentBenchmark result;
    result.decisions = decisions;
    result.warmup_decisions = kWarmup;
    result.seed = kSeed;
    result.window_ticks = static_cast<std::uint32_t>(cfg.window_ticks);
    result.input_count = static_cast<std::uint32_t>(topology.n_inputs);
    result.output_actions = static_cast<std::uint32_t>(topology.n_actions);
    result.group_size = static_cast<std::uint32_t>(topology.group_size);
    result.max_rate = cfg.max_rate;
    result.baseline_rate = cfg.baseline_rate;
    result.normalize_dopamine = cfg.normalize_dopamine;
    result.action_specific_credit = cfg.action_specific_credit;
    result.clear_eligibility_after_reward = cfg.clear_eligibility_after_reward;
    result.evolution_policy = topology_network.evolution_config().policy;
    result.structural_enabled = cfg.params.structural != 0;
    result.inference_synapses = topology_network.synapse_count();

    // Una única trayectoria de entrenamiento sirve como estado canónico.
    // En cada decisión se hacen dos copias idénticas de ese estado: una se
    // mide congelada y otra con plasticidad. Así cada pareja comienza desde
    // exactamente los mismos pesos, potenciales, trazas y estados RNG.
    drhen::Agent training_path(cfg, drhen::Network::load(model), kSeed);
    training_path.set_learning(true);
    for (std::uint64_t i = 0; i < kWarmup; ++i) {
        const auto observation = benchmark_observation(i, result.input_count);
        const float reward = (i % 4U == 0U) ? 1.0F : -0.25F;
        (void)training_path.act(observation);
        training_path.reward(reward);
    }

    result.training_synapses_start = training_path.network().synapse_count();
    const auto grown_before = training_path.network().grown_total();
    const auto pruned_before = training_path.network().pruned_total();
    result.training_neurons_start = training_path.network().active_neuron_count();
    const auto neurons_born_before = training_path.network().neurogenesis_total();
    const auto neurons_pruned_before = training_path.network().neurons_pruned_total();

    // Copy assignment reuses buffers where possible. Copy/restore happens
    // outside timed regions: this measures act/reward latency, not snapshot cost.
    drhen::Agent inference_trial = training_path;
    drhen::Agent training_trial = training_path;

    std::vector<double> inference_samples;
    std::vector<double> training_act_samples;
    std::vector<double> reward_samples;
    std::vector<double> profiler_accounting_samples;
    std::vector<double> training_total_samples;
    inference_samples.reserve(static_cast<std::size_t>(decisions));
    training_act_samples.reserve(static_cast<std::size_t>(decisions));
    reward_samples.reserve(static_cast<std::size_t>(decisions));
    profiler_accounting_samples.reserve(static_cast<std::size_t>(decisions));
    training_total_samples.reserve(static_cast<std::size_t>(decisions));
    result.inference_activity.topology_unchanged = true;
    result.training_activity.topology_unchanged = true;

    for (std::uint64_t i = 0; i < decisions; ++i) {
        // Rebase both trials on the exact same current training-path state.
        inference_trial = training_path;
        training_trial = training_path;
        inference_trial.set_learning(false);
        training_trial.set_learning(true);

        const auto observation = benchmark_observation(i + kWarmup, result.input_count);
        const float reward = (i % 4U == 0U) ? 1.0F : -0.25F;
        const SpikeSnapshot inference_before = snapshot_spike_totals(inference_trial.network());
        const SpikeSnapshot training_before = snapshot_spike_totals(training_trial.network());

        int inference_action = -1;
        int training_action = -1;
        double inference_elapsed_us = 0.0;
        double training_act_elapsed_us = 0.0;
        double reward_elapsed_us = 0.0;
        double profiler_accounting_elapsed_us = 0.0;
        double training_total_elapsed_us = 0.0;

        auto measure_inference = [&]() {
            const auto start = Clock::now();
            inference_action = inference_trial.act(observation);
            const auto end = Clock::now();
            inference_elapsed_us = std::chrono::duration<double, std::micro>(end - start).count();
            add_activity(result.inference_activity,
                         measure_activity(inference_trial.network(), inference_before, 1, false, true));
        };
        auto measure_training = [&]() {
            const auto act_start = Clock::now();
            training_action = training_trial.act(observation);
            const auto act_end = Clock::now();
            training_act_elapsed_us = std::chrono::duration<double, std::micro>(act_end - act_start).count();

            // Este recorrido de telemetría se mide aparte. No debe contaminar
            // la latencia combinada de Agent::act + Agent::reward.
            const auto accounting_start = Clock::now();
            add_activity(result.training_activity,
                         measure_activity(training_trial.network(), training_before, 1, true, true));
            const auto accounting_end = Clock::now();
            profiler_accounting_elapsed_us =
                std::chrono::duration<double, std::micro>(accounting_end - accounting_start).count();

            const auto reward_start = Clock::now();
            training_trial.reward(reward);
            const auto reward_end = Clock::now();
            reward_elapsed_us = std::chrono::duration<double, std::micro>(reward_end - reward_start).count();

            // Suma los intervalos de trabajo del agente y excluye la telemetría
            // que el perfilador ejecuta entre act y reward.
            training_total_elapsed_us = training_act_elapsed_us + reward_elapsed_us;
        };

        // Alternate order. Both trials are independent copies, so whichever
        // runs first cannot mutate the other trial's state.
        if ((i & 1U) == 0U) {
            measure_inference();
            measure_training();
        } else {
            measure_training();
            measure_inference();
        }

        inference_samples.push_back(inference_elapsed_us);
        training_act_samples.push_back(training_act_elapsed_us);
        reward_samples.push_back(reward_elapsed_us);
        profiler_accounting_samples.push_back(profiler_accounting_elapsed_us);
        training_total_samples.push_back(training_total_elapsed_us);
        if (inference_action >= 0 && inference_action < static_cast<int>(result.inference_actions.size()))
            ++result.inference_actions[static_cast<std::size_t>(inference_action)];
        if (training_action >= 0 && training_action < static_cast<int>(result.training_actions.size()))
            ++result.training_actions[static_cast<std::size_t>(training_action)];

        // Advance only the canonical learning trajectory. The next pair will
        // compare frozen-vs-learning from this newly learned checkpoint.
        training_path = training_trial;
    }

    result.inference_us = summarize(std::move(inference_samples));
    result.training_act_us = summarize(std::move(training_act_samples));
    result.reward_us = summarize(std::move(reward_samples));
    result.profiler_accounting_us = summarize(std::move(profiler_accounting_samples));
    result.training_total_us = summarize(std::move(training_total_samples));
    finalize_activity(result.inference_activity, decisions);
    finalize_activity(result.training_activity, decisions);

    result.training_neurons_end = training_path.network().active_neuron_count();
    result.neurons_born_during_training = training_path.network().neurogenesis_total() - neurons_born_before;
    result.neurons_pruned_during_training = training_path.network().neurons_pruned_total() - neurons_pruned_before;
    result.training_synapses_end = training_path.network().synapse_count();
    result.grown_during_training = training_path.network().grown_total() - grown_before;
    result.pruned_during_training = training_path.network().pruned_total() - pruned_before;
    const bool topology_unchanged =
        result.training_neurons_start == result.training_neurons_end &&
        result.training_synapses_start == result.training_synapses_end &&
        result.neurons_born_during_training == 0 && result.neurons_pruned_during_training == 0 &&
        result.grown_during_training == 0 && result.pruned_during_training == 0;
    result.inference_activity.topology_unchanged = topology_unchanged;
    result.training_activity.topology_unchanged = topology_unchanged;
    return result;
}

void write_report(const std::filesystem::path& out, const std::filesystem::path& model,
                  const drhen::Network& net, std::uint64_t file_bytes,
                  std::uint64_t rss_before, std::uint64_t rss_after_load,
                  std::uint64_t rss_after_benchmarks, std::uint64_t peak_rss,
                  std::uint64_t ticks, double elapsed_seconds,
                  const std::optional<AgentBenchmark>& agent_bench) {
    std::filesystem::create_directories(out);
    const auto m = net.memory_breakdown();
    const double ns_per_tick = ticks ? elapsed_seconds * 1.0e9 / static_cast<double>(ticks) : 0.0;
    const auto csv = out / "resource_profile.csv";
    std::ofstream c(csv, std::ios::binary);
    if (!c) throw std::runtime_error("No se pudo crear resource_profile.csv");
    c << "metric,value,unit,measurement\n"
      << "model_file_bytes," << file_bytes << ",bytes,exact_file_size\n"
      << "network_reserved_bytes," << m.total_reserved_bytes << ",bytes,capacity_based_estimate\n"
      << "neuron_storage_bytes," << m.neuron_storage_bytes << ",bytes,capacity_based_estimate\n"
      << "synapse_storage_bytes," << m.synapse_storage_bytes << ",bytes,capacity_based_estimate\n"
      << "adjacency_storage_bytes," << m.adjacency_storage_bytes << ",bytes,capacity_based_estimate\n"
      << "structural_history_bytes," << m.structural_history_bytes << ",bytes,capacity_based_estimate\n"
      << "plasticity_auxiliary_bytes," << m.plasticity_auxiliary_bytes << ",bytes,capacity_based_estimate\n"
      << "rng_and_parameters_bytes," << m.rng_and_parameters_bytes << ",bytes,sizeof_based_estimate\n"
      << "process_working_set_before_bytes," << rss_before << ",bytes,os_process_metric\n"
      << "process_working_set_after_load_bytes," << rss_after_load << ",bytes,os_process_metric\n"
      << "process_working_set_after_benchmarks_bytes," << rss_after_benchmarks << ",bytes,os_process_metric\n"
      << "process_peak_working_set_bytes," << peak_rss << ",bytes,os_process_metric\n"
      << "neuron_count," << net.active_neuron_count() << ",count,network\n"
      << "synapse_count," << net.synapse_count() << ",count,network\n"
      << "benchmark_ticks," << ticks << ",count,measured\n"
      << std::setprecision(12) << "benchmark_elapsed_seconds," << elapsed_seconds << ",seconds,steady_clock\n"
      << "benchmark_ns_per_tick," << ns_per_tick << ",nanoseconds,steady_clock\n";

    if (agent_bench) {
        const auto& a = *agent_bench;
        auto csv_dist = [&](const std::string& prefix, const Distribution& d) {
            c << prefix << "_mean," << d.mean << ",microseconds,steady_clock\n"
              << prefix << "_median," << d.median << ",microseconds,steady_clock\n"
              << prefix << "_p95," << d.p95 << ",microseconds,steady_clock\n"
              << prefix << "_p99," << d.p99 << ",microseconds,steady_clock\n"
              << prefix << "_min," << d.minimum << ",microseconds,steady_clock\n"
              << prefix << "_max," << d.maximum << ",microseconds,steady_clock\n";
        };
        auto csv_activity = [&](const std::string& prefix, const ActivityMetrics& m) {
            c << prefix << "_total_spikes," << m.total_spikes << ",count,spike_totals_delta\n"
              << prefix << "_input_spikes," << m.input_spikes << ",count,spike_totals_delta\n"
              << prefix << "_hidden_excitatory_spikes," << m.hidden_excitatory_spikes << ",count,spike_totals_delta\n"
              << prefix << "_hidden_inhibitory_spikes," << m.hidden_inhibitory_spikes << ",count,spike_totals_delta\n"
              << prefix << "_output_spikes," << m.output_spikes << ",count,spike_totals_delta\n"
              << prefix << "_spikes_per_decision," << m.spikes_per_decision << ",count_per_decision,derived\n"
              << prefix << "_synapse_delivery_visits," << m.synapse_delivery_visits << ",count,derived_from_spikes_and_out_degree\n"
              << prefix << "_synapse_visits_per_decision," << m.synapse_visits_per_decision << ",count_per_decision,derived\n"
              << prefix << "_stdp_trace_visits," << m.stdp_trace_visits << ",count,derived_from_spikes_and_plastic_degree\n"
              << prefix << "_stdp_trace_visits_per_decision," << m.stdp_trace_visits_per_decision << ",count_per_decision,derived\n"
              << prefix << "_topology_unchanged," << (m.topology_unchanged ? 1 : 0) << ",boolean,training_measurement_window\n";
        };
        c << "agent_benchmark_decisions," << a.decisions << ",count,measured\n"
          << "agent_benchmark_warmup_decisions," << a.warmup_decisions << ",count,measured\n"
          << "agent_window_ticks," << a.window_ticks << ",ticks,agent_config_assumption\n"
          << "agent_input_count," << a.input_count << ",count,inferred_skill_topology\n"
          << "agent_output_actions," << a.output_actions << ",count,inferred_skill_topology\n"
          << "agent_group_size," << a.group_size << ",neurons_per_action,inferred_skill_topology\n"
          << "agent_max_rate," << a.max_rate << ",ratio,agent_config_default\n"
          << "agent_baseline_rate," << a.baseline_rate << ",ratio,agent_config_default\n"
          << "agent_normalize_dopamine," << (a.normalize_dopamine ? 1 : 0) << ",boolean,agent_config_default\n"
          << "agent_action_specific_credit," << (a.action_specific_credit ? 1 : 0) << ",boolean,agent_config_default\n"
          << "agent_clear_eligibility_after_reward," << (a.clear_eligibility_after_reward ? 1 : 0) << ",boolean,agent_config_default\n"
          << "agent_evolution_policy," << a.evolution_policy << ",bitmask,loaded_network\n"
          << "agent_structural_enabled," << (a.structural_enabled ? 1 : 0) << ",boolean,loaded_network_params\n"
          << "agent_inference_synapses," << a.inference_synapses << ",count,loaded_network\n"
          << "agent_training_neurons_start," << a.training_neurons_start << ",count,training_after_warmup\n"
          << "agent_training_neurons_end," << a.training_neurons_end << ",count,training_after_measurement\n"
          << "agent_neurons_born," << a.neurons_born_during_training << ",count,training_measurement_window\n"
          << "agent_neurons_pruned," << a.neurons_pruned_during_training << ",count,training_measurement_window\n"
          << "agent_training_synapses_start," << a.training_synapses_start << ",count,training_after_warmup\n"
          << "agent_training_synapses_end," << a.training_synapses_end << ",count,training_after_measurement\n"
          << "agent_synapses_grown," << a.grown_during_training << ",count,training_measurement_window\n"
          << "agent_synapses_pruned," << a.pruned_during_training << ",count,training_measurement_window\n";
        csv_dist("agent_inference_us", a.inference_us);
        csv_dist("agent_training_act_us", a.training_act_us);
        csv_dist("agent_reward_update_us", a.reward_us);
        csv_dist("agent_profiler_activity_accounting_us", a.profiler_accounting_us);
        csv_dist("agent_training_total_us", a.training_total_us);
        csv_activity("agent_inference_activity", a.inference_activity);
        csv_activity("agent_training_activity", a.training_activity);
    }
    c.close();

    const auto json = out / "resource_profile.json";
    std::ofstream j(json, std::ios::binary);
    if (!j) throw std::runtime_error("No se pudo crear resource_profile.json");
    j << "{\n  \"schema\": \"drhen.resource_profile.v5\",\n"
      << "  \"model_file\": \"" << model.filename().string() << "\",\n"
      << "  \"model_file_bytes\": " << file_bytes << ",\n"
      << "  \"network_reserved_bytes_estimate\": " << m.total_reserved_bytes << ",\n"
      << "  \"memory_breakdown_bytes_estimate\": {\n"
      << "    \"neurons\": " << m.neuron_storage_bytes << ",\n"
      << "    \"synapses\": " << m.synapse_storage_bytes << ",\n"
      << "    \"adjacency\": " << m.adjacency_storage_bytes << ",\n"
      << "    \"structural_history\": " << m.structural_history_bytes << ",\n"
      << "    \"plasticity_auxiliary\": " << m.plasticity_auxiliary_bytes << ",\n"
      << "    \"rng_and_parameters\": " << m.rng_and_parameters_bytes << "\n  },\n"
      << "  \"process_working_set_before_bytes\": " << rss_before << ",\n"
      << "  \"process_working_set_after_load_bytes\": " << rss_after_load << ",\n"
      << "  \"process_working_set_after_benchmarks_bytes\": " << rss_after_benchmarks << ",\n"
      << "  \"process_peak_working_set_bytes\": " << peak_rss << ",\n"
      << "  \"active_neurons\": " << net.active_neuron_count() << ",\n"
      << "  \"active_synapses\": " << net.synapse_count() << ",\n"
      << "  \"network_tick_benchmark\": {\n    \"ticks\": " << ticks << ",\n"
      << "    \"elapsed_seconds\": " << std::setprecision(12) << elapsed_seconds << ",\n"
      << "    \"nanoseconds_per_tick\": " << ns_per_tick << "\n  },\n";

    if (agent_bench) {
        const auto& a = *agent_bench;
        auto json_dist = [&](const char* name, const Distribution& d, bool comma) {
            j << "    \"" << name << "\": {\"mean_us\": " << d.mean
              << ", \"median_us\": " << d.median << ", \"p95_us\": " << d.p95
              << ", \"p99_us\": " << d.p99 << ", \"min_us\": " << d.minimum
              << ", \"max_us\": " << d.maximum << "}" << (comma ? ",\n" : "\n");
        };
        auto json_activity = [&](const char* name, const ActivityMetrics& m, bool comma) {
            j << "    \"" << name << "\": {"
              << "\"total_spikes\": " << m.total_spikes
              << ", \"input_spikes\": " << m.input_spikes
              << ", \"hidden_excitatory_spikes\": " << m.hidden_excitatory_spikes
              << ", \"hidden_inhibitory_spikes\": " << m.hidden_inhibitory_spikes
              << ", \"output_spikes\": " << m.output_spikes
              << ", \"spikes_per_decision\": " << m.spikes_per_decision
              << ", \"synapse_delivery_visits\": " << m.synapse_delivery_visits
              << ", \"synapse_visits_per_decision\": " << m.synapse_visits_per_decision
              << ", \"stdp_trace_visits\": " << m.stdp_trace_visits
              << ", \"stdp_trace_visits_per_decision\": " << m.stdp_trace_visits_per_decision
              << ", \"topology_unchanged\": " << (m.topology_unchanged ? "true" : "false")
              << "}" << (comma ? ",\n" : "\n");
        };
        j << "  \"agent_benchmark\": {\n"
          << "    \"decisions\": " << a.decisions << ",\n"
          << "    \"warmup_decisions\": " << a.warmup_decisions << ",\n"
          << "    \"seed\": " << a.seed << ",\n"
          << "    \"window_ticks\": " << a.window_ticks << ",\n"
          << "    \"input_count\": " << a.input_count << ",\n"
          << "    \"output_actions\": " << a.output_actions << ",\n"
          << "    \"group_size\": " << a.group_size << ",\n"
          << "    \"max_rate\": " << a.max_rate << ",\n"
          << "    \"baseline_rate\": " << a.baseline_rate << ",\n"
          << "    \"normalize_dopamine\": " << (a.normalize_dopamine ? "true" : "false") << ",\n"
          << "    \"action_specific_credit\": " << (a.action_specific_credit ? "true" : "false") << ",\n"
          << "    \"clear_eligibility_after_reward\": " << (a.clear_eligibility_after_reward ? "true" : "false") << ",\n"
          << "    \"evolution_policy\": " << a.evolution_policy << ",\n"
          << "    \"structural_enabled\": " << (a.structural_enabled ? "true" : "false") << ",\n"
          << "    \"config_provenance\": \"Network Params loaded from model; Skill Lab topology inferred; AgentConfig fields not serialized in DRHN are defaults\",\n"
          << "    \"warmup_method\": \"one canonical training trajectory receives shared warmup; each measured decision forks matched copies\",\n"
          << "    \"pairing_method\": \"for each decision, inference and training trials are copied from the same current training-path state, including neuron state, synaptic state, and RNG; only inference trial is frozen\",\n"
          << "    \"copy_overhead\": \"agent state copies/restores are outside timed regions and excluded from latency\",\n"
          << "    \"inference_semantics\": \"one-step frozen counterfactual at each training-path checkpoint; not a persistent frozen trajectory\",\n"
          << "    \"measurement_order\": \"inference and training alternate first position per decision\",\n"
          << "    \"training_total_method\": \"per-decision sum of separately timed Agent::act and Agent::reward; excludes profiler activity accounting\",\n"
          << "    \"observation_pattern\": \"deterministic cyclic one-hot over inferred inputs; Agent sensor spike RNG remains active\",\n"
          << "    \"reward_pattern\": \"1.0 every fourth measured decision; -0.25 otherwise\",\n"
          << "    \"inference_synapses\": " << a.inference_synapses << ",\n"
          << "    \"training_neurons_start_after_warmup\": " << a.training_neurons_start << ",\n"
          << "    \"training_neurons_end\": " << a.training_neurons_end << ",\n"
          << "    \"neurons_born_during_measurement\": " << a.neurons_born_during_training << ",\n"
          << "    \"neurons_pruned_during_measurement\": " << a.neurons_pruned_during_training << ",\n"
          << "    \"training_synapses_start_after_warmup\": " << a.training_synapses_start << ",\n"
          << "    \"training_synapses_end\": " << a.training_synapses_end << ",\n"
          << "    \"synapses_grown_during_measurement\": " << a.grown_during_training << ",\n"
          << "    \"synapses_pruned_during_measurement\": " << a.pruned_during_training << ",\n"
          << "    \"action_counts_inference\": [" << a.inference_actions[0] << ", " << a.inference_actions[1] << ", "
          << a.inference_actions[2] << ", " << a.inference_actions[3] << "],\n"
          << "    \"action_counts_training\": [" << a.training_actions[0] << ", " << a.training_actions[1] << ", "
          << a.training_actions[2] << ", " << a.training_actions[3] << "],\n";
        json_dist("inference", a.inference_us, true);
        json_dist("training_act_only", a.training_act_us, true);
        json_dist("reward_update_only", a.reward_us, true);
        json_dist("profiler_activity_accounting", a.profiler_accounting_us, true);
        json_dist("training_act_plus_reward", a.training_total_us, true);
        json_activity("inference_activity", a.inference_activity, true);
        json_activity("training_activity", a.training_activity, false);
        j << "  },\n";
    }

    j << "  \"measurement_notes\": [\n"
      << "    \"Network memory is estimated from container capacities and known payload sizes.\",\n"
      << "    \"Allocator metadata and fragmentation are not included in the internal breakdown.\",\n"
      << "    \"Process working set includes the executable, runtime and loaded dependencies.\",\n"
      << "    \"Network tick benchmark measures Network::tick with no external input spikes.\",\n"
      << "    \"Agent benchmark uses synthetic observations and inferred Skill Lab ports, not a GridWorld episode.\",\n"
      << "    \"Activity counts are derived from spike_totals deltas and current adjacency; synapse visit counts are exact when topology is unchanged during the measurement window.\",\n"
      << "    \"AgentConfig fields absent from DRHN serialization use documented defaults; results are not a reconstruction of an unknown original training config.\"\n  ]\n}\n";
    j.close();

    const auto md = out / "resource_profile.md";
    std::ofstream r(md, std::ios::binary);
    if (!r) throw std::runtime_error("No se pudo crear resource_profile.md");
    r << "# DRHEN Resource Profile v5\n\n"
      << "- Modelo: `" << model.filename().string() << "`\n"
      << "- Neuronas activas: " << net.active_neuron_count() << "\n"
      << "- Sinapsis activas: " << net.synapse_count() << "\n\n"
      << "| Recurso | Bytes | Tipo de medición |\n|---|---:|---|\n"
      << "| Archivo cerebral | " << file_bytes << " | Exacto |\n"
      << "| Network reservado | " << m.total_reserved_bytes << " | Estimación por capacidad |\n"
      << "| Neuronas | " << m.neuron_storage_bytes << " | Estimación por capacidad |\n"
      << "| Sinapsis | " << m.synapse_storage_bytes << " | Estimación por capacidad |\n"
      << "| Adyacencia | " << m.adjacency_storage_bytes << " | Estimación por capacidad |\n"
      << "| Historial estructural | " << m.structural_history_bytes << " | Estimación por capacidad |\n"
      << "| Auxiliares de plasticidad | " << m.plasticity_auxiliary_bytes << " | Estimación por capacidad |\n"
      << "| Working Set antes/después de carga | " << rss_before << " / " << rss_after_load << " | Sistema operativo |\n"
      << "| Working Set después de benchmarks | " << rss_after_benchmarks << " | Sistema operativo |\n"
      << "| Working Set máximo | " << peak_rss << " | Sistema operativo |\n\n"
      << "## Microbenchmark de Network\n\n"
      << "- Ticks: " << ticks << "\n- Tiempo: " << std::setprecision(6) << elapsed_seconds << " s\n"
      << "- Tiempo medio por tick: " << ns_per_tick << " ns\n\n"
      << "**Alcance:** mide `Network::tick` sin spikes externos. No equivale a latencia de decisión de `Agent::act`.\n\n";

    if (agent_bench) {
        const auto& a = *agent_bench;
        auto md_dist = [&](const char* label, const Distribution& d) {
            r << "| " << label << " | " << d.mean << " | " << d.median << " | " << d.p95 << " | " << d.p99 << " |\n";
        };
        r << "## Benchmark de Agent\n\n"
          << "- Decisiones medidas: " << a.decisions << " por modo\n"
          << "- Calentamiento: " << a.warmup_decisions << " decisiones con plasticidad activa en una trayectoria canónica (fuera del tiempo medido)\n"
          << "- Ventana: " << a.window_ticks << " ticks/decisión\n"
          << "- Entradas/salidas: " << a.input_count << " / " << a.output_actions << " acciones, grupos de " << a.group_size << " neuronas\n"
          << "- `max_rate`: " << a.max_rate << "; `baseline_rate`: " << a.baseline_rate << "\n"
          << "- Dopamina normalizada: " << (a.normalize_dopamine ? "sí" : "no") << "; crédito específico por acción: " << (a.action_specific_credit ? "sí" : "no") << "\n"
          << "- Política de evolución (bitmask): " << a.evolution_policy << "\n"
          << "- Plasticidad estructural habilitada en el modelo: " << (a.structural_enabled ? "sí" : "no") << "\n"
          << "- Configuración: parámetros `Network` cargados del `.bin`; puertos inferidos; campos de `AgentConfig` no serializados usan valores predeterminados.\n"
          << "- Estímulos: patrones one-hot cíclicos sintéticos; el RNG de codificación sensorial sigue activo.\n"
          << "- Recompensa de entrenamiento: +1.0 cada cuarta decisión y -0.25 en las demás.\n\n"
          << "- Comparación emparejada: antes de cada decisión medida se clonan dos agentes desde el mismo estado canónico; uno se congela y el otro aprende.\n"
          << "- Las copias/restauraciones quedan fuera de los intervalos cronometrados. La inferencia es una medición contrafactual de un paso en cada checkpoint de la trayectoria de aprendizaje, no una trayectoria congelada persistente.\n"
          << "- Orden de medición: inferencia y entrenamiento alternan qué modo se ejecuta primero en cada decisión.\n"
          << "- El tiempo combinado es la suma de los intervalos cronometrados de `act` y `reward`; excluye el recorrido de telemetría del perfilador.\n\n"
          << "| Etapa | Media (µs) | Mediana (µs) | p95 (µs) | p99 (µs) |\n|---|---:|---:|---:|---:|\n";
        md_dist("Inferencia: Agent::act con aprendizaje congelado", a.inference_us);
        md_dist("Entrenamiento: Agent::act con plasticidad", a.training_act_us);
        md_dist("Actualización: Agent::reward", a.reward_us);
        md_dist("Telemetría del perfilador (fuera del coste del agente)", a.profiler_accounting_us);
        md_dist("Entrenamiento total: act + reward (sin telemetría)", a.training_total_us);
        r << "\n- Neuronas activas al inicio/final: " << a.training_neurons_start << " / " << a.training_neurons_end << "\n"
          << "- Neuronas nacidas/podadas durante la medición: " << a.neurons_born_during_training << " / " << a.neurons_pruned_during_training << "\n"
          << "- Sinapsis al inicio de medición de entrenamiento: " << a.training_synapses_start << "\n"
          << "- Sinapsis al final: " << a.training_synapses_end << "\n"
          << "- Sinapsis creadas durante la medición: " << a.grown_during_training << "\n"
          << "- Sinapsis podadas durante la medición: " << a.pruned_during_training << "\n"
          << "- Distribución de acciones (inferencia): [" << a.inference_actions[0] << ", " << a.inference_actions[1]
          << ", " << a.inference_actions[2] << ", " << a.inference_actions[3] << "]\n"
          << "- Distribución de acciones (entrenamiento): [" << a.training_actions[0] << ", " << a.training_actions[1]
          << ", " << a.training_actions[2] << ", " << a.training_actions[3] << "]\n\n"
          << "### Actividad durante las decisiones\n\n"
          << "| Métrica | Inferencia | Entrenamiento |\n|---|---:|---:|\n"
          << "| Spikes por decisión | " << a.inference_activity.spikes_per_decision << " | " << a.training_activity.spikes_per_decision << " |\n"
          << "| Spikes totales | " << a.inference_activity.total_spikes << " | " << a.training_activity.total_spikes << " |\n"
          << "| Spikes de entrada | " << a.inference_activity.input_spikes << " | " << a.training_activity.input_spikes << " |\n"
          << "| Spikes ocultas excitatorias | " << a.inference_activity.hidden_excitatory_spikes << " | " << a.training_activity.hidden_excitatory_spikes << " |\n"
          << "| Spikes ocultas inhibitorias | " << a.inference_activity.hidden_inhibitory_spikes << " | " << a.training_activity.hidden_inhibitory_spikes << " |\n"
          << "| Spikes de salida | " << a.inference_activity.output_spikes << " | " << a.training_activity.output_spikes << " |\n"
          << "| Visitas a sinapsis por decisión | " << a.inference_activity.synapse_visits_per_decision << " | " << a.training_activity.synapse_visits_per_decision << " |\n"
          << "| Visitas estimadas a trazas STDP por decisión | " << a.inference_activity.stdp_trace_visits_per_decision << " | " << a.training_activity.stdp_trace_visits_per_decision << " |\n\n"
          << "**Nota:** las visitas a sinapsis se derivan de los spikes y el grado de salida actual. Son exactas si la topología no cambia durante la ventana medida. Las actualizaciones STDP contabilizan los recorridos de sinapsis plásticas entrantes y salientes.\n\n"
          << "**Interpretación:** el benchmark separa coste de decisión, actualización de recompensa, coste combinado del agente y coste de telemetría. El coste combinado excluye el trabajo de inspección del perfilador. No simula movimiento, colisiones ni cierre de episodios de GridWorld.\n\n";
    }

    r << "## Limitaciones de memoria\n\n"
      << "La memoria interna es una estimación basada en capacidades de contenedores. No incluye metadata del asignador ni fragmentación. "
      << "El Working Set incluye el ejecutable, runtime y dependencias cargadas.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Uso: drhen_profile <modelo.bin> [--ticks N] [--agent-decisions N] [--out carpeta]\n";
            return 2;
        }
        const std::filesystem::path model = argv[1];
        std::uint64_t ticks = 20000;
        std::uint64_t agent_decisions = 0;
        std::filesystem::path out = "reports/resource_profile";
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--ticks" && i + 1 < argc) ticks = std::stoull(argv[++i]);
            else if (arg == "--agent-decisions" && i + 1 < argc) agent_decisions = std::stoull(argv[++i]);
            else if (arg == "--out" && i + 1 < argc) out = argv[++i];
            else throw std::invalid_argument("Argumento desconocido o incompleto: " + arg);
        }
        if (!std::filesystem::exists(model)) throw std::runtime_error("No existe el modelo: " + model.string());
        if (ticks == 0) throw std::invalid_argument("--ticks debe ser mayor que cero");

        const auto file_bytes = std::filesystem::file_size(model);
        const auto rss_before = process_working_set_bytes();
        drhen::Network net = drhen::Network::load(model);
        const auto rss_after = process_working_set_bytes();
        const std::vector<std::uint32_t> no_input;
        for (int i = 0; i < 1000; ++i) net.tick(no_input, false); // calentamiento
        const auto start = Clock::now();
        for (std::uint64_t i = 0; i < ticks; ++i) net.tick(no_input, false);
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();

        std::optional<AgentBenchmark> agent_bench;
        if (agent_decisions > 0) agent_bench = run_agent_benchmark(model, agent_decisions);
        const auto rss_after_benchmarks = process_working_set_bytes();
        const auto peak_rss = process_peak_working_set_bytes();
        write_report(out, model, net, file_bytes, rss_before, rss_after, rss_after_benchmarks, peak_rss,
                     ticks, elapsed, agent_bench);

        const auto m = net.memory_breakdown();
        std::cout << "Perfil guardado en: " << out.string() << "\n"
                  << "Archivo: " << file_bytes << " bytes | Network reservado (estimado): " << m.total_reserved_bytes
                  << " bytes | Working Set: " << rss_after << " bytes\n"
                  << "Benchmark Network::tick: " << (elapsed * 1.0e9 / static_cast<double>(ticks)) << " ns/tick\n";
        if (agent_bench) {
            std::cout << "Agent::act inferencia: " << agent_bench->inference_us.mean << " us/decision (media)\n"
                      << "Agent entrenamiento act+reward: " << agent_bench->training_total_us.mean
                      << " us/decision (media)\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
