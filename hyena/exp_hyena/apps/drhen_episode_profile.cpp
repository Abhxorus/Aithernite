#include "drhen/agent.hpp"
#include "drhen/network.hpp"
#include "drhen/skill_world.hpp"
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
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
        return 0;
    return static_cast<std::uint64_t>(counters.WorkingSetSize);
#else
    std::ifstream statm("/proc/self/statm");
    std::uint64_t total_pages = 0, resident_pages = 0;
    if (!(statm >> total_pages >> resident_pages)) return 0;
    (void)total_pages;
    return resident_pages * static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
#endif
}

struct Options {
    std::filesystem::path model;
    std::filesystem::path output = "reports/skill_episode_profile";
    drhen::SkillTask task = drhen::SkillTask::Navigate;
    std::uint64_t episodes = 30;
    std::uint64_t seed = 20261111;
    int width = 8;
    int height = 8;
    int max_steps = 60;
};

struct Distribution {
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
};

struct Activity {
    std::uint64_t total_spikes = 0;
    std::uint64_t input_spikes = 0;
    std::uint64_t hidden_e_spikes = 0;
    std::uint64_t hidden_i_spikes = 0;
    std::uint64_t output_spikes = 0;
    std::uint64_t synapse_visits_estimate = 0;
    double spikes_per_decision = 0.0;
    double synapse_visits_per_decision = 0.0;
    bool topology_unchanged = true;
};

struct EpisodeRecord {
    std::string mode;
    std::uint64_t episode = 0;
    std::uint64_t world_seed = 0;
    bool success = false;
    bool hazard_hit = false;
    bool timeout = false;
    bool collected = false;
    std::uint64_t steps = 0;
    double total_reward = 0.0;
    double wall_ms = 0.0;
    double act_total_us = 0.0;
    double reward_total_us = 0.0;
    double env_step_total_us = 0.0;
    double record_episode_us = 0.0;
    Distribution act_us;
    Distribution reward_us;
    Distribution env_step_us;
    Activity activity;
    std::uint64_t neurons_start = 0;
    std::uint64_t neurons_end = 0;
    std::uint64_t synapses_start = 0;
    std::uint64_t synapses_end = 0;
    std::uint64_t neurons_born = 0;
    std::uint64_t neurons_pruned = 0;
    std::uint64_t synapses_grown = 0;
    std::uint64_t synapses_pruned = 0;
    std::uint64_t memory_reserved_end = 0;
};

struct DecisionRecord {
    std::string mode;
    std::uint64_t episode = 0;
    std::uint64_t step = 0;
    std::uint64_t world_seed = 0;
    int action = -1;
    double reward = 0.0;
    bool done = false;
    bool success = false;
    bool hazard_hit = false;
    bool timeout = false;
    double act_us = 0.0;
    double env_step_us = 0.0;
    double reward_update_us = 0.0;
};

struct ModeSummary {
    std::string mode;
    std::uint64_t episodes = 0;
    std::uint64_t successes = 0;
    std::uint64_t hazards = 0;
    std::uint64_t timeouts = 0;
    std::uint64_t collections = 0;
    std::uint64_t total_steps = 0;
    double total_reward = 0.0;
    double total_wall_ms = 0.0;
    double total_act_us = 0.0;
    double total_reward_us = 0.0;
    double total_env_step_us = 0.0;
    double total_record_episode_us = 0.0;
    std::uint64_t total_spikes = 0;
    std::uint64_t total_synapse_visits_estimate = 0;
    std::uint64_t neurons_born = 0;
    std::uint64_t neurons_pruned = 0;
    std::uint64_t synapses_grown = 0;
    std::uint64_t synapses_pruned = 0;
    Distribution episode_wall_ms;
    Distribution act_per_decision_us;
    Distribution reward_per_decision_us;
    Distribution env_step_us;
    std::uint64_t final_neurons = 0;
    std::uint64_t final_synapses = 0;
    std::uint64_t final_memory_reserved = 0;
};

Options parse(int argc, char** argv) {
    if (argc < 2) {
        throw std::invalid_argument(
            "Uso: drhen_episode_profile <modelo.bin> [--episodes N] [--task navigate|avoid|collect_return|moving_hazard] "
            "[--max-steps N] [--width N] [--height N] [--seed N] [--out carpeta]");
    }
    Options options;
    options.model = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Falta valor para ") + flag);
            return argv[++i];
        };
        if (arg == "--episodes") options.episodes = std::stoull(need_value("--episodes"));
        else if (arg == "--task") options.task = drhen::parse_skill_task(need_value("--task"));
        else if (arg == "--max-steps") options.max_steps = std::stoi(need_value("--max-steps"));
        else if (arg == "--width") options.width = std::stoi(need_value("--width"));
        else if (arg == "--height") options.height = std::stoi(need_value("--height"));
        else if (arg == "--seed") options.seed = std::stoull(need_value("--seed"));
        else if (arg == "--out") options.output = need_value("--out");
        else throw std::invalid_argument("Argumento desconocido: " + arg);
    }
    if (options.episodes == 0) throw std::invalid_argument("--episodes debe ser mayor que cero");
    if (options.width < 3 || options.height < 3 || options.max_steps < 1)
        throw std::invalid_argument("Dimensiones y max-steps deben ser válidos (mínimo 3x3 y 1 paso)");
    if (!std::filesystem::exists(options.model))
        throw std::runtime_error("No existe el modelo: " + options.model.string());
    return options;
}

Distribution summarize(std::vector<double> values) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    const auto percentile = [&](double p) {
        const auto raw = static_cast<std::size_t>(std::ceil(p * static_cast<double>(values.size())));
        const auto index = std::clamp<std::size_t>(raw == 0 ? 0 : raw - 1, 0, values.size() - 1);
        return values[index];
    };
    return {sum / static_cast<double>(values.size()), percentile(0.50), percentile(0.95), percentile(0.99),
            values.front(), values.back()};
}

std::vector<std::uint32_t> snapshot_spikes(const drhen::Network& network) {
    const auto totals = network.spike_totals();
    return {totals.begin(), totals.end()};
}

Activity measure_activity(const drhen::Network& network,
                          const std::vector<std::uint32_t>& before,
                          std::uint64_t decisions,
                          bool topology_unchanged) {
    Activity result;
    result.topology_unchanged = topology_unchanged;
    const auto after = network.spike_totals();
    const auto& synapses = network.synapses();
    const std::size_t count = std::min(after.size(), network.neuron_count());
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t prior = i < before.size() ? before[i] : 0U;
        const std::uint64_t current = after[i];
        const std::uint64_t delta = current >= prior ? current - prior : 0U;
        if (delta == 0) continue;
        result.total_spikes += delta;
        const auto id = static_cast<std::uint32_t>(i);
        const auto layer = network.layer(id);
        const auto role = network.role(id);
        if (layer == drhen::Layer::Input) result.input_spikes += delta;
        else if (layer == drhen::Layer::Hidden && role == drhen::Role::Excitatory) result.hidden_e_spikes += delta;
        else if (layer == drhen::Layer::Hidden && role == drhen::Role::Inhibitory) result.hidden_i_spikes += delta;
        else if (layer == drhen::Layer::Output) result.output_spikes += delta;

        std::uint64_t outgoing = 0;
        for (const auto sid : network.outgoing(id)) {
            if (sid < synapses.size() && synapses[sid].alive != 0) ++outgoing;
        }
        result.synapse_visits_estimate += delta * outgoing;
    }
    if (decisions > 0) {
        const double d = static_cast<double>(decisions);
        result.spikes_per_decision = static_cast<double>(result.total_spikes) / d;
        result.synapse_visits_per_decision = static_cast<double>(result.synapse_visits_estimate) / d;
    }
    return result;
}

std::uint64_t episode_seed(std::uint64_t base, std::uint64_t episode) {
    return base + episode * 104729ULL + 1ULL;
}

EpisodeRecord run_episode(drhen::Agent& agent,
                          const std::string& mode,
                          drhen::SkillTask task,
                          const drhen::SkillWorldConfig& world_config,
                          std::uint64_t episode,
                          std::uint64_t world_seed,
                          std::ofstream& decisions_csv) {
    drhen::SkillWorld world(task, world_config, world_seed);
    drhen::Network& network = agent.network();
    EpisodeRecord record;
    record.mode = mode;
    record.episode = episode;
    record.world_seed = world_seed;
    record.neurons_start = network.active_neuron_count();
    record.synapses_start = network.synapse_count();
    record.memory_reserved_end = network.memory_breakdown().total_reserved_bytes;
    const auto grown_before = network.grown_total();
    const auto pruned_before = network.pruned_total();
    const auto born_before = network.neurogenesis_total();
    const auto neuron_pruned_before = network.neurons_pruned_total();
    const auto spikes_before = snapshot_spikes(network);

    std::vector<double> act_samples;
    std::vector<double> reward_samples;
    std::vector<double> env_samples;
    act_samples.reserve(static_cast<std::size_t>(world_config.max_steps));
    reward_samples.reserve(static_cast<std::size_t>(world_config.max_steps));
    env_samples.reserve(static_cast<std::size_t>(world_config.max_steps));

    const auto episode_start = Clock::now();
    drhen::SkillStepResult last;
    std::uint64_t step_index = 0;
    do {
        const auto observation = world.observe();
        const auto act_start = Clock::now();
        const int action = agent.act(observation);
        const auto act_end = Clock::now();
        const double act_us = std::chrono::duration<double, std::micro>(act_end - act_start).count();
        act_samples.push_back(act_us);

        const auto env_start = Clock::now();
        last = world.step(action);
        const auto env_end = Clock::now();
        const double env_us = std::chrono::duration<double, std::micro>(env_end - env_start).count();
        env_samples.push_back(env_us);

        double reward_us = 0.0;
        if (agent.learning()) {
            const auto reward_start = Clock::now();
            agent.reward(last.reward);
            const auto reward_end = Clock::now();
            reward_us = std::chrono::duration<double, std::micro>(reward_end - reward_start).count();
            reward_samples.push_back(reward_us);
        }

        record.total_reward += last.reward;
        record.collected = record.collected || last.collected;
        decisions_csv << mode << ',' << episode << ',' << step_index << ',' << world_seed << ',' << action << ','
                      << std::setprecision(12) << last.reward << ',' << (last.done ? 1 : 0) << ','
                      << (last.success ? 1 : 0) << ',' << (last.hazard_hit ? 1 : 0) << ','
                      << (last.timeout ? 1 : 0) << ',' << act_us << ',' << env_us << ',' << reward_us << '\n';
        ++step_index;
    } while (!last.done);

    record.success = last.success;
    record.hazard_hit = last.hazard_hit;
    record.timeout = last.timeout;
    record.steps = static_cast<std::uint64_t>(world.steps());

    if (agent.learning()) {
        const auto result_start = Clock::now();
        network.record_episode_result(record.success);
        const auto result_end = Clock::now();
        record.record_episode_us = std::chrono::duration<double, std::micro>(result_end - result_start).count();
    }
    const auto episode_end = Clock::now();
    record.wall_ms = std::chrono::duration<double, std::milli>(episode_end - episode_start).count();
    record.act_total_us = std::accumulate(act_samples.begin(), act_samples.end(), 0.0);
    record.reward_total_us = std::accumulate(reward_samples.begin(), reward_samples.end(), 0.0);
    record.env_step_total_us = std::accumulate(env_samples.begin(), env_samples.end(), 0.0);
    record.act_us = summarize(std::move(act_samples));
    record.reward_us = summarize(std::move(reward_samples));
    record.env_step_us = summarize(std::move(env_samples));

    record.neurons_end = network.active_neuron_count();
    record.synapses_end = network.synapse_count();
    record.neurons_born = network.neurogenesis_total() - born_before;
    record.neurons_pruned = network.neurons_pruned_total() - neuron_pruned_before;
    record.synapses_grown = network.grown_total() - grown_before;
    record.synapses_pruned = network.pruned_total() - pruned_before;
    const bool topology_unchanged = record.neurons_start == record.neurons_end &&
        record.synapses_start == record.synapses_end && record.neurons_born == 0 &&
        record.neurons_pruned == 0 && record.synapses_grown == 0 && record.synapses_pruned == 0;
    record.activity = measure_activity(network, spikes_before, record.steps, topology_unchanged);
    record.memory_reserved_end = network.memory_breakdown().total_reserved_bytes;
    return record;
}

ModeSummary summarize_mode(const std::string& mode, const std::vector<EpisodeRecord>& episodes,
                           const drhen::Agent& agent) {
    ModeSummary summary;
    summary.mode = mode;
    std::vector<double> wall, act, reward, env;
    for (const auto& e : episodes) {
        ++summary.episodes;
        summary.successes += e.success ? 1U : 0U;
        summary.hazards += e.hazard_hit ? 1U : 0U;
        summary.timeouts += e.timeout ? 1U : 0U;
        summary.collections += e.collected ? 1U : 0U;
        summary.total_steps += e.steps;
        summary.total_reward += e.total_reward;
        summary.total_wall_ms += e.wall_ms;
        summary.total_act_us += e.act_total_us;
        summary.total_reward_us += e.reward_total_us;
        summary.total_env_step_us += e.env_step_total_us;
        summary.total_record_episode_us += e.record_episode_us;
        summary.total_spikes += e.activity.total_spikes;
        summary.total_synapse_visits_estimate += e.activity.synapse_visits_estimate;
        summary.neurons_born += e.neurons_born;
        summary.neurons_pruned += e.neurons_pruned;
        summary.synapses_grown += e.synapses_grown;
        summary.synapses_pruned += e.synapses_pruned;
        wall.push_back(e.wall_ms);
        if (e.steps > 0) {
            act.push_back(e.act_total_us / static_cast<double>(e.steps));
            if (e.reward_total_us > 0.0) reward.push_back(e.reward_total_us / static_cast<double>(e.steps));
            env.push_back(e.env_step_total_us / static_cast<double>(e.steps));
        }
    }
    summary.episode_wall_ms = summarize(std::move(wall));
    summary.act_per_decision_us = summarize(std::move(act));
    summary.reward_per_decision_us = summarize(std::move(reward));
    summary.env_step_us = summarize(std::move(env));
    // El promedio global se pondera por el número real de decisiones, no por episodio.
    if (summary.total_steps > 0) {
        const double steps = static_cast<double>(summary.total_steps);
        summary.act_per_decision_us.mean = summary.total_act_us / steps;
        summary.reward_per_decision_us.mean = summary.total_reward_us / steps;
        summary.env_step_us.mean = summary.total_env_step_us / steps;
    }
    summary.final_neurons = agent.network().active_neuron_count();
    summary.final_synapses = agent.network().synapse_count();
    summary.final_memory_reserved = agent.network().memory_breakdown().total_reserved_bytes;
    return summary;
}

void write_summary(const std::filesystem::path& out, const Options& options,
                   const std::filesystem::path& model, std::uint64_t model_bytes,
                   const drhen::Network& initial_network,
                   const ModeSummary& inference, const ModeSummary& training,
                   std::uint64_t rss_before, std::uint64_t rss_after_load, std::uint64_t rss_after) {
    const auto initial_memory = initial_network.memory_breakdown();
    const auto json_path = out / "skill_episode_summary.json";
    std::ofstream j(json_path, std::ios::binary);
    if (!j) throw std::runtime_error("No se pudo crear skill_episode_summary.json");
    auto json_mode = [&](const ModeSummary& m) {
        const double n = static_cast<double>(std::max<std::uint64_t>(m.episodes, 1));
        j << "    \"" << m.mode << "\": {\n"
          << "      \"episodes\": " << m.episodes << ",\n"
          << "      \"successes\": " << m.successes << ",\n"
          << "      \"success_rate\": " << static_cast<double>(m.successes) / n << ",\n"
          << "      \"hazards\": " << m.hazards << ",\n"
          << "      \"timeouts\": " << m.timeouts << ",\n"
          << "      \"collections\": " << m.collections << ",\n"
          << "      \"mean_steps\": " << static_cast<double>(m.total_steps) / n << ",\n"
          << "      \"mean_reward\": " << m.total_reward / n << ",\n"
          << "      \"total_wall_ms\": " << m.total_wall_ms << ",\n"
          << "      \"mean_episode_wall_ms\": " << m.episode_wall_ms.mean << ",\n"
          << "      \"mean_act_us_per_decision\": " << m.act_per_decision_us.mean << ",\n"
          << "      \"mean_reward_us_per_decision\": " << m.reward_per_decision_us.mean << ",\n"
          << "      \"mean_env_step_us\": " << m.env_step_us.mean << ",\n"
          << "      \"total_spikes\": " << m.total_spikes << ",\n"
          << "      \"total_synapse_visits_estimate\": " << m.total_synapse_visits_estimate << ",\n"
          << "      \"neurons_born\": " << m.neurons_born << ",\n"
          << "      \"neurons_pruned\": " << m.neurons_pruned << ",\n"
          << "      \"synapses_grown\": " << m.synapses_grown << ",\n"
          << "      \"synapses_pruned\": " << m.synapses_pruned << ",\n"
          << "      \"final_neurons\": " << m.final_neurons << ",\n"
          << "      \"final_synapses\": " << m.final_synapses << ",\n"
          << "      \"final_memory_reserved_bytes_estimate\": " << m.final_memory_reserved << "\n"
          << "    }";
    };
    j << "{\n  \"schema\": \"drhen.skill_episode_profile.v1\",\n"
      << "  \"model_file\": \"" << model.filename().string() << "\",\n"
      << "  \"model_file_bytes\": " << model_bytes << ",\n"
      << "  \"task\": \"" << drhen::skill_task_name(options.task) << "\",\n"
      << "  \"episodes_per_mode\": " << options.episodes << ",\n"
      << "  \"world\": {\"width\": " << options.width << ", \"height\": " << options.height
      << ", \"max_steps\": " << options.max_steps << "},\n"
      << "  \"seed_base\": " << options.seed << ",\n"
      << "  \"agent_config_note\": \"Network params loaded from model; topology inferred; non-serialized AgentConfig fields use defaults.\",\n"
      << "  \"memory\": {\"network_reserved_bytes_estimate_initial\": " << initial_memory.total_reserved_bytes
      << ", \"process_working_set_before_bytes\": " << rss_before
      << ", \"process_working_set_after_load_bytes\": " << rss_after_load
      << ", \"process_working_set_after_benchmarks_bytes\": " << rss_after << "},\n"
      << "  \"modes\": {\n";
    json_mode(inference);
    j << ",\n";
    json_mode(training);
    j << "\n  }\n}\n";
    j.close();

    const auto md_path = out / "summary.md";
    std::ofstream md(md_path, std::ios::binary);
    if (!md) throw std::runtime_error("No se pudo crear summary.md");
    const auto n_i = static_cast<double>(std::max<std::uint64_t>(inference.episodes, 1));
    const auto n_t = static_cast<double>(std::max<std::uint64_t>(training.episodes, 1));
    md << "# DRHEN Skill Episode Resource Profile v1\n\n"
       << "- Modelo: `" << model.filename().string() << "` (" << model_bytes << " bytes)\n"
       << "- Tarea: `" << drhen::skill_task_name(options.task) << "`\n"
       << "- Episodios por modo: " << options.episodes << "\n"
       << "- Mundo: " << options.width << "x" << options.height << ", máximo " << options.max_steps << " pasos\n"
       << "- Semilla base: " << options.seed << "\n"
       << "- Working Set antes de cargar / después de cargar / tras benchmarks: " << rss_before << " / " << rss_after_load << " / " << rss_after << " bytes.\n"
       << "- Memoria inicial estimada de Network: " << initial_memory.total_reserved_bytes << " bytes.\n"
       << "- Entradas/salidas: topología inferida del modelo; parámetros no serializados de AgentConfig usan valores predeterminados.\n\n"
       << "## Resultados por modo\n\n"
       << "| Métrica | Inferencia congelada | Entrenamiento continuo |\n"
       << "|---|---:|---:|\n"
       << "| Episodios | " << inference.episodes << " | " << training.episodes << " |\n"
       << "| Éxitos | " << inference.successes << " (" << 100.0 * inference.successes / n_i << "%) | "
       << training.successes << " (" << 100.0 * training.successes / n_t << "%) |\n"
       << "| Peligros | " << inference.hazards << " | " << training.hazards << " |\n"
       << "| Timeouts | " << inference.timeouts << " | " << training.timeouts << " |\n"
       << "| Colecciones | " << inference.collections << " | " << training.collections << " |\n"
       << "| Pasos medios/episodio | " << static_cast<double>(inference.total_steps) / n_i << " | "
       << static_cast<double>(training.total_steps) / n_t << " |\n"
       << "| Recompensa media/episodio | " << inference.total_reward / n_i << " | " << training.total_reward / n_t << " |\n"
       << "| Tiempo medio episodio (ms) | " << inference.episode_wall_ms.mean << " | " << training.episode_wall_ms.mean << " |\n"
       << "| Agent::act medio (µs/decisión) | " << inference.act_per_decision_us.mean << " | "
       << training.act_per_decision_us.mean << " |\n"
       << "| Agent::reward medio (µs/decisión) | N/A | " << training.reward_per_decision_us.mean << " |\n"
       << "| Paso del entorno medio (µs) | " << inference.env_step_us.mean << " | " << training.env_step_us.mean << " |\n"
       << "| Spikes totales | " << inference.total_spikes << " | " << training.total_spikes << " |\n"
       << "| Visitas sinápticas estimadas | " << inference.total_synapse_visits_estimate << " | "
       << training.total_synapse_visits_estimate << " |\n"
       << "| Neuronas nacidas/podadas | " << inference.neurons_born << "/" << inference.neurons_pruned << " | "
       << training.neurons_born << "/" << training.neurons_pruned << " |\n"
       << "| Sinapsis crecidas/podadas | " << inference.synapses_grown << "/" << inference.synapses_pruned << " | "
       << training.synapses_grown << "/" << training.synapses_pruned << " |\n"
       << "| Neuronas finales | " << inference.final_neurons << " | " << training.final_neurons << " |\n"
       << "| Sinapsis finales | " << inference.final_synapses << " | " << training.final_synapses << " |\n"
       << "| Memoria Network final estimada (bytes) | " << inference.final_memory_reserved << " | "
       << training.final_memory_reserved << " |\n\n"
       << "## Latencias por modo\n\n"
       << "Las distribuciones de latencia se resumen en `skill_episodes.csv` por episodio. Los eventos del entorno, recompensa y cierre de episodio se cronometran por separado.\n\n"
       << "## Interpretación y límites\n\n"
       << "- Inferencia es una trayectoria persistente con aprendizaje congelado; no se aplica recompensa ni se llama a record_episode_result.\n"
       << "- Entrenamiento es una trayectoria persistente que actualiza plasticidad y recibe la recompensa real de SkillWorld después de cada paso; al cerrar cada episodio se llama a record_episode_result.\n"
       << "- Ambos modos usan el mismo modelo inicial, semilla de agente y semillas de mundo emparejadas por episodio. Sus trayectorias divergen naturalmente cuando eligen acciones distintas.\n"
       << "- El tiempo de episodio incluye Agent::act, SkillWorld::step, Agent::reward (solo entrenamiento) y record_episode_result (solo entrenamiento).\n"
       << "- Visitas sinápticas son una estimación derivada de spikes y grado de salida final del episodio; si cambia la topología, el indicador topology_unchanged lo advierte.\n"
       << "- La memoria interna es una estimación por capacidad de contenedores; Working Set es una medición del proceso completo.\n"
       << "- No se miden energía eléctrica, instrucciones exactas de CPU ni memoria exclusiva del agente.\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        const auto file_bytes = std::filesystem::file_size(options.model);
        const auto rss_before = process_working_set_bytes();
        drhen::Network loaded = drhen::Network::load(options.model);
        const auto rss_after_load = process_working_set_bytes();
        const drhen::TopologySpec topology = drhen::infer_skill_topology(loaded);
        if (topology.n_inputs != drhen::SkillWorld::kObservations || topology.n_actions != drhen::SkillWorld::kActions) {
            throw std::runtime_error("El modelo no cumple el contrato SkillWorld: se requieren 8 entradas y 4 acciones.");
        }

        drhen::AgentConfig cfg;
        cfg.params = loaded.params();
        cfg.topology = topology;
        constexpr std::uint64_t kAgentSeedSalt = 0xD1B54A32D192ED03ULL;
        drhen::Agent inference_agent(cfg, drhen::Network(loaded), options.seed ^ kAgentSeedSalt);
        drhen::Agent training_agent(cfg, drhen::Network(loaded), options.seed ^ kAgentSeedSalt);
        inference_agent.set_learning(false);
        training_agent.set_learning(true);

        drhen::SkillWorldConfig world_cfg;
        world_cfg.width = options.width;
        world_cfg.height = options.height;
        world_cfg.max_steps = options.max_steps;

        if (std::filesystem::exists(options.output) && !std::filesystem::is_empty(options.output)) {
            throw std::runtime_error("La carpeta de salida ya contiene archivos; usa una carpeta nueva para conservar los informes anteriores: " + options.output.string());
        }
        std::filesystem::create_directories(options.output);
        std::ofstream episodes_csv(options.output / "skill_episodes.csv", std::ios::binary);
        if (!episodes_csv) throw std::runtime_error("No se pudo crear skill_episodes.csv");
        episodes_csv << "mode,episode,world_seed,success,hazard_hit,timeout,collected,steps,total_reward,wall_ms,"
                        "act_total_us,act_mean_us,act_median_us,act_p95_us,act_p99_us,reward_total_us,reward_mean_us,"
                        "env_step_total_us,env_step_mean_us,record_episode_us,total_spikes,spikes_per_decision,input_spikes,"
                        "hidden_e_spikes,hidden_i_spikes,output_spikes,synapse_visits_estimate,synapse_visits_per_decision,"
                        "topology_unchanged,neurons_start,neurons_end,synapses_start,synapses_end,neurons_born,neurons_pruned,"
                        "synapses_grown,synapses_pruned,memory_reserved_end_bytes\n";
        std::ofstream decisions_csv(options.output / "skill_decisions.csv", std::ios::binary);
        if (!decisions_csv) throw std::runtime_error("No se pudo crear skill_decisions.csv");
        decisions_csv << "mode,episode,step,world_seed,action,reward,done,success,hazard_hit,timeout,act_us,env_step_us,reward_update_us\n";

        std::vector<EpisodeRecord> inference_records;
        std::vector<EpisodeRecord> training_records;
        inference_records.reserve(static_cast<std::size_t>(options.episodes));
        training_records.reserve(static_cast<std::size_t>(options.episodes));

        auto write_episode = [&](const EpisodeRecord& e) {
            episodes_csv << e.mode << ',' << e.episode << ',' << e.world_seed << ',' << (e.success ? 1 : 0) << ','
                         << (e.hazard_hit ? 1 : 0) << ',' << (e.timeout ? 1 : 0) << ',' << (e.collected ? 1 : 0) << ','
                         << e.steps << ',' << std::setprecision(12) << e.total_reward << ',' << e.wall_ms << ','
                         << e.act_total_us << ',' << e.act_us.mean << ',' << e.act_us.median << ',' << e.act_us.p95 << ','
                         << e.act_us.p99 << ',' << e.reward_total_us << ',' << e.reward_us.mean << ','
                         << e.env_step_total_us << ',' << e.env_step_us.mean << ',' << e.record_episode_us << ','
                         << e.activity.total_spikes << ',' << e.activity.spikes_per_decision << ','
                         << e.activity.input_spikes << ',' << e.activity.hidden_e_spikes << ','
                         << e.activity.hidden_i_spikes << ',' << e.activity.output_spikes << ','
                         << e.activity.synapse_visits_estimate << ',' << e.activity.synapse_visits_per_decision << ','
                         << (e.activity.topology_unchanged ? 1 : 0) << ',' << e.neurons_start << ',' << e.neurons_end << ','
                         << e.synapses_start << ',' << e.synapses_end << ',' << e.neurons_born << ','
                         << e.neurons_pruned << ',' << e.synapses_grown << ',' << e.synapses_pruned << ','
                         << e.memory_reserved_end << '\n';
        };

        const auto overall_start = Clock::now();
        for (std::uint64_t episode = 0; episode < options.episodes; ++episode) {
            const std::uint64_t seed = episode_seed(options.seed, episode);
            EpisodeRecord inf;
            EpisodeRecord train;
            // Alternate which mode runs first to reduce systematic order bias.
            if ((episode & 1U) == 0U) {
                inf = run_episode(inference_agent, "inference", options.task, world_cfg, episode + 1, seed, decisions_csv);
                train = run_episode(training_agent, "training", options.task, world_cfg, episode + 1, seed, decisions_csv);
            } else {
                train = run_episode(training_agent, "training", options.task, world_cfg, episode + 1, seed, decisions_csv);
                inf = run_episode(inference_agent, "inference", options.task, world_cfg, episode + 1, seed, decisions_csv);
            }
            write_episode(inf);
            write_episode(train);
            inference_records.push_back(std::move(inf));
            training_records.push_back(std::move(train));
            std::cout << "Episodio " << (episode + 1) << '/' << options.episodes
                      << " | inferencia=" << (inference_records.back().success ? "éxito" : "fallo")
                      << " | entrenamiento=" << (training_records.back().success ? "éxito" : "fallo") << '\n';
        }
        const double total_elapsed = std::chrono::duration<double>(Clock::now() - overall_start).count();
        episodes_csv.close();
        decisions_csv.close();

        const ModeSummary inference_summary = summarize_mode("inference", inference_records, inference_agent);
        const ModeSummary training_summary = summarize_mode("training", training_records, training_agent);
        const auto rss_after = process_working_set_bytes();
        write_summary(options.output, options, options.model, file_bytes, loaded,
                      inference_summary, training_summary, rss_before, rss_after_load, rss_after);

        std::cout << "\nPerfil episódico guardado en: " << options.output.string() << '\n'
                  << "Tarea: " << drhen::skill_task_name(options.task)
                  << " | Episodios por modo: " << options.episodes << '\n'
                  << std::fixed << std::setprecision(2)
                  << "Inferencia: " << (100.0 * inference_summary.successes / static_cast<double>(inference_summary.episodes))
                  << "% éxito | " << inference_summary.episode_wall_ms.mean << " ms/episodio\n"
                  << "Entrenamiento: " << (100.0 * training_summary.successes / static_cast<double>(training_summary.episodes))
                  << "% éxito | " << training_summary.episode_wall_ms.mean << " ms/episodio\n"
                  << "Tiempo total de la prueba: " << total_elapsed << " s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
