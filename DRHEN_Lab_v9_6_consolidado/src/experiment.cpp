#include "drhen/experiment.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <numeric>

namespace drhen {
namespace {
struct GroupResult {
    std::string name;
    std::string description;
    std::unique_ptr<Agent> agent;
    std::unique_ptr<SkillWorld> world;
    std::ofstream csv;
    std::uint64_t episodes = 0, successes = 0, hazards = 0, timeouts = 0;
    std::uint64_t first_80_episode = 0;
    std::vector<std::uint8_t> recent;
    std::uint64_t start_neurons = 0, start_synapses = 0;
    double elapsed_seconds = 0.0;
    std::ofstream structural_csv;
    std::size_t structural_cursor = 0;
};

void configure_group(GroupResult& group, const AgentConfig& config, const Network& initial,
                     std::uint64_t seed, std::uint32_t policy, const ABCDExperimentOptions& options) {
    Network brain = initial;
    brain.rng().reseed(seed ^ 0xD1B54A32D192ED03ULL);
    EvolutionConfig evolution;
    evolution.policy = policy;
    evolution.require_gating = !options.exploratory_growth;
    evolution.g_threshold = 0.62F;
    evolution.required_consecutive = 3;
    evolution.evaluation_window = 20;
    evolution.correlation_threshold = options.exploratory_growth
        ? options.exploratory_correlation_threshold : 3.0F;
    evolution.max_new_neurons_per_event = 1;
    evolution.max_new_synapses_per_event = options.exploratory_growth
        ? options.exploratory_max_new_synapses_per_event : 24U;
    if (options.exploratory_growth) {
        // Limites prudentes para el primer ensayo: se permite crecimiento real,
        // pero la población y el grafo no pueden dispararse sin control.
        evolution.structural_interval_ticks = std::max(evolution.structural_interval_ticks,
            options.exploratory_structural_interval_ticks);
        evolution.max_neurons_total = std::min(evolution.max_neurons_total,
            static_cast<std::uint32_t>(initial.neuron_count()) + options.exploratory_new_neurons_budget);
        evolution.max_synapses_total = std::min(evolution.max_synapses_total,
            static_cast<std::uint32_t>(initial.synapse_count()) + options.exploratory_new_synapses_budget);
    }
    brain.set_evolution_config(evolution);
    AgentConfig cfg = config;
    cfg.params.structural = 0; // toda la política está expresada en EvolutionConfig
    group.agent = std::make_unique<Agent>(cfg, std::move(brain), seed ^ 0x94D049BB133111EBULL);
    group.agent->set_learning(true);
    group.start_neurons = group.agent->network().active_neuron_count();
    group.start_synapses = group.agent->network().synapse_count();
}

std::uint64_t find_learning_speed(const GroupResult& group) {
    return group.first_80_episode;
}

void evaluate_retention(GroupResult& group, const AgentConfig& config,
                        const ABCDExperimentOptions& options, std::size_t group_index,
                        std::ofstream& retention_csv) {
    if (options.retention_episodes == 0) return;
    Agent evaluator(config, group.agent->network(), options.seed + 900000ULL + group_index);
    evaluator.set_learning(false);
    for (std::size_t task_index = 0; task_index < options.tasks.size(); ++task_index) {
        SkillWorld world(options.tasks[task_index], options.world,
                         options.seed ^ 0xE7037ED1A0B428DBULL ^ (task_index * 0x9E3779B97F4A7C15ULL));
        std::uint32_t successes = 0;
        for (std::uint32_t episode = 0; episode < options.retention_episodes; ++episode) {
            world.reset();
            SkillStepResult result;
            do { result = world.step(evaluator.act(world.observe())); } while (!result.done);
            successes += result.success ? 1U : 0U;
        }
        const double rate = 100.0 * successes / static_cast<double>(options.retention_episodes);
        retention_csv << group.name << ',' << skill_task_name(options.tasks[task_index]) << ','
                      << options.retention_episodes << ',' << std::fixed << std::setprecision(3) << rate << '\n';
    }
}
} // namespace

void run_abcd_experiment(const AgentConfig& config, const Network& initial_brain,
                         const ABCDExperimentOptions& options) {
    if (options.tasks.empty() || options.episodes_per_task == 0 || options.world.max_steps < 1)
        throw std::invalid_argument("Opciones de experimento A/B/C/D inválidas");
    std::filesystem::create_directories(options.output_dir);
    // A: algoritmo histórico v5 (STDP+dopamina, estructura fija).
    // B: poda únicamente. C: crecimiento únicamente. D: crecimiento + poda.
    std::array<GroupResult, 4> groups;
    const std::array<std::uint32_t, 4> policies{
        StructuralNone,
        static_cast<std::uint32_t>(PruneSynapses | PruneNeurons),
        static_cast<std::uint32_t>(GrowSynapses | Neurogenesis),
        static_cast<std::uint32_t>(StructuralFull)
    };
    const std::array<const char*, 4> descriptions{
        "STDP + dopamina; topología fija (línea base v5)",
        "STDP + dopamina + poda sináptica y neuronal",
        "STDP + dopamina + sinaptogénesis y neurogénesis",
        "STDP + dopamina + crecimiento y poda completos"
    };
    for (std::size_t i = 0; i < groups.size(); ++i) {
        auto& g = groups[i];
        g.name = std::string(1, static_cast<char>('A' + i));
        g.description = descriptions[i];
        configure_group(g, config, initial_brain, options.seed + i * 0x9E3779B97F4A7C15ULL, policies[i], options);
        g.csv.open(options.output_dir / ("episodes_" + g.name + ".csv"), std::ios::trunc);
        if (!g.csv) throw std::runtime_error("No se pudo crear CSV del grupo " + g.name);
        g.csv << "episode,task,success,hazard,timeout,steps,reward,neurons,synapses,neuron_births,neuron_deaths,synapses_created,synapses_pruned,G\n";
        g.structural_csv.open(options.output_dir / ("structural_events_" + g.name + ".csv"), std::ios::trunc);
        if (!g.structural_csv) throw std::runtime_error("No se pudo crear el registro estructural del grupo " + g.name);
        g.structural_csv << "tick,event,neuron_uid,related_uid,value\n";
    }

    // La inicialización idéntica de cada mundo y el mismo patrón de reset por
    // tarea/episodio genera condiciones ambientales emparejadas entre grupos.
    for (std::size_t task_index = 0; task_index < options.tasks.size(); ++task_index) {
        const auto task = options.tasks[task_index];
        const std::uint64_t world_seed = options.seed ^ 0xA0761D6478BD642FULL ^
            (static_cast<std::uint64_t>(task_index) * 0x9E3779B97F4A7C15ULL);
        for (std::size_t i = 0; i < groups.size(); ++i)
            groups[i].world = std::make_unique<SkillWorld>(task, options.world, world_seed);

        for (std::uint32_t episode = 1; episode <= options.episodes_per_task; ++episode) {
            for (auto& g : groups) {
                auto& world = *g.world;
                auto& agent = *g.agent;
                const auto group_episode_start = std::chrono::steady_clock::now();
                world.reset();
                SkillStepResult last;
                double reward_total = 0.0;
                do {
                    last = world.step(agent.act(world.observe()));
                    reward_total += last.reward;
                    agent.reward(last.reward);
                } while (!last.done);
                agent.network().record_episode_result(last.success);
                ++g.episodes;
                g.successes += last.success ? 1U : 0U;
                g.hazards += last.hazard_hit ? 1U : 0U;
                g.timeouts += last.timeout ? 1U : 0U;
                g.recent.push_back(last.success ? 1U : 0U);
                if (g.recent.size() > 50) g.recent.erase(g.recent.begin());
                if (g.first_80_episode == 0 && g.recent.size() == 50) {
                    std::uint32_t wins = 0; for (auto v : g.recent) wins += v;
                    if (wins >= 40) g.first_80_episode = g.episodes;
                }
                g.elapsed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - group_episode_start).count();
                const auto& net = agent.network();
                const auto& sm = net.structural_metrics();
                const auto history = net.structural_history();
                if (g.structural_cursor > history.size()) g.structural_cursor = 0;
                for (std::size_t event_index = g.structural_cursor; event_index < history.size(); ++event_index) {
                    const auto& event = history[event_index];
                    const char* event_name = "unknown";
                    switch (event.type) {
                        case StructuralEventType::SynapseCreated: event_name = "synapse_created"; break;
                        case StructuralEventType::SynapsePruned: event_name = "synapse_pruned"; break;
                        case StructuralEventType::NeuronBorn: event_name = "neuron_born"; break;
                        case StructuralEventType::NeuronPruned: event_name = "neuron_pruned"; break;
                    }
                    g.structural_csv << event.tick << ',' << event_name << ',' << event.neuron_uid << ','
                                     << event.related_uid << ',' << std::setprecision(9) << event.value << '\n';
                }
                g.structural_cursor = history.size();
                g.structural_csv.flush();
                g.csv << g.episodes << ',' << skill_task_name(task) << ',' << (last.success ? 1 : 0) << ','
                      << (last.hazard_hit ? 1 : 0) << ',' << (last.timeout ? 1 : 0) << ',' << world.steps() << ','
                      << std::setprecision(9) << reward_total << ',' << net.active_neuron_count() << ','
                      << net.synapse_count() << ',' << net.neurogenesis_total() << ',' << net.neurons_pruned_total() << ','
                      << net.grown_total() << ',' << net.pruned_total() << ',' << sm.g << '\n';
            }
        }
    }

    std::ofstream retention(options.output_dir / "retention.csv", std::ios::trunc);
    if (!retention) throw std::runtime_error("No se pudo crear retention.csv");
    retention << "group,task,episodes,success_pct\n";
    for (std::size_t i = 0; i < groups.size(); ++i) evaluate_retention(groups[i], config, options, i, retention);
    retention.close();

    std::ofstream comparison(options.output_dir / "comparison.csv", std::ios::trunc);
    std::ofstream summary(options.output_dir / "summary.md", std::ios::trunc);
    std::ofstream manifest(options.output_dir / "experiment_manifest.json", std::ios::trunc);
    if (!comparison || !summary || !manifest) throw std::runtime_error("No se pudieron crear los informes A/B/C/D");
    comparison << "group,description,episodes,success_pct,hazard_pct,timeout_pct,episodes_to_80pct,neuron_births,neuron_deaths,synapses_created,synapses_pruned,active_neurons,active_synapses,estimated_memory_bytes,seconds\n";
    summary << "# DRHEN v6 - experimento evolutivo A/B/C/D\n\n"
            << "Todas las variantes parten de una misma instantánea inicial; mundos con semillas emparejadas por tarea.\n"
            << "Modo de crecimiento: " << (options.exploratory_growth ? "exploratorio (puerta G omitida)" : "conservador (requiere G y estancamiento STDP)") << ".\n\n"
            << "| Grupo | Variante | Éxito | Peligro | Timeout | Episodios hasta 80% | Nacimientos | Muertes | Sinapsis + | Sinapsis - | Neuronas activas | Sinapsis activas | Memoria estimada |\n"
            << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    manifest << "{\n  \"schema\": \"DRHN_V6_ABCD\",\n  \"seed\": " << options.seed
             << ",\n  \"episodes_per_task\": " << options.episodes_per_task
             << ",\n  \"retention_episodes\": " << options.retention_episodes
             << ",\n  \"exploratory_growth\": " << (options.exploratory_growth ? "true" : "false")
             << ",\n  \"exploratory_correlation_threshold\": " << options.exploratory_correlation_threshold
             << ",\n  \"exploratory_structural_interval_ticks\": " << options.exploratory_structural_interval_ticks
             << ",\n  \"exploratory_new_neurons_budget\": " << options.exploratory_new_neurons_budget
             << ",\n  \"exploratory_new_synapses_budget\": " << options.exploratory_new_synapses_budget
             << ",\n  \"exploratory_max_new_synapses_per_event\": " << options.exploratory_max_new_synapses_per_event
             << ",\n  \"tasks\": [";
    for (std::size_t i = 0; i < options.tasks.size(); ++i) {
        if (i) manifest << ',';
        manifest << '"' << skill_task_name(options.tasks[i]) << '"';
    }
    manifest << "],\n  \"groups\": [\n";

    for (std::size_t i = 0; i < groups.size(); ++i) {
        auto& g = groups[i];
        const auto& net = g.agent->network();
        if (g.csv) { g.csv.flush(); g.csv.close(); }
        if (g.structural_csv) { g.structural_csv.flush(); g.structural_csv.close(); }
        const double total = static_cast<double>(std::max<std::uint64_t>(g.episodes, 1));
        const double success = 100.0 * g.successes / total;
        const double hazard = 100.0 * g.hazards / total;
        const double timeout = 100.0 * g.timeouts / total;
        const std::uint64_t estimated_memory = net.active_neuron_count() * 160ULL + net.synapse_count() * 64ULL;
        const auto brain_path = options.output_dir / ("model_" + g.name + ".bin");
        net.save(brain_path);
        const auto file_bytes = std::filesystem::file_size(brain_path);
        comparison << g.name << ",\"" << g.description << "\"," << g.episodes << ',' << success << ',' << hazard << ','
                   << timeout << ',' << find_learning_speed(g) << ',' << net.neurogenesis_total() << ','
                   << net.neurons_pruned_total() << ',' << net.grown_total() << ',' << net.pruned_total() << ','
                   << net.active_neuron_count() << ',' << net.synapse_count() << ',' << estimated_memory << ','
                   << g.elapsed_seconds << '\n';
        summary << "| " << g.name << " | " << g.description << " | " << std::fixed << std::setprecision(2)
                << success << "% | " << hazard << "% | " << timeout << "% | "
                << (g.first_80_episode ? std::to_string(g.first_80_episode) : "no alcanzado") << " | "
                << net.neurogenesis_total() << " | " << net.neurons_pruned_total() << " | " << net.grown_total()
                << " | " << net.pruned_total() << " | " << net.active_neuron_count() << " | "
                << net.synapse_count() << " | " << estimated_memory / 1024ULL << " KiB |\n";
        summary << "\n### Grupo " << g.name << "\n- Modelo: `" << brain_path.filename().string()
                << "`\n- Tamaño del archivo: " << file_bytes << " bytes\n- Tiempo total aproximado: "
                << g.elapsed_seconds << " s\n";
        manifest << "    {\"group\": \"" << g.name << "\", \"policy\": " << policies[i]
                 << ", \"description\": \"" << g.description << "\", \"model\": \""
                 << brain_path.filename().string() << "\"}" << (i + 1 < groups.size() ? "," : "") << '\n';
    }
    manifest << "  ]\n}\n";
    summary << "\n## Archivos\n- `comparison.csv`: métricas agregadas y coste computacional.\n"
            << "- `retention.csv`: evaluación congelada en cada tarea.\n"
            << "- `episodes_A.csv` ... `episodes_D.csv`: registros por episodio.\n"
            << "- `structural_events_A.csv` ... `structural_events_D.csv`: detalle de cada nacimiento, muerte, sinaptogenesis y poda.\n"
            << "- `model_A.bin` ... `model_D.bin`: cerebros finales DRHN v6.\n"
            << "- `experiment_manifest.json`: semillas, tareas y políticas.\n\n"
            << "La memoria estimada usa 160 bytes por neurona y 64 bytes por sinapsis activa; el tamaño del archivo guardado se registra por separado.\n";
    double elapsed = 0.0;
    for (const auto& group : groups) elapsed += group.elapsed_seconds;
    std::cout << "Experimento A/B/C/D finalizado en " << std::fixed << std::setprecision(2) << elapsed
              << " s. Informes: " << options.output_dir.string() << '\n';
}

void run_size_comparison(const AgentConfig& base_config,
                         const SizeComparisonOptions& options) {
    if (options.episodes == 0 || options.rolling_window == 0 || options.world.max_steps < 1 ||
        options.small_hidden_e == 0 || options.large_hidden_e == 0 ||
        options.small_hidden_i == 0 || options.large_hidden_i == 0 ||
        options.small_hidden_e >= options.large_hidden_e ||
        options.small_hidden_i >= options.large_hidden_i) {
        throw std::invalid_argument("Configuración inválida para la comparación de tamaños");
    }

    struct SizeGroup {
        std::string id;
        std::string label;
        std::uint32_t hidden_e = 0;
        std::uint32_t hidden_i = 0;
        AgentConfig config;
        std::unique_ptr<Agent> agent;
        std::unique_ptr<SkillWorld> world;
        std::ofstream episodes_csv;
        std::vector<std::uint8_t> recent;
        std::vector<std::uint8_t> recent_hazards;
        std::vector<std::uint8_t> recent_timeouts;
        std::vector<std::uint8_t> episode_successes;
        std::vector<std::uint32_t> recent_steps;
        std::vector<double> recent_rewards;
        std::uint64_t successes = 0;
        std::uint64_t hazards = 0;
        std::uint64_t timeouts = 0;
        std::uint64_t total_steps = 0;
        double total_reward = 0.0;
        double elapsed_seconds = 0.0;
        std::uint32_t first_80_episode = 0;
        std::uint32_t initial_neurons = 0;
        std::uint32_t initial_synapses = 0;
    };

    std::filesystem::create_directories(options.output_dir);
    std::array<SizeGroup, 2> groups;
    groups[0].id = "small";
    groups[0].label = "Pequeno";
    groups[0].hidden_e = options.small_hidden_e;
    groups[0].hidden_i = options.small_hidden_i;
    groups[1].id = "large";
    groups[1].label = "Grande";
    groups[1].hidden_e = options.large_hidden_e;
    groups[1].hidden_i = options.large_hidden_i;

    for (auto& group : groups) {
        group.config = base_config;
        group.config.topology.n_hidden_e = static_cast<int>(group.hidden_e);
        group.config.topology.n_hidden_i = static_cast<int>(group.hidden_i);
        // Aislar el tamaño: no se permiten poda, sinaptogénesis ni neurogénesis.
        group.config.params.structural = 0;
        group.agent = std::make_unique<Agent>(group.config, options.seed);
        EvolutionConfig fixed_topology;
        fixed_topology.policy = StructuralNone;
        fixed_topology.require_gating = true;
        group.agent->network().set_evolution_config(fixed_topology);
        // Ambos mundos nacen de la misma semilla y consumen la misma secuencia
        // de posiciones por episodio: las condiciones ambientales son pareadas.
        group.world = std::make_unique<SkillWorld>(
            SkillTask::Navigate, options.world,
            options.seed ^ 0xA0761D6478BD642FULL);
        group.initial_neurons = static_cast<std::uint32_t>(group.agent->network().active_neuron_count());
        group.initial_synapses = static_cast<std::uint32_t>(group.agent->network().synapse_count());
        group.episodes_csv.open(options.output_dir / ("episodes_" + group.id + ".csv"),
                                std::ios::trunc);
        if (!group.episodes_csv) {
            throw std::runtime_error("No se pudo crear el CSV del grupo " + group.id);
        }
        group.episodes_csv
            << "episode,success,hazard,timeout,steps,reward,active_neurons,synapses,mean_weight,"
               "saturated_fraction,network_ticks,elapsed_ms\n";
    }

    std::ofstream curve_csv(options.output_dir / "learning_curve.csv", std::ios::trunc);
    std::ofstream summary_csv(options.output_dir / "size_comparison.csv", std::ios::trunc);
    if (!curve_csv || !summary_csv) {
        throw std::runtime_error("No se pudieron crear los archivos agregados de la comparación");
    }
    curve_csv << "group,episode_start,episode_end,episodes,success_pct,hazard_pct,timeout_pct,mean_steps,mean_reward\n";
    summary_csv
        << "group,label,hidden_e,hidden_i,initial_neurons,initial_synapses,episodes,success_pct,"
           "hazard_pct,timeout_pct,mean_steps,mean_reward,first_80pct_episode,final_neurons,"
           "final_synapses,mean_weight,saturated_fraction,elapsed_seconds,estimated_memory_bytes,"
           "model_file_bytes\n";

    // Se avanza un episodio por modelo antes de pasar al siguiente. Ambos
    // reciben el mismo mapa del episodio n, pero conservan estados de agente
    // y redes independientes. Se alterna el orden para reducir sesgos térmicos.
    // No se entrena uno a partir del otro.
    for (std::uint32_t episode = 1; episode <= options.episodes; ++episode) {
        const std::size_t first_group = (episode % 2U == 1U) ? 0U : 1U;
        for (std::size_t offset = 0; offset < groups.size(); ++offset) {
            auto& group = groups[(first_group + offset) % groups.size()];
            const auto start = std::chrono::steady_clock::now();
            auto& world = *group.world;
            auto& agent = *group.agent;
            world.reset();
            const std::uint64_t ticks_before = agent.network().now();
            SkillStepResult last;
            double episode_reward = 0.0;
            do {
                last = world.step(agent.act(world.observe()));
                episode_reward += last.reward;
                agent.reward(last.reward);
            } while (!last.done);
            agent.network().record_episode_result(last.success);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            group.elapsed_seconds += elapsed_ms / 1000.0;
            group.successes += last.success ? 1U : 0U;
            group.hazards += last.hazard_hit ? 1U : 0U;
            group.timeouts += last.timeout ? 1U : 0U;
            group.total_steps += static_cast<std::uint64_t>(world.steps());
            group.total_reward += episode_reward;
            group.recent.push_back(last.success ? 1U : 0U);
            group.recent_hazards.push_back(last.hazard_hit ? 1U : 0U);
            group.recent_timeouts.push_back(last.timeout ? 1U : 0U);
            group.recent_steps.push_back(static_cast<std::uint32_t>(world.steps()));
            group.recent_rewards.push_back(episode_reward);
            group.episode_successes.push_back(last.success ? 1U : 0U);
            if (group.recent.size() > options.rolling_window) {
                group.recent.erase(group.recent.begin());
                group.recent_hazards.erase(group.recent_hazards.begin());
                group.recent_timeouts.erase(group.recent_timeouts.begin());
                group.recent_steps.erase(group.recent_steps.begin());
                group.recent_rewards.erase(group.recent_rewards.begin());
            }
            if (group.first_80_episode == 0 && group.recent.size() == options.rolling_window) {
                const auto wins = std::accumulate(group.recent.begin(), group.recent.end(), 0U);
                if (wins * 100U >= options.rolling_window * 80U) group.first_80_episode = episode;
            }

            const auto& net = agent.network();
            const auto weights = net.weight_stats();
            group.episodes_csv << episode << ',' << (last.success ? 1 : 0) << ','
                << (last.hazard_hit ? 1 : 0) << ',' << (last.timeout ? 1 : 0) << ','
                << world.steps() << ',' << std::fixed << std::setprecision(6) << episode_reward << ','
                << net.active_neuron_count() << ',' << net.synapse_count() << ','
                << weights.mean << ',' << weights.saturated_fraction << ','
                << (net.now() - ticks_before) << ',' << elapsed_ms << '\n';

            if ((episode % options.rolling_window) == 0 || episode == options.episodes) {
                const std::uint32_t begin = episode - static_cast<std::uint32_t>(group.recent.size()) + 1U;
                const std::uint32_t n = static_cast<std::uint32_t>(group.recent.size());
                const auto wins = std::accumulate(group.recent.begin(), group.recent.end(), 0U);
                const auto hazards = std::accumulate(group.recent_hazards.begin(), group.recent_hazards.end(), 0U);
                const auto timeouts = std::accumulate(group.recent_timeouts.begin(), group.recent_timeouts.end(), 0U);
                const auto steps_sum = std::accumulate(group.recent_steps.begin(), group.recent_steps.end(), 0ULL);
                const double reward_sum = std::accumulate(group.recent_rewards.begin(), group.recent_rewards.end(), 0.0);
                curve_csv << group.id << ',' << begin << ',' << episode << ',' << n << ','
                    << std::fixed << std::setprecision(3)
                    << (100.0 * wins / n) << ','
                    << (100.0 * hazards / n) << ','
                    << (100.0 * timeouts / n) << ','
                    << (static_cast<double>(steps_sum) / n) << ','
                    << (reward_sum / n) << '\n';
            }
        }
    }

    std::ofstream manifest(options.output_dir / "experiment_manifest.json", std::ios::trunc);
    std::ofstream summary(options.output_dir / "summary.md", std::ios::trunc);
    std::ofstream paired_csv(options.output_dir / "paired_outcomes.csv", std::ios::trunc);
    if (!manifest || !summary) throw std::runtime_error("No se pudo crear el manifiesto/resumen");
    if (!paired_csv) throw std::runtime_error("No se pudo crear paired_outcomes.csv");
    paired_csv << "both_success,small_only,large_only,both_fail\n";
    manifest << "{\n  \"experiment\": \"hidden_size_navigation\",\n"
             << "  \"task\": \"navigate\",\n"
             << "  \"seed\": " << options.seed << ",\n"
             << "  \"episodes_per_group\": " << options.episodes << ",\n"
             << "  \"rolling_window\": " << options.rolling_window << ",\n"
             << "  \"structural_plasticity\": false,\n"
             << "  \"world\": {\"width\": " << options.world.width
             << ", \"height\": " << options.world.height
             << ", \"max_steps\": " << options.world.max_steps << "},\n"
             << "  \"groups\": [\n";

    summary << "# Comparación de tamaño de cerebro — navegación\n\n"
            << "- Episodios de entrenamiento por grupo: **" << options.episodes << "**\n"
            << "- Semilla: **" << options.seed << "**\n"
            << "- Tarea: **navigate**\n"
            << "- Entorno: **" << options.world.width << 'x' << options.world.height
            << "**, máximo " << options.world.max_steps << " pasos\n"
            << "- Ventana de curva: **" << options.rolling_window << " episodios**\n"
            << "- Plasticidad estructural: **desactivada** (sin poda ni crecimiento)\n"
            << "- Las semillas del entorno están emparejadas; las redes y estados de aprendizaje son independientes.\n\n"
            << "## Resultados finales\n\n"
            << "| Grupo | Ocultas E/I | Neuronas iniciales | Sinapsis iniciales | Éxito | Peligros | Timeouts | Pasos medios | Recompensa media | Primer 80% móvil | Neuronas finales | Sinapsis finales | Tiempo | Memoria estimada | Archivo |\n"
            << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

    for (std::size_t index = 0; index < groups.size(); ++index) {
        auto& group = groups[index];
        group.episodes_csv.flush();
        group.episodes_csv.close();
        const auto& net = group.agent->network();
        const double n = static_cast<double>(std::max<std::uint32_t>(options.episodes, 1));
        const double success_pct = 100.0 * group.successes / n;
        const double hazard_pct = 100.0 * group.hazards / n;
        const double timeout_pct = 100.0 * group.timeouts / n;
        const double mean_steps = static_cast<double>(group.total_steps) / n;
        const double mean_reward = group.total_reward / n;
        const auto weights = net.weight_stats();
        const std::uint64_t estimated_memory = net.active_neuron_count() * 160ULL + net.synapse_count() * 64ULL;
        const auto model_path = options.output_dir / ("model_" + group.id + ".bin");
        net.save(model_path);
        const auto model_bytes = std::filesystem::file_size(model_path);

        summary_csv << group.id << ',' << group.label << ',' << group.hidden_e << ',' << group.hidden_i << ','
            << group.initial_neurons << ',' << group.initial_synapses << ',' << options.episodes << ','
            << std::fixed << std::setprecision(3) << success_pct << ',' << hazard_pct << ',' << timeout_pct << ','
            << mean_steps << ',' << mean_reward << ',' << group.first_80_episode << ','
            << net.active_neuron_count() << ',' << net.synapse_count() << ',' << weights.mean << ','
            << weights.saturated_fraction << ',' << group.elapsed_seconds << ',' << estimated_memory << ','
            << model_bytes << '\n';
        summary << "| " << group.label << " (" << group.id << ") | " << group.hidden_e << "E / "
            << group.hidden_i << "I | " << group.initial_neurons << " | " << group.initial_synapses << " | "
            << std::fixed << std::setprecision(2) << success_pct << "% | " << hazard_pct << "% | "
            << timeout_pct << "% | " << mean_steps << " | " << mean_reward << " | "
            << (group.first_80_episode ? std::to_string(group.first_80_episode) : "No alcanzado") << " | "
            << net.active_neuron_count() << " | " << net.synapse_count() << " | "
            << group.elapsed_seconds << " s | " << estimated_memory / 1024ULL << " KiB | "
            << model_bytes << " bytes |\n";

        manifest << "    {\"group\": \"" << group.id << "\", \"hidden_e\": " << group.hidden_e
            << ", \"hidden_i\": " << group.hidden_i << ", \"initial_neurons\": "
            << group.initial_neurons << ", \"initial_synapses\": " << group.initial_synapses
            << ", \"model\": \"" << model_path.filename().string() << "\"}"
            << (index + 1 < groups.size() ? "," : "") << '\n';
    }
    manifest << "  ]\n}\n";
    summary << "\n## Interpretación y límites\n\n"
            << "La métrica de convergencia es el primer episodio en que la ventana móvil de "
            << options.rolling_window << " episodios alcanza al menos 80% de éxito. Si indica "
            << "'No alcanzado', ningún bloque móvil llegó al umbral.\n\n"
            << "La memoria estimada usa 160 bytes por neurona activa y 64 bytes por sinapsis activa; "
            << "se informa aparte el tamaño real de cada archivo. El tiempo se midió en el mismo "
            << "proceso, intercalando ambos grupos por episodio.\n\n"
            << "**Precaución:** un único par de cerebros y 200 episodios sirven como prueba exploratoria, "
            << "no como evidencia estadística general. Conviene repetir con varias semillas antes de "
            << "concluir que un tamaño es superior.\n\n";
    std::uint32_t both_success = 0, small_only = 0, large_only = 0, both_fail = 0;
    for (std::size_t i = 0; i < groups[0].episode_successes.size() &&
                            i < groups[1].episode_successes.size(); ++i) {
        const bool small_ok = groups[0].episode_successes[i] != 0;
        const bool large_ok = groups[1].episode_successes[i] != 0;
        if (small_ok && large_ok) ++both_success;
        else if (small_ok) ++small_only;
        else if (large_ok) ++large_only;
        else ++both_fail;
    }
    paired_csv << both_success << ',' << small_only << ',' << large_only << ',' << both_fail << '\n';
    summary << "## Resultados pareados\n\n"
            << "Los dos grupos recorrieron la misma secuencia de escenarios. Por episodio:\n\n"
            << "| Resultado | Episodios |\n|---|---:|\n"
            << "| Ambos tuvieron éxito | " << both_success << " |\n"
            << "| Solo el pequeño tuvo éxito | " << small_only << " |\n"
            << "| Solo el grande tuvo éxito | " << large_only << " |\n"
            << "| Ambos fallaron | " << both_fail << " |\n\n"
            << "## Archivos\n- `episodes_small.csv` y `episodes_large.csv`: métricas por episodio.\n"
            << "- `learning_curve.csv`: rendimiento por ventanas móviles.\n"
            << "- `size_comparison.csv`: resumen cuantitativo.\n"
            << "- `paired_outcomes.csv`: resultados pareados por escenario.\n"
            << "- `model_small.bin` y `model_large.bin`: cerebros entrenados.\n"
            << "- `experiment_manifest.json`: configuración reproducible.\n";

    std::cout << "\nComparación de tamaño finalizada. Informes: " << options.output_dir.string() << '\n';
    for (const auto& group : groups) {
        const double rate = 100.0 * group.successes / static_cast<double>(options.episodes);
        std::cout << "  " << group.label << " (" << group.hidden_e << "E/" << group.hidden_i
                  << "I): " << std::fixed << std::setprecision(2) << rate << "% éxito, "
                  << group.agent->network().active_neuron_count() << " neuronas, "
                  << group.agent->network().synapse_count() << " sinapsis, "
                  << group.elapsed_seconds << " s\n";
    }
}


void run_size_evolution_experiment(const AgentConfig& base_config,
                                   const SizeEvolutionOptions& options) {
    if (options.episodes == 0 || options.seeds == 0 || options.rolling_window == 0 ||
        options.world.max_steps == 0 || options.small_hidden_e == 0 || options.small_hidden_i == 0 ||
        options.medium_hidden_e <= options.small_hidden_e || options.large_hidden_e <= options.medium_hidden_e ||
        options.medium_hidden_i <= options.small_hidden_i || options.large_hidden_i <= options.medium_hidden_i ||
        options.g_threshold < 0.0F || options.g_threshold > 1.0F ||
        options.required_consecutive == 0 || options.evaluation_window == 0 ||
        options.structural_interval_ticks == 0 || options.new_neurons_budget == 0 ||
        options.new_synapses_budget == 0 || options.correlation_threshold < 0.0F) {
        throw std::invalid_argument("Configuración inválida para el experimento de tamaño evolutivo");
    }

    struct GroupSpec {
        const char* id;
        const char* label;
        std::uint32_t hidden_e;
        std::uint32_t hidden_i;
    };
    const std::array<GroupSpec, 3> specs{{
        {"small", "Pequeño", options.small_hidden_e, options.small_hidden_i},
        {"medium", "Intermedio", options.medium_hidden_e, options.medium_hidden_i},
        {"large", "Grande", options.large_hidden_e, options.large_hidden_i}
    }};

    struct RunStats {
        std::string group;
        std::uint64_t seed = 0;
        double success_pct = 0.0;
        double hazard_pct = 0.0;
        double timeout_pct = 0.0;
        double mean_steps = 0.0;
        double mean_reward = 0.0;
        double elapsed_seconds = 0.0;
        double mean_g = 0.0;
        double max_g = 0.0;
        std::uint64_t first_80_episode = 0;
        std::uint32_t initial_active_neurons = 0;
        std::uint32_t final_active_neurons = 0;
        std::uint32_t final_hidden_e = 0;
        std::uint32_t final_hidden_i = 0;
        std::uint32_t initial_synapses = 0;
        std::uint32_t final_synapses = 0;
        std::uint64_t neuron_births = 0;
        std::uint64_t neuron_deaths = 0;
        std::uint64_t synapses_created = 0;
        std::uint64_t synapses_pruned = 0;
        std::uint32_t g_authorized_episodes = 0;
        std::uint64_t network_ticks = 0;
        std::uint64_t estimated_memory_bytes = 0;
        std::uint64_t model_bytes = 0;
    };

    std::filesystem::create_directories(options.output_dir);
    const auto models_dir = options.output_dir / "models";
    std::filesystem::create_directories(models_dir);

    std::ofstream episodes_csv(options.output_dir / "episodes.csv", std::ios::trunc);
    std::ofstream curves_csv(options.output_dir / "learning_curve.csv", std::ios::trunc);
    std::ofstream events_csv(options.output_dir / "structural_events.csv", std::ios::trunc);
    std::ofstream runs_csv(options.output_dir / "per_run.csv", std::ios::trunc);
    std::ofstream aggregates_csv(options.output_dir / "aggregates.csv", std::ios::trunc);
    std::ofstream paired_csv(options.output_dir / "paired_outcomes.csv", std::ios::trunc);
    if (!episodes_csv || !curves_csv || !events_csv || !runs_csv || !aggregates_csv || !paired_csv)
        throw std::runtime_error("No se pudieron crear los archivos del experimento de tamaño evolutivo");

    episodes_csv << "seed,group,episode,success,hazard,timeout,steps,reward,active_neurons,hidden_e,hidden_i,"
                    "synapses,births,deaths,synapses_created,synapses_pruned,E_error,S_saturation,C_competition,P_plateau,"
                    "G,growth_consecutive,growth_authorized,plasticity_stalled,network_ticks,elapsed_ms\n";
    curves_csv << "seed,group,episode_start,episode_end,episodes,success_pct,mean_steps,mean_active_neurons,mean_synapses\n";
    events_csv << "seed,group,tick,event,neuron_uid,related_uid,value\n";
    runs_csv << "seed,group,hidden_e,hidden_i,episodes,success_pct,hazard_pct,timeout_pct,mean_steps,mean_reward,"
                "first_80pct_episode,initial_active_neurons,final_active_neurons,final_hidden_e,final_hidden_i,"
                "initial_synapses,final_synapses,neuron_births,neuron_deaths,synapses_created,synapses_pruned,"
                "mean_G,max_G,G_authorized_episodes,network_ticks,elapsed_seconds,estimated_memory_bytes,model_bytes,model_file\n";
    aggregates_csv << "group,label,seeds,mean_success_pct,sd_success_pct,mean_final_hidden_e,sd_final_hidden_e,"
                      "mean_final_active_neurons,sd_final_active_neurons,mean_neuron_births,mean_neuron_deaths,"
                      "mean_synapses_created,mean_synapses_pruned,mean_final_synapses,mean_steps,mean_seconds\n";
    paired_csv << "seed,small_only_success,medium_only_success,large_only_success,all_success,all_fail\n";

    std::vector<RunStats> all_runs;
    all_runs.reserve(static_cast<std::size_t>(options.seeds) * specs.size());
    std::ofstream manifest(options.output_dir / "experiment_manifest.json", std::ios::trunc);
    if (!manifest) throw std::runtime_error("No se pudo crear experiment_manifest.json");
    manifest << "{\n"
             << "  \"experiment\": \"self_regulating_population_size\",\n"
             << "  \"task\": \"navigate\",\n"
             << "  \"episodes_per_group_seed\": " << options.episodes << ",\n"
             << "  \"seeds\": " << options.seeds << ",\n"
             << "  \"seed_start\": " << options.seed_start << ",\n"
             << "  \"structural_policy\": \"StructuralFull\",\n"
             << "  \"growth_gate\": " << (options.exploratory_growth ? "false" : "true") << ",\n"
             << "  \"g_threshold\": " << options.g_threshold << ",\n"
             << "  \"required_consecutive\": " << options.required_consecutive << ",\n"
             << "  \"evaluation_window\": " << options.evaluation_window << ",\n"
             << "  \"structural_interval_ticks\": " << options.structural_interval_ticks << ",\n"
             << "  \"neuron_inactive_ticks\": " << options.neuron_inactive_ticks << ",\n"
             << "  \"new_neurons_budget\": " << options.new_neurons_budget << ",\n"
             << "  \"new_synapses_budget\": " << options.new_synapses_budget << ",\n"
             << "  \"correlation_threshold\": " << options.correlation_threshold << ",\n"
             << "  \"world\": {\"width\": " << options.world.width << ", \"height\": "
             << options.world.height << ", \"max_steps\": " << options.world.max_steps << "},\n"
             << "  \"groups\": [\n";
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        manifest << "    {\"id\": \"" << spec.id << "\", \"hidden_e\": " << spec.hidden_e
                 << ", \"hidden_i\": " << spec.hidden_i << "}"
                 << (i + 1 < specs.size() ? "," : "") << '\n';
    }
    manifest << "  ]\n}\n";
    manifest.close();

    std::cout << "Experimento de autorregulación: " << options.seeds << " semillas x "
              << specs.size() << " tamaños x " << options.episodes
              << " episodios. Política estructural completa; puerta G "
              << (options.exploratory_growth ? "omitida (modo diagnóstico)" : "activa") << ".\n";

    for (std::uint32_t seed_index = 0; seed_index < options.seeds; ++seed_index) {
        const std::uint64_t seed = options.seed_start + seed_index;
        struct Group {
            std::unique_ptr<Agent> agent;
            std::unique_ptr<SkillWorld> world;
            std::vector<std::uint8_t> recent_success;
            std::vector<std::uint32_t> recent_steps;
            std::vector<std::uint32_t> recent_neurons;
            std::vector<std::uint32_t> recent_synapses;
            std::uint64_t successes = 0, hazards = 0, timeouts = 0, total_steps = 0;
            double total_reward = 0.0, elapsed_seconds = 0.0, g_sum = 0.0, g_max = 0.0;
            std::uint32_t g_samples = 0, g_authorized_episodes = 0, first_80_episode = 0;
            std::uint32_t initial_active = 0, initial_synapses = 0;
            std::vector<std::uint8_t> episode_successes;
        };
        std::array<Group, 3> groups;

        for (std::size_t index = 0; index < specs.size(); ++index) {
            auto& group = groups[index];
            AgentConfig cfg = base_config;
            cfg.topology.n_hidden_e = static_cast<int>(specs[index].hidden_e);
            cfg.topology.n_hidden_i = static_cast<int>(specs[index].hidden_i);
            group.agent = std::make_unique<Agent>(cfg, seed ^ 0xD1B54A32D192ED03ULL);

            EvolutionConfig evolution;
            evolution.policy = StructuralFull;
            evolution.require_gating = !options.exploratory_growth;
            evolution.g_threshold = options.g_threshold;
            evolution.required_consecutive = options.required_consecutive;
            evolution.evaluation_window = options.evaluation_window;
            evolution.structural_interval_ticks = options.structural_interval_ticks;
            evolution.correlation_threshold = options.correlation_threshold;
            evolution.max_new_neurons_per_event = 1;
            evolution.max_new_synapses_per_event = 4;
            evolution.max_neurons_total = static_cast<std::uint32_t>(group.agent->network().neuron_count()) +
                                          options.new_neurons_budget;
            evolution.max_synapses_total = static_cast<std::uint32_t>(group.agent->network().synapse_count()) +
                                           options.new_synapses_budget;
            evolution.neuron_min_age_ticks = options.neuron_min_age_ticks;
            evolution.neuron_inactive_ticks = options.neuron_inactive_ticks;
            evolution.min_hidden_excitatory = std::min<std::uint32_t>(8U, specs[index].hidden_e);
            group.agent->network().set_evolution_config(evolution);
            group.agent->set_learning(true);
            group.world = std::make_unique<SkillWorld>(SkillTask::Navigate, options.world,
                seed ^ 0xA0761D6478BD642FULL);
            group.initial_active = static_cast<std::uint32_t>(group.agent->network().active_neuron_count());
            group.initial_synapses = static_cast<std::uint32_t>(group.agent->network().synapse_count());
            group.recent_success.reserve(options.rolling_window);
            group.recent_steps.reserve(options.rolling_window);
            group.recent_neurons.reserve(options.rolling_window);
            group.recent_synapses.reserve(options.rolling_window);
            group.episode_successes.reserve(options.episodes);
        }

        // Rotar el orden de ejecución por episodio y semilla para no favorecer
        // siempre al mismo tamaño por frecuencia/temperatura del proceso.
        for (std::uint32_t episode = 1; episode <= options.episodes; ++episode) {
            for (std::size_t offset = 0; offset < groups.size(); ++offset) {
                const std::size_t index = (offset + episode + seed_index) % groups.size();
                auto& group = groups[index];
                auto& agent = *group.agent;
                auto& world = *group.world;
                const auto start = std::chrono::steady_clock::now();
                const std::uint64_t ticks_before = agent.network().now();
                world.reset();
                SkillStepResult last;
                double episode_reward = 0.0;
                do {
                    last = world.step(agent.act(world.observe()));
                    episode_reward += last.reward;
                    agent.reward(last.reward);
                } while (!last.done);
                agent.network().record_episode_result(last.success);

                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                group.elapsed_seconds += elapsed_ms / 1000.0;
                group.successes += last.success ? 1U : 0U;
                group.hazards += last.hazard_hit ? 1U : 0U;
                group.timeouts += last.timeout ? 1U : 0U;
                group.total_steps += static_cast<std::uint64_t>(world.steps());
                group.total_reward += episode_reward;
                group.episode_successes.push_back(last.success ? 1U : 0U);
                group.recent_success.push_back(last.success ? 1U : 0U);
                group.recent_steps.push_back(static_cast<std::uint32_t>(world.steps()));
                const auto& net = agent.network();
                group.recent_neurons.push_back(static_cast<std::uint32_t>(net.active_neuron_count()));
                group.recent_synapses.push_back(static_cast<std::uint32_t>(net.synapse_count()));
                if (group.recent_success.size() > options.rolling_window) {
                    group.recent_success.erase(group.recent_success.begin());
                    group.recent_steps.erase(group.recent_steps.begin());
                    group.recent_neurons.erase(group.recent_neurons.begin());
                    group.recent_synapses.erase(group.recent_synapses.begin());
                }
                if (group.first_80_episode == 0 && group.recent_success.size() == options.rolling_window) {
                    const auto wins = std::accumulate(group.recent_success.begin(), group.recent_success.end(), 0U);
                    if (wins * 100U >= options.rolling_window * 80U) group.first_80_episode = episode;
                }
                const auto& sm = net.structural_metrics();
                group.g_sum += sm.g;
                group.g_max = std::max(group.g_max, static_cast<double>(sm.g));
                ++group.g_samples;
                if (sm.growth_authorized) ++group.g_authorized_episodes;

                std::uint32_t hidden_e = 0, hidden_i = 0;
                for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
                    if (!net.neuron_alive(id) || net.layer(id) != Layer::Hidden) continue;
                    if (net.role(id) == Role::Excitatory) ++hidden_e;
                    else if (net.role(id) == Role::Inhibitory) ++hidden_i;
                }
                episodes_csv << seed << ',' << specs[index].id << ',' << episode << ','
                    << (last.success ? 1 : 0) << ',' << (last.hazard_hit ? 1 : 0) << ','
                    << (last.timeout ? 1 : 0) << ',' << world.steps() << ','
                    << std::fixed << std::setprecision(6) << episode_reward << ','
                    << net.active_neuron_count() << ',' << hidden_e << ',' << hidden_i << ','
                    << net.synapse_count() << ',' << net.neurogenesis_total() << ','
                    << net.neurons_pruned_total() << ',' << net.grown_total() << ',' << net.pruned_total() << ','
                    << sm.error << ',' << sm.saturation << ',' << sm.competition << ',' << sm.plateau << ','
                    << sm.g << ',' << sm.consecutive_high_g << ',' << (sm.growth_authorized ? 1 : 0) << ','
                    << (sm.plasticity_stalled ? 1 : 0) << ',' << (net.now() - ticks_before) << ','
                    << elapsed_ms << '\n';

                if ((episode % options.rolling_window) == 0 || episode == options.episodes) {
                    const auto n = static_cast<std::uint32_t>(group.recent_success.size());
                    const auto wins = std::accumulate(group.recent_success.begin(), group.recent_success.end(), 0U);
                    const auto steps = std::accumulate(group.recent_steps.begin(), group.recent_steps.end(), 0ULL);
                    const auto neurons = std::accumulate(group.recent_neurons.begin(), group.recent_neurons.end(), 0ULL);
                    const auto synapses = std::accumulate(group.recent_synapses.begin(), group.recent_synapses.end(), 0ULL);
                    curves_csv << seed << ',' << specs[index].id << ','
                        << (episode - n + 1U) << ',' << episode << ',' << n << ','
                        << std::fixed << std::setprecision(3) << (100.0 * wins / n) << ','
                        << (static_cast<double>(steps) / n) << ','
                        << (static_cast<double>(neurons) / n) << ','
                        << (static_cast<double>(synapses) / n) << '\n';
                }
            }
        }

        // Exportar modelos y cada evento estructural de manera independiente por
        // semilla/tamaño; esto permite reconstruir trayectorias de crecimiento y poda.
        std::uint32_t small_only = 0, medium_only = 0, large_only = 0, all_success = 0, all_fail = 0;
        for (std::size_t e = 0; e < groups[0].episode_successes.size(); ++e) {
            const bool a = groups[0].episode_successes[e] != 0;
            const bool b = groups[1].episode_successes[e] != 0;
            const bool c = groups[2].episode_successes[e] != 0;
            if (a && b && c) ++all_success;
            else if (!a && !b && !c) ++all_fail;
            else if (a && !b && !c) ++small_only;
            else if (!a && b && !c) ++medium_only;
            else if (!a && !b && c) ++large_only;
        }
        paired_csv << seed << ',' << small_only << ',' << medium_only << ',' << large_only << ','
                   << all_success << ',' << all_fail << '\n';

        for (std::size_t index = 0; index < groups.size(); ++index) {
            auto& group = groups[index];
            const auto& net = group.agent->network();
            RunStats run;
            run.group = specs[index].id;
            run.seed = seed;
            const double denominator = static_cast<double>(options.episodes);
            run.success_pct = 100.0 * group.successes / denominator;
            run.hazard_pct = 100.0 * group.hazards / denominator;
            run.timeout_pct = 100.0 * group.timeouts / denominator;
            run.mean_steps = static_cast<double>(group.total_steps) / denominator;
            run.mean_reward = group.total_reward / denominator;
            run.elapsed_seconds = group.elapsed_seconds;
            run.mean_g = group.g_samples ? group.g_sum / group.g_samples : 0.0;
            run.max_g = group.g_max;
            run.first_80_episode = group.first_80_episode;
            run.initial_active_neurons = group.initial_active;
            run.final_active_neurons = static_cast<std::uint32_t>(net.active_neuron_count());
            run.initial_synapses = group.initial_synapses;
            run.final_synapses = static_cast<std::uint32_t>(net.synapse_count());
            run.neuron_births = net.neurogenesis_total();
            run.neuron_deaths = net.neurons_pruned_total();
            run.synapses_created = net.grown_total();
            run.synapses_pruned = net.pruned_total();
            run.g_authorized_episodes = group.g_authorized_episodes;
            run.network_ticks = net.now();
            for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
                if (!net.neuron_alive(id) || net.layer(id) != Layer::Hidden) continue;
                if (net.role(id) == Role::Excitatory) ++run.final_hidden_e;
                else if (net.role(id) == Role::Inhibitory) ++run.final_hidden_i;
            }
            run.estimated_memory_bytes = net.active_neuron_count() * 160ULL + net.synapse_count() * 64ULL;

            std::ostringstream filename;
            filename << "model_seed_" << std::setw(3) << std::setfill('0') << seed
                     << '_' << specs[index].id << ".bin";
            const auto model_path = models_dir / filename.str();
            net.save(model_path);
            run.model_bytes = std::filesystem::file_size(model_path);

            for (const auto& event : net.structural_history()) {
                const char* event_name = "unknown";
                switch (event.type) {
                    case StructuralEventType::SynapseCreated: event_name = "synapse_created"; break;
                    case StructuralEventType::SynapsePruned: event_name = "synapse_pruned"; break;
                    case StructuralEventType::NeuronBorn: event_name = "neuron_born"; break;
                    case StructuralEventType::NeuronPruned: event_name = "neuron_pruned"; break;
                }
                events_csv << seed << ',' << specs[index].id << ',' << event.tick << ',' << event_name << ','
                           << event.neuron_uid << ',' << event.related_uid << ',' << event.value << '\n';
            }

            runs_csv << seed << ',' << specs[index].id << ',' << specs[index].hidden_e << ','
                << specs[index].hidden_i << ',' << options.episodes << ','
                << std::fixed << std::setprecision(3) << run.success_pct << ',' << run.hazard_pct << ','
                << run.timeout_pct << ',' << run.mean_steps << ',' << run.mean_reward << ','
                << run.first_80_episode << ',' << run.initial_active_neurons << ',' << run.final_active_neurons << ','
                << run.final_hidden_e << ',' << run.final_hidden_i << ',' << run.initial_synapses << ','
                << run.final_synapses << ',' << run.neuron_births << ',' << run.neuron_deaths << ','
                << run.synapses_created << ',' << run.synapses_pruned << ',' << run.mean_g << ',' << run.max_g << ','
                << run.g_authorized_episodes << ',' << run.network_ticks << ',' << run.elapsed_seconds << ','
                << run.estimated_memory_bytes << ',' << run.model_bytes << ',' << model_path.generic_string() << '\n';
            all_runs.push_back(run);
        }
        std::cout << "  Semilla " << seed << " completada: "
                  << groups[0].agent->network().active_neuron_count() << "/"
                  << groups[1].agent->network().active_neuron_count() << "/"
                  << groups[2].agent->network().active_neuron_count() << " neuronas activas (P/M/G).\n";
    }

    auto mean_sd = [](const std::vector<double>& values) {
        if (values.empty()) return std::pair<double, double>{0.0, 0.0};
        const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        double variance = 0.0;
        for (const double v : values) variance += (v - mean) * (v - mean);
        variance /= values.size() > 1 ? (values.size() - 1U) : 1U;
        return std::pair<double, double>{mean, std::sqrt(variance)};
    };

    std::ofstream summary(options.output_dir / "summary.md", std::ios::trunc);
    if (!summary) throw std::runtime_error("No se pudo crear el resumen del experimento evolutivo");
    summary << "# Autorregulación del tamaño neuronal — navegación\n\n"
            << "- Semillas emparejadas: **" << options.seeds << "** (desde " << options.seed_start << ")\n"
            << "- Episodios por tamaño y semilla: **" << options.episodes << "**\n"
            << "- Tarea: **navigate**; entorno " << options.world.width << 'x' << options.world.height
            << ", máximo " << options.world.max_steps << " pasos\n"
            << "- Política: **StructuralFull** (sinaptogénesis, neurogénesis excitatoria, poda sináptica y neuronal)\n"
            << "- Puerta G: **" << (options.exploratory_growth ? "omitida (control diagnóstico)" : "activa") << "**; umbral "
            << options.g_threshold << ", evaluaciones consecutivas " << options.required_consecutive << "\n"
            << "- Ventana G: " << options.evaluation_window << " episodios; intervalo estructural: "
            << options.structural_interval_ticks << " ticks\n"
            << "- Inactividad para poda: " << options.neuron_inactive_ticks << " ticks; edad mínima: "
            << options.neuron_min_age_ticks << " ticks\n"
            << "- Presupuesto adicional: " << options.new_neurons_budget << " slots neuronales y "
            << options.new_synapses_budget << " sinapsis; coactividad mínima "
            << options.correlation_threshold << "\n"
            << "- Los tres tamaños usan la misma política y los mismos límites; los escenarios se emparejan por semilla.\n\n"
            << "## Resumen por tamaño (media ± desviación estándar entre semillas)\n\n"
            << "| Grupo | Éxito % | Neuronas E ocultas finales | Neuronas activas finales | Nacimientos | Muertes | Sinapsis + | Sinapsis − | Sinapsis finales | Pasos medios | Tiempo medio |\n"
            << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

    for (const auto& spec : specs) {
        std::vector<double> success, final_e, active, births, deaths, created, pruned, synapses, steps, times;
        for (const auto& run : all_runs) if (run.group == spec.id) {
            success.push_back(run.success_pct); final_e.push_back(run.final_hidden_e);
            active.push_back(run.final_active_neurons); births.push_back(static_cast<double>(run.neuron_births));
            deaths.push_back(static_cast<double>(run.neuron_deaths));
            created.push_back(static_cast<double>(run.synapses_created));
            pruned.push_back(static_cast<double>(run.synapses_pruned));
            synapses.push_back(run.final_synapses); steps.push_back(run.mean_steps); times.push_back(run.elapsed_seconds);
        }
        const auto s = mean_sd(success), e = mean_sd(final_e), a = mean_sd(active);
        const auto b = mean_sd(births), d = mean_sd(deaths), c = mean_sd(created), p = mean_sd(pruned);
        const auto sy = mean_sd(synapses), st = mean_sd(steps), ti = mean_sd(times);
        aggregates_csv << spec.id << ',' << spec.label << ',' << success.size() << ','
            << s.first << ',' << s.second << ',' << e.first << ',' << e.second << ','
            << a.first << ',' << a.second << ',' << b.first << ',' << d.first << ','
            << c.first << ',' << p.first << ',' << sy.first << ',' << st.first << ',' << ti.first << '\n';
        summary << "| " << spec.label << " (" << spec.hidden_e << "E/" << spec.hidden_i << "I) | "
            << std::fixed << std::setprecision(2) << s.first << " ± " << s.second << " | "
            << e.first << " ± " << e.second << " | " << a.first << " ± " << a.second << " | "
            << b.first << " | " << d.first << " | " << c.first << " | " << p.first << " | "
            << sy.first << " | " << st.first << " | " << ti.first << " s |\n";
    }

    summary << "\n## Interpretación de la hipótesis\n\n"
            << "La hipótesis de convergencia de tamaño se apoya si el grupo pequeño aumenta su población, "
            << "el grande la reduce y la distancia entre sus neuronas excitatorias ocultas finales se "
            << "reduce frente a la distancia inicial. El grupo intermedio sirve como punto de referencia.\n\n"
            << "No debe concluirse convergencia solo porque dos medias finales sean parecidas: revisar "
            << "también cada semilla, las neuronas nacidas/muertas, el rendimiento y las sinapsis. "
            << "Con 200 episodios por corrida, un resultado sin cambios puede significar que la ventana "
            << "es demasiado corta o que G no autorizó crecimiento; no demuestra que no exista un tamaño óptimo.\n\n"
            << "## Archivos\n\n"
            << "- `episodes.csv`: métricas por episodio, población, G y contadores estructurales.\n"
            << "- `learning_curve.csv`: rendimiento y tamaño por ventanas.\n"
            << "- `structural_events.csv`: UID y tick de cada nacimiento, muerte, sinaptogénesis y poda.\n"
            << "- `per_run.csv`: resultados individuales por semilla y tamaño.\n"
            << "- `aggregates.csv`: medias y desviaciones estándar.\n"
            << "- `paired_outcomes.csv`: escenarios donde cada tamaño gana o pierde en exclusiva.\n"
            << "- `models/`: cerebro final de cada semilla/tamaño.\n"
            << "- `experiment_manifest.json`: configuración completa para reproducibilidad.\n";

    std::cout << "Experimento de tamaño evolutivo finalizado. Informes: "
              << options.output_dir.string() << '\n';
}

} // namespace drhen
