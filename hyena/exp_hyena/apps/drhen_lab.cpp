// Banco de pruebas de habilidades. Mantiene el cerebro SNN y el motor de
// entrenamiento separados de la evaluación congelada y reproducible.
#include "drhen/agent.hpp"
#include "drhen/experiment.hpp"
#include "drhen/skill_world.hpp"
#include "options.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace drhen;

struct Options {
    std::vector<SkillTask> sequence{
        SkillTask::Navigate,
        SkillTask::AvoidHazard,
        SkillTask::CollectReturn,
        SkillTask::MovingHazard
    };
    std::uint64_t seed_start = 1;
    int seeds = 5;
    int train_episodes = 500;
    int eval_episodes = 100;
    int report_every = 100;
    int curve_eval_episodes = 50;
    int max_steps = 60;
    int width = 8;
    int height = 8;
    bool random_baseline = true;
    std::string csv = "drhen_lab_results.csv";
    std::string save;
    std::string abcd_dir;
    std::string size_compare_dir;
    std::string size_evolution_dir;
    int abcd_episodes = 500;
    int abcd_retention_episodes = 100;
    int size_episodes = 200;
    int size_small_e = 40;
    int size_small_i = 10;
    int size_large_e = 240;
    int size_large_i = 60;
    int size_rolling_window = 25;
    int size_seeds = 5;
    int size_medium_e = 120;
    int size_medium_i = 30;
    bool exploratory_growth = false;
    AgentConfig agent;
};

struct EpisodeMetrics {
    int episodes = 0;
    int successes = 0;
    int hazard_hits = 0;
    int timeouts = 0;
    int collections = 0;
    double steps = 0.0;
    double reward = 0.0;

    void add(const SkillStepResult& result, int steps_taken, double total_reward, bool collected) {
        ++episodes;
        successes += result.success ? 1 : 0;
        hazard_hits += result.hazard_hit ? 1 : 0;
        timeouts += result.timeout ? 1 : 0;
        collections += collected ? 1 : 0;
        steps += steps_taken;
        reward += total_reward;
    }
};

struct NetworkMetrics {
    double hidden_hz = 0.0;
    double output_hz = 0.0;
    std::size_t synapses = 0;
    double mean_weight = 0.0;
    double saturated_fraction = 0.0;
    std::uint64_t grown = 0;
    std::uint64_t pruned = 0;
};

struct EvaluationRow {
    std::string policy;
    std::uint64_t seed = 0;
    int stage = 0;
    std::string trained_task;
    SkillTask evaluated_task = SkillTask::Navigate;
    std::string evaluation_type = "retention";
    int training_episodes_seen = 0;
    EpisodeMetrics episodes;
    NetworkMetrics network;
};

std::vector<SkillTask> parse_sequence(const std::string& text) {
    std::vector<SkillTask> tasks;
    std::stringstream input(text);
    std::string item;
    while (std::getline(input, item, ',')) {
        if (!item.empty()) tasks.push_back(parse_skill_task(item));
    }
    if (tasks.empty()) throw std::invalid_argument("--sequence debe contener al menos una tarea");
    return tasks;
}

void usage() {
    std::cout
        << "D.R.H.E.N. Skill Lab\n\n"
        << "  --sequence LIST       tareas separadas por coma (navigate,avoid,collect_return,moving_hazard)\n"
        << "  --train-episodes N    episodios de entrenamiento por tarea (def. 500)\n"
        << "  --eval-episodes N     episodios para la matriz de retención (def. 100)\n"
        << "  --report-every N      evalúa la curva cada N episodios (def. 100; 0 desactiva)\n"
        << "  --curve-eval-episodes N episodios por punto de la curva (def. 50)\n"
        << "  --seeds N             semillas independientes (def. 5)\n"
        << "  --seed-start N        primera semilla (def. 1)\n"
        << "  --max-steps N         límite de pasos por episodio (def. 60)\n"
        << "  --width N --height N  dimensiones del mapa (def. 8x8)\n"
        << "  --csv PATH            CSV detallado (def. drhen_lab_results.csv)\n"
        << "  --save PATH           guarda el cerebro final\n"
        << "  --abcd DIR            ejecuta las cuatro variantes A/B/C/D\n"
        << "  --abcd-episodes N     episodios por tarea y grupo (def. 500)\n"
        << "  --retention-episodes N evaluación congelada final (def. 100)\n"
        << "  --growth-exploratory omite G para probar crecimiento con filtros/presupuestos activos\n"
        << "  --size-compare DIR    compara cerebro pequeño vs grande con topología fija\n"
        << "  --size-evolution DIR prueba autorregulación neuronal pequeño/medio/grande\n"
        << "  --size-seeds N        semillas emparejadas para --size-evolution (def. 5)\n"
        << "  --medium-hidden N --medium-hidden-i N (def. 120E/30I)\n"
        << "  --size-episodes N     episodios de navegación por tamaño (def. 200)\n"
        << "  --small-hidden N --small-hidden-i N (def. 40E/10I)\n"
        << "  --large-hidden N --large-hidden-i N (def. 240E/60I)\n"
        << "  --size-window N       ventana móvil de rendimiento (def. 25)\n"
        << "  --no-random-baseline  omite la política aleatoria de referencia\n"
        << "  --lr X --tau-elig X --window N --hidden N --credit global|routed\n"
        << "  --help                muestra esta ayuda\n\n"
        << "Ejemplo rápido:\n"
        << "  ./build/drhen_lab --seeds 2 --train-episodes 100 --eval-episodes 30\n";
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Falta el valor de " + flag);
            return argv[++i];
        };
        if (flag == "--sequence") options.sequence = parse_sequence(next());
        else if (flag == "--train-episodes") options.train_episodes = std::stoi(next());
        else if (flag == "--eval-episodes") options.eval_episodes = std::stoi(next());
        else if (flag == "--report-every") options.report_every = std::stoi(next());
        else if (flag == "--curve-eval-episodes") options.curve_eval_episodes = std::stoi(next());
        else if (flag == "--seeds") options.seeds = std::stoi(next());
        else if (flag == "--seed-start") options.seed_start = std::stoull(next());
        else if (flag == "--max-steps") options.max_steps = std::stoi(next());
        else if (flag == "--width") options.width = std::stoi(next());
        else if (flag == "--height") options.height = std::stoi(next());
        else if (flag == "--csv") options.csv = next();
        else if (flag == "--save") options.save = next();
        else if (flag == "--abcd") options.abcd_dir = next();
        else if (flag == "--abcd-episodes") options.abcd_episodes = std::stoi(next());
        else if (flag == "--retention-episodes") options.abcd_retention_episodes = std::stoi(next());
        else if (flag == "--size-compare") options.size_compare_dir = next();
        else if (flag == "--size-evolution") options.size_evolution_dir = next();
        else if (flag == "--size-seeds") options.size_seeds = std::stoi(next());
        else if (flag == "--medium-hidden") options.size_medium_e = std::stoi(next());
        else if (flag == "--medium-hidden-i") options.size_medium_i = std::stoi(next());
        else if (flag == "--size-episodes") options.size_episodes = std::stoi(next());
        else if (flag == "--small-hidden") options.size_small_e = std::stoi(next());
        else if (flag == "--small-hidden-i") options.size_small_i = std::stoi(next());
        else if (flag == "--large-hidden") options.size_large_e = std::stoi(next());
        else if (flag == "--large-hidden-i") options.size_large_i = std::stoi(next());
        else if (flag == "--size-window") options.size_rolling_window = std::stoi(next());
        else if (flag == "--growth-exploratory") options.exploratory_growth = true;
        else if (flag == "--no-random-baseline") options.random_baseline = false;
        else if (flag == "--help" || flag == "-h") { usage(); std::exit(0); }
        else if (parse_agent_flag(flag, next, options.agent)) {}
        else throw std::invalid_argument("Opción desconocida: " + flag);
    }
    if (options.seeds < 1 || options.train_episodes < 1 || options.eval_episodes < 1 ||
        options.report_every < 0 || options.curve_eval_episodes < 1 ||
        options.max_steps < 1 || options.width < 3 || options.height < 3 ||
        options.abcd_episodes < 1 || options.abcd_retention_episodes < 0 ||
        options.size_episodes < 1 || options.size_seeds < 1 || options.size_medium_e < 1 ||
        options.size_medium_i < 1 || options.size_small_e < 1 || options.size_small_i < 1 ||
        options.size_large_e < 1 || options.size_large_i < 1 || options.size_rolling_window < 1 ||
        options.size_small_e >= options.size_large_e || options.size_small_i >= options.size_large_i ||
        (!options.size_evolution_dir.empty() &&
         (options.size_small_e >= options.size_medium_e || options.size_medium_e >= options.size_large_e ||
          options.size_small_i >= options.size_medium_i || options.size_medium_i >= options.size_large_i))) {
        throw std::invalid_argument("Semillas, episodios y dimensiones deben ser positivos (mapa mínimo 3x3)");
    }
    return options;
}

EpisodeMetrics train_one_episode(Agent& agent, SkillWorld& world) {
    world.reset();
    SkillStepResult last;
    double total_reward = 0.0;
    bool collected = false;
    do {
        last = world.step(agent.act(world.observe()));
        total_reward += last.reward;
        collected = collected || last.collected;
        agent.reward(last.reward);
    } while (!last.done);

    agent.network().record_episode_result(last.success);
    EpisodeMetrics metrics;
    metrics.add(last, world.steps(), total_reward, collected);
    return metrics;
}

NetworkMetrics measure_network(const Network& network,
                               const std::vector<std::uint32_t>& spikes_before,
                               std::uint64_t ticks_before) {
    NetworkMetrics metrics;
    const auto spikes_after = network.spike_totals();
    const std::uint64_t elapsed_ticks = network.now() - ticks_before;
    double hidden_spikes = 0.0;
    double output_spikes = 0.0;
    std::size_t hidden_count = 0;
    std::size_t output_count = 0;
    for (std::uint32_t id = 0; id < network.neuron_count(); ++id) {
        if (network.layer(id) == Layer::Hidden && network.role(id) == Role::Excitatory) {
            hidden_spikes += static_cast<double>(spikes_after[id] - spikes_before[id]);
            ++hidden_count;
        } else if (network.layer(id) == Layer::Output && network.role(id) == Role::Excitatory) {
            output_spikes += static_cast<double>(spikes_after[id] - spikes_before[id]);
            ++output_count;
        }
    }
    if (elapsed_ticks > 0 && hidden_count > 0) {
        metrics.hidden_hz = hidden_spikes / static_cast<double>(hidden_count) /
                            static_cast<double>(elapsed_ticks) * 1000.0;
    }
    if (elapsed_ticks > 0 && output_count > 0) {
        metrics.output_hz = output_spikes / static_cast<double>(output_count) /
                            static_cast<double>(elapsed_ticks) * 1000.0;
    }
    metrics.synapses = network.synapse_count();
    const WeightStats weights = network.weight_stats();
    metrics.mean_weight = weights.mean;
    metrics.saturated_fraction = weights.saturated_fraction;
    metrics.grown = network.grown_total();
    metrics.pruned = network.pruned_total();
    return metrics;
}

EpisodeMetrics evaluate_snn(AgentConfig cfg, const Network& trained_network, SkillTask task,
                            const SkillWorldConfig& world_cfg, int episodes,
                            std::uint64_t agent_seed, std::uint64_t world_seed,
                            NetworkMetrics& network_metrics) {
    // Copia del cerebro: la evaluación no toca el agente que seguirá entrenando.
    Agent evaluator(cfg, Network(trained_network), agent_seed ^ 0xD1B54A32D192ED03ULL);
    // Los dos generadores del evaluador tienen semillas fijas por escenario:
    // así las etapas se comparan con la misma secuencia de ruido y sensores.
    evaluator.network().rng().reseed(agent_seed ^ 0x8CB92BA72F3D8DD7ULL);
    evaluator.set_learning(false);
    SkillWorld world(task, world_cfg, world_seed);

    const auto before_span = evaluator.network().spike_totals();
    std::vector<std::uint32_t> before(before_span.begin(), before_span.end());
    const std::uint64_t ticks_before = evaluator.network().now();
    EpisodeMetrics metrics;
    for (int e = 0; e < episodes; ++e) {
        world.reset();
        SkillStepResult last;
        double total_reward = 0.0;
        bool collected = false;
        do {
            last = world.step(evaluator.act(world.observe()));
            total_reward += last.reward;
            collected = collected || last.collected;
        } while (!last.done);
        metrics.add(last, world.steps(), total_reward, collected);
    }
    network_metrics = measure_network(evaluator.network(), before, ticks_before);
    return metrics;
}

EpisodeMetrics evaluate_random(SkillTask task, const SkillWorldConfig& world_cfg,
                               int episodes, std::uint64_t seed) {
    SkillWorld world(task, world_cfg, seed);
    Rng rng(seed ^ 0xE7037ED1A0B428DBULL);
    EpisodeMetrics metrics;
    for (int e = 0; e < episodes; ++e) {
        world.reset();
        SkillStepResult last;
        double total_reward = 0.0;
        bool collected = false;
        do {
            last = world.step(static_cast<int>(rng.below(SkillWorld::kActions)));
            total_reward += last.reward;
            collected = collected || last.collected;
        } while (!last.done);
        metrics.add(last, world.steps(), total_reward, collected);
    }
    return metrics;
}

EvaluationRow make_snn_row(const Options& options, const Agent& agent, SkillTask task,
                           std::uint64_t seed, int stage, const std::string& trained_task,
                           int eval_episodes = -1, const std::string& evaluation_type = "retention",
                           int training_episodes_seen = 0) {
    EvaluationRow row;
    row.policy = "snn";
    row.seed = seed;
    row.stage = stage;
    row.trained_task = trained_task;
    row.evaluated_task = task;
    row.evaluation_type = evaluation_type;
    row.training_episodes_seen = training_episodes_seen;
    const std::uint64_t world_seed = seed * 2000003ULL + static_cast<std::uint64_t>(task) * 7919ULL;
    const std::uint64_t agent_seed = seed * 1000003ULL + static_cast<std::uint64_t>(task) * 9176ULL;
    const int count = eval_episodes > 0 ? eval_episodes : options.eval_episodes;
    row.episodes = evaluate_snn(options.agent, agent.network(), task,
                                SkillWorldConfig{options.width, options.height, options.max_steps},
                                count, agent_seed, world_seed, row.network);
    return row;
}

EvaluationRow make_random_row(const Options& options, SkillTask task, std::uint64_t seed) {
    EvaluationRow row;
    row.policy = "random";
    row.seed = seed;
    row.stage = 0;
    row.trained_task = "none";
    row.evaluated_task = task;
    row.evaluation_type = "baseline";
    const std::uint64_t world_seed = seed * 2000003ULL + static_cast<std::uint64_t>(task) * 7919ULL;
    row.episodes = evaluate_random(task,
                                   SkillWorldConfig{options.width, options.height, options.max_steps},
                                   options.eval_episodes, world_seed);
    return row;
}

void write_row(std::ofstream& csv, const EvaluationRow& row) {
    const double n = static_cast<double>(std::max(row.episodes.episodes, 1));
    csv << row.policy << ',' << row.evaluation_type << ',' << row.seed << ',' << row.stage << ','
        << row.training_episodes_seen << ',' << row.trained_task << ','
        << skill_task_name(row.evaluated_task) << ',' << row.episodes.episodes << ','
        << 100.0 * row.episodes.successes / n << ','
        << 100.0 * row.episodes.hazard_hits / n << ','
        << 100.0 * row.episodes.timeouts / n << ','
        << 100.0 * row.episodes.collections / n << ','
        << row.episodes.steps / n << ',' << row.episodes.reward / n << ','
        << row.network.hidden_hz << ',' << row.network.output_hz << ','
        << row.network.synapses << ',' << row.network.mean_weight << ','
        << row.network.saturated_fraction << ',' << row.network.grown << ','
        << row.network.pruned << '\n';
}

void print_row(const EvaluationRow& row) {
    const double n = static_cast<double>(std::max(row.episodes.episodes, 1));
    std::cout << "  [" << row.policy << "/" << row.evaluation_type << "] " << skill_task_name(row.evaluated_task)
              << " éxito=" << std::fixed << std::setprecision(1)
              << (100.0 * row.episodes.successes / n) << "%"
              << " peligro=" << (100.0 * row.episodes.hazard_hits / n) << "%"
              << " timeout=" << (100.0 * row.episodes.timeouts / n) << "%"
              << " pasos=" << (row.episodes.steps / n);
    if (row.policy == "snn") {
        std::cout << " | spikes E ocultas=" << row.network.hidden_hz << " Hz"
                  << " | sinapsis=" << row.network.synapses;
    }
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        SkillWorldConfig world_cfg;
        world_cfg.width = options.width;
        world_cfg.height = options.height;
        world_cfg.max_steps = options.max_steps;

        if (!options.size_evolution_dir.empty()) {
            SizeEvolutionOptions evolution;
            evolution.output_dir = options.size_evolution_dir;
            evolution.episodes = static_cast<std::uint32_t>(options.size_episodes);
            evolution.seeds = static_cast<std::uint32_t>(options.size_seeds);
            evolution.seed_start = options.seed_start;
            evolution.small_hidden_e = static_cast<std::uint32_t>(options.size_small_e);
            evolution.small_hidden_i = static_cast<std::uint32_t>(options.size_small_i);
            evolution.medium_hidden_e = static_cast<std::uint32_t>(options.size_medium_e);
            evolution.medium_hidden_i = static_cast<std::uint32_t>(options.size_medium_i);
            evolution.large_hidden_e = static_cast<std::uint32_t>(options.size_large_e);
            evolution.large_hidden_i = static_cast<std::uint32_t>(options.size_large_i);
            evolution.rolling_window = static_cast<std::uint32_t>(options.size_rolling_window);
            evolution.exploratory_growth = options.exploratory_growth;
            evolution.world = world_cfg;
            run_size_evolution_experiment(options.agent, evolution);
            return 0;
        }

        if (!options.size_compare_dir.empty()) {
            SizeComparisonOptions comparison;
            comparison.output_dir = options.size_compare_dir;
            comparison.episodes = static_cast<std::uint32_t>(options.size_episodes);
            comparison.seed = options.seed_start;
            comparison.small_hidden_e = static_cast<std::uint32_t>(options.size_small_e);
            comparison.small_hidden_i = static_cast<std::uint32_t>(options.size_small_i);
            comparison.large_hidden_e = static_cast<std::uint32_t>(options.size_large_e);
            comparison.large_hidden_i = static_cast<std::uint32_t>(options.size_large_i);
            comparison.rolling_window = static_cast<std::uint32_t>(options.size_rolling_window);
            comparison.world = world_cfg;
            run_size_comparison(options.agent, comparison);
            return 0;
        }

        if (!options.abcd_dir.empty()) {
            Network initial = build_network(options.agent.params, options.agent.topology, options.seed_start);
            ABCDExperimentOptions experiment;
            experiment.output_dir = options.abcd_dir;
            experiment.tasks = options.sequence;
            experiment.episodes_per_task = static_cast<std::uint32_t>(options.abcd_episodes > 0 ? options.abcd_episodes : options.train_episodes);
            experiment.retention_episodes = static_cast<std::uint32_t>(std::max(0, options.abcd_retention_episodes));
            experiment.seed = options.seed_start;
            experiment.exploratory_growth = options.exploratory_growth;
            experiment.world = world_cfg;
            run_abcd_experiment(options.agent, initial, experiment);
            return 0;
        }

        std::ofstream csv(options.csv);
        if (!csv) throw std::runtime_error("No se pudo crear el CSV: " + options.csv);
        csv << "policy,evaluation_type,seed,stage,training_episodes_seen,trained_task,evaluated_task,episodes,"
               "success_pct,hazard_pct,timeout_pct,collection_pct,mean_steps,mean_return,hidden_hz,output_hz,"
               "synapses,mean_weight,saturated_fraction,grown,pruned\n";

        std::cout << "D.R.H.E.N. Skill Lab | SNN " << options.agent.topology.n_hidden_e
                  << "E/" << options.agent.topology.n_hidden_i << "I | credit="
                  << (options.agent.action_specific_credit ? "routed" : "global")
                  << " | mapa=" << options.width << 'x' << options.height
                  << " | semillas=" << options.seeds << "\n";
        std::cout << "Secuencia:";
        for (SkillTask task : options.sequence) std::cout << ' ' << skill_task_name(task);
        std::cout << "\nCSV: " << options.csv << "\n";

        std::vector<EvaluationRow> all_rows;
        const auto start_time = std::chrono::steady_clock::now();
        for (int seed_index = 0; seed_index < options.seeds; ++seed_index) {
            const std::uint64_t seed = options.seed_start + static_cast<std::uint64_t>(seed_index);
            std::cout << "\n=== Semilla " << seed << " ===\n";
            Agent agent(options.agent, seed);

            if (options.random_baseline) {
                for (SkillTask task : options.sequence) {
                    EvaluationRow row = make_random_row(options, task, seed);
                    write_row(csv, row);
                    print_row(row);
                    all_rows.push_back(row);
                }
            }

            // Stage 0: capacidad inicial del cerebro, antes de entrenar.
            for (SkillTask task : options.sequence) {
                EvaluationRow row = make_snn_row(options, agent, task, seed, 0, "none",
                                                 options.eval_episodes, "baseline", 0);
                write_row(csv, row);
                print_row(row);
                all_rows.push_back(row);
            }
            csv.flush();

            for (std::size_t stage = 0; stage < options.sequence.size(); ++stage) {
                const SkillTask training_task = options.sequence[stage];
                const std::uint64_t train_seed = seed * 3000017ULL +
                    static_cast<std::uint64_t>(stage + 1) * 65537ULL;
                SkillWorld training_world(training_task, world_cfg, train_seed);
                EpisodeMetrics training;
                EpisodeMetrics block;
                for (int episode = 1; episode <= options.train_episodes; ++episode) {
                    const EpisodeMetrics one = train_one_episode(agent, training_world);
                    training.episodes += one.episodes;
                    training.successes += one.successes;
                    training.hazard_hits += one.hazard_hits;
                    training.timeouts += one.timeouts;
                    training.collections += one.collections;
                    training.steps += one.steps;
                    training.reward += one.reward;
                    block.episodes += one.episodes;
                    block.successes += one.successes;
                    block.hazard_hits += one.hazard_hits;
                    block.timeouts += one.timeouts;
                    block.collections += one.collections;
                    block.steps += one.steps;
                    block.reward += one.reward;

                    const bool report = options.report_every > 0 &&
                        (episode % options.report_every == 0 || episode == options.train_episodes);
                    if (report) {
                        EvaluationRow curve = make_snn_row(options, agent, training_task, seed,
                            static_cast<int>(stage + 1), skill_task_name(training_task),
                            options.curve_eval_episodes, "learning_curve", episode);
                        write_row(csv, curve);
                        print_row(curve);
                        const double bn = static_cast<double>(std::max(block.episodes, 1));
                        std::cout << "    progreso " << episode << '/' << options.train_episodes
                                  << " | éxito train-bloque=" << (100.0 * block.successes / bn)
                                  << "% | colisiones=" << (100.0 * block.hazard_hits / bn) << "%\n";
                        block = EpisodeMetrics{};
                        all_rows.push_back(curve);
                        csv.flush();
                    }
                }
                const double n = static_cast<double>(std::max(training.episodes, 1));
                std::cout << "\nEtapa " << (stage + 1) << '/' << options.sequence.size()
                          << ": entrenamiento " << skill_task_name(training_task)
                          << " | éxito durante entrenamiento="
                          << std::fixed << std::setprecision(1)
                          << (100.0 * training.successes / n) << "%"
                          << " | colisiones=" << (100.0 * training.hazard_hits / n)
                          << "% | episodios=" << training.episodes << '\n';

                // Evalúa todas las habilidades con copias congeladas del cerebro.
                // La evaluación no actualiza pesos, homeostasis ni predictor de recompensa.
                for (SkillTask evaluated_task : options.sequence) {
                    EvaluationRow row = make_snn_row(options, agent, evaluated_task, seed,
                        static_cast<int>(stage + 1), skill_task_name(training_task),
                        options.eval_episodes, "retention", options.train_episodes);
                    write_row(csv, row);
                    print_row(row);
                    all_rows.push_back(row);
                }
                csv.flush();
            }
            std::cout << "Topología final: " << agent.network().neuron_count() << " neuronas, "
                      << agent.network().synapse_count() << " sinapsis; creadas="
                      << agent.network().grown_total() << ", podadas="
                      << agent.network().pruned_total() << '\n';
            if (!options.save.empty() && seed_index == options.seeds - 1) {
                agent.network().save(options.save);
                std::cout << "Cerebro final guardado en " << options.save << '\n';
            }
        }

        // Resumen agregado por variante/etapa/tarea. Las filas por semilla quedan en CSV.
        using Key = std::tuple<std::string, int, std::string>;
        std::map<Key, std::pair<double, int>> summary;
        for (const EvaluationRow& row : all_rows) {
            if (row.evaluation_type == "learning_curve") continue;
            const double rate = 100.0 * row.episodes.successes /
                                static_cast<double>(std::max(row.episodes.episodes, 1));
            auto& entry = summary[{row.policy, row.stage, skill_task_name(row.evaluated_task)}];
            entry.first += rate;
            ++entry.second;
        }
        std::cout << "\n=== Resumen medio entre semillas ===\n";
        for (const auto& [key, value] : summary) {
            std::cout << "  " << std::get<0>(key) << " | etapa " << std::get<1>(key)
                      << " | " << std::get<2>(key) << " = "
                      << std::fixed << std::setprecision(1)
                      << value.first / static_cast<double>(value.second) << "%\n";
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        std::cout << "\nExperimento terminado en " << std::fixed << std::setprecision(2)
                  << seconds << " s. Resultados: " << options.csv << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
