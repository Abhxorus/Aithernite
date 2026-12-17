// Entrenamiento continuo de D.R.H.E.N. en el gridworld.
// El agente nunca "termina de entrenar": las estaciones (reglas) cambian y el
// aprendizaje sigue activo todo el tiempo.

#include "drhen/agent.hpp"
#include "drhen/experiment.hpp"
#include "drhen/gridworld.hpp"
#include "options.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace drhen;

struct Phase {
    Season season;
    int episodes;
};

struct Options {
    std::vector<Phase> schedule{{Season::Normal, 1500}};
    std::uint64_t seed = 1;
    int report = 100;
    std::string csv;
    std::string save;
    std::string load;
    std::string abcd_dir;
    int abcd_episodes = 500;
    int abcd_retention_episodes = 100;
    bool exploratory_growth = false;
    bool random_policy = false;
    bool render = false;
    bool no_shaping = false;
    bool cue = false;
    int probe = 0;
    AgentConfig agent;
};

void usage() {
    std::cout << "Uso: drhen_train [opciones]\n"
                 "  --schedule normal:600,mirrored:600,swapped:600  estaciones y episodios (def. normal:1500)\n"
                 "  --seed N            semilla (def. 1)\n"
                 "  --report N          imprime cada N episodios (def. 100)\n"
                 "  --csv ruta          guarda un CSV por episodio\n"
                 "  --load ruta         continúa desde un cerebro guardado\n"
                 "  --save ruta         guarda el cerebro al terminar\n"
                 "  --abcd DIR          ejecuta experimento A/B/C/D en SkillWorld\n"
                 "  --abcd-episodes N   episodios por tarea y grupo (def. 500)\n"
                 "  --retention-episodes N evaluación congelada final (def. 100)\n"
                 "  --growth-exploratory omite G para probar crecimiento con filtros/presupuestos activos\n"
                 "  --random            política aleatoria (línea base)\n"
                 "  --no-shaping        recompensa dispersa (sin moldeado)\n"
                 "  --cue               añade la señal de contexto (qué regla está activa)\n"
                 "  --probe N           al final, N episodios con el aprendizaje congelado\n"
                 "  --render            dibuja el último episodio\n"
                 "  --lr X --tau-elig X --window N --max-rate X --hidden N   ajustes del cerebro\n"
                 "  --credit global|routed  asignación de crédito (def. routed)\n"
                 "  --clear-eligibility     consume las trazas tras cada recompensa\n"
                 "  --homeo-mode 0|1 --target-hidden Hz --target-output Hz --no-normalize\n";
}

std::vector<Phase> parse_schedule(const std::string& text) {
    std::vector<Phase> phases;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto colon = item.find(':');
        if (colon == std::string::npos) {
            throw std::invalid_argument("Formato de --schedule: estacion:episodios");
        }
        phases.push_back({parse_season(item.substr(0, colon)), std::stoi(item.substr(colon + 1))});
    }
    if (phases.empty()) {
        throw std::invalid_argument("--schedule vacío");
    }
    return phases;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Falta el valor de " + a);
            return argv[++i];
        };
        if (a == "--schedule") o.schedule = parse_schedule(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--report") o.report = std::stoi(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--save") o.save = next();
        else if (a == "--load") o.load = next();
        else if (a == "--abcd") o.abcd_dir = next();
        else if (a == "--abcd-episodes") o.abcd_episodes = std::stoi(next());
        else if (a == "--retention-episodes") o.abcd_retention_episodes = std::stoi(next());
        else if (a == "--growth-exploratory") o.exploratory_growth = true;
        else if (a == "--random") o.random_policy = true;
        else if (a == "--no-shaping") o.no_shaping = true;
        else if (a == "--cue") o.cue = true;
        else if (a == "--probe") o.probe = std::stoi(next());
        else if (a == "--render") o.render = true;
        else if (parse_agent_flag(a, next, o.agent)) {}
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else throw std::invalid_argument("Opción desconocida: " + a);
    }
    if (o.report < 0 || o.abcd_episodes < 1 || o.abcd_retention_episodes < 0) {
        throw std::invalid_argument("--report debe ser >= 0, --abcd-episodes > 0 y --retention-episodes >= 0");
    }
    return o;
}

struct Block {
    int episodes = 0, good = 0, bad = 0, timeout = 0;
    long steps = 0;
    double reward = 0.0;
    void add(const StepResult& last, int steps_taken, double total) {
        ++episodes;
        good += last.good;
        bad += last.bad;
        timeout += last.timeout;
        steps += steps_taken;
        reward += total;
    }
};

double layer_rate_hz(const Network& net, const std::vector<std::uint32_t>& before, Layer layer, std::uint64_t ticks) {
    const auto now = net.spike_totals();
    double spikes = 0;
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < net.neuron_count(); ++i) {
        if (net.layer(i) == layer && net.role(i) == Role::Excitatory) {
            spikes += now[i] - before[i];
            ++count;
        }
    }
    return (count == 0 || ticks == 0) ? 0.0 : spikes / static_cast<double>(count) / static_cast<double>(ticks) * 1000.0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parse(argc, argv);
        GridConfig grid;
        if (opt.no_shaping) grid.shaping = 0.0F;
        if (opt.cue) {
            grid.context_cue = true;
            opt.agent.topology.n_inputs = GridWorld::kObservations + GridWorld::kCueInputs;
        }
        if (!opt.abcd_dir.empty()) {
            Network initial = opt.load.empty() ? build_network(opt.agent.params, opt.agent.topology, opt.seed)
                                               : Network::load(opt.load);
            ABCDExperimentOptions experiment;
            experiment.output_dir = opt.abcd_dir;
            experiment.episodes_per_task = static_cast<std::uint32_t>(opt.abcd_episodes);
            experiment.retention_episodes = static_cast<std::uint32_t>(opt.abcd_retention_episodes);
            experiment.seed = opt.seed;
            experiment.exploratory_growth = opt.exploratory_growth;
            run_abcd_experiment(opt.agent, initial, experiment);
            return 0;
        }
        GridWorld world(grid, opt.seed * 7919ULL + 13ULL);

        Agent agent = opt.load.empty() ? Agent(opt.agent, opt.seed)
                                       : Agent(opt.agent, Network::load(opt.load), opt.seed);
        Rng random_rng(opt.seed + 99);

        std::ofstream csv;
        if (!opt.csv.empty()) {
            csv.open(opt.csv);
            csv << "episode,season,good,bad,timeout,steps,reward\n";
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "D.R.H.E.N. | neuronas=" << agent.network().neuron_count() << " sinapsis=" << agent.network().synapse_count()
                  << " | política=" << (opt.random_policy ? "aleatoria" : "cerebro SNN") << " | shaping="
                  << (opt.no_shaping ? "no" : "sí") << " | crédito="
                  << (opt.agent.action_specific_credit ? "enrutado" : "global")
                  << (opt.agent.clear_eligibility_after_reward ? " (consume trazas)" : "") << "\n";
        std::cout << "episodio  estación  éxito%  castigo%  timeout%  pasos  recomp.  Hz(oculta) Hz(salida)  w_medio  saturado%\n";

        int episode = 0;
        Block block;
        std::vector<std::uint32_t> spikes_before(agent.network().spike_totals().begin(), agent.network().spike_totals().end());
        std::uint64_t ticks_before = agent.network().now();

        for (const Phase& phase : opt.schedule) {
            world.set_season(phase.season);
            for (int e = 0; e < phase.episodes; ++e) {
                world.reset();
                StepResult last;
                double total = 0.0;
                do {
                    const int action = opt.random_policy ? static_cast<int>(random_rng.below(4)) : agent.act(world.observe());
                    last = world.step(action);
                    total += last.reward;
                    if (!opt.random_policy) agent.reward(last.reward);
                } while (!last.done);
                if (!opt.random_policy) agent.network().record_episode_result(last.good);
                block.add(last, world.steps(), total);
                ++episode;
                if (csv) {
                    csv << episode << ',' << season_name(phase.season) << ',' << last.good << ',' << last.bad << ','
                        << last.timeout << ',' << world.steps() << ',' << total << '\n';
                }
                if (opt.report > 0 && episode % opt.report == 0) {
                    const Network& net = agent.network();
                    const std::uint64_t ticks = net.now() - ticks_before;
                    const WeightStats ws = net.weight_stats();
                    const double n = block.episodes;
                    std::cout << std::setw(8) << episode << "  " << std::setw(8) << season_name(phase.season) << "  "
                              << std::setw(6) << 100.0 * block.good / n << "  " << std::setw(8) << 100.0 * block.bad / n
                              << "  " << std::setw(8) << 100.0 * block.timeout / n << "  " << std::setw(5)
                              << block.steps / n << "  " << std::setw(7) << block.reward / n << "  " << std::setw(10)
                              << layer_rate_hz(net, spikes_before, Layer::Hidden, ticks) << " " << std::setw(10)
                              << layer_rate_hz(net, spikes_before, Layer::Output, ticks) << "  " << std::setw(7) << ws.mean
                              << "  " << std::setw(8) << 100.0 * ws.saturated_fraction << "\n";
                    block = Block{};
                    spikes_before.assign(net.spike_totals().begin(), net.spike_totals().end());
                    ticks_before = net.now();
                }
            }
        }

        if (opt.probe > 0 && !opt.random_policy) {
            agent.set_learning(false);
            Block probe;
            for (int e = 0; e < opt.probe; ++e) {
                world.reset();
                StepResult last;
                double total = 0.0;
                do {
                    last = world.step(agent.act(world.observe()));
                    total += last.reward;
                } while (!last.done);
                probe.add(last, world.steps(), total);
            }
            std::cout << "PROBE (aprendizaje congelado, " << opt.probe << " episodios): éxito "
                      << 100.0 * probe.good / probe.episodes << "%  castigo " << 100.0 * probe.bad / probe.episodes
                      << "%  timeout " << 100.0 * probe.timeout / probe.episodes << "%\n";
            agent.set_learning(true);
        }

        if (opt.render) {
            world.reset();
            std::cout << "\nÚltimo escenario (A = objetivo normal, B = peligro normal, @ = agente):\n" << world.render();
        }
        if (!opt.save.empty()) {
            agent.network().save(opt.save);
            std::cout << "Cerebro guardado en " << opt.save << "\n";
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "Tiempo: " << secs << " s | ticks simulados: " << agent.network().now() << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
