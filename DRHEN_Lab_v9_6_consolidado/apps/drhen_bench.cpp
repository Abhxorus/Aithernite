// Mide el aprendizaje en muchas semillas (en paralelo) para comparar
// configuraciones con estadística, no con una sola corrida afortunada.

#include "drhen/agent.hpp"
#include "drhen/gridworld.hpp"
#include "options.hpp"

#include <algorithm>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace drhen;

struct Phase {
    Season season;
    int episodes;
};

struct Result {
    std::vector<double> phase_success;  // éxito en los últimos `measure` episodios de cada fase
    std::vector<double> phase_head;     // éxito en los primeros `head` episodios (coste del cambio)
    std::size_t synapses_start = 0, synapses_end = 0;
    std::uint64_t grown = 0, pruned = 0;
};

Result run_seed(const AgentConfig& cfg, const GridConfig& grid, const std::vector<Phase>& schedule, int measure,
                int head, std::uint64_t seed) {
    Agent agent(cfg, seed);
    GridWorld world(grid, seed + 100);
    Result r;
    r.synapses_start = agent.network().synapse_count();
    for (const Phase& ph : schedule) {
        world.set_season(ph.season);
        int good = 0, n = 0, head_good = 0, head_n = 0;
        for (int e = 0; e < ph.episodes; ++e) {
            world.reset();
            StepResult last;
            do {
                last = world.step(agent.act(world.observe()));
                agent.reward(last.reward);
            } while (!last.done);
            if (e >= ph.episodes - measure) {
                ++n;
                good += last.good ? 1 : 0;
            }
            if (e < head) {
                ++head_n;
                head_good += last.good ? 1 : 0;
            }
        }
        r.phase_success.push_back(100.0 * good / std::max(n, 1));
        r.phase_head.push_back(100.0 * head_good / std::max(head_n, 1));
    }
    r.synapses_end = agent.network().synapse_count();
    r.grown = agent.network().grown_total();
    r.pruned = agent.network().pruned_total();
    return r;
}

std::vector<Phase> parse_schedule(const std::string& text) {
    std::vector<Phase> phases;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto c = item.find(':');
        phases.push_back({parse_season(item.substr(0, c)), std::stoi(item.substr(c + 1))});
    }
    return phases;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        AgentConfig cfg;
        GridConfig grid;
        std::vector<Phase> schedule{{Season::Normal, 1500}};
        int seeds = 10, measure = 300, jobs = 2, head = 50;
        bool cue = false;
        std::string label;
        float reward_scale = 1.0F;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("Falta el valor de " + a);
                return argv[++i];
            };
            if (a == "--seeds") seeds = std::stoi(next());
            else if (a == "--schedule") schedule = parse_schedule(next());
            else if (a == "--measure") measure = std::stoi(next());
            else if (a == "--jobs") jobs = std::stoi(next());
            else if (a == "--head") head = std::stoi(next());
            else if (a == "--cue") cue = true;
            else if (a == "--label") label = next();
            else if (a == "--no-shaping") grid.shaping = 0.0F;
            else if (a == "--reward-scale") reward_scale = std::stof(next());
            else if (parse_agent_flag(a, next, cfg)) {}
            else throw std::invalid_argument("Opción desconocida: " + a);
        }

        if (cue) {
            grid.context_cue = true;
            cfg.topology.n_inputs = GridWorld::kObservations + GridWorld::kCueInputs;
        }
        grid.good_reward *= reward_scale;
        grid.bad_reward *= reward_scale;
        grid.step_cost *= reward_scale;
        grid.shaping *= reward_scale;

        std::vector<std::future<Result>> pending;
        std::vector<Result> results(static_cast<std::size_t>(seeds));
        for (int base = 0; base < seeds; base += jobs) {
            pending.clear();
            for (int k = base; k < std::min(seeds, base + jobs); ++k) {
                pending.push_back(std::async(std::launch::async, run_seed, cfg, grid, schedule, measure, head,
                                             static_cast<std::uint64_t>(k + 1)));
            }
            for (std::size_t j = 0; j < pending.size(); ++j) results[static_cast<std::size_t>(base) + j] = pending[j].get();
        }

        std::cout << std::fixed << std::setprecision(2);
        if (!label.empty()) std::cout << "[" << label << "] ";
        for (std::size_t p = 0; p < schedule.size(); ++p) {
            std::vector<double> v;
            for (const Result& r : results) v.push_back(r.phase_success[p]);
            std::vector<double> sorted = v;
            std::sort(sorted.begin(), sorted.end());
            const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
            std::cout << season_name(schedule[p].season) << ": media " << mean << "% mediana "
                      << sorted[sorted.size() / 2] << "% mín " << sorted.front() << "% máx " << sorted.back() << "%";
            if (p + 1 < schedule.size()) std::cout << " | ";
        }
        std::cout << "\n  inicio de fase (primeros " << head << " ep.): ";
        for (std::size_t p = 0; p < schedule.size(); ++p) {
            double sum = 0;
            for (const Result& r : results) sum += r.phase_head[p];
            std::cout << (p ? " / " : "") << sum / static_cast<double>(results.size()) << "%";
        }
        double s0 = 0, s1 = 0, g = 0, pr = 0;
        for (const Result& r : results) {
            s0 += static_cast<double>(r.synapses_start);
            s1 += static_cast<double>(r.synapses_end);
            g += static_cast<double>(r.grown);
            pr += static_cast<double>(r.pruned);
        }
        const double k = static_cast<double>(results.size());
        std::cout << "\n  sinapsis: " << s0 / k << " -> " << s1 / k << " (crecidas " << g / k << ", podadas " << pr / k << ")";
        std::cout << "\n  por semilla:";
        for (const Result& r : results) {
            std::cout << " ";
            for (std::size_t p = 0; p < r.phase_success.size(); ++p) std::cout << (p ? "/" : "") << r.phase_success[p];
        }
        std::cout << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
