// DRHEN Neural Architecture Lab — frente costo-precisión (paso 7).
//
// Para cada tarea y semilla entrena SNN (red completa y reducida, con y sin aprendizaje en la red)
// y controles sin pulsos de varios tamaños, y mide en evaluación congelada: acierto, operaciones por
// decisión y tiempo real por decisión en esta CPU. Las SNN se evalúan con la simulación densa
// original y con la de eventos sobre el MISMO cerebro. Los controles se miden tal como están
// implementados y con un producto matriz-vector ajustado ("ideal") para no castigarlos por asignaciones.
//
// Mide un hilo a la vez para que los tiempos sean comparables.

#include "drhen/lab/architectures.hpp"
#include "drhen/lab/tasks.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace drhen;
using namespace drhen::lab;
using Clock = std::chrono::steady_clock;

namespace {

struct Config {
    std::string label;      // nombre del punto
    std::string arch;
    std::string overrides;
    int hidden_e = 120;
    int hidden_i = 30;
};

struct Measure {
    double accuracy = 0.0;
    double ops = 0.0;        // eventos sinápticos o multiplicaciones-acumulación por decisión
    double us = 0.0;         // µs por decisión (solo act)
};

double ideal_dense_us(int n_in, int hidden, int actions) {
    // Capa lineal + activación + capa lineal con buffers fijos: cota inferior razonable de un MLP denso.
    std::vector<float> w1(static_cast<std::size_t>(n_in) * hidden, 0.01F), w2(static_cast<std::size_t>(hidden) * actions, 0.02F);
    std::vector<float> x(static_cast<std::size_t>(n_in), 0.5F), h(static_cast<std::size_t>(hidden)), y(static_cast<std::size_t>(actions));
    volatile float sink = 0.0F;
    const int reps = std::max(2000, 20000000 / std::max(1, n_in * hidden));
    const auto start = Clock::now();
    for (int r = 0; r < reps; ++r) {
        x[0] = static_cast<float>(r & 7);
        for (int j = 0; j < hidden; ++j) {
            float acc = 0.0F;
            const float* row = &w1[static_cast<std::size_t>(j) * n_in];
            for (int i = 0; i < n_in; ++i) acc += row[i] * x[static_cast<std::size_t>(i)];
            h[static_cast<std::size_t>(j)] = acc > 0.0F ? acc : 0.0F;
        }
        for (int k = 0; k < actions; ++k) {
            float acc = 0.0F;
            const float* row = &w2[static_cast<std::size_t>(k) * hidden];
            for (int j = 0; j < hidden; ++j) acc += row[j] * h[static_cast<std::size_t>(j)];
            y[static_cast<std::size_t>(k)] = acc;
        }
        sink = sink + y[0];
    }
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    return us / reps;
}

Measure evaluate(IBrain& trained, const std::string& task_name, std::uint64_t seed, int episodes, int window) {
    auto brain = trained.clone();
    brain->set_learning(false);
    auto task = make_task(task_name, seed, window);
    // Calentamiento (también construye el motor por eventos).
    for (int i = 0; i < 20; ++i) { task->reset(); brain->act(task->observe()); }
    Measure m;
    double total_us = 0.0;
    int correct = 0;
    double ops = 0.0;
    for (int i = 0; i < episodes; ++i) {
        task->reset();
        const Stimulus s = task->observe();
        const auto start = Clock::now();
        const int a = brain->act(s);
        total_us += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        correct += task->step(a).success ? 1 : 0;
        const auto& d = brain->last_decision();
        ops += static_cast<double>(d.synaptic_events) + static_cast<double>(d.dense_macs);
    }
    m.accuracy = static_cast<double>(correct) / episodes;
    m.us = total_us / episodes;
    m.ops = ops / episodes;
    return m;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_dir = "cost_frontier";
        int seeds = 5, train_episodes = 1500, eval_episodes = 500;
        std::vector<std::string> tasks = {"xor_and", "temporal_interval", "temporal_order"};
        for (int i = 1; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (f == "--seeds" && i + 1 < argc) seeds = std::stoi(argv[++i]);
            else if (f == "--train" && i + 1 < argc) train_episodes = std::stoi(argv[++i]);
            else if (f == "--eval" && i + 1 < argc) eval_episodes = std::stoi(argv[++i]);
            else if (f == "--tasks" && i + 1 < argc) {
                tasks.clear();
                std::stringstream ss(argv[++i]);
                for (std::string t; std::getline(ss, t, ',');) tasks.push_back(t);
            }
        }
        std::filesystem::create_directories(out_dir);
        std::ofstream csv(std::filesystem::path(out_dir) / "cost_frontier.csv");
        csv << "task,family,config,seed,accuracy,ops_per_decision,us_per_decision,ideal_dense_us,train_seconds\n";

        std::vector<Config> snn, ann;
        for (const auto& [h, hi] : {std::pair{30, 8}, std::pair{60, 15}, std::pair{120, 30}}) {
            snn.push_back({"stab_all_h" + std::to_string(h), "stab_all", "", h, hi});
            snn.push_back({"floor_h" + std::to_string(h), "eprop_symmetric", "eprop_lr=0", h, hi});
        }
 for (const int h : {4, 8, 16}) ann.push_back({"ann_times_h" + std::to_string(h), "ann_times", "mlp_lr=0.003,mlp_hidden=" + std::to_string(h)});
        for (const int h : {4, 8, 16, 32, 64}) {
            ann.push_back({"ann_counts_h" + std::to_string(h), "ann_counts", "mlp_lr=0.003,mlp_hidden=" + std::to_string(h)});
            ann.push_back({"ann_raster_h" + std::to_string(h), "ann_raster", "mlp_lr=0.001,mlp_hidden=" + std::to_string(h)});
        }

        for (const auto& task_name : tasks) {
            for (int seed = 1; seed <= seeds; ++seed) {
                std::vector<Config> all = snn;
                all.insert(all.end(), ann.begin(), ann.end());
                for (const auto& cfg : all) {
                    AgentConfig base;
                    base.topology.n_hidden_e = static_cast<std::uint32_t>(cfg.hidden_e);
                    base.topology.n_hidden_i = static_cast<std::uint32_t>(cfg.hidden_i);
                    base.window_ticks = 120;
                    auto spec = architecture_by_name(cfg.arch);
                    if (!cfg.overrides.empty()) apply_overrides(spec, cfg.overrides);
                    auto task = make_task(task_name, 1000 + static_cast<std::uint64_t>(seed), base.window_ticks);
                    auto brain = make_brain(spec, base, task->n_inputs(), task->n_actions(), static_cast<std::uint64_t>(seed));
                    const auto t0 = Clock::now();
                    for (int e = 0; e < train_episodes; ++e) {
                        task->reset();
                        const auto outcome = task->step(brain->act(task->observe()));
                        brain->reward(outcome.reward);
                        brain->end_episode(outcome.success);
                    }
                    const double train_s = std::chrono::duration<double>(Clock::now() - t0).count();
                    const std::uint64_t eval_seed = 5000 + static_cast<std::uint64_t>(seed);
                    const bool is_snn = cfg.arch == "stab_all" || cfg.arch == "eprop_symmetric";
                    auto write = [&](const std::string& family, const Measure& m, double ideal) {
                        csv << task_name << ',' << family << ',' << cfg.label << ',' << seed << ',' << m.accuracy << ',' << m.ops
                            << ',' << m.us << ',' << ideal << ',' << train_s << '\n';
                        csv.flush();
                    };
                    if (is_snn) {
                        auto* snn_brain = dynamic_cast<SpikingBrain*>(brain.get());
                        snn_brain->set_event_driven(false);
                        write("snn_dense", evaluate(*brain, task_name, eval_seed, eval_episodes, base.window_ticks), 0.0);
                        snn_brain->set_event_driven(true);
                        write("snn_events", evaluate(*brain, task_name, eval_seed, eval_episodes, base.window_ticks), 0.0);
                    } else {
                        const int n_in = task->n_inputs() * (cfg.arch == "ann_raster" ? base.window_ticks : cfg.arch == "ann_times" ? 2 : 1);
                        const int hidden = std::stoi(cfg.overrides.substr(cfg.overrides.find("mlp_hidden=") + 11));
                        write("ann", evaluate(*brain, task_name, eval_seed, eval_episodes, base.window_ticks),
                              ideal_dense_us(n_in, hidden, task->n_actions()));
                    }
                }
                std::cerr << task_name << " semilla " << seed << " lista\n";
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
