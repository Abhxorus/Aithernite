#include "drhen/lab/experiment_manager.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace drhen::lab {

std::vector<NoiseCondition> default_noise_conditions() {
    std::vector<NoiseCondition> conditions;
    conditions.push_back({"clean", {}});
    InputNoise drop; drop.drop_prob = 0.2F;
    conditions.push_back({"drop20", drop});
    InputNoise jitter; jitter.jitter = 2;
    conditions.push_back({"jitter2", jitter});
    InputNoise background; background.background_rate = 0.02F;
    conditions.push_back({"background2", background});
    return conditions;
}

namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t mix(std::uint64_t a, std::uint64_t b, std::uint64_t salt) {
    std::uint64_t z = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x632BE59BD9B4E019ULL) ^ salt;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Clave estable por tarea: las semillas no dependen de qué otras tareas hay
// en el plan ni de su orden.
std::uint64_t task_key(const std::string& name) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const char c : name) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ULL; }
    return h;
}

bool is_skill_task(const std::string& name) {
    return name == "navigate" || name == "avoid" || name == "collect_return" || name == "moving_hazard";
}

int window_for(const std::string& task, const ExperimentPlan& plan) {
    return is_skill_task(task) ? plan.base.window_ticks : plan.decision_window_ticks;
}

constexpr std::uint64_t kTrainSalt = 0x11;
constexpr std::uint64_t kCurveSalt = 0x22;
constexpr std::uint64_t kEvalSalt = 0x33;
constexpr std::uint64_t kRandomSalt = 0x44;

// Política aleatoria uniforme expresada como un cerebro más.
class RandomBrain final : public IBrain {
public:
    RandomBrain(int actions, std::uint64_t seed) : name_("random_policy"), actions_(actions), rng_(seed) {}
    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    int act(const Stimulus&) override { return static_cast<int>(rng_.below(static_cast<std::uint32_t>(actions_))); }
    void reward(float) override {}
    void end_episode(bool) override {}
    void set_learning(bool) override {}
    bool set_input_noise(const InputNoise&) override { return true; }
    [[nodiscard]] std::unique_ptr<IBrain> clone() const override { return std::make_unique<RandomBrain>(*this); }
    [[nodiscard]] const DecisionStats& last_decision() const noexcept override { return stats_; }
    [[nodiscard]] ResourceSnapshot resources() const override { return {}; }

private:
    std::string name_;
    int actions_;
    Rng rng_;
    DecisionStats stats_{};
};

struct EpisodeRecord {
    bool success = false;
    float reward = 0.0F;
    std::uint32_t decisions = 0;
};

struct Accumulator {
    std::uint64_t decisions = 0, successes = 0, episodes = 0, no_output = 0, latency_count = 0;
    std::uint64_t bit_count = 0;
    double bits = 0.0;
    double reward = 0.0, input_spikes = 0.0, network_spikes = 0.0, events = 0.0, latency = 0.0, macs = 0.0;

    void decision(const DecisionStats& d) {
        ++decisions;
        input_spikes += d.input_spikes;
        network_spikes += d.network_spikes;
        events += static_cast<double>(d.synaptic_events);
        macs += static_cast<double>(d.dense_macs);
        if (d.first_output_tick >= 0) { latency += d.first_output_tick; ++latency_count; }
        if (d.output_spikes == 0 && d.dense_macs == 0) ++no_output;  // sin pulsos de salida: decisión al azar
    }
};

EpisodeRecord run_episode(IBrain& brain, ITask& task, bool learning, Accumulator* acc) {
    EpisodeRecord record;
    task.reset();
    // Las tareas de SkillWorld terminan por éxito, peligro o tiempo límite;
    // las lógicas y temporales en una decisión. El tope evita bucles infinitos.
    for (int guard = 0; guard < 100000; ++guard) {
        const int action = brain.act(task.observe());
        if (acc != nullptr && task.target() >= 0) {
            // Entropía cruzada de la política contra la acción correcta (solo si el cerebro la expone).
            const auto* policy = brain.policy();
            if (policy != nullptr && static_cast<std::size_t>(task.target()) < policy->size()) {
                acc->bits -= std::log2(std::max((*policy)[static_cast<std::size_t>(task.target())], 1.0e-6F));
                ++acc->bit_count;
            }
        }
        const TaskOutcome outcome = task.step(action);
        if (acc != nullptr) acc->decision(brain.last_decision());
        ++record.decisions;
        record.reward += outcome.reward;
        if (learning) brain.reward(outcome.reward);
        if (outcome.done) {
            record.success = outcome.success;
            if (learning) brain.end_episode(outcome.success);
            return record;
        }
    }
    throw std::runtime_error("Episodio sin terminar en " + task.name());
}

EvalStats evaluate(const IBrain& trained, const std::string& task_name, std::uint64_t env_seed,
                   std::uint32_t episodes, const InputNoise& noise, const ExperimentPlan& plan) {
    EvalStats stats;
    std::unique_ptr<IBrain> brain = trained.clone();
    brain->set_learning(false);
    if (!brain->set_input_noise(noise)) {
        stats.supported = false;
        return stats;
    }
    auto task = make_task(task_name, env_seed, window_for(task_name, plan), plan.world);
    Accumulator acc;
    const auto start = Clock::now();
    for (std::uint32_t e = 0; e < episodes; ++e) {
        const EpisodeRecord r = run_episode(*brain, *task, false, &acc);
        ++acc.episodes;
        acc.successes += r.success ? 1U : 0U;
        acc.reward += r.reward;
    }
    const double elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto n = static_cast<double>(std::max<std::uint64_t>(acc.decisions, 1));
    stats.success_rate = episodes == 0 ? 0.0F : static_cast<float>(acc.successes) / static_cast<float>(episodes);
    stats.mean_reward = episodes == 0 ? 0.0F : static_cast<float>(acc.reward / episodes);
    stats.input_spikes_per_decision = acc.input_spikes / n;
    stats.network_spikes_per_decision = acc.network_spikes / n;
    stats.synaptic_events_per_decision = acc.events / n;
    stats.dense_macs_per_decision = acc.macs / n;
    stats.latency_ticks = acc.latency_count == 0 ? -1.0 : acc.latency / static_cast<double>(acc.latency_count);
    stats.no_output_fraction = static_cast<double>(acc.no_output) / n;
    stats.decisions = acc.decisions;
    stats.bits_per_decision = acc.bit_count == 0 ? -1.0 : acc.bits / static_cast<double>(acc.bit_count);
    stats.wall_us_per_decision = elapsed_us / n;
    return stats;
}

// --- Estadística ---------------------------------------------------------------

double t_critical_95(std::size_t df) {
    static const double table[] = {0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                                   2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
                                   2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
    if (df == 0) return 0.0;
    return df <= 30 ? table[df] : 1.96;
}

struct Summary { std::size_t n = 0; double mean = 0, sd = 0, min = 0, max = 0; };

Summary summarize(const std::vector<double>& values) {
    Summary s;
    s.n = values.size();
    if (values.empty()) return s;
    s.min = *std::min_element(values.begin(), values.end());
    s.max = *std::max_element(values.begin(), values.end());
    for (const double v : values) s.mean += v;
    s.mean /= static_cast<double>(s.n);
    if (s.n > 1) {
        double var = 0.0;
        for (const double v : values) var += (v - s.mean) * (v - s.mean);
        s.sd = std::sqrt(var / static_cast<double>(s.n - 1));
    }
    return s;
}

std::string fmt(double v, int precision = 4) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(precision) << v;
    return o.str();
}

std::string pct(double v) { return fmt(100.0 * v, 1) + " %"; }

std::string json_escape(const std::string& s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

void ensure_empty_output(const std::filesystem::path& dir) {
    if (std::filesystem::exists(dir)) {
        if (!std::filesystem::is_directory(dir)) throw std::runtime_error("La salida no es una carpeta: " + dir.string());
        if (!std::filesystem::is_empty(dir))
            throw std::runtime_error("La carpeta de salida ya contiene informes; usa otra: " + dir.string());
    }
    std::filesystem::create_directories(dir);
}

std::ofstream open_csv(const std::filesystem::path& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << std::setprecision(8);
    return out;
}

// Métricas que se agregan y comparan de forma pareada.
struct MetricDef {
    std::string name;
    std::function<double(const RunResult&)> get;
};

std::vector<MetricDef> metric_defs(const ExperimentPlan& plan) {
    std::vector<MetricDef> defs;
    for (std::size_t c = 0; c < plan.noise_conditions.size(); ++c) {
        defs.push_back({"eval_" + plan.noise_conditions[c].name + "_success", [c](const RunResult& r) {
            return r.evaluations[c].supported ? static_cast<double>(r.evaluations[c].success_rate) : std::nan("");
        }});
    }
    defs.push_back({"final_train_success", [](const RunResult& r) { return static_cast<double>(r.final_train_success); }});
    defs.push_back({"episodes_to_threshold", [](const RunResult& r) {
        return r.episodes_to_threshold < 0 ? std::nan("") : static_cast<double>(r.episodes_to_threshold);
    }});
    defs.push_back({"network_spikes_per_decision", [](const RunResult& r) { return r.evaluations[0].network_spikes_per_decision; }});
    defs.push_back({"synaptic_events_per_decision", [](const RunResult& r) { return r.evaluations[0].synaptic_events_per_decision; }});
    defs.push_back({"latency_ticks", [](const RunResult& r) {
        return r.evaluations[0].latency_ticks < 0.0 ? std::nan("") : r.evaluations[0].latency_ticks;
    }});
    defs.push_back({"no_output_fraction", [](const RunResult& r) { return r.evaluations[0].no_output_fraction; }});
    defs.push_back({"synapses", [](const RunResult& r) { return static_cast<double>(r.resources.synapses); }});
    defs.push_back({"memory_bytes", [](const RunResult& r) { return static_cast<double>(r.resources.memory_bytes); }});
    defs.push_back({"operations_per_decision", [](const RunResult& r) {
        return r.evaluations[0].synaptic_events_per_decision + r.evaluations[0].dense_macs_per_decision;
    }});
    return defs;
}

void write_reports(const ExperimentPlan& plan, const std::vector<RunResult>& results,
                   const std::vector<ArchitectureSpec>& specs, double total_seconds) {
    const auto& dir = plan.output_dir;
    const auto& conds = plan.noise_conditions;

    // per_run.csv: determinista (sin tiempos de reloj).
    {
        auto out = open_csv(dir / "per_run.csv");
        out << "task,family,architecture,seed,train_episodes,final_train_success,episodes_to_threshold";
        for (const auto& c : conds) out << ",eval_" << c.name << "_success";
        out << ",input_spikes_per_decision,network_spikes_per_decision,synaptic_events_per_decision,"
               "dense_macs_per_decision,latency_ticks,no_output_fraction,neurons,synapses,plastic_synapses,memory_bytes,max_delay";
        // Columna extra solo si hay tareas de lenguaje: así los informes anteriores no cambian.
        const bool with_bits = std::any_of(results.begin(), results.end(),
                                           [](const RunResult& r) { return r.family == "language"; });
        if (with_bits) out << ",eval_clean_bits";
        out << '\n';
        for (const auto& r : results) {
            out << r.task << ',' << r.family << ',' << r.architecture << ',' << r.seed << ',' << r.train_episodes << ','
                << r.final_train_success << ',' << r.episodes_to_threshold;
            for (const auto& e : r.evaluations) {
                out << ',';
                if (e.supported) out << e.success_rate; else out << "NA";
            }
            const auto& clean = r.evaluations.front();
            out << ',' << clean.input_spikes_per_decision << ',' << clean.network_spikes_per_decision << ','
                << clean.synaptic_events_per_decision << ',' << clean.dense_macs_per_decision << ',' << clean.latency_ticks << ',' << clean.no_output_fraction
                << ',' << r.resources.neurons << ',' << r.resources.synapses << ',' << r.resources.plastic_synapses
                << ',' << r.resources.memory_bytes << ',' << r.resources.max_delay;
            if (with_bits) {
                out << ',';
                if (clean.bits_per_decision >= 0.0) out << clean.bits_per_decision;
            }
            out << '\n';
        }
    }
    // timing.csv: dependiente de la máquina.
    {
        auto out = open_csv(dir / "timing.csv");
        out << "task,architecture,seed,train_seconds,eval_clean_wall_us_per_decision\n";
        for (const auto& r : results)
            out << r.task << ',' << r.architecture << ',' << r.seed << ',' << r.train_seconds << ','
                << r.evaluations.front().wall_us_per_decision << '\n';
    }
    // learning_curve.csv
    {
        auto out = open_csv(dir / "learning_curve.csv");
        out << "task,architecture,seed,episode,eval_clean_success\n";
        for (const auto& r : results)
            for (const auto& [episode, success] : r.curve)
                out << r.task << ',' << r.architecture << ',' << r.seed << ',' << episode << ',' << success << '\n';
    }

    // Agregados y comparaciones pareadas contra baseline.
    const auto defs = metric_defs(plan);
    std::vector<std::string> archs;
    std::vector<std::string> tasks;
    for (const auto& r : results) {
        if (std::find(archs.begin(), archs.end(), r.architecture) == archs.end()) archs.push_back(r.architecture);
        if (std::find(tasks.begin(), tasks.end(), r.task) == tasks.end()) tasks.push_back(r.task);
    }
    auto find_run = [&](const std::string& task, const std::string& arch, std::uint64_t seed) -> const RunResult* {
        for (const auto& r : results)
            if (r.task == task && r.architecture == arch && r.seed == seed) return &r;
        return nullptr;
    };
    auto values = [&](const std::string& task, const std::string& arch, const MetricDef& m) {
        std::vector<double> v;
        for (const auto& r : results)
            if (r.task == task && r.architecture == arch) {
                const double x = m.get(r);
                if (!std::isnan(x)) v.push_back(x);
            }
        return v;
    };

    {
        auto out = open_csv(dir / "aggregates.csv");
        out << "task,architecture,metric,n,mean,sd,min,max\n";
        for (const auto& t : tasks)
            for (const auto& a : archs)
                for (const auto& m : defs) {
                    const auto s = summarize(values(t, a, m));
                    out << t << ',' << a << ',' << m.name << ',' << s.n << ',' << s.mean << ',' << s.sd << ','
                        << s.min << ',' << s.max << '\n';
                }
    }

    struct Paired { std::size_t n = 0; double mean = 0, low = 0, high = 0; int wins = 0, losses = 0, ties = 0; };
    auto paired = [&](const std::string& task, const std::string& arch, const std::string& ref, const MetricDef& m) {
        Paired p;
        std::vector<double> diffs;
        for (std::uint32_t k = 0; k < plan.seeds; ++k) {
            const auto seed = plan.seed_start + k;
            const auto* a = find_run(task, arch, seed);
            const auto* b = find_run(task, ref, seed);
            if (a == nullptr || b == nullptr) continue;
            const double x = m.get(*a), y = m.get(*b);
            if (std::isnan(x) || std::isnan(y)) continue;
            const double d = x - y;
            diffs.push_back(d);
            if (d > 1e-12) ++p.wins; else if (d < -1e-12) ++p.losses; else ++p.ties;
        }
        const auto s = summarize(diffs);
        p.n = s.n;
        p.mean = s.mean;
        const double half = s.n > 1 ? t_critical_95(s.n - 1) * s.sd / std::sqrt(static_cast<double>(s.n)) : 0.0;
        p.low = s.mean - half;
        p.high = s.mean + half;
        return p;
    };
    const bool has_baseline = std::find(archs.begin(), archs.end(), "baseline") != archs.end();
    if (has_baseline) {
        auto out = open_csv(dir / "paired_vs_baseline.csv");
        out << "task,architecture,metric,n,mean_diff,ci95_low,ci95_high,wins,losses,ties\n";
        for (const auto& t : tasks)
            for (const auto& a : archs) {
                if (a == "baseline") continue;
                for (const auto& m : defs) {
                    const auto p = paired(t, a, "baseline", m);
                    out << t << ',' << a << ',' << m.name << ',' << p.n << ',' << p.mean << ',' << p.low << ','
                        << p.high << ',' << p.wins << ',' << p.losses << ',' << p.ties << '\n';
                }
            }
    }

    // summary.md
    {
        std::ofstream md(dir / "summary.md");
        md << "# DRHEN Neural Architecture Lab — resumen\n\n";
        md << "Réplicas: " << plan.seeds << " (semillas " << plan.seed_start << "–" << plan.seed_start + plan.seeds - 1
           << "). Episodios de entrenamiento: " << plan.skill_train_episodes << " (skill) / "
           << plan.decision_train_episodes << " (lógicas y temporales). Evaluación congelada: "
           << plan.skill_eval_episodes << " / " << plan.decision_eval_episodes << " episodios por condición. Ventana de decisión: "
           << plan.base.window_ticks << " ticks (skill) / " << plan.decision_window_ticks << " ticks (lógicas y temporales).\n\n";
        md << "Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia "
              "se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en "
              "los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.\n\n";
        md << "## Arquitecturas\n\n| Nombre | Mecanismos |\n|---|---|\n";
        for (const auto& s : specs) md << "| `" << s.name << "` | " << s.description << " |\n";
        if (plan.include_random_policy) md << "| `random_policy` | Acción uniforme al azar (referencia) |\n";

        for (const auto& t : tasks) {
            const auto probe = make_task(t, 1, window_for(t, plan), plan.world);
            md << "\n## " << t << " (" << probe->family() << ")\n\n";
            if (probe->majority_rate() > 0.0F)
                md << "Mejor política constante: " << pct(probe->majority_rate()) << ".\n\n";
            md << "| Arquitectura | Eval limpia";
            for (std::size_t c = 1; c < conds.size(); ++c) md << " | " << conds[c].name;
            md << " | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta "
               << static_cast<int>(plan.learned_threshold * 100) << " % | Sinapsis o parámetros |\n|---";
            for (std::size_t c = 0; c < conds.size(); ++c) md << "|---";
            md << "|---|---|---|---|---|\n";
            for (const auto& a : archs) {
                md << "| `" << a << "`";
                for (std::size_t c = 0; c < conds.size(); ++c) {
                    const auto s = summarize(values(t, a, defs[c]));
                    if (s.n == 0) md << " | n/a";
                    else md << " | " << pct(s.mean) << " ± " << fmt(100.0 * s.sd, 1);
                }
                const auto spikes = summarize(values(t, a, defs[conds.size() + 2]));
                const auto events = summarize(values(t, a, defs[conds.size() + 8]));
                const auto latency = summarize(values(t, a, defs[conds.size() + 4]));
                const auto learned = summarize(values(t, a, defs[conds.size() + 1]));
                const auto synapses = summarize(values(t, a, defs[conds.size() + 6]));
                std::size_t runs = 0;
                for (const auto& r : results) if (r.task == t && r.architecture == a) ++runs;
                md << " | " << fmt(spikes.mean, 1) << " | " << fmt(events.mean, 0) << " | "
                   << (latency.n == 0 ? std::string("—") : fmt(latency.mean, 1)) << " | "
                   << (learned.n == 0 ? std::string("nunca") : fmt(learned.mean, 0) + " (" + std::to_string(learned.n) + "/" + std::to_string(runs) + ")")
                   << " | " << fmt(synapses.mean, 0) << " |\n";
            }
            if (has_baseline) {
                md << "\nDiferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, "
                      "victorias/derrotas/empates por semilla):\n\n";
                for (const auto& a : archs) {
                    if (a == "baseline" || a == "random_policy") continue;
                    const auto p = paired(t, a, "baseline", defs[0]);
                    if (p.n == 0) continue;
                    md << "- `" << a << "`: " << (p.mean >= 0 ? "+" : "") << fmt(100.0 * p.mean, 1) << " pp [" << fmt(100.0 * p.low, 1)
                       << ", " << fmt(100.0 * p.high, 1) << "], " << p.wins << "/" << p.losses << "/" << p.ties << "\n";
                }
            }
        }
        md << "\n## Lectura\n\n"
              "- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.\n"
              "- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; "
              "el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.\n"
              "- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia "
              "producen el mismo tren de pulsos.\n"
              "- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.\n";
        md << "\nTiempo total: " << fmt(total_seconds, 1) << " s (ver timing.csv).\n";
    }

    // experiment_manifest.json
    {
        std::ofstream js(dir / "experiment_manifest.json");
        const auto& p = plan.base.params;
        js << "{\n  \"lab\": \"DRHEN Neural Architecture Lab\",\n  \"brain_format\": \"DRHN v7\",\n";
        js << "  \"seeds\": " << plan.seeds << ",\n  \"seed_start\": " << plan.seed_start << ",\n";
        js << "  \"skill_train_episodes\": " << plan.skill_train_episodes << ",\n  \"skill_eval_episodes\": "
           << plan.skill_eval_episodes << ",\n  \"decision_train_episodes\": " << plan.decision_train_episodes
           << ",\n  \"decision_eval_episodes\": " << plan.decision_eval_episodes << ",\n  \"curve_points\": "
           << plan.curve_points << ",\n  \"curve_eval_episodes\": " << plan.curve_eval_episodes
           << ",\n  \"rolling_window\": " << plan.rolling_window << ",\n  \"learned_threshold\": " << plan.learned_threshold << ",\n";
        js << "  \"tasks\": [";
        for (std::size_t i = 0; i < plan.tasks.size(); ++i) js << (i ? ", " : "") << '"' << plan.tasks[i] << '"';
        js << "],\n  \"noise_conditions\": [\n";
        for (std::size_t i = 0; i < conds.size(); ++i) {
            const auto& c = conds[i];
            js << "    {\"name\": \"" << c.name << "\", \"drop_prob\": " << c.noise.drop_prob << ", \"jitter\": "
               << c.noise.jitter << ", \"background_rate\": " << c.noise.background_rate << "}" << (i + 1 < conds.size() ? "," : "") << "\n";
        }
        js << "  ],\n  \"architectures\": [\n";
        for (std::size_t i = 0; i < specs.size(); ++i) {
            const auto& s = specs[i];
            js << "    {\"name\": \"" << s.name << "\", \"description\": \"" << json_escape(s.description)
               << "\", \"encoder\": \"" << encoder_name(s.encoder.kind) << "\", \"max_rate\": " << s.encoder.max_rate
               << ", \"period\": " << s.encoder.period << ", \"max_latency\": " << s.encoder.max_latency
               << ", \"decoder\": \"" << decoder_name(s.decoder) << "\", \"delay_in_hidden\": [" << int(s.in_hidden.min) << ", "
               << int(s.in_hidden.max) << "], \"delay_hidden_hidden\": [" << int(s.hidden_hidden.min) << ", "
               << int(s.hidden_hidden.max) << "], \"delay_hidden_output\": [" << int(s.hidden_output.min) << ", "
               << int(s.hidden_output.max) << "], \"legacy_agent\": " << (s.legacy_agent ? "true" : "false")
               << ", \"non_spiking\": " << (s.mlp ? "true" : "false")
               << ", \"lr\": " << (s.lr > 0.0F ? s.lr : plan.base.params.lr)
               << ", \"target_hz\": " << (s.target_hz > 0.0F ? s.target_hz : plan.base.params.target_hz_hidden)
               << ", \"readout\": " << (s.readout ? "true" : "false")
               << ", \"freeze_network\": " << (s.freeze_network ? "true" : "false")
               << ", \"readout_lr\": " << s.readout_lr
               << ", \"readout_bins\": " << s.readout_bins
               << ", \"readout_entropy\": " << s.readout_entropy
               << ", \"readout_lr_decay\": " << s.readout_lr_decay
               << ", \"network_anneal\": " << s.network_anneal
               << ", \"network_rule\": \"" << (s.network_rule == NetworkRule::Eprop ? "eprop" : "routed_stdp") << "\""
               << ", \"eprop_feedback\": \"" << (s.eprop_feedback == EpropFeedback::Symmetric ? "symmetric" : "random") << "\""
               << ", \"eprop_lr\": " << s.eprop_lr
               << ", \"eprop_adam\": " << (s.eprop_adam ? "true" : "false")
               << ", \"eprop_supervised\": " << (s.eprop_supervised ? "true" : "false")
               << ", \"train_drop\": " << s.train_noise.drop_prob;
            if (s.mlp) js << ", \"mlp_features\": \"" << mlp_features_name(s.mlp_features) << "\", \"mlp_hidden\": "
                          << s.mlp_hidden << ", \"mlp_learning_rate\": " << s.mlp_learning_rate
                          << ", \"mlp_training\": \"actor-critic, Monte Carlo returns gamma 0.9, Adam, entropy 0.01, greedy evaluation\"";
            js << "}"
               << (i + 1 < specs.size() ? "," : "") << "\n";
        }
        js << "  ],\n  \"common\": {\"window_ticks\": " << plan.base.window_ticks << ", \"decision_window_ticks\": "
           << plan.decision_window_ticks << ", \"hidden_excitatory\": "
           << plan.base.topology.n_hidden_e << ", \"hidden_inhibitory\": " << plan.base.topology.n_hidden_i
           << ", \"group_size\": " << plan.base.topology.group_size << ", \"tau_m\": " << p.tau_m << ", \"lr\": " << p.lr
           << ", \"target_hz_hidden\": " << p.target_hz_hidden << ", \"action_specific_credit\": "
           << (plan.base.action_specific_credit ? "true" : "false") << "},\n";
        js << "  \"seed_protocol\": \"brain seed = replica seed (same wiring across architectures); environment seeds "
              "derived per task and replica, shared by all architectures\",\n";
        js << "  \"threads\": " << plan.threads << ",\n";
        js << "  \"compiler\": \"" <<
#if defined(_MSC_VER)
            "MSVC " << _MSC_VER
#elif defined(__clang__)
            "clang " << __clang_major__ << "." << __clang_minor__
#elif defined(__GNUC__)
            "gcc " << __GNUC__ << "." << __GNUC_MINOR__
#else
            "unknown"
#endif
           << "\"\n}\n";
    }
}

} // namespace

namespace {

// Una unidad de trabajo = una tarea y una semilla, con todas las arquitecturas.
// Las unidades no comparten estado: se pueden ejecutar en paralelo y el
// resultado no depende del número de hilos ni del orden de ejecución.
struct UnitOutput {
    std::vector<RunResult> runs;
    std::string episodes_csv;
};

UnitOutput run_unit(const ExperimentPlan& plan, const std::vector<ArchitectureSpec>& specs,
                    const std::string& task_name, std::uint64_t seed,
                    const std::function<void(const std::string&)>& progress) {
    UnitOutput out;
    std::ostringstream episodes;
    episodes << std::setprecision(8);
    const int window_ticks = window_for(task_name, plan);
    const auto probe = make_task(task_name, 1, window_ticks, plan.world);
    const bool skill = is_skill_task(task_name);
    AgentConfig base = plan.base;
    base.window_ticks = window_ticks;
    const std::uint64_t key = task_key(task_name);
    const std::uint32_t train_n = skill ? plan.skill_train_episodes : plan.decision_train_episodes;
    const std::uint32_t eval_n = skill ? plan.skill_eval_episodes : plan.decision_eval_episodes;
    const std::uint64_t train_seed = mix(seed, key, kTrainSalt);
    const std::uint64_t curve_seed = mix(seed, key, kCurveSalt);
    // Mismos episodios en todas las condiciones: el efecto del ruido queda pareado.
    const std::uint64_t eval_seed = mix(seed, key, kEvalSalt);

    std::vector<std::unique_ptr<IBrain>> brains;
    std::vector<std::string> names;
    for (const auto& spec : specs) {
        brains.push_back(make_brain(spec, base, probe->n_inputs(), probe->n_actions(), seed));
        // Ruido de entrenamiento: la evaluación congelada (y las curvas) fijan el suyo.
        if (spec.train_noise.active() && !brains.back()->set_input_noise(spec.train_noise))
            throw std::invalid_argument(spec.name + " no admite ruido de entrenamiento");
        names.push_back(spec.name);
    }
    if (plan.include_random_policy) {
        brains.push_back(std::make_unique<RandomBrain>(probe->n_actions(), mix(seed, key, kRandomSalt)));
        names.push_back("random_policy");
    }

    for (std::size_t b = 0; b < brains.size(); ++b) {
        IBrain& brain = *brains[b];
        const bool is_random = names[b] == "random_policy";
        if (progress) progress(task_name + " | " + names[b] + " | semilla " + std::to_string(seed));

        RunResult run;
        run.task = task_name;
        run.family = probe->family();
        run.architecture = names[b];
        run.seed = seed;
        run.train_episodes = is_random ? 0 : train_n;

        const std::uint32_t points = std::max<std::uint32_t>(1, plan.curve_points);
        auto curve_eval = [&](std::uint32_t episode) {
            const auto s = evaluate(brain, task_name, curve_seed, plan.curve_eval_episodes, {}, plan);
            run.curve.emplace_back(episode, s.success_rate);
        };

        if (!is_random) {
            auto task = make_task(task_name, train_seed, window_ticks, plan.world);
            std::deque<int> rolling;
            int rolling_sum = 0;
            if (plan.curve_eval_episodes > 0) curve_eval(0);
            const auto start = Clock::now();
            double curve_seconds = 0.0;
            const std::uint32_t interval = std::max<std::uint32_t>(1, train_n / points);
            for (std::uint32_t e = 1; e <= train_n; ++e) {
                const EpisodeRecord r = run_episode(brain, *task, true, nullptr);
                if (plan.write_episodes)
                    episodes << task_name << ',' << names[b] << ',' << seed << ',' << e << ','
                             << (r.success ? 1 : 0) << ',' << r.reward << ',' << r.decisions << '\n';
                rolling.push_back(r.success ? 1 : 0);
                rolling_sum += r.success ? 1 : 0;
                if (rolling.size() > plan.rolling_window) { rolling_sum -= rolling.front(); rolling.pop_front(); }
                if (run.episodes_to_threshold < 0 && rolling.size() == plan.rolling_window &&
                    static_cast<float>(rolling_sum) >= plan.learned_threshold * static_cast<float>(plan.rolling_window))
                    run.episodes_to_threshold = e;
                if (plan.curve_eval_episodes > 0 && (e % interval == 0 || e == train_n)) {
                    const auto c0 = Clock::now();
                    curve_eval(e);
                    curve_seconds += std::chrono::duration<double>(Clock::now() - c0).count();
                }
            }
            run.train_seconds = std::chrono::duration<double>(Clock::now() - start).count() - curve_seconds;
            run.final_train_success = rolling.empty() ? 0.0F
                : static_cast<float>(rolling_sum) / static_cast<float>(rolling.size());
        }

        for (const auto& condition : plan.noise_conditions) {
            run.evaluations.push_back(evaluate(brain, task_name, eval_seed, eval_n, condition.noise, plan));
        }
        if (is_random) run.final_train_success = run.evaluations.front().success_rate;
        run.resources = brain.resources();
        out.runs.push_back(std::move(run));
    }
    out.episodes_csv = episodes.str();
    return out;
}

} // namespace

std::vector<RunResult> run_experiment(const ExperimentPlan& plan) {
    if (plan.architectures.empty() || plan.tasks.empty() || plan.seeds == 0)
        throw std::invalid_argument("El plan necesita arquitecturas, tareas y al menos una semilla");
    if (plan.noise_conditions.empty() || plan.noise_conditions.front().noise.active())
        throw std::invalid_argument("La primera condición de evaluación debe ser limpia");
    std::vector<ArchitectureSpec> specs;
    for (const auto& name : plan.architectures) {
        specs.push_back(architecture_by_name(name));
        if (specs.back().mlp) specs.back().mlp_learning_rate = plan.mlp_learning_rate;
        for (const auto& [target, assignments] : plan.overrides)
            if (target == name) apply_overrides(specs.back(), assignments);
    }
    for (const auto& [target, assignments] : plan.overrides)
        if (std::find(plan.architectures.begin(), plan.architectures.end(), target) == plan.architectures.end())
            throw std::invalid_argument("Ajuste para una arquitectura que no está en el plan: " + target);
    for (const auto& task : plan.tasks)
        if (!is_known_task(task)) throw std::invalid_argument("Tarea desconocida: " + task);

    ensure_empty_output(plan.output_dir);

    struct Unit { std::string task; std::uint64_t seed; };
    std::vector<Unit> units;
    for (const auto& task : plan.tasks)
        for (std::uint32_t k = 0; k < plan.seeds; ++k) units.push_back({task, plan.seed_start + k});
    std::vector<UnitOutput> outputs(units.size());

    std::mutex progress_mutex;
    const std::function<void(const std::string&)> progress = [&](const std::string& msg) {
        if (!plan.progress) return;
        const std::lock_guard<std::mutex> lock(progress_mutex);
        plan.progress(msg);
    };

    const auto overall = Clock::now();
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto worker = [&]() {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= units.size()) return;
            try {
                outputs[i] = run_unit(plan, specs, units[i].task, units[i].seed, progress);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(failure_mutex);
                if (!failure) failure = std::current_exception();
                next = units.size();
                return;
            }
        }
    };
    const unsigned threads = std::max(1U, std::min<unsigned>(plan.threads == 0 ? 1U : plan.threads,
                                                            static_cast<unsigned>(units.size())));
    if (threads == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }
    if (failure) std::rethrow_exception(failure);

    std::vector<RunResult> results;
    for (auto& o : outputs)
        for (auto& r : o.runs) results.push_back(std::move(r));
    if (plan.write_episodes) {
        auto csv = open_csv(plan.output_dir / "episodes.csv");
        csv << "task,architecture,seed,episode,success,reward,decisions\n";
        for (const auto& o : outputs) csv << o.episodes_csv;
    }
    const double total = std::chrono::duration<double>(Clock::now() - overall).count();
    write_reports(plan, results, specs, total);
    return results;
}

} // namespace drhen::lab
