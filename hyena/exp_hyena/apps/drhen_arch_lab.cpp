// DRHEN Neural Architecture Lab: compara arquitecturas neuronales bajo
// exactamente las mismas tareas, semillas y condiciones de evaluación.
#include "drhen/lab/experiment_manager.hpp"
#include "options.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace drhen;
using namespace drhen::lab;

namespace {

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void usage() {
    std::cout <<
        "Uso: drhen_arch_lab --out DIR [opciones]\n\n"
        "  --archs a,b,c            arquitecturas (por defecto baseline,binary_pulse,temporal_pulse)\n"
        "  --tasks t1,t2            tareas (por defecto navigate,xor,temporal_order); 'all' = todas\n"
        "  --seeds N                réplicas (5)\n"
        "  --seed-start S           primera semilla (1)\n"
        "  --skill-train N          episodios de entrenamiento en tareas SkillWorld (300)\n"
        "  --skill-eval N           episodios de evaluación SkillWorld por condición (100)\n"
        "  --decision-train N       episodios en tareas lógicas/temporales (1500)\n"
        "  --decision-eval N        evaluación lógicas/temporales por condición (200)\n"
        "  --decision-window N      ticks por decisión en lógicas/temporales (120); skill usa --window (40)\n"
        "  --curve-points N         puntos de la curva de aprendizaje (10)\n"
        "  --curve-eval N           episodios por punto de curva (50)\n"
        "  --mlp-lr X               tasa de aprendizaje (Adam) de ann_counts/ann_raster (0.001)\n"
        "  --arch-override A:k=v,.. ajustes por arquitectura (lr, hz, readout_lr, mlp_lr, mlp_hidden, train_drop);\n"
        "                           se puede repetir\n"
        "  --threads N              hilos (por defecto: núcleos disponibles); no cambia los resultados\n"
        "  --no-noise               solo evaluación limpia\n"
        "  --no-random              sin política aleatoria de referencia\n"
        "  --episodes-csv           escribe episodes.csv\n"
        "  --verify-baseline        comprueba que 'baseline' reproduce al Agent original y termina\n"
        "  --list                   muestra arquitecturas y tareas\n"
        "  --language-reference     imprime los techos de n-grama del corpus de nextchar y termina\n"
        "  Además acepta las opciones comunes del agente (--hidden, --hidden-i, --window, --lr, ...).\n";
}

// Entrena legacy_agent y baseline con la misma semilla y episodios; compara
// acciones, pulsos totales y pesos finales.
bool verify_baseline(const AgentConfig& base) {
    bool all_equal = true;
    for (const std::string task_name : {"navigate", "moving_hazard", "xor", "temporal_order"}) {
        const auto probe = make_task(task_name, 1, base.window_ticks);
        auto legacy = make_brain(architecture_by_name("legacy_agent"), base, probe->n_inputs(), probe->n_actions(), 9);
        auto lab = make_brain(architecture_by_name("baseline"), base, probe->n_inputs(), probe->n_actions(), 9);
        auto task_a = make_task(task_name, 77, base.window_ticks);
        auto task_b = make_task(task_name, 77, base.window_ticks);
        bool equal = true;
        std::uint64_t decisions = 0;
        for (int episode = 0; episode < 60 && equal; ++episode) {
            task_a->reset();
            task_b->reset();
            for (int guard = 0; guard < 1000; ++guard) {
                const auto stim_a = task_a->observe();
                // El Agent original solo recibe intensidades: el baseline del
                // laboratorio recibe lo mismo para que la comparación sea válida.
                Stimulus stim_b;
                stim_b.intensities = task_b->observe().intensities;
                Stimulus stim_legacy;
                stim_legacy.intensities = stim_a.intensities;
                const int a = legacy->act(stim_legacy);
                const int b = lab->act(stim_b);
                ++decisions;
                if (a != b) { equal = false; break; }
                const auto ra = task_a->step(a);
                const auto rb = task_b->step(b);
                legacy->reward(ra.reward);
                lab->reward(rb.reward);
                if (ra.done) { legacy->end_episode(ra.success); lab->end_episode(rb.success); break; }
            }
        }
        const auto* na = legacy->network();
        const auto* nb = lab->network();
        if (equal) {
            equal = na->now() == nb->now() && na->synapses().size() == nb->synapses().size();
            for (std::size_t i = 0; equal && i < na->synapses().size(); ++i) {
                const auto& x = na->synapses()[i];
                const auto& y = nb->synapses()[i];
                equal = x.weight == y.weight && x.elig == y.elig && x.alive == y.alive;
            }
            for (std::size_t i = 0; equal && i < na->neuron_count(); ++i)
                equal = na->spike_totals()[i] == nb->spike_totals()[i];
        }
        std::cout << "  " << task_name << ": " << decisions << " decisiones, " << na->now() << " ticks -> "
                  << (equal ? "IDÉNTICOS" : "DIFERENTES") << "\n";
        all_equal = all_equal && equal;
    }
    return all_equal;
}

} // namespace

int main(int argc, char** argv) {
    try {
        ExperimentPlan plan;
        plan.threads = std::max(1U, std::thread::hardware_concurrency());
        bool verify = false;
        std::vector<std::string> args(argv + 1, argv + argc);
        std::size_t i = 0;
        auto next = [&]() -> std::string {
            if (i + 1 >= args.size()) throw std::invalid_argument("Falta el valor de " + args[i]);
            return args[++i];
        };
        bool have_out = false;
        for (; i < args.size(); ++i) {
            const std::string& f = args[i];
            if (f == "--help" || f == "-h") { usage(); return 0; }
            if (f == "--list") {
                std::cout << "Arquitecturas:\n";
                for (const auto& a : known_architectures())
                    std::cout << "  " << a << " — " << architecture_by_name(a).description << "\n";
                std::cout << "Tareas:\n";
                for (const auto& t : known_tasks()) std::cout << "  " << t << "\n";
                std::cout << "Tareas de lenguaje (no entran en 'all'):\n";
                for (const auto& t : language_tasks()) std::cout << "  " << t << "\n";
                return 0;
            }
            if (f == "--language-reference") {
                std::cout << "Corpus sintético: " << nextchar_corpus().size() << " símbolos. Muestra: "
                          << nextchar_text(0, 120) << "\n";
                for (const int k : {1, 2, 3, 4}) {
                    const auto r = nextchar_reference(k);
                    std::cout << "contexto " << k << ": constante " << 100.0 * r.majority_accuracy << " %, entropía de símbolos "
                              << r.unigram_bits << " bits | consulta por contexto (en muestra): acierto "
                              << 100.0 * r.lookup_accuracy << " %, " << r.lookup_bits << " bits, " << r.contexts
                              << " contextos\n";
                }
                return 0;
            }
            if (f == "--out") { plan.output_dir = next(); have_out = true; }
            else if (f == "--archs") plan.architectures = split(next());
            else if (f == "--tasks") {
                const std::string v = next();
                plan.tasks = v == "all" ? known_tasks() : split(v);
            }
            else if (f == "--seeds") plan.seeds = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--seed-start") plan.seed_start = std::stoull(next());
            else if (f == "--skill-train") plan.skill_train_episodes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--skill-eval") plan.skill_eval_episodes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--decision-train") plan.decision_train_episodes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--decision-eval") plan.decision_eval_episodes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--decision-window") plan.decision_window_ticks = std::stoi(next());
            else if (f == "--curve-points") plan.curve_points = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--curve-eval") plan.curve_eval_episodes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (f == "--mlp-lr") plan.mlp_learning_rate = std::stof(next());
            else if (f == "--arch-override") {
                const std::string v = next();
                const auto colon = v.find(':');
                if (colon == std::string::npos) throw std::invalid_argument("Formato: nombre:clave=valor,...");
                plan.overrides.emplace_back(v.substr(0, colon), v.substr(colon + 1));
            }
            else if (f == "--threads") plan.threads = static_cast<unsigned>(std::stoul(next()));
            else if (f == "--no-noise") plan.noise_conditions.resize(1);
            else if (f == "--no-random") plan.include_random_policy = false;
            else if (f == "--episodes-csv") plan.write_episodes = true;
            else if (f == "--verify-baseline") verify = true;
            else if (!parse_agent_flag(f, next, plan.base)) throw std::invalid_argument("Opción desconocida: " + f);
        }

        if (verify) {
            std::cout << "Verificando que 'baseline' reproduce al Agent original:\n";
            const bool ok = verify_baseline(plan.base);
            std::cout << (ok ? "Equivalencia confirmada.\n" : "ATENCIÓN: hay diferencias.\n");
            return ok ? 0 : 1;
        }
        if (!have_out) { usage(); return 2; }

        plan.progress = [](const std::string& msg) { std::cout << "  " << msg << std::endl; };
        const auto start = std::chrono::steady_clock::now();
        const auto results = run_experiment(plan);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "\n" << results.size() << " ejecuciones en " << seconds << " s. Informe: "
                  << (plan.output_dir / "summary.md").string() << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
