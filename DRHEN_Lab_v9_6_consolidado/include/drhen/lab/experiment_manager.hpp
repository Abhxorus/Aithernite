#pragma once

// DRHEN Neural Architecture Lab — administrador de experimentos.
//
// Protocolo común para todas las arquitecturas:
//  - Misma semilla de cerebro por réplica: el cableado (quién conecta con quién
//    y con qué peso) es idéntico entre arquitecturas; solo cambian los
//    mecanismos declarados en ArchitectureSpec.
//  - Mismas semillas de entorno por tarea y réplica, para entrenamiento, curva y
//    evaluación: todas ven los mismos episodios.
//  - Evaluación congelada sobre una copia del cerebro, en condiciones limpias y
//    con ruido en los pulsos (pérdida, desfase temporal, pulsos espurios).
//  - Métricas en tiempo simulado (ticks, pulsos, eventos sinápticos); el tiempo
//    de reloj se guarda aparte en timing.csv porque depende de la máquina.

#include "drhen/lab/architectures.hpp"
#include "drhen/lab/tasks.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace drhen::lab {

struct NoiseCondition {
    std::string name;
    InputNoise noise;
};

[[nodiscard]] std::vector<NoiseCondition> default_noise_conditions();

struct ExperimentPlan {
    std::filesystem::path output_dir = "reports/arch_lab";
    std::vector<std::string> architectures{"baseline", "binary_pulse", "temporal_pulse"};
    std::vector<std::string> tasks{"navigate", "xor", "temporal_order"};
    std::uint32_t seeds = 5;
    std::uint64_t seed_start = 1;

    // Episodios por familia: las tareas lógicas y temporales duran 1 decisión.
    std::uint32_t skill_train_episodes = 300;
    std::uint32_t skill_eval_episodes = 100;
    std::uint32_t decision_train_episodes = 1500;
    std::uint32_t decision_eval_episodes = 200;
    // Ventana de las tareas de una sola decisión (lógicas y temporales). Con 40
    // ticks el Baseline decide con 1-3 pulsos de salida y la precisión queda
    // limitada por ese ruido de lectura; 120 ticks separa cómputo de lectura.
    // SkillWorld conserva base.window_ticks (40, valor histórico).
    int decision_window_ticks = 120;

    std::uint32_t curve_points = 10;         // evaluaciones congeladas durante el entrenamiento
    std::uint32_t curve_eval_episodes = 50;
    std::uint32_t rolling_window = 50;       // para "episodios hasta aprender"
    float learned_threshold = 0.8F;

    std::vector<NoiseCondition> noise_conditions = default_noise_conditions();
    bool include_random_policy = true;
    bool write_episodes = false;             // episodes.csv (grande)
    // Hilos de trabajo (unidad = tarea x semilla). Los resultados son idénticos
    // con cualquier número de hilos; solo cambian los tiempos de reloj.
    unsigned threads = 1;

    AgentConfig base;                        // común a todas las arquitecturas
    float mlp_learning_rate = 1.0e-3F;       // Adam de los controles sin pulsos (barrido en semillas 101-102)
    // Ajustes por arquitectura: nombre -> "clave=valor,..." (ver apply_overrides).
    std::vector<std::pair<std::string, std::string>> overrides;
    SkillWorldConfig world;
    std::function<void(const std::string&)> progress;  // opcional
};

struct EvalStats {
    bool supported = true;              // false si la arquitectura no admite la condición
    float success_rate = 0.0F;
    float mean_reward = 0.0F;
    double input_spikes_per_decision = 0.0;
    double network_spikes_per_decision = 0.0;
    double synaptic_events_per_decision = 0.0;
    double dense_macs_per_decision = 0.0;    // controles sin pulsos
    double latency_ticks = -1.0;        // media del primer pulso de salida (-1 si nunca)
    double no_output_fraction = 0.0;    // decisiones sin ningún pulso de salida (azar)
    double bits_per_decision = -1.0;    // entropía cruzada media en bits (-1 si no aplica)
    std::uint64_t decisions = 0;
    double wall_us_per_decision = 0.0;  // informativo, no determinista
};

struct RunResult {
    std::string task;
    std::string family;
    std::string architecture;
    std::uint64_t seed = 0;
    std::uint32_t train_episodes = 0;
    float final_train_success = 0.0F;   // última ventana móvil de entrenamiento
    std::int64_t episodes_to_threshold = -1;
    std::vector<EvalStats> evaluations;  // una por condición de ruido, en orden del plan
    std::vector<std::pair<std::uint32_t, float>> curve;
    ResourceSnapshot resources{};
    double train_seconds = 0.0;          // informativo
};

// Ejecuta el plan completo y escribe los informes en output_dir (que no debe
// contener informes previos). Devuelve los resultados en memoria.
std::vector<RunResult> run_experiment(const ExperimentPlan& plan);

} // namespace drhen::lab
