#pragma once

#include "drhen/agent.hpp"
#include "drhen/skill_world.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace drhen {

struct ABCDExperimentOptions {
    std::filesystem::path output_dir = "reports/abcd_experiment";
    std::vector<SkillTask> tasks{SkillTask::Navigate, SkillTask::AvoidHazard,
                                 SkillTask::CollectReturn, SkillTask::MovingHazard};
    std::uint32_t episodes_per_task = 500;
    std::uint32_t retention_episodes = 100;
    std::uint64_t seed = 1;
    // Modo exploratorio: omite la puerta G, pero conserva coactividad y presupuestos.
    bool exploratory_growth = false;
    float exploratory_correlation_threshold = 1.5F;
    std::uint32_t exploratory_structural_interval_ticks = 512;
    std::uint32_t exploratory_new_neurons_budget = 32;
    std::uint32_t exploratory_new_synapses_budget = 1024;
    std::uint32_t exploratory_max_new_synapses_per_event = 4;
    SkillWorldConfig world{};
};

// Ejecuta A/B/C/D en lockstep por tarea y episodio. Las cuatro variantes parten
// de la misma instantánea inicial y comparten semillas de entorno emparejadas,
// pero mantienen RNG de agente/red y estado de aprendizaje independientes.
void run_abcd_experiment(const AgentConfig& config, const Network& initial_brain,
                         const ABCDExperimentOptions& options);

// Comparación controlada del efecto del tamaño de la población oculta.
// Ambos modelos entrenan únicamente en Navigate, con semillas emparejadas
// del entorno, misma configuración de aprendizaje y topología fija.
struct SizeComparisonOptions {
    std::filesystem::path output_dir = "reports/size_comparison";
    std::uint32_t episodes = 200;
    std::uint64_t seed = 1;
    std::uint32_t small_hidden_e = 40;
    std::uint32_t small_hidden_i = 10;
    std::uint32_t large_hidden_e = 240;
    std::uint32_t large_hidden_i = 60;
    std::uint32_t rolling_window = 25;
    SkillWorldConfig world{};
};

void run_size_comparison(const AgentConfig& base_config,
                         const SizeComparisonOptions& options);

// Prueba de autorregulación del tamaño neuronal. Los tres tamaños iniciales
// entrenan con la misma política estructural completa y semillas emparejadas.
// La puerta G decide cuándo crecer; poda sináptica y neuronal siempre activas.
struct SizeEvolutionOptions {
    std::filesystem::path output_dir = "reports/size_evolution_navigation";
    std::uint32_t episodes = 200;
    std::uint32_t seeds = 5;
    std::uint64_t seed_start = 1;
    std::uint32_t small_hidden_e = 40, small_hidden_i = 10;
    std::uint32_t medium_hidden_e = 120, medium_hidden_i = 30;
    std::uint32_t large_hidden_e = 240, large_hidden_i = 60;
    std::uint32_t rolling_window = 25;
    float g_threshold = 0.45F;
    std::uint32_t required_consecutive = 2;
    std::uint32_t evaluation_window = 20;
    std::uint32_t structural_interval_ticks = 512;
    std::uint32_t neuron_min_age_ticks = 1000;
    std::uint32_t neuron_inactive_ticks = 20000;
    std::uint32_t new_neurons_budget = 32;
    std::uint32_t new_synapses_budget = 1024;
    float correlation_threshold = 1.5F;
    bool exploratory_growth = false; // true omite G; útil solo como control diagnóstico
    SkillWorldConfig world{};
};

void run_size_evolution_experiment(const AgentConfig& base_config,
                                   const SizeEvolutionOptions& options);

} // namespace drhen
