#include "drhen/agent.hpp"
#include "drhen/skill_world.hpp"

#include <SFML/Graphics.hpp>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui-SFML.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using drhen::Agent;
using drhen::AgentConfig;
using drhen::EvolutionConfig;
using drhen::SkillTask;
using drhen::SkillWorld;
using drhen::SkillWorldConfig;

constexpr unsigned kWindowWidth = 1600;
constexpr unsigned kWindowHeight = 960;
constexpr unsigned kWorldTextureSize = 720;
constexpr std::uint64_t kWorldSeedSalt = 0xD1B54A32D192ED03ULL;
constexpr std::uint64_t kEvalSeedSalt = 0x94D049BB133111EBULL;

std::uint64_t next_brain_seed(std::uint64_t seed) noexcept {
    // SplitMix64: genera una semilla nueva reproducible sin depender de random_device.
    std::uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return z == 0 ? 1 : z;
}

const char* structural_event_name(drhen::StructuralEventType type) noexcept {
    switch (type) {
        case drhen::StructuralEventType::SynapseCreated: return "synapse_created";
        case drhen::StructuralEventType::SynapsePruned: return "synapse_pruned";
        case drhen::StructuralEventType::NeuronBorn: return "neuron_born";
        case drhen::StructuralEventType::NeuronPruned: return "neuron_pruned";
    }
    return "unknown";
}

const std::array<SkillTask, 4> kCurriculum{
    SkillTask::Navigate,
    SkillTask::AvoidHazard,
    SkillTask::CollectReturn,
    SkillTask::MovingHazard
};

const char* task_label(SkillTask task) {
    switch (task) {
        case SkillTask::Navigate: return "Navegacion";
        case SkillTask::AvoidHazard: return "Evasion";
        case SkillTask::CollectReturn: return "Recolectar y regresar";
        case SkillTask::MovingHazard: return "Peligro movil";
    }
    return "Desconocida";
}

const char* action_label(int action) {
    switch (action) {
        case 0: return "ARRIBA";
        case 1: return "ABAJO";
        case 2: return "IZQUIERDA";
        case 3: return "DERECHA";
    }
    return "SIN DECISION";
}

struct LoadedModel {
    std::string path;
    drhen::Network network;
    drhen::TopologySpec topology;
    std::array<double, 4> success{};
    bool evaluated = false;

    LoadedModel(std::string source, drhen::Network brain, drhen::TopologySpec spec)
        : path(std::move(source)), network(std::move(brain)), topology(spec) {}
};

// El adaptador de Skill Lab reconstruye la plantilla inicial y acepta el sufijo
// de neuronas ocultas creado por neurogénesis (también slots podados).

struct EpisodeRecord {
    bool success = false;
    bool hazard = false;
    bool timeout = false;
    bool collected = false;
    int steps = 0;
    float reward = 0.0F;
    std::uint64_t hidden_spikes = 0;
    std::uint64_t output_spikes = 0;
};

struct EvaluationResult {
    int episodes = 0;
    int successes = 0;
    int hazards = 0;
    int timeouts = 0;
    double mean_steps = 0.0;
    double mean_reward = 0.0;
};

void build_default_dock_layout(bool force);

class DrhenVisualizer {
public:
    DrhenVisualizer()
        : worldTexture_(sf::Vector2u{kWorldTextureSize, kWorldTextureSize}) {
        // Las opciones evolutivas quedan disponibles desde el primer cerebro.
        // El modo conservador exige G; el botón de prueba permite abrir la puerta
        // experimental sin desactivar límites de conexiones, neuronas ni coactividad.
        evolutionDefaults_.policy = drhen::StructuralFull;
        evolutionDefaults_.require_gating = true;
        evolutionDefaults_.max_new_neurons_per_event = 1;
        evolutionDefaults_.max_new_synapses_per_event = 16;
        newBrainHiddenE_ = agentConfig_.topology.n_hidden_e;
        newBrainHiddenI_ = agentConfig_.topology.n_hidden_i;
        reset_brain();
    }

    void run_frame() {
        const int count = std::clamp(actionsPerFrame_, 1, 128);
        if (training_ && agent_ && world_) {
            for (int i = 0; i < count && training_; ++i) advance_one_decision();
        }
        // Los entrenadores A/B avanzan de forma independiente, pero dentro del mismo frame.
        for (int i = 0; i < count; ++i) {
            if (parallelA_ && parallelA_->running) advance_parallel(*parallelA_, 0);
            if (parallelB_ && parallelB_->running) advance_parallel(*parallelB_, 1);
        }
    }

    void advance_one_decision() {
        if (!agent_ || !world_) return;
        const int oldX = world_->agent_x();
        const int oldY = world_->agent_y();
        lastAction_ = agent_->act(world_->observe());
        const auto result = world_->step(lastAction_);
        agent_->reward(result.reward);
        ++decisionTicks_;
        if (spikeLog_) {
            for (const auto id : agent_->network().last_spikes())
                spikeLog_ << decisionTicks_ << ',' << id << ','
                          << static_cast<int>(agent_->network().role(id)) << ','
                          << static_cast<int>(agent_->network().layer(id)) << '\n';
            spikeLog_.flush();
        }
        std::vector<std::uint32_t> recent;
        recent.reserve(agent_->network().last_spikes().size());
        for (const auto id : agent_->network().last_spikes())
            if (agent_->network().layer(id) == drhen::Layer::Hidden) recent.push_back(id);
        spikeHistory_.push_back(std::move(recent));
        if (spikeHistory_.size() > 180) spikeHistory_.pop_front();

        episodeReward_ += result.reward;
        lastReward_ = result.reward;
        lastCollected_ = lastCollected_ || result.collected;
        trail_.push_back({world_->agent_x(), world_->agent_y()});
        if (trail_.size() > 120) trail_.pop_front();
        previousPosition_ = {oldX, oldY};

        if (result.done) {
            EpisodeRecord record;
            record.success = result.success;
            record.hazard = result.hazard_hit;
            record.timeout = result.timeout;
            record.collected = lastCollected_;
            record.steps = world_->steps();
            record.reward = episodeReward_;
            const auto& net = agent_->network();
            const auto& layout = agent_->layout();
            const auto spikes = net.spike_totals();
            for (std::uint32_t id = layout.first_hidden_e; id < layout.first_output; ++id)
                record.hidden_spikes += spikes[id];
            for (std::uint32_t id = layout.first_output; id < layout.total(); ++id)
                record.output_spikes += spikes[id];
            register_episode(record);
        }
    }

    void start_current_task() {
        if (sessionFinished_) begin_experiment_session();
        curriculumMode_ = false;
        training_ = true;
        add_event(std::string("Entrenamiento iniciado: ") + task_label(currentTask_));
    }

    void start_curriculum() {
        if (sessionFinished_) begin_experiment_session();
        curriculumMode_ = true;
        currentStage_ = 0;
        stageEpisodes_ = 0;
        set_task(kCurriculum[0]);
        training_ = true;
        add_event("Curriculum iniciado. El mismo cerebro recorrera las cuatro tareas.");
    }

    void pause_or_resume() {
        training_ = !training_;
        add_event(training_ ? "Entrenamiento reanudado." : "Entrenamiento pausado.");
    }

    void set_task_by_index(int index) {
        index = std::clamp(index, 0, static_cast<int>(kCurriculum.size()) - 1);
        curriculumMode_ = false;
        currentStage_ = index;
        stageEpisodes_ = 0;
        set_task(kCurriculum[static_cast<std::size_t>(index)]);
    }

    void reset_episode() {
        if (!world_) return;
        world_->reset();
        trail_.clear();
        episodeReward_ = 0.0F;
        lastReward_ = 0.0F;
        lastAction_ = -1;
        lastCollected_ = false;
        add_event("Entorno reiniciado; el cerebro conserva lo aprendido.");
    }

    void reset_brain() {
        // No perder el resumen de la sesión anterior al crear otro cerebro.
        if (!sessionDir_.empty()) {
            if (!sessionFinished_) {
                sessionAborted_ = true;
                sessionFinishedAt_ = timestamp_now();
            }
            save_report(false);
        }
        training_ = false;
        curriculumMode_ = false;
        currentStage_ = 0;
        stageEpisodes_ = 0;
        totalEpisodes_ = 0;
        totalSuccesses_ = 0;
        totalHazards_ = 0;
        totalTimeouts_ = 0;
        episodeReward_ = 0.0F;
        lastReward_ = 0.0F;
        lastAction_ = -1;
        lastCollected_ = false;
        lastEvaluation_.reset();
        taskEpisodes_.fill(0);
        taskSuccesses_.fill(0);
        taskHazards_.fill(0);
        taskTimeouts_.fill(0);
        successHistory_.clear();
        rewardHistory_.clear();
        episodeHistory_.clear();
        spikeHistory_.clear();
        decisionTicks_ = 0;
        events_.clear();
        trail_.clear();
        agent_ = std::make_unique<Agent>(agentConfig_, baseSeed_);
        // Si el usuario aumenta E/I para el siguiente cerebro, el presupuesto
        // evolutivo no puede quedar por debajo de la topología recién creada.
        EvolutionConfig appliedEvolution = evolutionDefaults_;
        const auto neuronSlots = static_cast<std::uint32_t>(agent_->network().neuron_count());
        const auto synapsesNow = static_cast<std::uint32_t>(agent_->network().synapse_count());
        if (appliedEvolution.max_neurons_total < neuronSlots) {
            appliedEvolution.max_neurons_total = neuronSlots + 32U;
        }
        if (appliedEvolution.max_synapses_total < synapsesNow) {
            appliedEvolution.max_synapses_total = synapsesNow + 1024U;
        }
        agent_->network().set_evolution_config(appliedEvolution);
        evolutionDefaults_ = appliedEvolution;
        agent_->set_learning(learningEnabled_);
        currentTask_ = SkillTask::Navigate;
        world_ = std::make_unique<SkillWorld>(currentTask_, worldConfig_, baseSeed_ ^ kWorldSeedSalt);
        begin_experiment_session();
        add_event(std::string("Nueva sesion experimental: ") + sessionDir_.string());
    }

    EvaluationResult evaluate_current_task(int episodes = 50) {
        if (!agent_ || !world_) return {};
        Agent evaluator(agentConfig_, agent_->network(), baseSeed_ ^ kEvalSeedSalt ^ static_cast<std::uint64_t>(totalEpisodes_));
        evaluator.set_learning(false);
        SkillWorld evalWorld(currentTask_, worldConfig_, baseSeed_ ^ (kWorldSeedSalt + kEvalSeedSalt + static_cast<std::uint64_t>(totalEpisodes_)));

        EvaluationResult result;
        result.episodes = episodes;
        double steps = 0.0;
        double rewards = 0.0;
        for (int ep = 0; ep < episodes; ++ep) {
            evalWorld.reset();
            drhen::SkillStepResult step;
            double episodeReward = 0.0;
            do {
                const int action = evaluator.act(evalWorld.observe());
                step = evalWorld.step(action);
                episodeReward += step.reward;
                evaluator.reward(step.reward); // no-op mientras learning=false
            } while (!step.done);

            result.successes += step.success ? 1 : 0;
            result.hazards += step.hazard_hit ? 1 : 0;
            result.timeouts += step.timeout ? 1 : 0;
            steps += evalWorld.steps();
            rewards += episodeReward;
        }
        result.mean_steps = episodes > 0 ? steps / episodes : 0.0;
        result.mean_reward = episodes > 0 ? rewards / episodes : 0.0;
        lastEvaluation_ = result;
        std::ostringstream msg;
        msg << "Evaluacion congelada " << task_label(currentTask_) << ": "
            << result.successes << "/" << result.episodes << " exitos.";
        add_event(msg.str());
        return result;
    }

    void save_brain() {
        if (!agent_) return;
        try {
            const std::filesystem::path outputPath(brainSavePath_);
            if (outputPath.has_parent_path()) std::filesystem::create_directories(outputPath.parent_path());
            agent_->network().save(outputPath);
            add_event(std::string("Cerebro guardado: ") + outputPath.string() + " (estado de Network).");
        } catch (const std::exception& e) {
            add_event(std::string("Error al guardar cerebro: ") + e.what());
        }
    }

    void save_report(bool markFinished = false) {
        if (sessionDir_.empty()) {
            add_event("No hay una sesion experimental activa para guardar.");
            return;
        }
        if (markFinished) {
            training_ = false;
            curriculumMode_ = false;
            sessionFinished_ = true;
            sessionAborted_ = false;
            sessionFinishedAt_ = timestamp_now();
        }
        // Asegura que también los cambios estructurales ocurridos desde el último
        // cierre de episodio estén presentes en el guardado manual.
        append_structural_events();
        if (episodeLog_) episodeLog_.flush();
        if (spikeLog_) spikeLog_.flush();
        if (structuralLog_) structuralLog_.flush();
        lastReportSavedAt_ = timestamp_now();
        write_session_summary();
        add_event(std::string(markFinished ? "Informe final guardado: " : "Informe guardado: ")
                  + (sessionDir_ / "summary.md").string());
    }

    void request_new_brain() {
        // OpenPopup debe ejecutarse desde el mismo ID stack donde se dibuja el
        // BeginPopupModal. Las llamadas hechas dentro de otras ventanas hacían
        // que el botón pareciera no responder.
        newBrainModalRequested_ = true;
        if (!modelA_) newBrainSlotChoice_ = 0;
        else if (!modelB_) newBrainSlotChoice_ = 1;
        else newBrainSlotChoice_ = -1;
    }

    int default_free_brain_slot() const noexcept {
        if (!modelA_) return 0;
        if (!modelB_) return 1;
        return -1;
    }

    bool slot_can_be_replaced(int slot) const noexcept {
        if (slot == 0) return !parallelA_ || !parallelA_->running;
        if (slot == 1) return !parallelB_ || !parallelB_->running;
        return false;
    }

    double estimate_initial_synapses() const noexcept {
        const auto& t = agentConfig_.topology;
        const double e = static_cast<double>(newBrainHiddenE_);
        const double outputs = static_cast<double>(t.n_actions * t.group_size);
        double expected =
            t.n_inputs * e * t.p_in_hid +
            t.n_inputs * outputs * t.p_in_out +
            e * std::max(0.0, e - 1.0) * t.p_hid_hid +
            e * outputs * t.p_hid_out +
            e * newBrainHiddenI_ * t.p_e_to_i +
            newBrainHiddenI_ * e * t.p_i_to_e;
        if (t.winner_take_all) {
            expected += outputs; // salidas -> interneuronas WTA
            expected += t.n_actions * (outputs - t.group_size); // WTA -> otros grupos
        }
        return expected;
    }

    void create_new_brain() {
        newBrainHiddenE_ = std::clamp(newBrainHiddenE_, 8, 5000);
        newBrainHiddenI_ = std::clamp(newBrainHiddenI_, 0, 2000);
        const int slot = (modelA_ || modelB_) && default_free_brain_slot() < 0
            ? newBrainSlotChoice_ : default_free_brain_slot();
        if (slot < 0 || slot > 1 || !slot_can_be_replaced(slot)) {
            add_event("No se creó el cerebro: selecciona un espacio A/B disponible o detén su entrenamiento.");
            return;
        }

        agentConfig_.topology.n_hidden_e = newBrainHiddenE_;
        agentConfig_.topology.n_hidden_i = newBrainHiddenI_;
        baseSeed_ = next_brain_seed(baseSeed_);
        ++brainGeneration_;
        reset_brain();

        try {
            const std::filesystem::path modelDir = "models";
            std::filesystem::create_directories(modelDir);
            const auto modelPath = modelDir / ("brain_g" + std::to_string(brainGeneration_) +
                "_seed_" + std::to_string(baseSeed_) + "_" + timestamp_now() + ".bin");
            agent_->network().save(modelPath);
            auto snapshot = std::make_unique<LoadedModel>(
                modelPath.string(), agent_->network(), agentConfig_.topology);

            // No permitir que un entrenador terminado vuelva a escribir sobre
            // el slot recién asignado usando una copia vieja del cerebro.
            if (slot == 0) {
                parallelA_.reset();
                modelA_ = std::move(snapshot);
                std::snprintf(modelPathA_, sizeof(modelPathA_), "%s", modelPath.string().c_str());
            } else {
                parallelB_.reset();
                modelB_ = std::move(snapshot);
                std::snprintf(modelPathB_, sizeof(modelPathB_), "%s", modelPath.string().c_str());
            }
            networkViewSelection_ = 0; // ver en vivo el nuevo cerebro activo
            explorerSource_ = 0;
            selectedNeuron_ = 0;
            add_event("Nuevo cerebro creado y asignado a " + std::string(slot == 0 ? "A" : "B") +
                " | generacion=" + std::to_string(brainGeneration_) +
                " | semilla=" + std::to_string(baseSeed_) +
                " | ocultas E=" + std::to_string(newBrainHiddenE_) +
                " | ocultas I=" + std::to_string(newBrainHiddenI_) +
                " | neuronas=" + std::to_string(agent_->network().active_neuron_count()) +
                " | sinapsis=" + std::to_string(agent_->network().synapse_count()) +
                " | archivo=" + modelPath.string());
        } catch (const std::exception& e) {
            add_event(std::string("El cerebro se creó, pero no pudo asignarse/guardarse en A/B: ") + e.what());
        }
    }

    void draw_world_image() {
        if (!world_) return;
        worldTexture_.clear(sf::Color(13, 19, 31));

        constexpr float margin = 42.0F;
        constexpr float cell = 79.5F;
        constexpr int width = 8;
        constexpr int height = 8;
        const float boardSize = cell * width;
        const float offsetX = (static_cast<float>(kWorldTextureSize) - boardSize) * 0.5F;
        const float offsetY = (static_cast<float>(kWorldTextureSize) - boardSize) * 0.5F;
        (void)margin;

        sf::RectangleShape board({boardSize + 8.0F, boardSize + 8.0F});
        board.setPosition({offsetX - 4.0F, offsetY - 4.0F});
        board.setFillColor(sf::Color(20, 29, 45));
        board.setOutlineColor(sf::Color(53, 70, 94));
        board.setOutlineThickness(2.0F);
        worldTexture_.draw(board);

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                sf::RectangleShape tile({cell - 3.0F, cell - 3.0F});
                tile.setPosition({offsetX + x * cell + 1.5F, offsetY + y * cell + 1.5F});
                const bool alternate = ((x + y) % 2) == 0;
                tile.setFillColor(alternate ? sf::Color(25, 37, 56) : sf::Color(22, 33, 50));
                tile.setOutlineThickness(1.0F);
                tile.setOutlineColor(sf::Color(39, 54, 75));
                worldTexture_.draw(tile);
            }
        }

        // Rastro de la trayectoria reciente.
        for (std::size_t i = 0; i < trail_.size(); ++i) {
            const auto& p = trail_[i];
            const float alpha = 20.0F + 100.0F * static_cast<float>(i + 1) / static_cast<float>(trail_.size());
            sf::CircleShape dot(5.0F);
            dot.setOrigin({5.0F, 5.0F});
            dot.setPosition({offsetX + (p.x + 0.5F) * cell, offsetY + (p.y + 0.5F) * cell});
            dot.setFillColor(sf::Color(92, 170, 210, static_cast<std::uint8_t>(std::clamp(alpha, 0.0F, 255.0F))));
            worldTexture_.draw(dot);
        }

        // Punto de origen para la tarea de recoleccion y regreso.
        if (currentTask_ == SkillTask::CollectReturn) {
            sf::CircleShape home(25.0F);
            home.setOrigin({25.0F, 25.0F});
            home.setPosition({offsetX + (world_->home_x() + 0.5F) * cell,
                              offsetY + (world_->home_y() + 0.5F) * cell});
            home.setFillColor(sf::Color::Transparent);
            home.setOutlineColor(sf::Color(75, 190, 150));
            home.setOutlineThickness(3.0F);
            worldTexture_.draw(home);
        }

        // Objetivo.
        sf::CircleShape goal(20.0F);
        goal.setOrigin({20.0F, 20.0F});
        goal.setPosition({offsetX + (world_->goal_x() + 0.5F) * cell,
                          offsetY + (world_->goal_y() + 0.5F) * cell});
        goal.setFillColor(sf::Color(69, 201, 150));
        goal.setOutlineColor(sf::Color(177, 255, 220));
        goal.setOutlineThickness(3.0F);
        worldTexture_.draw(goal);

        // Peligro.
        if (world_->has_hazard() && world_->hazard_x() >= 0 && world_->hazard_y() >= 0) {
            sf::CircleShape hazard(22.0F, 4);
            hazard.setOrigin({22.0F, 22.0F});
            hazard.setPosition({offsetX + (world_->hazard_x() + 0.5F) * cell,
                                offsetY + (world_->hazard_y() + 0.5F) * cell});
            hazard.setRotation(sf::degrees(45.0F));
            hazard.setFillColor(sf::Color(214, 77, 91));
            hazard.setOutlineColor(sf::Color(255, 173, 180));
            hazard.setOutlineThickness(2.0F);
            worldTexture_.draw(hazard);
        }

        // Agente.
        sf::CircleShape agent(19.0F);
        agent.setOrigin({19.0F, 19.0F});
        agent.setPosition({offsetX + (world_->agent_x() + 0.5F) * cell,
                           offsetY + (world_->agent_y() + 0.5F) * cell});
        agent.setFillColor(sf::Color(80, 154, 245));
        agent.setOutlineColor(sf::Color(203, 226, 255));
        agent.setOutlineThickness(3.0F);
        worldTexture_.draw(agent);

        // Pequeño indicador de la ultima accion.
        const sf::Vector2f center{offsetX + (world_->agent_x() + 0.5F) * cell,
                                  offsetY + (world_->agent_y() + 0.5F) * cell};
        sf::RectangleShape arrow({19.0F, 4.0F});
        arrow.setOrigin({9.5F, 2.0F});
        arrow.setPosition(center);
        if (lastAction_ == 0) arrow.setRotation(sf::degrees(-90.0F));
        else if (lastAction_ == 1) arrow.setRotation(sf::degrees(90.0F));
        else if (lastAction_ == 2) arrow.setRotation(sf::degrees(180.0F));
        else arrow.setRotation(sf::degrees(0.0F));
        arrow.setFillColor(sf::Color::White);
        worldTexture_.draw(arrow);

        worldTexture_.display();
    }

    struct ParallelTrainer {
        std::unique_ptr<Agent> agent;
        std::unique_ptr<SkillWorld> world;
        SkillTask task = SkillTask::Navigate;
        bool running = false;
        int targetEpisodes = 500;
        int episodes = 0, successes = 0, hazards = 0, timeouts = 0, steps = 0;
        float episodeReward = 0.0F;
        std::filesystem::path reportDir;
        std::ofstream csv;
        std::string startedAt;
    };

    void start_parallel_trainer(int slot) {
        auto* model = slot == 0 ? modelA_.get() : modelB_.get();
        auto& trainer = slot == 0 ? parallelA_ : parallelB_;
        if (trainer && !trainer->running && trainer->agent && trainer->episodes < trainer->targetEpisodes) {
            trainer->running = true;
            add_event(std::string("Entrenamiento del modelo ") + (slot == 0 ? "A" : "B") + " reanudado.");
            return;
        }
        if (slot == 1 && modelA_ && modelB_ && std::filesystem::path(modelA_->path) == std::filesystem::path(modelB_->path)) {
            add_event("A y B apuntan al mismo archivo. Usa dos archivos distintos para evitar sobrescrituras.");
            return;
        }
        if (!model) { add_event(std::string("Carga primero el modelo ") + (slot == 0 ? "A." : "B.")); return; }
        try {
            auto t = std::make_unique<ParallelTrainer>();
            AgentConfig cfg;
            cfg.params = model->network.params();
            cfg.topology = model->topology;
            // Semillas de mundo iguales para A/B (comparación pareada); RNG neuronal distinto.
            const std::uint64_t seed = baseSeed_ ^ (slot == 0 ? 0xA24BAED4963EE407ULL : 0x9FB21C651E98DF25ULL);
            t->agent = std::make_unique<Agent>(cfg, model->network, seed);
            t->agent->set_learning(true);
            t->task = currentTask_;
            const auto taskIndex = static_cast<std::uint64_t>(std::find(kCurriculum.begin(), kCurriculum.end(), t->task) - kCurriculum.begin());
            t->world = std::make_unique<SkillWorld>(t->task, worldConfig_, baseSeed_ ^ kWorldSeedSalt ^ (taskIndex * 0x9E3779B97F4A7C15ULL));
            t->targetEpisodes = parallelEpisodes_;
            t->startedAt = timestamp_now();
            const auto stamp = t->startedAt + (slot == 0 ? "_A" : "_B");
            t->reportDir = std::filesystem::path("reports") / (std::string("parallel_") + stamp);
            std::filesystem::create_directories(t->reportDir);
            t->csv.open(t->reportDir / "episodes.csv", std::ios::out | std::ios::trunc);
            if (!t->csv) throw std::runtime_error("No se pudo crear episodes.csv");
            t->csv << "episode,task,success,hazard,timeout,steps,reward,hidden_spikes,output_spikes\n";
            t->csv.flush();
            t->running = true;
            trainer = std::move(t);
            add_event(std::string("Entrenamiento paralelo iniciado para modelo ") + (slot == 0 ? "A." : "B."));
        } catch (const std::exception& e) {
            add_event(std::string("No se pudo iniciar entrenamiento paralelo: ") + e.what());
        }
    }

    void finish_parallel_trainer(ParallelTrainer& t, int slot) {
        t.running = false;
        auto* model = slot == 0 ? modelA_.get() : modelB_.get();
        if (model && t.agent) {
            model->network = t.agent->network();
            model->evaluated = false;
            model->network.save(model->path);
        }
        if (t.csv) { t.csv.flush(); t.csv.close(); }
        const double rate = t.episodes ? 100.0 * t.successes / t.episodes : 0.0;
        std::ofstream md(t.reportDir / "summary.md");
        md << "# Entrenamiento paralelo - Modelo " << (slot == 0 ? "A" : "B") << "\n\n"
           << "- Estado: Finalizado\n- Tarea: " << task_label(t.task)
           << "\n- Episodios: " << t.episodes << "\n- Exitos: " << t.successes
           << "\n- Peligros: " << t.hazards << "\n- Timeouts: " << t.timeouts
           << "\n- Tasa de exito: " << std::fixed << std::setprecision(2) << rate
           << "%\n- Cerebro actualizado y guardado en: `" << (model ? model->path : "")
           << "`\n- Datos por episodio: `episodes.csv`\n";
        add_event(std::string("Modelo ") + (slot == 0 ? "A" : "B") + " finalizo; informe y cerebro guardados en " + t.reportDir.string());
    }

    void advance_parallel(ParallelTrainer& t, int slot) {
        if (!t.running || !t.agent || !t.world) return;
        const int action = t.agent->act(t.world->observe());
        const auto result = t.world->step(action);
        t.agent->reward(result.reward);
        t.episodeReward += result.reward;
        ++t.steps;
        if (!result.done) return;
        ++t.episodes;
        t.agent->network().record_episode_result(result.success);
        t.successes += result.success ? 1 : 0;
        t.hazards += result.hazard_hit ? 1 : 0;
        t.timeouts += result.timeout ? 1 : 0;
        const auto& net = t.agent->network();
        const auto& layout = t.agent->layout();
        const auto spikes = net.spike_totals();
        std::uint64_t hidden = 0, output = 0;
        for (std::uint32_t id = layout.first_hidden_e; id < layout.first_output; ++id) hidden += spikes[id];
        for (std::uint32_t id = layout.first_output; id < layout.total(); ++id) output += spikes[id];
        if (t.csv) { t.csv << t.episodes << ',' << drhen::skill_task_name(t.task) << ','
            << (result.success ? 1 : 0) << ',' << (result.hazard_hit ? 1 : 0) << ','
            << (result.timeout ? 1 : 0) << ',' << t.world->steps() << ',' << t.episodeReward
            << ',' << hidden << ',' << output << '\n'; t.csv.flush(); }
        t.episodeReward = 0.0F;
        t.steps = 0;
        t.world->reset();
        if (t.episodes >= t.targetEpisodes) finish_parallel_trainer(t, slot);
    }

    void draw_parallel_training_panel() {
        ImGui::Begin("Entrenamiento paralelo A/B");
        ImGui::TextWrapped("Cada modelo entrena con su propia red, agente, entorno y RNG. Ambos usan semillas de entorno emparejadas para facilitar comparaciones justas.");
        ImGui::SliderInt("Episodios por cerebro", &parallelEpisodes_, 25, 3000);
        ImGui::Text("Tarea: %s (se toma la tarea seleccionada en el laboratorio)", task_label(currentTask_));
        if (ImGui::Button("Iniciar A", ImVec2(100, 0))) start_parallel_trainer(0);
        ImGui::SameLine();
        if (ImGui::Button("Iniciar B", ImVec2(100, 0))) start_parallel_trainer(1);
        ImGui::SameLine();
        if (ImGui::Button("Iniciar A + B", ImVec2(130, 0))) { start_parallel_trainer(0); start_parallel_trainer(1); }
        auto drawStatus = [](const char* label, const std::unique_ptr<ParallelTrainer>& t) {
            ImGui::Separator(); ImGui::Text("Modelo %s", label);
            if (!t) { ImGui::TextDisabled("Sin entrenamiento paralelo en esta sesión."); return; }
            ImGui::Text("%s | %d / %d episodios", t->running ? "ENTRENANDO" : "FINALIZADO", t->episodes, t->targetEpisodes);
            const float progress = t->targetEpisodes ? static_cast<float>(t->episodes) / t->targetEpisodes : 0.0F;
            ImGui::ProgressBar(progress, ImVec2(-1, 0));
            ImGui::Text("Exito: %.1f%% | Peligros: %d | Timeouts: %d", t->episodes ? 100.0 * t->successes / t->episodes : 0.0, t->hazards, t->timeouts);
        };
        drawStatus("A", parallelA_); drawStatus("B", parallelB_);
        if (parallelA_ && parallelA_->agent) {
            if (ImGui::Button(parallelA_->running ? "Pausar A" : "Reanudar A")) parallelA_->running = !parallelA_->running;
        }
        if (parallelB_ && parallelB_->agent) {
            if (ImGui::Button(parallelB_->running ? "Pausar B" : "Reanudar B")) parallelB_->running = !parallelB_->running;
        }
        ImGui::TextDisabled("Al finalizar, cada cerebro sobrescribe el archivo cargado y genera reports/parallel_.../summary.md + episodes.csv.");
        ImGui::End();
    }

    void load_comparison_model(int slot) {
        try {
            const char* path = slot == 0 ? modelPathA_ : modelPathB_;
            auto network = drhen::Network::load(std::filesystem::path(path));
            const auto topology = drhen::infer_skill_topology(network);
            auto model = std::make_unique<LoadedModel>(path, std::move(network), topology);
            if (slot == 0) modelA_ = std::move(model);
            else modelB_ = std::move(model);
            add_event(std::string("Modelo ") + (slot == 0 ? "A" : "B") + " cargado: " + path);
        } catch (const std::exception& e) {
            add_event(std::string("Error cargando modelo ") + (slot == 0 ? "A: " : "B: ") + e.what());
        }
    }

    std::array<double, 4> evaluate_model(LoadedModel& model, int episodes) {
        std::array<double, 4> rates{};
        const std::array<SkillTask, 4> tasks{SkillTask::Navigate, SkillTask::AvoidHazard,
            SkillTask::CollectReturn, SkillTask::MovingHazard};
        AgentConfig config;
        config.params = model.network.params();
        config.topology = model.topology;
        for (std::size_t t = 0; t < tasks.size(); ++t) {
            Agent evaluator(config, model.network, baseSeed_ ^ 0xA0761D6478BD642FULL);
            evaluator.set_learning(false);
            SkillWorld world(tasks[t], worldConfig_, baseSeed_ ^ (0xE7037ED1A0B428DBULL + t));
            int successes = 0;
            for (int ep = 0; ep < episodes; ++ep) {
                world.reset();
                drhen::SkillStepResult result;
                do {
                    const int action = evaluator.act(world.observe());
                    result = world.step(action);
                } while (!result.done);
                successes += result.success ? 1 : 0;
            }
            rates[t] = episodes > 0 ? 100.0 * successes / episodes : 0.0;
        }
        model.success = rates;
        model.evaluated = true;
        return rates;
    }

    void draw_model_comparison_panel() {
        ImGui::Begin("Comparador de modelos");
        ImGui::TextWrapped("Carga dos cerebros .bin y evalualos con los mismos mapas/semillas. La evaluacion es congelada: no entrena ni altera los archivos.");
        ImGui::Separator();
        ImGui::Text("Modelo A");
        ImGui::SetNextItemWidth(-100.0F);
        ImGui::InputText("##model_path_a", modelPathA_, sizeof(modelPathA_));
        ImGui::SameLine();
        if (ImGui::Button("Cargar A")) load_comparison_model(0);
        if (modelA_) {
            const auto stats = modelA_->network.weight_stats();
            ImGui::Text("%s", modelA_->path.c_str());
            ImGui::Text("Neuronas: %zu | Sinapsis: %zu | E: %d | I ocultas: %d | Grupo salida: %d",
                modelA_->network.neuron_count(), modelA_->network.synapse_count(),
                modelA_->topology.n_hidden_e, modelA_->topology.n_hidden_i, modelA_->topology.group_size);
            ImGui::Text("Peso medio: %.4f | Plasticas: %zu | LR: %.5f | tau_m: %.1f | v_th: %.2f",
                stats.mean, stats.plastic_count, modelA_->network.params().lr,
                modelA_->network.params().tau_m, modelA_->network.params().v_th);
        }
        ImGui::Separator();
        ImGui::Text("Modelo B");
        ImGui::SetNextItemWidth(-100.0F);
        ImGui::InputText("##model_path_b", modelPathB_, sizeof(modelPathB_));
        ImGui::SameLine();
        if (ImGui::Button("Cargar B")) load_comparison_model(1);
        if (modelB_) {
            const auto stats = modelB_->network.weight_stats();
            ImGui::Text("%s", modelB_->path.c_str());
            ImGui::Text("Neuronas: %zu | Sinapsis: %zu | E: %d | I ocultas: %d | Grupo salida: %d",
                modelB_->network.neuron_count(), modelB_->network.synapse_count(),
                modelB_->topology.n_hidden_e, modelB_->topology.n_hidden_i, modelB_->topology.group_size);
            ImGui::Text("Peso medio: %.4f | Plasticas: %zu | LR: %.5f | tau_m: %.1f | v_th: %.2f",
                stats.mean, stats.plastic_count, modelB_->network.params().lr,
                modelB_->network.params().tau_m, modelB_->network.params().v_th);
        }
        ImGui::Separator();
        ImGui::Text("Visualizacion de modelos cargados");
        if (modelA_) {
            if (ImGui::Button("Ver modelo A en la red")) networkViewSelection_ = 1;
            ImGui::SameLine();
        }
        if (modelB_ && ImGui::Button("Ver modelo B en la red")) networkViewSelection_ = 2;
        ImGui::SliderInt("Episodios por tarea", &comparisonEpisodes_, 20, 300);
        if (ImGui::Button("Comparar A vs B", ImVec2(180, 0))) {
            if (modelA_ && modelB_) {
                evaluate_model(*modelA_, comparisonEpisodes_);
                evaluate_model(*modelB_, comparisonEpisodes_);
                export_comparison_report();
                add_event("Comparacion terminada. Informe CSV/MD guardado en reports.");
            } else add_event("Carga los modelos A y B antes de comparar.");
        }
        if (modelA_ && modelB_ && modelA_->evaluated && modelB_->evaluated) {
            ImGui::Separator();
            ImGui::Text("Resultado | exito por tarea");
            const char* labels[] = {"Navegacion", "Evasion", "Recoger/regresar", "Peligro movil"};
            for (int i = 0; i < 4; ++i) {
                ImGui::Text("%s", labels[i]);
                ImGui::Text("A %.1f%%", modelA_->success[static_cast<std::size_t>(i)]);
                ImGui::SameLine(115.0F);
                ImGui::Text("B %.1f%%", modelB_->success[static_cast<std::size_t>(i)]);
                ImGui::SameLine(230.0F);
                const double delta = modelB_->success[static_cast<std::size_t>(i)] - modelA_->success[static_cast<std::size_t>(i)];
                ImGui::TextColored(delta >= 0.0 ? ImVec4(0.35F,0.85F,0.65F,1) : ImVec4(0.95F,0.42F,0.42F,1), "%+.1f pp", delta);
                ImGui::ProgressBar(static_cast<float>(modelA_->success[static_cast<std::size_t>(i)] / 100.0), ImVec2(140, 0), "A");
                ImGui::SameLine();
                ImGui::ProgressBar(static_cast<float>(modelB_->success[static_cast<std::size_t>(i)] / 100.0), ImVec2(140, 0), "B");
            }
        }
        ImGui::TextDisabled("Formatos: DRHN v5 y v6 (migracion automatica) y DRHN v7 (retardos sinapticos + topologia evolutiva).");
        ImGui::End();
    }

    void draw_environment_panel() {
        ImGui::Begin("Entorno | Sandbox");
        ImGui::Text("Tarea: %s", task_label(currentTask_));
        ImGui::SameLine();
        ImGui::TextDisabled("Mapa 8 x 8 | acciones discretas");

        draw_world_image();
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float side = std::max(220.0F, std::min(avail.x, avail.y - 56.0F));
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0F, (avail.x - side) * 0.5F));
        ImGui::Image(worldTexture_, sf::Vector2f{side, side});

        ImGui::Spacing();
        ImGui::Text("Agente: (%d, %d)", world_->agent_x(), world_->agent_y());
        ImGui::SameLine();
        ImGui::Text("Objetivo: (%d, %d)", world_->goal_x(), world_->goal_y());
        if (world_->has_hazard()) {
            ImGui::SameLine();
            ImGui::Text("Peligro: (%d, %d)", world_->hazard_x(), world_->hazard_y());
        }
        ImGui::Text("Paso %d | Accion: %s | Recompensa: %.3f",
                    world_->steps(), action_label(lastAction_), lastReward_);
        if (ImGui::TreeNode("Editor de escenario / condiciones")) {
            bool changed = false;
            changed |= ImGui::SliderInt("Pasos maximos", &worldConfig_.max_steps, 20, 240);
            changed |= ImGui::SliderInt("Movimiento del peligro", &worldConfig_.hazard_move_every, 1, 8);
            changed |= ImGui::SliderFloat("Penalizacion por paso", &worldConfig_.step_cost, -0.10F, 0.0F, "%.3f");
            changed |= ImGui::SliderFloat("Recompensa objetivo", &worldConfig_.goal_reward, 0.1F, 3.0F, "%.2f");
            changed |= ImGui::SliderFloat("Penalizacion peligro", &worldConfig_.hazard_penalty, -3.0F, -0.1F, "%.2f");
            changed |= ImGui::SliderFloat("Shaping", &worldConfig_.shaping, 0.0F, 0.5F, "%.2f");
            if (changed) ImGui::TextColored(ImVec4(1,0.8F,0.35F,1), "Cambios aplicados al siguiente reinicio de episodio.");
            if (ImGui::Button("Reiniciar con escenario actualizado")) {
                world_ = std::make_unique<SkillWorld>(currentTask_, worldConfig_, baseSeed_ ^ kWorldSeedSalt ^ static_cast<std::uint64_t>(totalEpisodes_ + 1));
                trail_.clear(); episodeReward_ = 0.0F; lastCollected_ = false;
                add_event("Escenario reiniciado con parametros personalizados.");
            }
            ImGui::TreePop();
        }
        if (world_->has_collected()) ImGui::TextColored(ImVec4(0.35F, 0.88F, 0.67F, 1.0F), "Objetivo recogido: regresando al origen");
        ImGui::End();
    }

    void draw_control_panel() {
        ImGui::Begin("Control de entrenamiento");
        ImGui::Text("D.R.H.E.N. Skill Lab v6 | Evolutivo");
        ImGui::TextDisabled("Generacion %llu | Semilla %llu | %zu neuronas / %zu sinapsis",
            static_cast<unsigned long long>(brainGeneration_), static_cast<unsigned long long>(baseSeed_),
            agent_->network().active_neuron_count(), agent_->network().synapse_count());
        ImGui::Separator();

        if (training_) {
            if (ImGui::Button("Pausar", ImVec2(112, 0))) pause_or_resume();
        } else {
            if (ImGui::Button("Reanudar", ImVec2(112, 0))) pause_or_resume();
        }
        ImGui::SameLine();
        if (ImGui::Button("Un paso", ImVec2(112, 0))) advance_one_decision();
        ImGui::SameLine();
        if (ImGui::Button("Reset episodio", ImVec2(130, 0))) reset_episode();

        if (ImGui::Button("Entrenar tarea actual", ImVec2(180, 0))) start_current_task();
        ImGui::SameLine();
        if (ImGui::Button("Iniciar curriculum", ImVec2(180, 0))) start_curriculum();
        if (ImGui::Button("Nuevo cerebro", ImVec2(140, 0))) request_new_brain();
        ImGui::SameLine();
        if (ImGui::Button("Evaluar (50 episodios)", ImVec2(180, 0))) evaluate_current_task(50);
        if (ImGui::Button("Guardar informe", ImVec2(140, 0))) save_report(false);
        ImGui::SameLine();
        ImGui::TextDisabled("Autoguardado por episodio y al terminar el curriculum");
        ImGui::Separator();
        ImGui::SetNextItemWidth(-145.0F);
        ImGui::InputText("Ruta para guardar cerebro", brainSavePath_, sizeof(brainSavePath_));
        ImGui::SameLine();
        if (ImGui::Button("Guardar cerebro", ImVec2(135, 0))) save_brain();

        ImGui::Separator();
        const char* tasks[] = {"Navegacion", "Evasion", "Recolectar y regresar", "Peligro movil"};
        int selected = currentStage_;
        if (ImGui::Combo("Tarea", &selected, tasks, 4)) set_task_by_index(selected);
        ImGui::SliderInt("Decisiones por frame", &actionsPerFrame_, 1, 64);
        ImGui::SliderInt("Episodios por tarea/etapa", &episodesPerStage_, 25, 1500);
        ImGui::Checkbox("Aprendizaje activo", &learningEnabled_);
        agent_->set_learning(learningEnabled_);
        ImGui::Text("Estado: %s", training_ ? "ENTRENANDO" : "PAUSADO");
        ImGui::Text("Modo: %s", curriculumMode_ ? "Curriculum secuencial" : "Tarea individual");
        ImGui::Text("Etapa: %d / 4 | Episodios en etapa: %d / %d",
                    currentStage_ + 1, stageEpisodes_, episodesPerStage_);
        ImGui::End();
    }

    void draw_metrics_panel() {
        ImGui::Begin("Rendimiento y actividad");
        const double successRate = totalEpisodes_ > 0 ? 100.0 * totalSuccesses_ / totalEpisodes_ : 0.0;
        ImGui::Text("Episodios completados: %d", totalEpisodes_);
        ImGui::Text("Totales del curriculum: exitos %d | peligros %d | timeouts %d",
                    totalSuccesses_, totalHazards_, totalTimeouts_);
        ImGui::Text("Exito global (tareas mezcladas): %.1f%%", successRate);
        const std::size_t taskIndex = static_cast<std::size_t>(std::clamp(currentStage_, 0, 3));
        const double taskRate = taskEpisodes_[taskIndex] > 0
            ? 100.0 * taskSuccesses_[taskIndex] / taskEpisodes_[taskIndex] : 0.0;
        ImGui::Text("Rendimiento en %s: %.1f%% (%d/%d)", task_label(currentTask_), taskRate,
                    taskSuccesses_[taskIndex], taskEpisodes_[taskIndex]);
        if (!episodeHistory_.empty()) {
            int wins = 0;
            for (bool value : episodeHistory_) wins += value ? 1 : 0;
            ImGui::Text("Exito ultimos %zu episodios: %.1f%%", episodeHistory_.size(),
                        100.0 * wins / static_cast<double>(episodeHistory_.size()));
        }
        ImGui::Separator();

        const auto& counts = agent_->last_counts();
        static const char* names[] = {"Arriba", "Abajo", "Izquierda", "Derecha"};
        ImGui::Text("Spikes de salida en la ultima decision");
        for (std::size_t i = 0; i < counts.size() && i < 4; ++i) {
            ImGui::Text("%s", names[i]);
            ImGui::SameLine(110.0F);
            const float fraction = static_cast<float>(counts[i]) / 8.0F;
            ImGui::ProgressBar(std::clamp(fraction, 0.0F, 1.0F), ImVec2(-1.0F, 0.0F), std::to_string(counts[i]).c_str());
        }

        const auto& net = agent_->network();
        const auto& layout = agent_->layout();
        const auto spikes = net.spike_totals();
        std::uint64_t hiddenSpikes = 0;
        std::uint64_t outputSpikes = 0;
        for (std::uint32_t id = layout.first_hidden_e; id < layout.first_output; ++id) hiddenSpikes += spikes[id];
        for (std::uint32_t id = layout.first_output; id < layout.total(); ++id) outputSpikes += spikes[id];
        const auto weights = net.weight_stats();
        ImGui::Separator();
        ImGui::Text("Neuronas: %zu | Sinapsis vivas: %zu", net.neuron_count(), net.synapse_count());
        ImGui::Text("Spikes acumulados ocultas: %llu", static_cast<unsigned long long>(hiddenSpikes));
        ImGui::Text("Spikes acumulados salidas: %llu", static_cast<unsigned long long>(outputSpikes));
        ImGui::Text("Peso medio plastico: %.4f | Saturacion: %.1f%%", weights.mean, weights.saturated_fraction * 100.0);
        ImGui::Text("Sinapsis creadas: %llu | podadas: %llu",
                    static_cast<unsigned long long>(net.grown_total()),
                    static_cast<unsigned long long>(net.pruned_total()));
        ImGui::Text("Frecuencia oculta media: %.2f Hz", mean_hidden_hz());

        if (lastEvaluation_) {
            ImGui::Separator();
            ImGui::Text("Ultima evaluacion congelada: %d/%d (%.1f%%)",
                        lastEvaluation_->successes, lastEvaluation_->episodes,
                        100.0 * lastEvaluation_->successes / std::max(1, lastEvaluation_->episodes));
            ImGui::Text("Pasos medios: %.1f | Recompensa media: %.3f",
                        lastEvaluation_->mean_steps, lastEvaluation_->mean_reward);
        }
        ImGui::End();
    }

    double mean_hidden_hz() const {
        const auto& net = agent_->network();
        double sum = 0.0;
        int count = 0;
        for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
            if (!net.neuron_alive(id) || net.layer(id) != drhen::Layer::Hidden) continue;
            sum += net.firing_rate(id) * 1000.0;
            ++count;
        }
        return count ? sum / count : 0.0;
    }

    void draw_learning_panel() {
        ImGui::Begin("Curvas de aprendizaje");
        if (successHistory_.size() >= 2) {
            ImGui::Text("Exito por episodio en %s (1 = exito, 0 = fallo)", task_label(currentTask_));
            ImGui::PlotLines("##success", successHistory_.data(), static_cast<int>(successHistory_.size()),
                             0, nullptr, 0.0F, 1.0F, ImVec2(-1.0F, 100.0F));
        } else {
            ImGui::TextDisabled("Completa episodios para generar una curva de exito.");
        }
        if (rewardHistory_.size() >= 2) {
            ImGui::Text("Recompensa acumulada por episodio");
            ImGui::PlotLines("##reward", rewardHistory_.data(), static_cast<int>(rewardHistory_.size()),
                             0, nullptr, -10.0F, 10.0F, ImVec2(-1.0F, 90.0F));
        }
        ImGui::End();
    }

    void draw_network_panel() {
        ImGui::Begin("Red neuronal | actividad reciente");

        const char* sourcePreview = networkViewSelection_ == 1 ? "Modelo A (instantanea)" :
                                    networkViewSelection_ == 2 ? "Modelo B (instantanea)" : "Cerebro en entrenamiento";
        if (ImGui::BeginCombo("Visualizar", sourcePreview)) {
            if (ImGui::Selectable("Cerebro en entrenamiento", networkViewSelection_ == 0)) networkViewSelection_ = 0;
            if (modelA_ && ImGui::Selectable("Modelo A (instantanea)", networkViewSelection_ == 1)) networkViewSelection_ = 1;
            if (modelB_ && ImGui::Selectable("Modelo B (instantanea)", networkViewSelection_ == 2)) networkViewSelection_ = 2;
            ImGui::EndCombo();
        }

        const drhen::Network* selectedNetwork = &agent_->network();
        drhen::Layout selectedLayout = agent_->layout();
        bool liveActivity = true;
        const char* selectedName = "Cerebro en entrenamiento";
        if (networkViewSelection_ == 1 && modelA_) {
            selectedNetwork = &modelA_->network;
            selectedLayout = drhen::make_layout(modelA_->topology);
            liveActivity = false;
            selectedName = "Modelo A";
        } else if (networkViewSelection_ == 2 && modelB_) {
            selectedNetwork = &modelB_->network;
            selectedLayout = drhen::make_layout(modelB_->topology);
            liveActivity = false;
            selectedName = "Modelo B";
        } else {
            networkViewSelection_ = 0;
        }

        const auto& net = *selectedNetwork;
        const auto weights = net.weight_stats();
        ImGui::Text("%s | %zu neuronas activas (%zu slots) | %zu sinapsis vivas | peso medio %.3f",
                    selectedName, net.active_neuron_count(), net.neuron_count(), net.synapse_count(), weights.mean);
        ImGui::Text("Neuronas nacidas: %llu | neuronas podadas: %llu",
                    static_cast<unsigned long long>(net.neurogenesis_total()),
                    static_cast<unsigned long long>(net.neurons_pruned_total()));
        ImGui::Text("Sinapsis creadas: %llu | sinapsis podadas: %llu | plasticas: %zu",
                    static_cast<unsigned long long>(net.grown_total()),
                    static_cast<unsigned long long>(net.pruned_total()), weights.plastic_count);
        if (liveActivity) {
            ImGui::TextDisabled("En vivo: el brillo indica actividad reciente y el grosor/intensidad refleja el peso sinaptico.");
        } else {
            ImGui::TextDisabled("Instantanea guardada: muestra estructura y pesos del archivo; no genera spikes en vivo.");
        }

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const ImVec2 canvasSize(std::max(320.0F, avail.x), std::max(220.0F, avail.y - 8.0F));
        ImGui::InvisibleButton("network_canvas", canvasSize);
        const bool canvasHovered = ImGui::IsItemHovered();
        const bool canvasClicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(min, max, IM_COL32(12, 18, 30, 255), 8.0F);
        draw->AddRect(min, max, IM_COL32(48, 65, 88, 255), 8.0F);

        std::vector<ImVec2> positions(net.neuron_count());
        std::vector<bool> spiking(net.neuron_count(), false);
        if (liveActivity) {
            for (const std::uint32_t id : net.last_spikes()) {
                if (id < spiking.size()) spiking[id] = true;
            }
        }

        const float width = max.x - min.x;
        const float height = max.y - min.y;
        auto point = [&](float nx, float ny) {
            return ImVec2(min.x + nx * width, min.y + ny * height);
        };

        for (std::uint32_t i = 0; i < selectedLayout.n_inputs; ++i) {
            positions[selectedLayout.first_input + i] = point(0.06F,
                (static_cast<float>(i) + 0.5F) / std::max(1U, selectedLayout.n_inputs));
        }
        for (std::uint32_t i = 0; i < selectedLayout.n_hidden_e; ++i) {
            const std::uint32_t col = i % 12U;
            const std::uint32_t row = i / 12U;
            const float rows = static_cast<float>((selectedLayout.n_hidden_e + 11U) / 12U);
            positions[selectedLayout.first_hidden_e + i] = point(0.19F + 0.23F * col / 11.0F,
                0.06F + 0.88F * (static_cast<float>(row) + 0.5F) / std::max(1.0F, rows));
        }
        for (std::uint32_t i = 0; i < selectedLayout.n_hidden_i; ++i) {
            const std::uint32_t col = i % 5U;
            const std::uint32_t row = i / 5U;
            const float rows = static_cast<float>((selectedLayout.n_hidden_i + 4U) / 5U);
            positions[selectedLayout.first_hidden_i + i] = point(0.53F + 0.11F * col / 4.0F,
                0.08F + 0.84F * (static_cast<float>(row) + 0.5F) / std::max(1.0F, rows));
        }
        for (std::uint32_t i = 0; i < selectedLayout.n_out_inh; ++i) {
            positions[selectedLayout.first_out_inh + i] = point(0.77F,
                (static_cast<float>(i) + 0.5F) / std::max(1U, selectedLayout.n_out_inh));
        }
        for (std::uint32_t i = 0; i < selectedLayout.output_count(); ++i) {
            const std::uint32_t group = i / std::max(1U, selectedLayout.group_size);
            const std::uint32_t local = i % std::max(1U, selectedLayout.group_size);
            const float centerY = (static_cast<float>(group) + 0.5F) / std::max(1U, selectedLayout.n_actions);
            const float offset = (static_cast<float>(local) - (selectedLayout.group_size - 1.0F) * 0.5F) * 0.025F;
            positions[selectedLayout.first_output + i] = point(0.93F, centerY + offset);
        }
        // Neuronas nacidas por neurogénesis: son IDs posteriores a la plantilla
        // inicial. Se distribuyen en una banda propia para que nunca queden en
        // (0,0), ni se dibujen como neuronas de salida.
        const std::uint32_t dynamicBegin = static_cast<std::uint32_t>(
            std::min<std::size_t>(selectedLayout.total(), positions.size()));
        constexpr std::uint32_t dynamicColumns = 6;
        std::uint32_t dynamicTotal = 0;
        for (std::uint32_t id = dynamicBegin; id < positions.size(); ++id)
            if (net.neuron_alive(id) && net.layer(id) == drhen::Layer::Hidden) ++dynamicTotal;
        const std::uint32_t dynamicRows = std::max(1U, (dynamicTotal + dynamicColumns - 1U) / dynamicColumns);
        std::uint32_t dynamicIndex = 0;
        for (std::uint32_t id = dynamicBegin; id < positions.size(); ++id) {
            if (!net.neuron_alive(id) || net.layer(id) != drhen::Layer::Hidden) continue;
            const std::uint32_t col = dynamicIndex % dynamicColumns;
            const std::uint32_t row = dynamicIndex / dynamicColumns;
            positions[id] = point(0.425F + 0.085F * static_cast<float>(col) / (dynamicColumns - 1U),
                                  0.06F + 0.88F * (static_cast<float>(row) + 0.5F) / dynamicRows);
            ++dynamicIndex;
        }

        // Seleccion directa: un clic sobre una neurona sincroniza el explorador.
        if (canvasHovered && canvasClicked) {
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            float nearestDistanceSquared = 14.0F * 14.0F;
            int nearest = -1;
            for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
                if (!net.neuron_alive(id)) continue;
                const float dx = positions[id].x - mouse.x;
                const float dy = positions[id].y - mouse.y;
                const float distanceSquared = dx * dx + dy * dy;
                if (distanceSquared < nearestDistanceSquared) {
                    nearestDistanceSquared = distanceSquared;
                    nearest = static_cast<int>(id);
                }
            }
            if (nearest >= 0) {
                selectedNeuron_ = nearest;
                explorerSource_ = networkViewSelection_;
                add_event("Neurona seleccionada desde el mapa: ID " + std::to_string(nearest));
            }
        }

        // El peso se representa con intensidad y grosor; las conexiones activas
        // del cerebro en entrenamiento destacan sin ocultar la estructura general.
        const float maxWeight = std::max(0.001F, net.params().w_max);
        for (const auto& syn : net.synapses()) {
            if (syn.alive == 0 || syn.pre >= positions.size() || syn.post >= positions.size() ||
                !net.neuron_alive(syn.pre) || !net.neuron_alive(syn.post)) continue;
            const bool active = spiking[syn.pre] || spiking[syn.post];
            const bool inhibitory = net.role(syn.pre) == drhen::Role::Inhibitory;
            const float strength = std::clamp(syn.weight / maxWeight, 0.0F, 1.0F);
            const int alpha = active ? 205 : static_cast<int>(18.0F + 82.0F * strength);
            const ImU32 color = inhibitory
                ? IM_COL32(234, 132, 101, alpha)
                : IM_COL32(91, 191, 194, alpha);
            const float thickness = 0.30F + 1.45F * strength + (active ? 0.9F : 0.0F);
            draw->AddLine(positions[syn.pre], positions[syn.post], color, thickness);
        }

        draw->AddText(point(0.025F, 0.015F), IM_COL32(145, 177, 210, 255), "INPUT");
        draw->AddText(point(0.28F, 0.015F), IM_COL32(145, 220, 205, 255), "HIDDEN E");
        draw->AddText(point(0.55F, 0.015F), IM_COL32(236, 166, 132, 255), "HIDDEN I");
        draw->AddText(point(0.425F, 0.955F), IM_COL32(113, 197, 231, 255), "NEUROGENESIS");
        draw->AddText(point(0.86F, 0.015F), IM_COL32(191, 169, 245, 255), "OUTPUT");

        for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
            if (!net.neuron_alive(id)) continue;
            ImU32 color = IM_COL32(90, 155, 220, 255);
            float radius = 3.0F;
            if (net.role(id) == drhen::Role::Inhibitory) color = IM_COL32(224, 130, 96, 255);
            else if (net.layer(id) == drhen::Layer::Hidden) color = IM_COL32(81, 191, 166, 255);
            else if (net.layer(id) == drhen::Layer::Output) color = IM_COL32(162, 133, 225, 255);
            if (net.layer(id) == drhen::Layer::Output) radius = 4.5F;
            if (id >= selectedLayout.total()) color = IM_COL32(113, 197, 231, 255);
            if (spiking[id]) {
                color = IM_COL32(255, 218, 102, 255);
                radius += 1.8F;
            }
            draw->AddCircleFilled(positions[id], radius, color, 8);
            if (static_cast<int>(id) == selectedNeuron_ && explorerSource_ == networkViewSelection_) {
                draw->AddCircle(positions[id], radius + 4.0F, IM_COL32(255, 235, 128, 255), 16, 2.0F);
            }
        }
        ImGui::End();
    }

    void draw_network_diagnostics_panel() {
        ImGui::Begin("Diagnostico neuronal");
        const auto& net = agent_->network();
        std::vector<float> rates;
        rates.reserve(net.neuron_count());
        std::vector<float> weights;
        weights.reserve(net.synapse_count());
        for (std::uint32_t id = 0; id < net.neuron_count(); ++id) {
            if (net.layer(id) == drhen::Layer::Hidden)
                rates.push_back(net.firing_rate(id) * 1000.0F);
        }
        for (const auto& syn : net.synapses()) {
            if (syn.alive != 0) weights.push_back(syn.weight);
        }
        if (!rates.empty()) {
            ImGui::Text("Frecuencia de disparo estimada (Hz), neuronas ocultas");
            ImGui::PlotHistogram("##hidden_rates", rates.data(), static_cast<int>(rates.size()), 0,
                                 nullptr, 0.0F, std::max(10.0F, net.params().target_hz_hidden * 3.0F), ImVec2(-1, 100));
        }
        if (!weights.empty()) {
            ImGui::Text("Distribucion de pesos sinapticos vivos");
            ImGui::PlotHistogram("##syn_weights", weights.data(), static_cast<int>(weights.size()), 0,
                                 nullptr, 0.0F, net.params().w_max, ImVec2(-1, 100));
        }
        const auto stats = net.weight_stats();
        ImGui::Separator();
        ImGui::Text("Sinapsis: %zu | peso medio: %.4f", net.synapse_count(), stats.mean);
        ImGui::Text("Plasticidad: %zu | saturadas: %.1f%%", stats.plastic_count, stats.saturated_fraction * 100.0);
        ImGui::Text("Crecidas: %llu | podadas: %llu",
                    static_cast<unsigned long long>(net.grown_total()),
                    static_cast<unsigned long long>(net.pruned_total()));
        ImGui::End();
    }

    void draw_inspector_panel() {
        ImGui::Begin("Explorador de cerebros | neuronas y conexiones");
        const char* preview = explorerSource_ == 1 ? "Modelo A" : explorerSource_ == 2 ? "Modelo B" : "Cerebro activo";
        if (ImGui::BeginCombo("Cerebro", preview)) {
            if (ImGui::Selectable("Cerebro activo", explorerSource_ == 0)) explorerSource_ = 0;
            if (modelA_ && ImGui::Selectable("Modelo A", explorerSource_ == 1)) explorerSource_ = 1;
            if (modelB_ && ImGui::Selectable("Modelo B", explorerSource_ == 2)) explorerSource_ = 2;
            ImGui::EndCombo();
        }
        const drhen::Network* selected = &agent_->network();
        if (explorerSource_ == 1 && modelA_) selected = &modelA_->network;
        else if (explorerSource_ == 2 && modelB_) selected = &modelB_->network;
        else explorerSource_ = 0;
        const auto& net = *selected;
        const int maxId = static_cast<int>(net.neuron_count()) - 1;
        selectedNeuron_ = std::clamp(selectedNeuron_, 0, std::max(0, maxId));
        ImGui::SliderInt("Neuron ID", &selectedNeuron_, 0, std::max(0, maxId));
        ImGui::TextDisabled("Consejo: tambien puedes hacer clic directamente en una neurona del mapa.");
        const auto id = static_cast<std::uint32_t>(selectedNeuron_);
        if (!net.neuron_alive(id)) {
            ImGui::TextDisabled("Este ID corresponde a un slot historico podado.");
            ImGui::End();
            return;
        }
        const char* role = net.role(id) == drhen::Role::Input ? "Entrada" :
                           net.role(id) == drhen::Role::Inhibitory ? "Inhibitoria" : "Excitatoria";
        const char* layer = net.layer(id) == drhen::Layer::Input ? "Input" :
                            net.layer(id) == drhen::Layer::Hidden ? "Hidden" : "Output";
        ImGui::Text("Rol: %s | Capa: %s | Tipo: %s", role, layer,
            net.neuron_type(id) == drhen::NeuronTypeId::ALIF ? "ALIF" : "LIF");
        ImGui::Text("UID: %llu | Activa: %s | Adaptacion: %.4f",
            static_cast<unsigned long long>(net.neuron_uid(id)), net.neuron_alive(id) ? "si" : "no", net.adaptation(id));
        ImGui::Text("Potencial: %.4f | Umbral: %.4f", net.potential(id), net.params().v_th + net.threshold_offset(id));
        ImGui::Text("Frecuencia: %.3f Hz | Spikes: %u", net.firing_rate(id) * 1000.0F, net.spike_totals()[id]);
        ImGui::Separator();
        ImGui::Text("Conexiones entrantes (%zu)", net.incoming(id).size());
        const auto synapses = net.synapses();
        int shown = 0;
        for (const auto sid : net.incoming(id)) {
            if (sid >= synapses.size() || synapses[sid].alive == 0) continue;
            const auto& syn = synapses[sid];
            ImGui::BulletText("%u -> %u | peso %.4f | %s%s", syn.pre, syn.post, syn.weight,
                net.role(syn.pre) == drhen::Role::Inhibitory ? "I" : "E", syn.plastic ? " | plastica" : " | fija");
            if (++shown >= 10) break;
        }
        if (net.incoming(id).empty()) ImGui::TextDisabled("Sin conexiones entrantes.");
        ImGui::Separator();
        ImGui::Text("Conexiones salientes (%zu)", net.outgoing(id).size());
        shown = 0;
        for (const auto sid : net.outgoing(id)) {
            if (sid >= synapses.size() || synapses[sid].alive == 0) continue;
            const auto& syn = synapses[sid];
            ImGui::BulletText("%u -> %u | peso %.4f | %s%s", syn.pre, syn.post, syn.weight,
                net.role(syn.pre) == drhen::Role::Inhibitory ? "I" : "E", syn.plastic ? " | plastica" : " | fija");
            if (++shown >= 10) break;
        }
        if (net.outgoing(id).empty()) ImGui::TextDisabled("Sin conexiones salientes.");
        ImGui::TextDisabled("Se muestran hasta 10 conexiones por direccion. A/B son instantaneas congeladas.");
        ImGui::End();
    }

    void draw_spike_raster_panel() {
        ImGui::Begin("Monitor temporal de spikes");
        ImGui::TextDisabled("Cada columna es una decision; cada punto representa un spike oculto reciente.");
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const ImVec2 canvas(std::max(300.0F, avail.x), std::max(150.0F, avail.y));
        ImGui::InvisibleButton("spike_raster_canvas", canvas);
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(min, max, IM_COL32(10, 16, 27, 255), 5.0F);
        const std::size_t cols = spikeHistory_.size();
        const std::size_t rows = agent_ ? std::min<std::size_t>(agent_->network().neuron_count(), 150) : 0;
        if (cols > 0 && rows > 0) {
            const float cw = (max.x - min.x) / static_cast<float>(cols);
            const float rh = (max.y - min.y) / static_cast<float>(rows);
            for (std::size_t x = 0; x < cols; ++x) {
                for (const auto id : spikeHistory_[x]) {
                    if (id >= rows) continue;
                    const float px = min.x + (static_cast<float>(x) + 0.5F) * cw;
                    const float py = min.y + (static_cast<float>(id) + 0.5F) * rh;
                    draw->AddRectFilled({px - std::max(0.7F, cw * 0.35F), py - std::max(0.7F, rh * 0.35F)},
                                        {px + std::max(0.7F, cw * 0.35F), py + std::max(0.7F, rh * 0.35F)},
                                        IM_COL32(255, 207, 94, 230));
                }
            }
        } else {
            draw->AddText({min.x + 12.0F, min.y + 12.0F}, IM_COL32(150, 165, 185, 255), "Aun no hay actividad registrada.");
        }
        ImGui::End();
    }

    void draw_evolution_panel() {
        ImGui::Begin("DRHN v6 | Regulador evolutivo");
        auto& net = agent_->network();
        EvolutionConfig cfg = net.evolution_config();
        bool changed = false;
        auto toggle_policy = [&](const char* label, std::uint32_t bit) {
            bool value = (cfg.policy & bit) != 0;
            if (ImGui::Checkbox(label, &value)) {
                if (value) cfg.policy |= bit;
                else cfg.policy &= ~bit;
                changed = true;
            }
        };
        ImGui::TextWrapped("El laboratorio conserva la puerta G como modo conservador. La prueba exploratoria permite intentar crecimiento aunque G no lo haya autorizado; los filtros de coactividad y los presupuestos siguen activos.");
        toggle_policy("Poda sinaptica", drhen::PruneSynapses);
        toggle_policy("Sinaptogenesis", drhen::GrowSynapses);
        toggle_policy("Neurogenesis excitatoria", drhen::Neurogenesis);
        toggle_policy("Poda neuronal", drhen::PruneNeurons);
        bool requireGating = cfg.require_gating;
        if (ImGui::Checkbox("Exigir G alto + estancamiento STDP (conservador)", &requireGating)) {
            cfg.require_gating = requireGating;
            changed = true;
        }
        if (ImGui::Button("Activar prueba exploratoria de crecimiento")) {
            cfg.policy |= drhen::GrowSynapses | drhen::Neurogenesis;
            cfg.require_gating = false;
            cfg.correlation_threshold = std::min(cfg.correlation_threshold, 1.5F);
            cfg.max_new_neurons_per_event = 1U;
            cfg.max_new_synapses_per_event = 4U;
            cfg.structural_interval_ticks = std::max(cfg.structural_interval_ticks, 512U);
            cfg.max_neurons_total = std::min(cfg.max_neurons_total,
                static_cast<std::uint32_t>(net.neuron_count()) + 32U);
            cfg.max_synapses_total = std::min(cfg.max_synapses_total,
                static_cast<std::uint32_t>(net.synapse_count()) + 1024U);
            changed = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Restaurar puerta G")) {
            cfg.require_gating = true;
            changed = true;
        }
        if (ImGui::SliderFloat("Umbral G", &cfg.g_threshold, 0.0F, 1.0F)) changed = true;
        int consecutive = static_cast<int>(cfg.required_consecutive);
        if (ImGui::SliderInt("Ventanas consecutivas", &consecutive, 1, 12)) {
            cfg.required_consecutive = static_cast<std::uint32_t>(consecutive); changed = true;
        }
        int window = static_cast<int>(cfg.evaluation_window);
        if (ImGui::SliderInt("Episodios por ventana", &window, 5, 100)) {
            cfg.evaluation_window = static_cast<std::uint32_t>(window); changed = true;
        }
        int correlation = static_cast<int>(std::lround(cfg.correlation_threshold * 10.0F));
        if (ImGui::SliderInt("Umbral de coactividad x10", &correlation, 1, 100)) {
            cfg.correlation_threshold = static_cast<float>(correlation) / 10.0F; changed = true;
        }
        int maxNew = static_cast<int>(cfg.max_new_synapses_per_event);
        if (ImGui::SliderInt("Max. sinapsis nuevas/evento", &maxNew, 1, 128)) {
            cfg.max_new_synapses_per_event = static_cast<std::uint32_t>(maxNew); changed = true;
        }
        int maxBirths = static_cast<int>(cfg.max_new_neurons_per_event);
        if (ImGui::SliderInt("Max. neuronas nuevas/evento", &maxBirths, 0, 8)) {
            cfg.max_new_neurons_per_event = static_cast<std::uint32_t>(maxBirths); changed = true;
        }
        int structural_interval = static_cast<int>(cfg.structural_interval_ticks);
        if (ImGui::SliderInt("Intervalo estructural (ticks)", &structural_interval, 1, 256)) {
            cfg.structural_interval_ticks = static_cast<std::uint32_t>(structural_interval); changed = true;
        }
        int max_neurons = static_cast<int>(cfg.max_neurons_total);
        const int topologyMinimum = std::max(8, static_cast<int>(agent_->layout().total()));
        if (ImGui::SliderInt("Presupuesto max. neuronas", &max_neurons, topologyMinimum, 20000)) {
            cfg.max_neurons_total = static_cast<std::uint32_t>(max_neurons); changed = true;
        }
        if (changed) {
            try {
                net.set_evolution_config(cfg);
                evolutionDefaults_ = cfg; // los próximos cerebros heredan esta configuración
                add_event("Configuracion evolutiva actualizada; se aplicara tambien a nuevos cerebros.");
            } catch (const std::exception& e) { add_event(std::string("Config evolutiva invalida: ") + e.what()); }
        }
        const auto& m = net.structural_metrics();
        const bool growthPolicyEnabled = (cfg.policy & (drhen::GrowSynapses | drhen::Neurogenesis)) != 0;
        const bool effectiveGateOpen = !cfg.require_gating || m.growth_authorized;
        const bool effectiveGrowth = growthPolicyEnabled && effectiveGateOpen;
        ImGui::Separator();
        ImGui::Text("G = %.3f | umbral %.3f", m.g, cfg.g_threshold);
        ImGui::Text("E %.3f | S %.3f | C %.3f | P %.3f", m.error, m.saturation, m.competition, m.plateau);
        ImGui::Text("Ventanas altas: %u / %u | STDP estancado: %s",
            m.consecutive_high_g, cfg.required_consecutive, m.plasticity_stalled ? "si" : "no");
        ImGui::Text("Politica de crecimiento: %s", growthPolicyEnabled ? "ACTIVA" : "desactivada");
        ImGui::Text("Puerta efectiva: %s", !growthPolicyEnabled ? "cerrada (politica apagada)" :
            cfg.require_gating ? (m.growth_authorized ? "ABIERTA (G autorizo)" : "cerrada (G no autorizo)") :
            "ABIERTA (prueba exploratoria; G omitido)");
        ImGui::Text("Intento de crecimiento permitido: %s", effectiveGrowth ? "SI" : "NO");
        if (cfg.require_gating) ImGui::TextDisabled("Causa actual: requiere G >= umbral en %u ventanas y estancamiento de STDP.", cfg.required_consecutive);
        else ImGui::TextDisabled("Modo experimental: aun requiere coactividad suficiente, presupuesto y fan-in/fan-out disponibles.");
        ImGui::Separator();
        ImGui::Text("Neuronas: %zu activas / %zu slots | Nacimientos: %llu | Muertes: %llu",
            net.active_neuron_count(), net.neuron_count(),
            static_cast<unsigned long long>(net.neurogenesis_total()),
            static_cast<unsigned long long>(net.neurons_pruned_total()));
        ImGui::Text("Sinapsis: %zu | Creadas: %llu | Podadas: %llu",
            net.synapse_count(), static_cast<unsigned long long>(net.grown_total()),
            static_cast<unsigned long long>(net.pruned_total()));
        ImGui::TextDisabled("Modo exploratorio: max. +32 neuronas, +1024 sinapsis, 1 nacimiento y 4 sinapsis por evento; intervalo >=512 ticks.");
        ImGui::TextDisabled("La neurogenesis inhibitoria permanece desactivada. I/O y las conexiones protegidas no se podan.");
        ImGui::End();
    }

    void draw_event_panel() {
        ImGui::Begin("Registro de eventos");
        for (auto it = events_.rbegin(); it != events_.rend(); ++it) {
            ImGui::BulletText("%s", it->c_str());
        }
        if (events_.empty()) ImGui::TextDisabled("Sin eventos.");
        ImGui::End();
    }

    void draw_ui() {
        if (ImGui::BeginMainMenuBar()) {
            if (ImGui::Button("+ Nuevo cerebro")) request_new_brain();
            ImGui::SameLine();
            if (ImGui::Button("Guardar cerebro")) save_brain();
            ImGui::SameLine();
            if (ImGui::Button("Guardar informe")) save_report(false);
            ImGui::SameLine();
            if (ImGui::Button("Restablecer paneles")) build_default_dock_layout(true);
            ImGui::SameLine();
            ImGui::TextDisabled("Sesion: %s | Episodios: %d", sessionFinished_ ? "finalizada" : training_ ? "entrenando" : "en pausa", totalEpisodes_);
            ImGui::EndMainMenuBar();
        }

        const ImGuiID dockspaceId = ImHashStr("DRHEN_DockSpace");
        if (ImGui::DockBuilderGetNode(dockspaceId) == nullptr) build_default_dock_layout(false);
        ImGui::DockSpaceOverViewport(dockspaceId, ImGui::GetMainViewport(), ImGuiDockNodeFlags_PassthruCentralNode);

        draw_environment_panel();
        draw_control_panel();
        draw_metrics_panel();
        draw_learning_panel();
        draw_network_panel();
        draw_inspector_panel();
        draw_network_diagnostics_panel();
        draw_spike_raster_panel();
        draw_model_comparison_panel();
        draw_parallel_training_panel();
        draw_evolution_panel();
        draw_event_panel();

        if (newBrainModalRequested_) {
            ImGui::OpenPopup("Crear un cerebro nuevo?");
            newBrainModalRequested_ = false;
        }
        if (ImGui::BeginPopupModal("Crear un cerebro nuevo?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextWrapped("Configura la topologia inicial. Al crear, el cerebro sustituye al agente activo y se guarda como modelo A/B para que puedas inspeccionarlo o compararlo. La sesion anterior se conserva en su informe.");
            ImGui::Separator();
            ImGui::Text("Poblacion neuronal inicial");
            ImGui::SetNextItemWidth(300.0F);
            ImGui::SliderInt("Neuronas excitatorias ocultas (E)", &newBrainHiddenE_, 8, 2000);
            ImGui::SetNextItemWidth(300.0F);
            ImGui::SliderInt("Neuronas inhibitorias ocultas (I)", &newBrainHiddenI_, 0, 1000);
            ImGui::SetNextItemWidth(120.0F);
            ImGui::InputInt("E exactas", &newBrainHiddenE_, 1, 16);
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120.0F);
            ImGui::InputInt("I exactas", &newBrainHiddenI_, 1, 8);
            newBrainHiddenE_ = std::clamp(newBrainHiddenE_, 8, 5000);
            newBrainHiddenI_ = std::clamp(newBrainHiddenI_, 0, 2000);

            const auto& topology = agentConfig_.topology;
            const int outputs = topology.n_actions * topology.group_size;
            const int wta = topology.winner_take_all ? topology.n_actions : 0;
            const int initialTotal = topology.n_inputs + newBrainHiddenE_ + newBrainHiddenI_ + wta + outputs;
            ImGui::Separator();
            ImGui::Text("Caracteristicas previstas");
            ImGui::BulletText("Entradas: %d", topology.n_inputs);
            ImGui::BulletText("Ocultas: %d excitatorias + %d inhibitorias", newBrainHiddenE_, newBrainHiddenI_);
            ImGui::BulletText("Interneuronas WTA: %d | Salidas: %d (%d acciones)", wta, outputs, topology.n_actions);
            ImGui::BulletText("Total inicial: %d neuronas", initialTotal);
            ImGui::BulletText("Sinapsis esperadas: aproximadamente %.0f (el cableado es probabilistico)", estimate_initial_synapses());
            ImGui::BulletText("Semilla: %llu", static_cast<unsigned long long>(next_brain_seed(baseSeed_)));
            ImGui::BulletText("Tipo neuronal: LIF en la plantilla predeterminada; la evolución puede añadir ALIF.");
            ImGui::Separator();

            const int defaultSlot = default_free_brain_slot();
            if (defaultSlot >= 0) {
                ImGui::Text("Asignacion automatica: espacio %s (primer espacio libre).", defaultSlot == 0 ? "A" : "B");
            } else {
                ImGui::TextWrapped("A y B ya contienen modelos. Selecciona cual deseas reemplazar:");
                const bool canA = slot_can_be_replaced(0);
                const bool canB = slot_can_be_replaced(1);
                if (canA) ImGui::RadioButton("Reemplazar modelo A", &newBrainSlotChoice_, 0);
                else ImGui::TextDisabled("Modelo A (entrenamiento en curso; no disponible)");
                if (canB) ImGui::RadioButton("Reemplazar modelo B", &newBrainSlotChoice_, 1);
                else ImGui::TextDisabled("Modelo B (entrenamiento en curso; no disponible)");
            }

            const int targetSlot = defaultSlot >= 0 ? defaultSlot : newBrainSlotChoice_;
            const bool canCreate = targetSlot >= 0 && targetSlot <= 1 && slot_can_be_replaced(targetSlot);
            if (!canCreate) ImGui::TextColored(ImVec4(1.0F, 0.65F, 0.25F, 1.0F), "Detén el entrenamiento del espacio elegido o selecciona otro.");
            if (canCreate && ImGui::Button("Crear y asignar cerebro", ImVec2(210, 0))) {
                create_new_brain();
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(110, 0))) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
    }

private:
    void set_task(SkillTask task) {
        currentTask_ = task;
        successHistory_.clear();
        rewardHistory_.clear();
        episodeHistory_.clear();
        lastEvaluation_.reset();
        world_ = std::make_unique<SkillWorld>(currentTask_, worldConfig_,
                                               baseSeed_ ^ kWorldSeedSalt ^ (static_cast<std::uint64_t>(currentStage_ + 1) * 0x9E3779B97F4A7C15ULL));
        trail_.clear();
        episodeReward_ = 0.0F;
        lastReward_ = 0.0F;
        lastAction_ = -1;
        lastCollected_ = false;
        add_event(std::string("Tarea seleccionada: ") + task_label(currentTask_));
    }

    void register_episode(const EpisodeRecord& record) {
        agent_->network().record_episode_result(record.success);
        ++totalEpisodes_;
        ++stageEpisodes_;
        const std::size_t taskIndex = static_cast<std::size_t>(std::clamp(currentStage_, 0, 3));
        ++taskEpisodes_[taskIndex];
        taskSuccesses_[taskIndex] += record.success ? 1 : 0;
        taskHazards_[taskIndex] += record.hazard ? 1 : 0;
        taskTimeouts_[taskIndex] += record.timeout ? 1 : 0;
        totalSuccesses_ += record.success ? 1 : 0;
        totalHazards_ += record.hazard ? 1 : 0;
        totalTimeouts_ += record.timeout ? 1 : 0;
        successHistory_.push_back(record.success ? 1.0F : 0.0F);
        rewardHistory_.push_back(record.reward);
        episodeHistory_.push_back(record.success);
        if (successHistory_.size() > 300) successHistory_.erase(successHistory_.begin());
        if (rewardHistory_.size() > 300) rewardHistory_.erase(rewardHistory_.begin());
        if (episodeHistory_.size() > 50) episodeHistory_.pop_front();

        std::ostringstream msg;
        msg << "Episodio " << totalEpisodes_ << " | " << task_label(currentTask_)
            << " | " << (record.success ? "exito" : record.hazard ? "peligro" : "timeout")
            << " | pasos=" << record.steps << " | recompensa=" << std::fixed << std::setprecision(3) << record.reward;
        add_event(msg.str());
        append_episode_log(record);

        episodeReward_ = 0.0F;
        lastCollected_ = false;
        trail_.clear();

        if (curriculumMode_ && stageEpisodes_ >= episodesPerStage_) {
            ++currentStage_;
            stageEpisodes_ = 0;
            if (currentStage_ >= static_cast<int>(kCurriculum.size())) {
                currentStage_ = static_cast<int>(kCurriculum.size()) - 1;
                training_ = false;
                curriculumMode_ = false;
                add_event("Curriculum terminado. El cerebro conserva su aprendizaje.");
                save_report(true);
                world_->reset();
                return;
            }
            set_task(kCurriculum[static_cast<std::size_t>(currentStage_)]);
        } else if (!curriculumMode_ && stageEpisodes_ >= episodesPerStage_) {
            training_ = false;
            add_event(std::string("Entrenamiento completado para ") + task_label(currentTask_)
                      + ". El cerebro conserva su aprendizaje.");
            save_report(true);
            world_->reset();
            return;
        } else {
            world_->reset();
        }
    }

    std::string timestamp_now() const {
        const auto now = std::chrono::system_clock::now();
        const std::time_t value = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#if defined(_WIN32)
        localtime_s(&tm, &value);
#else
        localtime_r(&value, &tm);
#endif
        std::ostringstream out;
        out << std::put_time(&tm, "%Y%m%d_%H%M%S");
        return out.str();
    }

    void begin_experiment_session() {
        try {
            totalEpisodes_ = 0;
            totalSuccesses_ = 0;
            totalHazards_ = 0;
            totalTimeouts_ = 0;
            stageEpisodes_ = 0;
            taskEpisodes_.fill(0);
            taskSuccesses_.fill(0);
            taskHazards_.fill(0);
            taskTimeouts_.fill(0);
            successHistory_.clear();
            rewardHistory_.clear();
            episodeHistory_.clear();
            spikeHistory_.clear();
            decisionTicks_ = 0;
            lastEvaluation_.reset();
            sessionStartNeurons_ = agent_ ? agent_->network().active_neuron_count() : 0;
            sessionStartSynapses_ = agent_ ? agent_->network().synapse_count() : 0;
            sessionStartBirths_ = agent_ ? agent_->network().neurogenesis_total() : 0;
            sessionStartNeuronDeaths_ = agent_ ? agent_->network().neurons_pruned_total() : 0;
            sessionStartSynapsesCreated_ = agent_ ? agent_->network().grown_total() : 0;
            sessionStartSynapsesPruned_ = agent_ ? agent_->network().pruned_total() : 0;
            structuralHistoryCursor_ = agent_ ? agent_->network().structural_history().size() : 0;
            const auto stamp = timestamp_now();
            sessionStartedAt_ = stamp;
            sessionFinishedAt_.clear();
            lastReportSavedAt_.clear();
            lastAutoSaveAt_.clear();
            sessionFinished_ = false;
            sessionAborted_ = false;
            const std::filesystem::path reportsRoot("reports");
            std::filesystem::create_directories(reportsRoot);
            sessionDir_ = reportsRoot / ("experiment_" + stamp);
            for (unsigned suffix = 1; std::filesystem::exists(sessionDir_); ++suffix) {
                sessionDir_ = reportsRoot / ("experiment_" + stamp + "_" + std::to_string(suffix));
            }
            std::filesystem::create_directories(sessionDir_);
            episodeLog_.close();
            episodeLog_.open(sessionDir_ / "episodes.csv", std::ios::out | std::ios::trunc);
            if (!episodeLog_) throw std::runtime_error("No se pudo crear episodes.csv");
            episodeLog_ << "seed,global_episode,task,episode_in_task,success,hazard,timeout,collected,steps,reward,hidden_spikes,output_spikes,synapses,mean_weight,saturated_fraction,hidden_mean_hz,grown_total,pruned_total,active_neurons,neuron_births_total,neuron_deaths_total,G,E,S,C,P,plasticity_stalled,growth_policy_enabled,growth_gate_open,growth_operational\n";
            episodeLog_.flush();
            spikeLog_.close();
            spikeLog_.open(sessionDir_ / "spikes.csv", std::ios::out | std::ios::trunc);
            if (!spikeLog_) throw std::runtime_error("No se pudo crear spikes.csv");
            spikeLog_ << "decision_tick,neuron_id,role,layer\n";
            spikeLog_.flush();
            structuralLog_.close();
            structuralLog_.open(sessionDir_ / "structural_events.csv", std::ios::out | std::ios::trunc);
            if (!structuralLog_) throw std::runtime_error("No se pudo crear structural_events.csv");
            structuralLog_ << "tick,event,neuron_uid,related_uid,value\n";
            structuralLog_.flush();
            std::ofstream manifest(sessionDir_ / "experiment_manifest.json", std::ios::trunc);
            const auto& network = agent_->network();
            const auto& evolution = network.evolution_config();
            manifest << std::setprecision(9)
                << "{\n  \"schema\": \"DRHEN_EXPERIMENT_V2\",\n"
                << "  \"created_local\": \"" << stamp << "\",\n"
                << "  \"seed\": " << baseSeed_ << ",\n"
                << "  \"brain_generation\": " << brainGeneration_ << ",\n"
                << "  \"task\": \"" << drhen::skill_task_name(currentTask_) << "\",\n"
                << "  \"agent\": {\"window_ticks\": " << agentConfig_.window_ticks
                << ", \"max_rate\": " << agentConfig_.max_rate
                << ", \"baseline_rate\": " << agentConfig_.baseline_rate
                << ", \"normalize_dopamine\": " << (agentConfig_.normalize_dopamine ? "true" : "false")
                << ", \"action_specific_credit\": " << (agentConfig_.action_specific_credit ? "true" : "false")
                << ", \"clear_eligibility_after_reward\": " << (agentConfig_.clear_eligibility_after_reward ? "true" : "false")
                << ", \"scale_rate\": " << agentConfig_.scale_rate
                << ", \"dopamine_clip\": " << agentConfig_.dopamine_clip << "},\n"
                << "  \"world\": {\"width\": " << worldConfig_.width << ", \"height\": " << worldConfig_.height
                << ", \"max_steps\": " << worldConfig_.max_steps << ", \"hazard_move_every\": " << worldConfig_.hazard_move_every
                << ", \"step_cost\": " << worldConfig_.step_cost << ", \"goal_reward\": " << worldConfig_.goal_reward
                << ", \"hazard_penalty\": " << worldConfig_.hazard_penalty << ", \"shaping\": " << worldConfig_.shaping << "},\n"
                << "  \"topology\": {\"inputs\": " << agentConfig_.topology.n_inputs
                << ", \"hidden_excitatory\": " << agentConfig_.topology.n_hidden_e
                << ", \"hidden_inhibitory\": " << agentConfig_.topology.n_hidden_i
                << ", \"actions\": " << agentConfig_.topology.n_actions
                << ", \"group_size\": " << agentConfig_.topology.group_size
                << ", \"winner_take_all\": " << (agentConfig_.topology.winner_take_all ? "true" : "false") << "},\n"
                << "  \"network\": {\"neurons_initial\": " << sessionStartNeurons_
                << ", \"synapses_initial\": " << sessionStartSynapses_
                << ", \"lr\": " << network.params().lr
                << ", \"tau_m\": " << network.params().tau_m
                << ", \"v_th\": " << network.params().v_th
                << ", \"refractory\": " << network.params().refractory
                << ", \"homeo_mode\": " << network.params().homeo_mode
                << ", \"target_hz_hidden\": " << network.params().target_hz_hidden
                << ", \"target_hz_output\": " << network.params().target_hz_output << "},\n"
                << "  \"evolution\": {\"policy\": " << evolution.policy
                << ", \"prune_synapses\": " << ((evolution.policy & drhen::PruneSynapses) ? "true" : "false")
                << ", \"grow_synapses\": " << ((evolution.policy & drhen::GrowSynapses) ? "true" : "false")
                << ", \"neurogenesis\": " << ((evolution.policy & drhen::Neurogenesis) ? "true" : "false")
                << ", \"prune_neurons\": " << ((evolution.policy & drhen::PruneNeurons) ? "true" : "false")
                << ", \"require_gating\": " << (evolution.require_gating ? "true" : "false")
                << ", \"g_threshold\": " << evolution.g_threshold
                << ", \"required_consecutive\": " << evolution.required_consecutive
                << ", \"evaluation_window\": " << evolution.evaluation_window
                << ", \"correlation_threshold\": " << evolution.correlation_threshold
                << ", \"max_synapses_total\": " << evolution.max_synapses_total
                << ", \"max_neurons_total\": " << evolution.max_neurons_total
                << ", \"max_incoming\": " << evolution.max_incoming
                << ", \"max_outgoing\": " << evolution.max_outgoing
                << ", \"max_new_neurons_per_event\": " << evolution.max_new_neurons_per_event
                << ", \"max_new_synapses_per_event\": " << evolution.max_new_synapses_per_event
                << ", \"structural_interval_ticks\": " << evolution.structural_interval_ticks << "},\n"
                << "  \"structural_totals\": {\"neuron_births\": " << network.neurogenesis_total()
                << ", \"neuron_deaths\": " << network.neurons_pruned_total()
                << ", \"synapses_created\": " << network.grown_total()
                << ", \"synapses_pruned\": " << network.pruned_total() << "}\n}\n";
            manifest.flush();
            write_session_summary();
        } catch (const std::exception& e) {
            add_event(std::string("ERROR creando informe: ") + e.what());
        }
    }

    void write_session_summary() {
        if (sessionDir_.empty() || !agent_) return;
        std::ofstream out(sessionDir_ / "summary.md", std::ios::trunc);
        if (!out) return;
        const auto& net = agent_->network();
        const auto& evolution = net.evolution_config();
        const auto& metrics = net.structural_metrics();
        const double rate = totalEpisodes_ ? 100.0 * totalSuccesses_ / totalEpisodes_ : 0.0;
        const bool growthPolicyEnabled = (evolution.policy & (drhen::GrowSynapses | drhen::Neurogenesis)) != 0;
        const bool growthGateOpen = !evolution.require_gating || metrics.growth_authorized;
        const bool growthOperational = growthPolicyEnabled && growthGateOpen;
        out << "# Informe de experimento D.R.H.E.N.\n\n"
            << "- Estado: " << (sessionFinished_ ? "Finalizada" : sessionAborted_ ? "Interrumpida por nuevo cerebro" : training_ ? "Entrenando" : "En pausa / lista para continuar") << "\n"
            << "- Inicio de sesion: " << sessionStartedAt_ << "\n"
            << "- Fin de sesion: " << (sessionFinishedAt_.empty() ? "Aun no finalizada" : sessionFinishedAt_) << "\n"
            << "- Ultimo autoguardado: " << (lastAutoSaveAt_.empty() ? "Sin episodios completados" : lastAutoSaveAt_) << "\n"
            << "- Ultimo guardado manual/final: " << (lastReportSavedAt_.empty() ? "No solicitado" : lastReportSavedAt_) << "\n"
            << "- Semilla: " << baseSeed_ << "\n- Generacion de cerebro: " << brainGeneration_
            << "\n- Episodios registrados: " << totalEpisodes_
            << "\n- Exitos: " << totalSuccesses_ << "\n- Fallos por peligro: " << totalHazards_
            << "\n- Timeouts: " << totalTimeouts_ << "\n- Tasa de exito global: " << std::fixed << std::setprecision(2) << rate << "%\n\n"
            << "## Resultados por tarea\n\n| Tarea | Episodios | Exitos | Peligros | Timeouts | Exito % |\n|---|---:|---:|---:|---:|---:|\n";
        for (std::size_t i = 0; i < 4; ++i) {
            const double r = taskEpisodes_[i] ? 100.0 * taskSuccesses_[i] / taskEpisodes_[i] : 0.0;
            out << "| " << task_label(kCurriculum[i]) << " | " << taskEpisodes_[i] << " | " << taskSuccesses_[i]
                << " | " << taskHazards_[i] << " | " << taskTimeouts_[i] << " | " << r << "% |\n";
        }
        out << "\n## Evolucion estructural\n\n"
            << "| Metrica | Inicio | Final / acumulado |\n|---|---:|---:|\n"
            << "| Neuronas activas | " << sessionStartNeurons_ << " | " << net.active_neuron_count() << " |\n"
            << "| Sinapsis vivas | " << sessionStartSynapses_ << " | " << net.synapse_count() << " |\n"
            << "| Neuronas nacidas durante sesion | 0 | " << (net.neurogenesis_total() - std::min(net.neurogenesis_total(), sessionStartBirths_)) << " |\n"
            << "| Neuronas podadas durante sesion | 0 | " << (net.neurons_pruned_total() - std::min(net.neurons_pruned_total(), sessionStartNeuronDeaths_)) << " |\n"
            << "| Sinapsis creadas durante sesion | 0 | " << (net.grown_total() - std::min(net.grown_total(), sessionStartSynapsesCreated_)) << " |\n"
            << "| Sinapsis podadas durante sesion | 0 | " << (net.pruned_total() - std::min(net.pruned_total(), sessionStartSynapsesPruned_)) << " |\n\n"
            << "### Politica evolutiva\n\n"
            << "- Poda sinaptica: " << ((evolution.policy & drhen::PruneSynapses) ? "activa" : "desactivada") << "\n"
            << "- Sinaptogenesis: " << ((evolution.policy & drhen::GrowSynapses) ? "activa" : "desactivada") << "\n"
            << "- Neurogenesis excitatoria: " << ((evolution.policy & drhen::Neurogenesis) ? "activa" : "desactivada") << "\n"
            << "- Poda neuronal: " << ((evolution.policy & drhen::PruneNeurons) ? "activa" : "desactivada") << "\n"
            << "- Puerta G: " << (evolution.require_gating ? "obligatoria" : "omitida (modo exploratorio)") << "\n"
            << "- Intento de crecimiento permitido ahora: " << (growthOperational ? "si" : "no") << "\n"
            << "- Nota: permitido no significa garantizado; se requieren pares con coactividad y presupuesto libre.\n"
            << "- G / umbral: " << metrics.g << " / " << evolution.g_threshold << "\n"
            << "- Componentes E/S/C/P: " << metrics.error << " / " << metrics.saturation << " / "
            << metrics.competition << " / " << metrics.plateau << "\n"
            << "- Ventanas consecutivas con G alto: " << metrics.consecutive_high_g << " de " << evolution.required_consecutive << "\n"
            << "- STDP estancado: " << (metrics.plasticity_stalled ? "si" : "no") << "\n"
            << "- Umbral de coactividad: " << evolution.correlation_threshold << "\n"
            << "- Presupuesto maximo de neuronas: " << evolution.max_neurons_total << "\n"
            << "- Presupuesto maximo de sinapsis: " << evolution.max_synapses_total << "\n\n"
            << "## Archivos\n"
            << "- `episodes.csv`: metricas de rendimiento y estructura por episodio.\n"
            << "- `spikes.csv`: registro temporal de spikes.\n"
            << "- `structural_events.csv`: nacimientos, muertes, creacion y poda de sinapsis con UIDs y tick.\n"
            << "- `experiment_manifest.json`: semilla y configuracion del agente, entorno, topologia y evolucion.\n"
            << "- `summary.md`: resumen acumulado actualizado despues de cada episodio.\n\n"
            << "Nota: los contadores estructurales son acumulados desde el estado cargado; los valores iniciales/finales reflejan el numero vivo durante esta sesion.\n";
    }

    void append_structural_events() {
        if (!structuralLog_ || !agent_) return;
        const auto history = agent_->network().structural_history();
        if (structuralHistoryCursor_ > history.size()) structuralHistoryCursor_ = 0;
        for (std::size_t i = structuralHistoryCursor_; i < history.size(); ++i) {
            const auto& event = history[i];
            structuralLog_ << event.tick << ',' << structural_event_name(event.type) << ','
                << event.neuron_uid << ',' << event.related_uid << ',' << std::setprecision(9) << event.value << '\n';
        }
        structuralHistoryCursor_ = history.size();
        structuralLog_.flush();
    }

    void append_episode_log(const EpisodeRecord& record) {
        if (!episodeLog_ || !agent_) return;
        const auto& net = agent_->network();
        const auto weights = net.weight_stats();
        const auto& metrics = net.structural_metrics();
        const auto& evolution = net.evolution_config();
        const bool growthPolicyEnabled = (evolution.policy & (drhen::GrowSynapses | drhen::Neurogenesis)) != 0;
        const bool growthGateOpen = !evolution.require_gating || metrics.growth_authorized;
        const bool growthOperational = growthPolicyEnabled && growthGateOpen;
        append_structural_events();
        episodeLog_ << baseSeed_ << ',' << totalEpisodes_ << ',' << drhen::skill_task_name(currentTask_)
            << ',' << stageEpisodes_ << ',' << (record.success ? 1 : 0) << ',' << (record.hazard ? 1 : 0)
            << ',' << (record.timeout ? 1 : 0) << ',' << (record.collected ? 1 : 0) << ',' << record.steps
            << ',' << std::setprecision(9) << record.reward << ',' << record.hidden_spikes << ',' << record.output_spikes
            << ',' << net.synapse_count() << ',' << weights.mean << ',' << weights.saturated_fraction
            << ',' << mean_hidden_hz() << ',' << net.grown_total() << ',' << net.pruned_total()
            << ',' << net.active_neuron_count() << ',' << net.neurogenesis_total() << ',' << net.neurons_pruned_total()
            << ',' << metrics.g << ',' << metrics.error << ',' << metrics.saturation << ',' << metrics.competition << ',' << metrics.plateau
            << ',' << (metrics.plasticity_stalled ? 1 : 0) << ',' << (growthPolicyEnabled ? 1 : 0)
            << ',' << (growthGateOpen ? 1 : 0) << ',' << (growthOperational ? 1 : 0) << '\n';
        episodeLog_.flush();
        lastAutoSaveAt_ = timestamp_now();
        write_session_summary();
    }

    void export_comparison_report() {
        if (!modelA_ || !modelB_) return;
        const auto stamp = timestamp_now();
        const auto reportDir = std::filesystem::path("reports") / ("comparison_" + stamp);
        std::filesystem::create_directories(reportDir);
        std::ofstream csv(reportDir / "comparison.csv");
        std::ofstream md(reportDir / "summary.md");
        std::ofstream manifest(reportDir / "comparison_manifest.json");
        if (!csv || !md || !manifest) { add_event("No se pudo escribir el informe de comparacion."); return; }
        manifest << "{\n  \"schema\": \"DRHEN_COMPARISON_V1\",\n"
                 << "  \"created_at\": \"" << stamp << "\",\n"
                 << "  \"model_a\": \"" << modelA_->path << "\",\n"
                 << "  \"model_b\": \"" << modelB_->path << "\",\n"
                 << "  \"episodes_per_task\": " << comparisonEpisodes_ << ",\n"
                 << "  \"base_seed\": " << baseSeed_ << ",\n"
                 << "  \"evaluation\": \"frozen\"\n}\n";
        const char* names[] = {"navigate", "avoid", "collect_return", "moving_hazard"};
        csv << "task,episodes,model_a_success_pct,model_b_success_pct,delta_b_minus_a_pp\n";
        md << "# Comparacion de modelos\n\n- Estado: Finalizada\n- Fecha: " << stamp
           << "\n- Modelo A: `" << modelA_->path << "`\n- Modelo B: `" << modelB_->path
           << "`\n- Episodios por tarea/modelo: " << comparisonEpisodes_
           << "\n- Semilla base: " << baseSeed_
           << "\n- Evaluacion: congelada (sin aprendizaje ni modificacion de pesos)\n\n| Tarea | A % | B % | Delta B-A (pp) |\n|---|---:|---:|---:|\n";
        for (int i = 0; i < 4; ++i) {
            const double a = modelA_->success[static_cast<std::size_t>(i)];
            const double b = modelB_->success[static_cast<std::size_t>(i)];
            csv << names[i] << ',' << comparisonEpisodes_ << ',' << a << ',' << b << ',' << (b-a) << '\n';
            md << "| " << names[i] << " | " << a << " | " << b << " | " << (b-a) << " |\n";
        }
        md << "\nAmbos modelos se evaluaron con la misma configuracion de entorno y semilla base por tarea.\n\n"
              "Archivos: `comparison.csv` (datos tabulares) y `comparison_manifest.json` (procedencia y configuracion).\n";
        add_event(std::string("Informe comparativo guardado en: ") + reportDir.string());
    }

    void add_event(const std::string& message) {
        events_.push_back(message);
        if (events_.size() > 14) events_.pop_front();
    }

    AgentConfig agentConfig_{};
    SkillWorldConfig worldConfig_{};
    EvolutionConfig evolutionDefaults_{};
    int newBrainHiddenE_ = 120;
    int newBrainHiddenI_ = 30;
    bool newBrainModalRequested_ = false;
    int newBrainSlotChoice_ = -1;
    std::uint64_t brainGeneration_ = 0;
    std::uint64_t baseSeed_ = 1;
    std::unique_ptr<Agent> agent_;
    std::unique_ptr<SkillWorld> world_;
    sf::RenderTexture worldTexture_;

    SkillTask currentTask_ = SkillTask::Navigate;
    bool training_ = false;
    bool curriculumMode_ = false;
    bool learningEnabled_ = true;
    int currentStage_ = 0;
    int stageEpisodes_ = 0;
    int episodesPerStage_ = 500;
    int actionsPerFrame_ = 1;

    int totalEpisodes_ = 0;
    int totalSuccesses_ = 0;
    int totalHazards_ = 0;
    int totalTimeouts_ = 0;
    float episodeReward_ = 0.0F;
    float lastReward_ = 0.0F;
    int lastAction_ = -1;
    bool lastCollected_ = false;
    sf::Vector2i previousPosition_{-1, -1};

    std::deque<sf::Vector2i> trail_;
    std::vector<float> successHistory_;
    std::vector<float> rewardHistory_;
    std::deque<bool> episodeHistory_;
    std::deque<std::string> events_;
    std::optional<EvaluationResult> lastEvaluation_;
    std::array<int, 4> taskEpisodes_{};
    std::array<int, 4> taskSuccesses_{};
    std::array<int, 4> taskHazards_{};
    std::array<int, 4> taskTimeouts_{};
    std::ofstream episodeLog_;
    std::ofstream spikeLog_;
    std::ofstream structuralLog_;
    std::size_t structuralHistoryCursor_ = 0;
    std::uint64_t sessionStartNeurons_ = 0;
    std::uint64_t sessionStartSynapses_ = 0;
    std::uint64_t sessionStartBirths_ = 0;
    std::uint64_t sessionStartNeuronDeaths_ = 0;
    std::uint64_t sessionStartSynapsesCreated_ = 0;
    std::uint64_t sessionStartSynapsesPruned_ = 0;
    std::deque<std::vector<std::uint32_t>> spikeHistory_;
    std::uint64_t decisionTicks_ = 0;
    std::filesystem::path sessionDir_;
    char brainSavePath_[512] = "reports\\drhen_visual_brain.bin";
    char modelPathA_[512] = "reports\\drhen_visual_brain.bin";
    char modelPathB_[512] = "reports\\drhen_visual_brain_v2.bin";
    int comparisonEpisodes_ = 100;
    int parallelEpisodes_ = 500;
    std::unique_ptr<ParallelTrainer> parallelA_;
    std::unique_ptr<ParallelTrainer> parallelB_;
    int networkViewSelection_ = 0; // 0 = cerebro vivo, 1 = modelo A, 2 = modelo B
    int explorerSource_ = 0; // cerebro activo / instantaneas A y B
    int selectedNeuron_ = 10;
    bool sessionFinished_ = false;
    bool sessionAborted_ = false;
    std::string sessionStartedAt_;
    std::string sessionFinishedAt_;
    std::string lastReportSavedAt_;
    std::string lastAutoSaveAt_;
    std::unique_ptr<LoadedModel> modelA_;
    std::unique_ptr<LoadedModel> modelB_;
};

void build_default_dock_layout(bool force) {
    const ImGuiID dockspaceId = ImHashStr("DRHEN_DockSpace");
    if (!force && ImGui::DockBuilderGetNode(dockspaceId) != nullptr) return;

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::DockBuilderRemoveNode(dockspaceId);
    ImGui::DockBuilderAddNode(dockspaceId, static_cast<ImGuiDockNodeFlags>(ImGuiDockNodeFlags_DockSpace) | ImGuiDockNodeFlags_PassthruCentralNode);
    ImGui::DockBuilderSetNodePos(dockspaceId, viewport->WorkPos);
    ImGui::DockBuilderSetNodeSize(dockspaceId, viewport->WorkSize);

    ImGuiID left = 0, centerRight = 0;
    ImGui::DockBuilderSplitNode(dockspaceId, ImGuiDir_Left, 0.27F, &left, &centerRight);
    ImGuiID right = 0, center = 0;
    ImGui::DockBuilderSplitNode(centerRight, ImGuiDir_Right, 0.27F, &right, &center);

    ImGuiID leftBottom = 0, leftTop = 0;
    ImGui::DockBuilderSplitNode(left, ImGuiDir_Down, 0.40F, &leftBottom, &leftTop);
    ImGuiID centerBottom = 0, centerTop = 0;
    ImGui::DockBuilderSplitNode(center, ImGuiDir_Down, 0.30F, &centerBottom, &centerTop);
    ImGuiID learningPane = 0, metricsPane = 0;
    ImGui::DockBuilderSplitNode(centerBottom, ImGuiDir_Right, 0.46F, &learningPane, &metricsPane);
    ImGuiID rightBottom = 0, rightTop = 0;
    ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.45F, &rightBottom, &rightTop);

    ImGui::DockBuilderDockWindow("Entorno | Sandbox", leftTop);
    ImGui::DockBuilderDockWindow("Control de entrenamiento", leftBottom);
    ImGui::DockBuilderDockWindow("Red neuronal | actividad reciente", centerTop);
    ImGui::DockBuilderDockWindow("Rendimiento y actividad", metricsPane);
    ImGui::DockBuilderDockWindow("Curvas de aprendizaje", learningPane);
    ImGui::DockBuilderDockWindow("Comparador de modelos", rightTop);
    ImGui::DockBuilderDockWindow("Explorador de cerebros | neuronas y conexiones", rightBottom);
    ImGui::DockBuilderDockWindow("Diagnostico neuronal", rightBottom);
    ImGui::DockBuilderDockWindow("Monitor temporal de spikes", rightBottom);
    ImGui::DockBuilderDockWindow("Registro de eventos", rightBottom);
    ImGui::DockBuilderFinish(dockspaceId);
}

void apply_dark_style() {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 7.0F;
    style.ChildRounding = 6.0F;
    style.FrameRounding = 5.0F;
    style.PopupRounding = 5.0F;
    style.ScrollbarRounding = 8.0F;
    style.GrabRounding = 5.0F;
    style.WindowPadding = ImVec2(12.0F, 10.0F);
    style.FramePadding = ImVec2(9.0F, 6.0F);
    style.ItemSpacing = ImVec2(8.0F, 7.0F);

    ImVec4* colors = style.Colors;
    colors[ImGuiCol_WindowBg] = ImVec4(0.055F, 0.075F, 0.105F, 0.96F);
    colors[ImGuiCol_ChildBg] = ImVec4(0.065F, 0.090F, 0.125F, 0.95F);
    colors[ImGuiCol_Border] = ImVec4(0.18F, 0.24F, 0.32F, 0.75F);
    colors[ImGuiCol_FrameBg] = ImVec4(0.11F, 0.15F, 0.21F, 1.00F);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.16F, 0.23F, 0.31F, 1.00F);
    colors[ImGuiCol_Button] = ImVec4(0.12F, 0.34F, 0.42F, 1.00F);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.16F, 0.46F, 0.52F, 1.00F);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.12F, 0.54F, 0.55F, 1.00F);
    colors[ImGuiCol_Header] = ImVec4(0.12F, 0.27F, 0.34F, 1.00F);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.16F, 0.39F, 0.46F, 1.00F);
    colors[ImGuiCol_CheckMark] = ImVec4(0.36F, 0.85F, 0.72F, 1.00F);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.27F, 0.72F, 0.68F, 1.00F);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.41F, 0.91F, 0.78F, 1.00F);
}

} // namespace

int main() {
    sf::RenderWindow window(sf::VideoMode({kWindowWidth, kWindowHeight}),
                            "D.R.H.E.N. | Skill Lab v6 Evolutivo", sf::Style::Default);
    window.setFramerateLimit(60);
    window.setVerticalSyncEnabled(true);

    if (!ImGui::SFML::Init(window)) {
        return 1;
    }
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    apply_dark_style();

    DrhenVisualizer app;
    sf::Clock frameClock;
    bool open = true;

    while (open && window.isOpen()) {
        while (const std::optional event = window.pollEvent()) {
            ImGui::SFML::ProcessEvent(window, *event);
            if (event->is<sf::Event::Closed>()) {
                open = false;
                window.close();
            }
            if (const auto* resized = event->getIf<sf::Event::Resized>()) {
                const auto [w, h] = resized->size;
                if (h > 0) window.setView(sf::View(sf::FloatRect({0.0F, 0.0F}, {static_cast<float>(w), static_cast<float>(h)})));
            }
        }

        const sf::Time delta = frameClock.restart();
        ImGui::SFML::Update(window, delta);
        app.run_frame();
        app.draw_ui();

        window.clear(sf::Color(8, 12, 20));
        ImGui::SFML::Render(window);
        window.display();
    }

    ImGui::SFML::Shutdown();
    return 0;
}
