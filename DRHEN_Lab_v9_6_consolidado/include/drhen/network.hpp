#pragma once

#include "drhen/rng.hpp"
#include "drhen/neuron_types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>
#include <unordered_map>

namespace drhen {

// Unidades: el tiempo se mide en "ticks" (1 tick = 1 ms simulado) y el
// potencial de membrana es adimensional (reposo = 0, umbral base = 1).
enum class Role : std::uint8_t { Input = 0, Excitatory = 1, Inhibitory = 2 };
enum class Layer : std::uint8_t { Input = 0, Hidden = 1, Output = 2 };

// Solo miembros de 4 bytes: se guarda tal cual en el archivo del cerebro.
struct Params {
    // Neurona
    float v_th = 1.0F;
    float v_reset = 0.0F;
    float v_min = -1.0F;
    float tau_m = 20.0F;
    std::int32_t refractory = 2;
    float noise_sigma = 0.15F;  // ruido de membrana (solo neuronas "noisy")

    // Trazas y elegibilidad (STDP en dos factores -> traza de elegibilidad)
    float tau_pre = 20.0F;
    float tau_post = 20.0F;
    float a_plus = 1.0F;
    float a_minus = 1.0F;
    float tau_elig = 50.0F;

    // Modulación por dopamina (tercer factor)
    float lr = 0.008F;
    float w_max = 1.0F;

    // Homeostasis: umbral adaptativo.
    //  modo 2: controlador proporcional sobre la tasa estimada (ver rate_target).
    //  modo 0 (clásico): sube con cada spike y decae exponencialmente.
    //  modo 1 (controlador de tasa): sube con cada spike y baja a ritmo constante,
    //   de modo que cada neurona converge sola a su tasa objetivo (Hz); el umbral
    //   puede bajar hasta theta_min, así que también "despierta" neuronas mudas.
    std::int32_t homeo_mode = 1;
    float theta_plus = 0.05F;
    float tau_theta = 20000.0F;  // solo modo 0
    float theta_max = 3.0F;
    float theta_min = -0.5F;     // solo modo 1
    // 5 Hz: medido con 40 semillas (media 83 %, peor caso 77 %); con 2-3 Hz la
    // decisión se toma con ~1 spike por ventana y el aprendizaje es ruidoso
    // (media 79 %, peor caso 58 %); con 50 Hz empeora (58 %).
    float target_hz_hidden = 5.0F;
    float target_hz_output = 5.0F;
    // Modo 2 (propuesta de Gemini): el umbral sube/baja en proporción al error entre
    // la tasa estimada (media móvil, `rate_tau`) y una tasa objetivo común, en
    // spikes por tick (0.05 = 50 Hz). Se limita con theta_min/theta_max.
    float rate_target = 0.005F;
    float rate_tau = 0.01F;
    float bias_lr = 0.01F;

    // Competencia sináptica: tras cada modulación, los pesos plásticos que
    // llegan a una neurona se reescalan a su suma inicial (1 = activado).
    std::int32_t normalize = 1;

    // Plasticidad estructural: la red crece y poda sus propias conexiones.
    //  - Reemplazo: una neurona al tope de entradas (`max_in`) sustituye su sinapsis
    //    más débil (si es menor que `replace_below`) cuando necesita crecer.
    //  - Poda por tiempo (`prune_after` > 0): una sinapsis débil durante `prune_after`
    //    pasos se elimina, SALVO si alguna vez fue fuerte (peso máximo histórico >=
    //    `consolidate_above`): esas guardan algo aprendido y quedan protegidas. Sin
    //    esa protección la poda borraba las conexiones de la regla anterior.
    //  - Crecimiento: con dopamina positiva, entre neuronas que acaban de estar
    //    activas a la vez (trazas pre y post altas) nace una sinapsis nueva.
    std::int32_t structural = 0;   // 0 = estructura fija
    float prune_below = 0.02F;     // fracción de w_max
    std::int32_t prune_after = 40;  // 0 = sin poda por tiempo
    float consolidate_above = 0.35F;  // fracción de w_max
    std::int32_t min_in = 2;       // una neurona nunca queda con menos entradas
    std::int32_t max_in = 40;      // tope de entradas plásticas por neurona
    float replace_below = 0.05F;   // fracción de w_max
    std::int32_t grow_trials = 20;
    float grow_prob = 0.3F;        // por intento, multiplicada por la dopamina
    float grow_weight = 0.05F;
    float grow_min_pre = 0.4F;
    float grow_min_post = 0.2F;
    // Crecimiento homeostático: una neurona "hambrienta" (umbral ya al mínimo y
    // aun así por debajo de su tasa objetivo) busca nuevas entradas activas.
    float starve_prob = 0.2F;      // por intento
};

struct Synapse {
    std::uint32_t pre = 0;
    std::uint32_t post = 0;
    float weight = 0.0F;  // magnitud >= 0; el signo lo da el rol de la presináptica
    float elig = 0.0F;
    float peak = 0.0F;  // peso máximo alcanzado (memoria de consolidación)
    std::uint64_t last_t = 0;
    std::uint16_t low_count = 0;  // pasos estructurales seguidos con peso bajo
    std::uint8_t plastic = 0;
    std::uint8_t alive = 0;
    std::uint64_t created_tick = 0;
    std::uint64_t last_contribution_tick = 0;
    std::uint8_t protected_io = 0;

    // --- DRHN v7 ---------------------------------------------------------
    // Retardo de transmisión en ticks: el spike emitido en t llega a la
    // membrana postsináptica en t + delay. delay = 1 reproduce exactamente
    // la dinámica histórica (v5/v6).
    std::uint8_t delay = 1;
    // Compartimento destino. 0 = soma (único admitido hoy). Reservado para
    // dendritas activas: el formato ya lo persiste para no necesitar un v8.
    std::uint8_t compartment = 0;
    // Traza presináptica vista en el punto de llegada. Solo se usa cuando
    // delay > 1: STDP debe comparar la llegada con el spike post, no la emisión.
    float arrival_trace = 0.0F;
    std::uint64_t arrival_trace_t = 0;
};

// Límites del retardo sináptico (ticks). El anillo de eventos tiene kDelaySlots
// posiciones, suficientes para el retardo máximo.
inline constexpr std::uint8_t kMinSynapticDelay = 1;
inline constexpr std::uint8_t kMaxSynapticDelay = 255;
inline constexpr std::uint8_t kSomaCompartment = 0;

// Spike en tránsito por una sinapsis con retardo > 1.
struct DelayedSpike {
    std::uint32_t synapse = 0;
    std::uint64_t emit_tick = 0;     // tick en que disparó la presináptica
    std::uint64_t deliver_tick = 0;  // tick en que se procesa (= emit + delay - 1)
};

// Políticas independientes para los experimentos evolutivos A/B/C/D.
enum StructuralPolicy : std::uint32_t {
    StructuralNone = 0,
    PruneSynapses = 1U << 0U,
    GrowSynapses = 1U << 1U,
    Neurogenesis = 1U << 2U,
    PruneNeurons = 1U << 3U,
    StructuralFull = PruneSynapses | GrowSynapses | Neurogenesis | PruneNeurons
};

struct EvolutionConfig {
    std::uint32_t policy = StructuralNone;
    float w_error = 0.35F, w_saturation = 0.20F, w_competition = 0.15F, w_plateau = 0.30F;
    float g_threshold = 0.62F;
    std::uint32_t required_consecutive = 3;
    std::uint32_t evaluation_window = 20;
    std::uint32_t structural_interval_ticks = 32; // evita ordenar/colectar el grafo en cada recompensa
    float minimum_plasticity_delta = 1.0e-4F;
    float correlation_threshold = 3.0F;
    float correlation_decay = 0.995F;
    std::uint32_t max_synapses_total = 250000;
    std::uint32_t max_incoming = 40;
    std::uint32_t max_outgoing = 128;
    std::uint32_t max_neurons_total = 10000;
    std::uint32_t max_new_neurons_per_event = 2;
    std::uint32_t max_new_synapses_per_event = 32;
    std::uint32_t neuron_min_age_ticks = 5000;
    std::uint32_t neuron_inactive_ticks = 100000;
    std::uint32_t min_hidden_excitatory = 8;
    float new_synapse_weight = 0.025F;
    float neuron_activity_threshold = 0.01F;
    bool allow_inhibitory_neurogenesis = false; // reservado hasta estabilizar E/I
    bool require_gating = true;
};

struct StructuralMetrics {
    float error = 0.0F;
    float saturation = 0.0F;
    float competition = 0.0F;
    float plateau = 0.0F;
    float g = 0.0F;
    std::uint32_t consecutive_high_g = 0;
    bool plasticity_stalled = false;
    bool growth_authorized = false;
};

enum class StructuralEventType : std::uint8_t { SynapseCreated, SynapsePruned, NeuronBorn, NeuronPruned };
struct StructuralEvent {
    StructuralEventType type = StructuralEventType::SynapseCreated;
    std::uint64_t tick = 0;
    std::uint64_t neuron_uid = 0;
    std::uint64_t related_uid = 0;
    float value = 0.0F;
};

struct CoactivationRecord {
    std::uint32_t pre = 0, post = 0;
    float score = 0.0F;
    std::uint64_t last_tick = 0;
};

struct WeightStats {
    double mean = 0.0;
    double saturated_fraction = 0.0;  // fracción de sinapsis plásticas en los límites
    std::size_t plastic_count = 0;
};

// Estimación de memoria reservada por las estructuras propias de Network.
// No incluye el overhead exacto del allocator ni objetos externos del proceso.
struct MemoryBreakdown {
    std::uint64_t neuron_storage_bytes = 0;
    std::uint64_t synapse_storage_bytes = 0;
    std::uint64_t adjacency_storage_bytes = 0;
    std::uint64_t structural_history_bytes = 0;
    std::uint64_t plasticity_auxiliary_bytes = 0;
    std::uint64_t rng_and_parameters_bytes = 0;
    std::uint64_t total_reserved_bytes = 0;
};

class Network {
public:
    Network(const Params& params, std::uint64_t seed);

    // --- Construcción -------------------------------------------------
    std::uint32_t add_neuron(Role role, Layer layer, bool homeostasis = false, bool noisy = false,
                             NeuronTypeId type = NeuronTypeId::LIF,
                             const NeuronTypeParameters& type_params = {});
    bool remove_neuron(std::uint32_t id);
    // Devuelve el id de la sinapsis o -1 si es inválida/duplicada.
    // `delay` en ticks [1, 255]; `compartment` debe ser 0 (soma) en esta versión.
    std::int64_t add_synapse(std::uint32_t pre, std::uint32_t post, float weight, bool plastic,
                             std::uint8_t delay = kMinSynapticDelay,
                             std::uint8_t compartment = kSomaCompartment);
    void remove_synapse(std::uint32_t id);
    // Cambia el retardo de una sinapsis viva. Los spikes ya en tránsito
    // conservan el momento de llegada con el que fueron emitidos.
    bool set_synapse_delay(std::uint32_t id, std::uint8_t delay);
    // Spikes en tránsito por sinapsis con retardo > 1 (inspección y pruebas).
    [[nodiscard]] std::size_t pending_delayed_spikes() const noexcept { return pending_delayed_; }
    [[nodiscard]] std::uint8_t max_synaptic_delay() const noexcept;

    // --- Simulación ---------------------------------------------------
    // Avanza un tick. `input_spikes` son ids de neuronas Input que disparan.
    // `plasticity_enabled=false` mantiene la dinámica de membrana y la propagación,
    // pero congela homeostasis, STDP y actualización de trazas durante evaluaciones.
    void tick(std::span<const std::uint32_t> input_spikes, bool plasticity_enabled = true);
    // Aplica dopamina a las trazas de elegibilidad. La sobrecarga simple conserva
    // el comportamiento histórico (crédito global y trazas persistentes).
    void apply_modulation(float dopamine);
    // post_credit vacío = crédito global; en otro caso, un factor [0,1] por
    // neurona postsináptica. clear_eligibility consume las trazas tras la recompensa.
    void apply_modulation(float dopamine, std::span<const float> post_credit, bool clear_eligibility);
    // Poda y crecimiento de sinapsis (si Params::structural != 0).
    void structural_step(float dopamine);
    // Debe llamarse al cerrar cada episodio. G solo autoriza crecimiento tras
    // varias ventanas elevadas y cuando STDP+dopamina deja de producir cambios.
    void record_episode_result(bool success);
    void set_evolution_config(const EvolutionConfig& config);
    [[nodiscard]] const EvolutionConfig& evolution_config() const noexcept { return evolution_; }
    [[nodiscard]] const StructuralMetrics& structural_metrics() const noexcept { return structural_metrics_; }
    [[nodiscard]] std::span<const StructuralEvent> structural_history() const noexcept { return structural_history_; }
    [[nodiscard]] std::span<const CoactivationRecord> coactivation_records() const noexcept { return coactivation_; }
    [[nodiscard]] std::uint64_t grown_total() const noexcept { return grown_total_; }
    [[nodiscard]] std::uint64_t pruned_total() const noexcept { return pruned_total_; }

    // --- Lectura ------------------------------------------------------
    [[nodiscard]] const Params& params() const noexcept { return p_; }
    [[nodiscard]] std::uint64_t now() const noexcept { return now_; }
    [[nodiscard]] std::size_t neuron_count() const noexcept { return v_.size(); }
    [[nodiscard]] std::size_t active_neuron_count() const noexcept { return active_neuron_count_; }
    [[nodiscard]] std::uint64_t neurogenesis_total() const noexcept { return neurogenesis_total_; }
    [[nodiscard]] std::uint64_t neurons_pruned_total() const noexcept { return neurons_pruned_total_; }
    [[nodiscard]] NeuronTypeId neuron_type(std::uint32_t id) const { return static_cast<NeuronTypeId>(type_id_.at(id)); }
    [[nodiscard]] std::uint64_t neuron_uid(std::uint32_t id) const { return neuron_uid_.at(id); }
    [[nodiscard]] bool neuron_alive(std::uint32_t id) const { return neuron_alive_.at(id) != 0; }
    [[nodiscard]] bool is_noisy(std::uint32_t id) const { return noisy_.at(id) != 0; }
    [[nodiscard]] Rng rng_copy() const { return rng_; }
    [[nodiscard]] float adaptation(std::uint32_t id) const { return adaptation_.at(id); }
    [[nodiscard]] std::size_t synapse_count() const noexcept { return alive_count_; }
    [[nodiscard]] std::span<const std::uint32_t> last_spikes() const noexcept { return spiked_; }
    [[nodiscard]] std::span<const std::uint32_t> spike_totals() const noexcept { return spike_total_; }
    [[nodiscard]] Role role(std::uint32_t id) const { return static_cast<Role>(role_.at(id)); }
    [[nodiscard]] Layer layer(std::uint32_t id) const { return static_cast<Layer>(layer_.at(id)); }
    [[nodiscard]] float potential(std::uint32_t id) const { return v_.at(id); }
    [[nodiscard]] float threshold_offset(std::uint32_t id) const { return theta_.at(id); }
    [[nodiscard]] float firing_rate(std::uint32_t id) const { return rate_.at(id); }
    [[nodiscard]] const std::vector<Synapse>& synapses() const noexcept { return syn_; }
    [[nodiscard]] std::span<const std::uint32_t> incoming(std::uint32_t id) const { return in_.at(id); }
    [[nodiscard]] std::span<const std::uint32_t> outgoing(std::uint32_t id) const { return out_.at(id); }
    [[nodiscard]] WeightStats weight_stats() const;
    [[nodiscard]] MemoryBreakdown memory_breakdown() const noexcept;
    Rng& rng() noexcept { return rng_; }

    // Comprueba la consistencia interna; devuelve false y explica por qué.
    [[nodiscard]] bool check_invariants(std::string* reason = nullptr) const;

    // --- Instantánea del estado en ejecución (motor por eventos del laboratorio) -----------
    struct RuntimeSnapshot {
        std::uint64_t now = 0;
        std::vector<float> v, adaptation, acc;
        std::vector<std::uint16_t> refractory;
        // Spikes en tránsito: llegan a `acc` al final del tick `deliver_tick`.
        struct Transit { std::uint64_t deliver_tick; std::uint32_t post; float signed_weight; };
        std::vector<Transit> transit;
    };
    [[nodiscard]] RuntimeSnapshot runtime_snapshot() const;

    // --- Reglas de aprendizaje externas (p. ej. e-prop en el laboratorio) ------
    // Umbral de disparo efectivo de la neurona en este momento.
    [[nodiscard]] float effective_threshold(std::uint32_t id) const {
        return p_.v_th * type_params_.at(id).threshold_gain + theta_.at(id) + adaptation_.at(id);
    }
    // Suma `delta` al peso de una sinapsis plástica viva, recortado a [0, w_max].
    // Devuelve el cambio aplicado. No altera la dinámica si nadie lo llama.
    float adjust_weight(std::uint32_t id, float delta);
    // Reescala las entradas plásticas a su suma objetivo si Params::normalize está activo.
    void normalize_plastic_inputs() { if (p_.normalize != 0) normalize_incoming(); }

    // --- Persistencia (estado completo: se puede seguir aprendiendo) --------
    void save(const std::filesystem::path& path) const;
    [[nodiscard]] static Network load(const std::filesystem::path& path);

private:
    void rebuild_tables();
    void normalize_incoming();
    void update_coactivation();
    void prune_neurons();
    void attempt_neurogenesis(std::uint32_t& event_synapses);
    void push_structural_event(StructuralEventType type, std::uint64_t uid, std::uint64_t related, float value);
    [[nodiscard]] float elig_decay(std::uint64_t dt) const noexcept {
        return dt < elig_table_.size() ? elig_table_[dt] : 0.0F;
    }

    Params p_;
    Rng rng_;
    std::uint64_t now_ = 0;

    // Neuronas (estructura de arreglos)
    std::vector<std::uint8_t> role_, layer_, homeo_, noisy_;
    std::vector<std::uint8_t> neuron_alive_;
    std::vector<std::uint16_t> type_id_;
    std::vector<NeuronTypeParameters> type_params_;
    std::vector<float> adaptation_;
    std::vector<std::uint64_t> neuron_uid_, birth_tick_, last_spike_tick_;
    std::vector<std::uint32_t> neuron_growth_count_, neuron_prune_count_;
    std::vector<float> v_, theta_, acc_, x_pre_, y_post_;
    std::vector<std::uint16_t> refr_;
    std::vector<std::uint32_t> spike_total_;
    std::vector<float> rate_;       // tasa de disparo estimada (spikes/tick)
    std::vector<float> target_in_;  // suma objetivo de pesos plásticos entrantes

    // Sinapsis con ids estables + listas de entrada/salida
    std::vector<Synapse> syn_;
    std::vector<std::vector<std::uint32_t>> out_, in_;
    std::vector<std::uint32_t> free_;
    std::size_t alive_count_ = 0;
    std::uint64_t grown_total_ = 0, pruned_total_ = 0;
    std::uint64_t neurogenesis_total_ = 0, neurons_pruned_total_ = 0;
    std::size_t active_neuron_count_ = 0;
    std::uint64_t next_neuron_uid_ = 1;
    EvolutionConfig evolution_{};
    StructuralMetrics structural_metrics_{};
    std::vector<StructuralEvent> structural_history_;
    std::vector<CoactivationRecord> coactivation_;
    std::unordered_map<std::uint64_t, std::uint32_t> coactivation_index_;
    std::vector<std::uint8_t> episode_success_;
    std::size_t episode_cursor_ = 0;
    std::uint64_t episodes_seen_ = 0;
    std::uint64_t last_structural_step_tick_ = 0;
    float previous_window_success_ = -1.0F;
    float plasticity_delta_accum_ = 0.0F;
    std::uint64_t multi_spike_ticks_ = 0, observed_ticks_ = 0;

    std::vector<std::uint32_t> spiked_;

    // DRHN v7: anillo de spikes retardados indexado por tick de entrega.
    // Se reserva al crear la red (vectores vacíos) para que copiar o
    // serializar no dependa de si ya hubo sinapsis con retardo.
    std::vector<std::vector<DelayedSpike>> delayed_;
    std::size_t pending_delayed_ = 0;
    void schedule_delayed(std::uint32_t sid, const Synapse& s);
    void deliver_delayed(bool plasticity_enabled);
    [[nodiscard]] float arrival_trace_now(const Synapse& s) const noexcept;

    // Constantes derivadas
    float decay_m_ = 0, decay_pre_ = 0, decay_post_ = 0, decay_theta_ = 0;
    std::vector<float> elig_table_;
};

}  // namespace drhen
