#pragma once

// DRHEN Neural Architecture Lab — interfaz común de cerebro.
//
// Las tareas y el Experiment Manager solo conocen IBrain. Así cualquier
// arquitectura (de pulsos o, en el futuro, un control sin pulsos) se entrena y
// se evalúa con exactamente el mismo protocolo.

#include "drhen/lab/event_engine.hpp"
#include "drhen/agent.hpp"
#include "drhen/lab/coding.hpp"
#include "drhen/network.hpp"
#include "drhen/topology.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace drhen::lab {

// Medidas de la última decisión. Todo en tiempo simulado, nunca en reloj real.
struct DecisionStats {
    std::uint32_t ticks = 0;             // duración de la ventana
    std::uint32_t input_spikes = 0;      // pulsos entregados a las neuronas de entrada
    std::uint32_t network_spikes = 0;    // pulsos de neuronas no-entrada
    std::uint32_t output_spikes = 0;     // pulsos de los grupos de acción
    std::uint64_t synaptic_events = 0;   // entregas sinápticas = suma del fan-out de cada pulso
    std::int32_t first_output_tick = -1; // latencia: primer pulso de salida (-1 = ninguno)
    std::uint64_t dense_macs = 0;        // multiplicaciones-acumulación (cerebros sin pulsos)
};

struct ResourceSnapshot {
    std::uint64_t neurons = 0;           // neuronas vivas
    std::uint64_t synapses = 0;          // sinapsis vivas
    std::uint64_t plastic_synapses = 0;  // parámetros entrenables
    std::uint64_t memory_bytes = 0;      // estimación de Network::memory_breakdown
    std::uint32_t max_delay = 0;         // retardo sináptico máximo
};

class IBrain {
public:
    virtual ~IBrain() = default;

    [[nodiscard]] virtual const std::string& name() const noexcept = 0;
    // Presenta un estímulo durante una ventana y devuelve la acción.
    virtual int act(const Stimulus& stimulus) = 0;
    // Recompensa de la última acción.
    virtual void reward(float r) = 0;
    // Cierre de episodio (alimenta el evaluador estructural G).
    virtual void end_episode(bool success) = 0;
    virtual void set_learning(bool enabled) = 0;
    // Devuelve false si la arquitectura no admite ruido en los pulsos.
    virtual bool set_input_noise(const InputNoise& noise) = 0;
    // Copia independiente (evaluación congelada sin contaminar el original).
    [[nodiscard]] virtual std::unique_ptr<IBrain> clone() const = 0;

    [[nodiscard]] virtual const DecisionStats& last_decision() const noexcept = 0;
    [[nodiscard]] virtual ResourceSnapshot resources() const = 0;
    // Acceso de solo lectura para inspección (nullptr si no es una red DRHEN).
    [[nodiscard]] virtual const Network* network() const noexcept { return nullptr; }
    // Distribución sobre acciones de la última decisión (nullptr si el cerebro no la tiene).
    // Sirve para medir la entropía cruzada (bits por decisión) en tareas de lenguaje.
    [[nodiscard]] virtual const std::vector<float>* policy() const noexcept { return nullptr; }
};

// Regla con la que aprende la red (las sinapsis plásticas).
enum class NetworkRule : std::uint8_t {
    RoutedStdp,  // STDP + dopamina con crédito enrutado por acción (DRHEN)
    Eprop        // e-prop: elegibilidad por sinapsis x señal de aprendizaje por neurona
};
enum class EpropFeedback : std::uint8_t {
    Symmetric,   // la señal llega por los mismos pesos de la lectura
    Random       // pesos de retroalimentación aleatorios fijos (feedback alignment)
};

// Configuración de un cerebro de pulsos del laboratorio.
struct SpikingBrainConfig {
    AgentConfig agent;                 // parámetros, topología (con retardos), ventana, dopamina
    EncoderConfig encoder;             // cómo entra la información
    DecoderKind decoder = DecoderKind::Count;

    // Capa de lectura entrenada (paso 1 de mejora). Si está activa, la acción
    // ya no sale de los grupos de salida: una capa lineal lee los pulsos de
    // todas las neuronas no-entrada durante la ventana, aplica softmax y aprende
    // con una regla local de tres factores con señal por acción:
    //   dW[k][j] = readout_lr * RPE * (1[k = acción] - pi_k) * x_j
    // (gradiente de política del último nivel; cada salida recibe su propio
    // error, no una dopamina global). Entrena muestreando de pi y se evalúa
    // eligiendo la acción más probable.
    bool readout = false;
    bool freeze_network = false;       // reservorio: la red no aprende (ni homeostasis)
    float readout_lr = 0.01F;
    // Tramos de la ventana que la lectura distingue (paso 2). Con 1 suma los
    // pulsos de toda la ventana; con B > 1 cada neurona aporta B conteos, uno
    // por tramo consecutivo, de modo que la lectura ve cuándo disparó.
    int readout_bins = 1;

    // Estabilización (paso 3). Todos en 0 = comportamiento del paso 2.
    //  readout_entropy: β de la regularización de entropía de la lectura; la
    //    empuja a seguir explorando en vez de colapsar a una sola acción:
    //    dz_k += β · ∂H/∂z_k = −β · π_k (log π_k + H).
    //  readout_lr_decay: τ (decisiones) de la tasa de lectura, lr / (1 + t/τ).
    //  network_anneal: τ (decisiones) de la plasticidad de la red; la dopamina
    //    que recibe la red se escala por 1 / (1 + t/τ).
    float readout_entropy = 0.0F;
    float readout_lr_decay = 0.0F;
    float network_anneal = 0.0F;

    // e-prop (paso 4; requiere `readout`). Por cada ventana y tramo b de la
    // lectura se acumula, para cada sinapsis plástica i -> j,
    //   E_ji[b] = sum_{t en b} psi_j(t) * xbar_i(t - d_ji)
    // con psi_j la derivada sustituta de j (gamma * max(0, 1 - |v - umbral| / umbral),
    // gamma si disparó) y xbar_i la traza de i filtrada con tau_m. Al recibir la
    // recompensa:  dw_ji = eprop_lr * RPE * sum_b L_j[b] * E_ji[b],
    //               L_j[b] = sum_k B_(j,b),k (1[k = a] - pi_k).
    // Con retroalimentación simétrica, B es el peso de la lectura de la columna
    // (neurona j, tramo b): el crédito de cada tramo va a la elegibilidad de ese tramo.
    // Sustituye al STDP con dopamina (la homeostasis sigue activa). network_anneal
    // también escala eprop_lr.
    NetworkRule network_rule = NetworkRule::RoutedStdp;
    EpropFeedback eprop_feedback = EpropFeedback::Symmetric;
    float eprop_lr = 0.01F;
    float eprop_gamma = 0.3F;
    // Aplica las actualizaciones de e-prop con Adam por sinapsis, como en la
    // formulación original (Bellec et al., 2020): el paso deja de depender de la
    // magnitud de la elegibilidad, que varía en órdenes de magnitud entre sinapsis.
    bool eprop_adam = false;
    // e-prop supervisado (paso 5): la red recibe el error exacto contra la acción
    // correcta, (1[k = objetivo] - pi_k), en vez de RPE * (1[k = acción] - pi_k).
    // El objetivo se deduce de la recompensa solo en tareas de 2 acciones
    // (r > 0: acertó, el objetivo es la acción tomada; si no, la otra). Con más
    // acciones no se puede deducir y la red sigue con la señal de recompensa.
    // La lectura no cambia, así el piso (eprop_lr = 0) sigue siendo comparable.
    bool eprop_supervised = false;

    // Inferencia por eventos (paso 7): con la red congelada y lectura entrenada, simula la red con
    // FrozenEventNet (solo procesa las neuronas que reciben corriente) y calcula la lectura de
    // forma dispersa (suma por pulso en vez de producto matriz-vector). Mismas decisiones que la
    // simulación densa salvo diferencias de redondeo; solo cambia el costo.
    bool event_driven = false;
};

// Cerebro de pulsos con codificador y decodificador intercambiables.
//
// Es una reimplementación de drhen::Agent dentro del laboratorio: el Agent
// original no se modifica. Con codificador Rate y decodificador Count reproduce
// a Agent bit a bit (misma red, mismo consumo de RNG, misma recompensa), lo que
// verifica la prueba `el_baseline_del_laboratorio_reproduce_al_agent_bit_a_bit`.
class SpikingBrain final : public IBrain {
public:
    SpikingBrain(std::string name, const SpikingBrainConfig& config, std::uint64_t seed);
    SpikingBrain(std::string name, const SpikingBrainConfig& config, Network network, std::uint64_t seed);

    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    int act(const Stimulus& stimulus) override;
    void reward(float r) override;
    void end_episode(bool success) override { net_.record_episode_result(success); }
    void set_learning(bool enabled) override { learning_ = enabled; if (enabled) fast_.reset(); }
    bool set_input_noise(const InputNoise& noise) override { noise_ = noise; return true; }
    [[nodiscard]] std::unique_ptr<IBrain> clone() const override;
    [[nodiscard]] const DecisionStats& last_decision() const noexcept override { return stats_; }
    [[nodiscard]] ResourceSnapshot resources() const override;
    [[nodiscard]] const Network* network() const noexcept override { return &net_; }
    [[nodiscard]] const std::vector<float>* policy() const noexcept override {
        return cfg_.readout && !readout_pi_.empty() ? &readout_pi_ : nullptr;
    }

    // Cambia entre la simulación densa y la de eventos (solo afecta a la evaluación congelada).
    void set_event_driven(bool on) { cfg_.event_driven = on; fast_.reset(); }
    [[nodiscard]] Network& mutable_network() noexcept { return net_; }
    [[nodiscard]] const SpikingBrainConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::vector<int>& last_counts() const noexcept { return decoder_.counts(); }

private:
    std::string name_;
    SpikingBrainConfig cfg_;
    Layout layout_;
    Network net_;
    Rng rng_;        // mismo papel y semilla que Agent::rng_
    Rng noise_rng_;  // independiente: sin ruido no altera la ejecución
    ActionDecoder decoder_;
    InputNoise noise_{};
    bool learning_ = true;
    float expected_ = 0.0F;
    float scale_var_ = -1.0F;
    int last_action_ = -1;
    std::vector<float> action_credit_;
    SpikeSchedule schedule_;
    DecisionStats stats_{};

    // Capa de lectura (solo si cfg_.readout).
    std::vector<std::uint32_t> window_counts_;   // pulsos por neurona y tramo: [neurona * bins + tramo]
    std::vector<float> readout_w_;               // [acción][neurona * bins + tramo], fila de longitud readout_cols_
    std::vector<float> readout_b_;
    std::size_t readout_cols_ = 0;
    std::vector<float> readout_x_;               // características de la última decisión
    std::vector<float> readout_pi_;              // política de la última decisión
    std::uint64_t learned_decisions_ = 0;        // recompensas recibidas aprendiendo (reloj de los decaimientos)

    // e-prop
    std::vector<float> eprop_e_;                 // elegibilidad por sinapsis y tramo: [sinapsis * bins + tramo]
    std::vector<float> eprop_trace_;             // xbar por neurona
    std::vector<float> eprop_history_;           // [slot (256)][neurona]: xbar de ticks anteriores (retardos)
    std::vector<float> eprop_psi_;
    std::vector<float> eprop_feedback_;          // [neurona * bins + tramo][acción] (solo retroalimentación aleatoria)
    std::size_t eprop_neurons_ = 0;
    std::vector<float> eprop_m_, eprop_v_;       // momentos de Adam por sinapsis
    std::uint64_t eprop_steps_ = 0;

    std::optional<FrozenEventNet> fast_;       // motor por eventos (solo congelado)
    std::vector<float> sparse_logits_;
    std::uint64_t sparse_adds_ = 0;

    void build_action_credit(int action);
    int readout_decide();
    void readout_learn(float rpe);
    void eprop_prepare();
    void eprop_tick(int tick_in_window);
    void eprop_learn(float rpe, int target = -1);
    int act_event_driven();
    int readout_decide_sparse();
};

// Adaptador del drhen::Agent original, sin cambios. Solo recibe intensidades
// (recodifica por frecuencia), ignora pulsos ya formados y no admite ruido.
// Sirve como referencia para comprobar la equivalencia del Baseline.
class LegacyAgentBrain final : public IBrain {
public:
    LegacyAgentBrain(std::string name, const AgentConfig& config, std::uint64_t seed);

    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    int act(const Stimulus& stimulus) override;
    void reward(float r) override { agent_.reward(r); }
    void end_episode(bool success) override { agent_.network().record_episode_result(success); }
    void set_learning(bool enabled) override { agent_.set_learning(enabled); }
    bool set_input_noise(const InputNoise& noise) override { return !noise.active(); }
    [[nodiscard]] std::unique_ptr<IBrain> clone() const override;
    [[nodiscard]] const DecisionStats& last_decision() const noexcept override { return stats_; }
    [[nodiscard]] ResourceSnapshot resources() const override;
    [[nodiscard]] const Network* network() const noexcept override { return &agent_.network(); }

    [[nodiscard]] Agent& agent() noexcept { return agent_; }

private:
    std::string name_;
    Agent agent_;
    DecisionStats stats_{};
};

[[nodiscard]] ResourceSnapshot snapshot_of(const Network& network);

} // namespace drhen::lab
