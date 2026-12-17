#pragma once

// DRHEN Neural Architecture Lab — fábrica de arquitecturas.
//
// Cada arquitectura es una combinación explícita de mecanismos: codificador,
// decodificador y retardos sinápticos. El resto (parámetros neuronales,
// aprendizaje, tamaño, ventana de decisión) es común y viene de la
// configuración base, para que ninguna arquitectura gane por tener mejores
// condiciones.

#include "drhen/lab/brain.hpp"
#include "drhen/lab/mlp_brain.hpp"

#include <memory>
#include <string>
#include <vector>

namespace drhen::lab {

struct DelayRange {
    std::uint8_t min = 1;
    std::uint8_t max = 1;
};

struct ArchitectureSpec {
    std::string name;
    std::string description;
    EncoderConfig encoder;
    DecoderKind decoder = DecoderKind::Count;
    DelayRange in_hidden;
    DelayRange hidden_hidden;
    DelayRange hidden_output;
    bool legacy_agent = false;  // usa drhen::Agent sin cambios (solo verificación)

    // Control sin pulsos (neuronas tipo LLM). Si `mlp` es true, se ignoran
    // decodificador y retardos; el codificador define qué pulsos lee.
    bool mlp = false;
    MlpFeatures mlp_features = MlpFeatures::Counts;
    int mlp_hidden = 64;
    float mlp_learning_rate = 1.0e-3F;  // elegido con un barrido en semillas 101-102

    // Capa de lectura entrenada (ver SpikingBrainConfig).
    bool readout = false;
    bool freeze_network = false;
    float readout_lr = 0.01F;
    int readout_bins = 1;
    float readout_entropy = 0.0F;
    float readout_lr_decay = 0.0F;
    float network_anneal = 0.0F;
    NetworkRule network_rule = NetworkRule::RoutedStdp;
    EpropFeedback eprop_feedback = EpropFeedback::Symmetric;
    float eprop_lr = 0.01F;
    bool eprop_adam = false;
    bool eprop_supervised = false;
    bool event_driven = false;

    // Ruido aplicado a los pulsos durante el entrenamiento (la evaluación usa
    // siempre sus propias condiciones).
    InputNoise train_noise{};

    // Ajustes por arquitectura (0 = valor común de la configuración base).
    float lr = 0.0F;          // Params::lr
    float target_hz = 0.0F;   // Params::target_hz_hidden y target_hz_output
};

// Aplica "clave=valor,clave=valor" a una especificación. Claves: lr, hz,
// readout_lr, bins, delays (1 = retardos de temporal_pulse, 0 = sin retardos),
// entropy, decay (τ de la tasa de lectura), anneal (τ de la plasticidad de la red),
// eprop_lr, eprop_adam (0/1), mlp_lr, mlp_hidden, train_drop.
void apply_overrides(ArchitectureSpec& spec, const std::string& assignments);

// Arquitecturas conocidas:
//  baseline         frecuencia + conteo, retardo 1 (cerebro DRHEN actual)
//  binary_pulse     tren binario regular + conteo, retardo 1
//  temporal_pulse   latencia + primer disparo + retardos heterogéneos
//  delays_only      ablación: baseline + los retardos de temporal_pulse
//  first_spike_only ablación: baseline + decodificador de primer disparo
//  legacy_agent     drhen::Agent original (referencia de equivalencia)
//  ann_counts       control sin pulsos: FFN tipo LLM que lee conteos por canal
//  ann_raster       control sin pulsos: FFN tipo LLM que lee conteos + raster temporal
//  readout_reservoir    red de pulsos fija (reservorio) + capa de lectura entrenada
//  readout_plastic      red de pulsos que sigue aprendiendo + capa de lectura entrenada
//  baseline_noisytrain  baseline entrenado perdiendo el 20 % de los pulsos
//  binary_pulse_noisytrain  binary_pulse entrenado perdiendo el 20 % de los pulsos
//  readout_binned           readout_plastic con lectura por tramos de la ventana (8 por defecto)
//  readout_binned_delays    readout_binned con los retardos de temporal_pulse
//  stab_entropy / stab_lrdecay / stab_netanneal / stab_all
//                           readout_binned_delays + un mecanismo de estabilización
//                           (o los tres juntos)
//  eprop_symmetric / eprop_random
//                           stab_all con la red aprendiendo por e-prop en lugar de
//                           STDP con crédito enrutado (retroalimentación simétrica o aleatoria)
[[nodiscard]] std::vector<std::string> known_architectures();
[[nodiscard]] ArchitectureSpec architecture_by_name(const std::string& name);

// Construye un cerebro para una tarea con `n_inputs` canales y `n_actions` acciones.
// El tamaño oculto, la ventana y el aprendizaje salen de `base`.
[[nodiscard]] std::unique_ptr<IBrain> make_brain(const ArchitectureSpec& spec, const AgentConfig& base,
                                                 int n_inputs, int n_actions, std::uint64_t seed);

} // namespace drhen::lab
