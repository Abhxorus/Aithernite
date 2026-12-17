#pragma once

#include "drhen/network.hpp"

#include <cstdint>

namespace drhen {

// Plantilla inicial del cerebro: entradas -> pool oculto (E/I) -> salidas.
// Es solo el punto de partida; la estructura final la decide el aprendizaje
// (y, en fases posteriores, la plasticidad estructural).
struct TopologySpec {
    int n_inputs = 8;
    int n_hidden_e = 120;
    int n_hidden_i = 30;
    int n_actions = 4;
    int group_size = 5;  // neuronas de salida por acción

    // La plantilla puede mezclar tipos neuronales. Los IDs y parámetros se
    // conservan en DRHN v6; por defecto se mantiene la dinámica histórica LIF.
    NeuronTypeId hidden_excitatory_type = NeuronTypeId::LIF;
    NeuronTypeParameters hidden_excitatory_parameters{};
    NeuronTypeId output_type = NeuronTypeId::LIF;
    NeuronTypeParameters output_parameters{};

    // Probabilidad de conexión
    float p_in_hid = 0.30F;
    float p_in_out = 0.0F;  // sin ruta directa: todo pasa por la capa oculta (más estable)
    float p_hid_hid = 0.10F;
    float p_hid_out = 0.30F;
    float p_e_to_i = 0.30F;
    float p_i_to_e = 0.30F;

    // Peso medio inicial (se sortea en [0.5, 1.5] x media)
    float w_in_hid = 0.20F;
    float w_in_out = 0.15F;
    float w_hid_hid = 0.10F;
    float w_hid_out = 0.08F;
    float w_e_to_i = 0.15F;
    float w_i_to_e = 0.30F;

    // DRHN v7: retardos sinápticos (ticks) por proyección plástica. Con
    // min = max = 1 (valor por defecto) la red es idéntica a la histórica y
    // no se consume ningún número aleatorio adicional. Si max > min, cada
    // sinapsis sortea su retardo uniforme en [min, max] con un RNG propio,
    // de modo que el cableado (quién conecta con quién y con qué peso) no cambia.
    std::uint8_t delay_in_hid_min = 1, delay_in_hid_max = 1;
    std::uint8_t delay_hid_hid_min = 1, delay_hid_hid_max = 1;
    std::uint8_t delay_hid_out_min = 1, delay_hid_out_max = 1;

    // Competencia entre acciones: cada grupo de salida excita un interneurona
    // que inhibe a los demás grupos (el ganador silencia a los otros).
    bool winner_take_all = true;
    float w_out_to_inh = 0.30F;
    float w_inh_to_out = 0.60F;
};

// Posición de cada grupo de neuronas dentro del espacio de ids.
struct Layout {
    std::uint32_t first_input = 0;
    std::uint32_t n_inputs = 0;
    std::uint32_t first_hidden_e = 0;
    std::uint32_t n_hidden_e = 0;
    std::uint32_t first_hidden_i = 0;
    std::uint32_t n_hidden_i = 0;
    std::uint32_t first_out_inh = 0;  // una interneurona por acción (si winner_take_all)
    std::uint32_t n_out_inh = 0;
    std::uint32_t first_output = 0;
    std::uint32_t n_actions = 0;
    std::uint32_t group_size = 0;

    [[nodiscard]] std::uint32_t output_count() const noexcept { return n_actions * group_size; }
    [[nodiscard]] std::uint32_t total() const noexcept { return first_output + output_count(); }
};

[[nodiscard]] Layout make_layout(const TopologySpec& spec);

// Reconstruye el contrato de puertos del Skill Lab a partir de un cerebro
// guardado. Las neuronas ocultas añadidas por neurogénesis se permiten como
// sufijo (incluidos slots podados), sin desplazarlas a la plantilla inicial.
[[nodiscard]] TopologySpec infer_skill_topology(const Network& network);

[[nodiscard]] Network build_network(const Params& params, const TopologySpec& spec, std::uint64_t seed);

}  // namespace drhen
