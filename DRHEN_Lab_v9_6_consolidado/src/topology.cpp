#include "drhen/topology.hpp"

#include <algorithm>
#include <stdexcept>

namespace drhen {

TopologySpec infer_skill_topology(const Network& net) {
    // SkillWorld usa un contrato fijo de 8 observaciones y 4 acciones. La
    // topología de arranque se serializa en orden: Input, Hidden-E, Hidden-I
    // (incluye cuatro interneuronas WTA), Output. La neurogénesis añade neuronas
    // Hidden-E al final; las podadas conservan su rol/capa como tombstones.
    const std::uint32_t n = static_cast<std::uint32_t>(net.neuron_count());
    std::uint32_t i = 0;
    auto matches = [&](std::uint32_t id, Role role, Layer layer) {
        return id < n && net.role(id) == role && net.layer(id) == layer;
    };

    const std::uint32_t firstInput = i;
    while (i < n && matches(i, Role::Input, Layer::Input)) ++i;
    const std::uint32_t inputs = i - firstInput;

    const std::uint32_t firstHiddenE = i;
    while (i < n && matches(i, Role::Excitatory, Layer::Hidden)) ++i;
    const std::uint32_t hiddenE = i - firstHiddenE;

    const std::uint32_t firstHiddenI = i;
    while (i < n && matches(i, Role::Inhibitory, Layer::Hidden)) ++i;
    const std::uint32_t hiddenI = i - firstHiddenI;

    const std::uint32_t firstOutput = i;
    while (i < n && matches(i, Role::Excitatory, Layer::Output)) ++i;
    const std::uint32_t outputs = i - firstOutput;
    const std::uint32_t initialEnd = i;

    if (inputs != 8U || hiddenE == 0U || hiddenI < 4U || outputs == 0U || outputs % 4U != 0U) {
        throw std::runtime_error(
            "Contrato Skill Lab incompatible: se requieren 8 entradas, neuronas ocultas excitatorias, "
            "al menos 4 interneuronas WTA y salidas divisibles entre 4.");
    }

    // El único sufijo válido son neuronas ocultas excitatorias nacidas después
    // de construir los puertos. Se permiten también sus slots inactivos.
    for (; i < n; ++i) {
        if (!matches(i, Role::Excitatory, Layer::Hidden)) {
            throw std::runtime_error(
                "El modelo contiene roles/capas fuera de la plantilla Skill Lab y del sufijo de neurogénesis.");
        }
    }

    TopologySpec spec;
    spec.n_inputs = static_cast<int>(inputs);
    spec.n_hidden_e = static_cast<int>(hiddenE);
    spec.n_hidden_i = static_cast<int>(hiddenI - 4U); // las cuatro restantes son WTA
    spec.n_actions = 4;
    spec.group_size = static_cast<int>(outputs / 4U);
    spec.winner_take_all = true;

    if (make_layout(spec).total() != initialEnd) {
        throw std::runtime_error("La plantilla inicial de puertos no coincide con el orden de neuronas del modelo.");
    }
    return spec;
}

Layout make_layout(const TopologySpec& spec) {
    if (spec.n_inputs <= 0 || spec.n_hidden_e <= 0 || spec.n_hidden_i < 0 || spec.n_actions <= 0 ||
        spec.group_size <= 0) {
        throw std::invalid_argument("Topología inválida");
    }
    Layout l;
    l.first_input = 0;
    l.n_inputs = static_cast<std::uint32_t>(spec.n_inputs);
    l.first_hidden_e = l.n_inputs;
    l.n_hidden_e = static_cast<std::uint32_t>(spec.n_hidden_e);
    l.first_hidden_i = l.first_hidden_e + l.n_hidden_e;
    l.n_hidden_i = static_cast<std::uint32_t>(spec.n_hidden_i);
    l.n_actions = static_cast<std::uint32_t>(spec.n_actions);
    l.first_out_inh = l.first_hidden_i + l.n_hidden_i;
    l.n_out_inh = spec.winner_take_all ? l.n_actions : 0U;
    l.first_output = l.first_out_inh + l.n_out_inh;
    l.group_size = static_cast<std::uint32_t>(spec.group_size);
    return l;
}

Network build_network(const Params& params, const TopologySpec& spec, std::uint64_t seed) {
    const Layout l = make_layout(spec);
    Network net(params, seed);
    Rng wiring(seed ^ 0xD1B54A32D192ED03ULL);  // el cableado no consume el RNG de la simulación
    Rng delays(seed ^ 0x9E3779B97F4A7C15ULL);  // v7: retardos independientes del cableado

    const auto valid_range = [](std::uint8_t lo, std::uint8_t hi) { return lo >= kMinSynapticDelay && lo <= hi; };
    if (!valid_range(spec.delay_in_hid_min, spec.delay_in_hid_max) ||
        !valid_range(spec.delay_hid_hid_min, spec.delay_hid_hid_max) ||
        !valid_range(spec.delay_hid_out_min, spec.delay_hid_out_max)) {
        throw std::invalid_argument("Rango de retardos sinápticos inválido");
    }

    for (std::uint32_t i = 0; i < l.n_inputs; ++i) {
        net.add_neuron(Role::Input, Layer::Input);
    }
    for (std::uint32_t i = 0; i < l.n_hidden_e; ++i) {
        net.add_neuron(Role::Excitatory, Layer::Hidden, /*homeostasis=*/true, /*noisy=*/false,
                       spec.hidden_excitatory_type, spec.hidden_excitatory_parameters);
    }
    for (std::uint32_t i = 0; i < l.n_hidden_i; ++i) {
        net.add_neuron(Role::Inhibitory, Layer::Hidden, false, false);
    }
    for (std::uint32_t i = 0; i < l.n_out_inh; ++i) {
        net.add_neuron(Role::Inhibitory, Layer::Hidden, false, false);
    }
    for (std::uint32_t i = 0; i < l.output_count(); ++i) {
        net.add_neuron(Role::Excitatory, Layer::Output, /*homeostasis=*/true, /*noisy=*/true,
                       spec.output_type, spec.output_parameters);
    }

    auto connect = [&](std::uint32_t first_pre, std::uint32_t n_pre, std::uint32_t first_post, std::uint32_t n_post,
                       float probability, float mean_weight, bool plastic,
                       std::uint8_t delay_min = 1, std::uint8_t delay_max = 1) {
        for (std::uint32_t a = 0; a < n_pre; ++a) {
            for (std::uint32_t b = 0; b < n_post; ++b) {
                if (wiring.chance(probability)) {
                    const float w = mean_weight * wiring.uniform(0.5F, 1.5F);
                    std::uint8_t delay = delay_min;
                    if (delay_max > delay_min) {
                        const auto span = static_cast<std::uint32_t>(delay_max - delay_min) + 1U;
                        delay = static_cast<std::uint8_t>(delay_min + delays.below(span));
                    }
                    net.add_synapse(first_pre + a, first_post + b, std::min(w, params.w_max), plastic, delay);
                }
            }
        }
    };

    // Los pesos medios de la plantilla están calibrados para 120 excitatorias y
    // 30 inhibitorias ocultas; se reescalan para que la entrada total por neurona
    // (fan-in) se mantenga al cambiar el tamaño del pool.
    const float se = 120.0F / static_cast<float>(l.n_hidden_e);
    const float si = l.n_hidden_i > 0 ? 30.0F / static_cast<float>(l.n_hidden_i) : 1.0F;

    // Excitatorias plásticas (aprenden por refuerzo)
    connect(l.first_input, l.n_inputs, l.first_hidden_e, l.n_hidden_e, spec.p_in_hid, spec.w_in_hid, true,
            spec.delay_in_hid_min, spec.delay_in_hid_max);
    connect(l.first_input, l.n_inputs, l.first_output, l.output_count(), spec.p_in_out, spec.w_in_out, true);
    connect(l.first_hidden_e, l.n_hidden_e, l.first_hidden_e, l.n_hidden_e, spec.p_hid_hid, spec.w_hid_hid * se, true,
            spec.delay_hid_hid_min, spec.delay_hid_hid_max);
    connect(l.first_hidden_e, l.n_hidden_e, l.first_output, l.output_count(), spec.p_hid_out, spec.w_hid_out * se, true,
            spec.delay_hid_out_min, spec.delay_hid_out_max);
    // Lazo E/I del pool oculto (fijo: da estabilidad)
    connect(l.first_hidden_e, l.n_hidden_e, l.first_hidden_i, l.n_hidden_i, spec.p_e_to_i, spec.w_e_to_i * se, false);
    connect(l.first_hidden_i, l.n_hidden_i, l.first_hidden_e, l.n_hidden_e, spec.p_i_to_e, spec.w_i_to_e * si, false);
    if (spec.winner_take_all) {
        for (std::uint32_t g = 0; g < l.n_actions; ++g) {
            for (std::uint32_t k = 0; k < l.group_size; ++k) {
                net.add_synapse(l.first_output + g * l.group_size + k, l.first_out_inh + g,
                                spec.w_out_to_inh * wiring.uniform(0.5F, 1.5F), false);
            }
            for (std::uint32_t o = 0; o < l.output_count(); ++o) {
                if (o / l.group_size != g) {
                    net.add_synapse(l.first_out_inh + g, l.first_output + o,
                                    std::min(spec.w_inh_to_out * wiring.uniform(0.5F, 1.5F), params.w_max), false);
                }
            }
        }
    }
    return net;
}

}  // namespace drhen
