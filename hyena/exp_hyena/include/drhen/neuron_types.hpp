#pragma once

#include <cstdint>
#include <string>

namespace drhen {

// Los IDs persistidos forman parte del contrato DRHN v6. Nunca reutilizar IDs.
enum class NeuronTypeId : std::uint16_t { LIF = 1, ALIF = 2 };

struct NeuronTypeParameters {
    float tau_adaptation = 200.0F; // ms; ALIF
    float beta = 0.05F;            // incremento de adaptación por spike
    float threshold_gain = 1.0F;  // escala del umbral base
};

struct NeuronDynamics {
    float voltage = 0.0F;
    float adaptation = 0.0F;
    float input = 0.0F;
    float membrane_decay = 0.0F;
    float threshold_offset = 0.0F;
    float base_threshold = 1.0F;
};

struct NeuronTypeDescriptor {
    NeuronTypeId id;
    std::string name;
    bool adaptive;
    void (*integrate)(NeuronDynamics&, const NeuronTypeParameters&) noexcept;
    void (*on_spike)(NeuronDynamics&, const NeuronTypeParameters&) noexcept;
    NeuronTypeParameters default_parameters{};
};

class NeuronTypeRegistry {
public:
    // Los tipos integrados LIF/ALIF se registran automáticamente. Los tipos
    // futuros pueden añadirse antes de cargar/crear redes que los utilicen.
    // Los descriptores registrados permanecen estables durante toda la vida
    // del proceso; no existe unregister para no invalidar punteros en inferencia.
    [[nodiscard]] static bool register_type(NeuronTypeDescriptor descriptor);
    [[nodiscard]] static const NeuronTypeDescriptor* find(NeuronTypeId id) noexcept;
    [[nodiscard]] static bool supports(std::uint16_t id) noexcept;
    [[nodiscard]] static NeuronTypeParameters defaults(NeuronTypeId id);
};

} // namespace drhen
