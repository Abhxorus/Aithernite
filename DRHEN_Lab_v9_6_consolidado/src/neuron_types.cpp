#include "drhen/neuron_types.hpp"

#include <array>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace drhen {
namespace {
void integrate_lif(NeuronDynamics& s, const NeuronTypeParameters& p) noexcept {
    s.voltage = s.voltage * s.membrane_decay + s.input;
    s.adaptation *= p.tau_adaptation > 0.0F ? std::exp(-1.0F / p.tau_adaptation) : 0.0F;
}
void spike_lif(NeuronDynamics&, const NeuronTypeParameters&) noexcept {}
void integrate_alif(NeuronDynamics& s, const NeuronTypeParameters& p) noexcept {
    s.adaptation *= p.tau_adaptation > 0.0F ? std::exp(-1.0F / p.tau_adaptation) : 0.0F;
    // ALIF adapta el umbral; la integración de membrana sigue siendo LIF.
    s.voltage = s.voltage * s.membrane_decay + s.input;
}
void spike_alif(NeuronDynamics& s, const NeuronTypeParameters& p) noexcept { s.adaptation += p.beta; }

struct RegistryStorage {
    std::shared_mutex mutex;
    std::unordered_map<std::uint16_t, NeuronTypeDescriptor> types;

    RegistryStorage() {
        types.emplace(static_cast<std::uint16_t>(NeuronTypeId::LIF),
            NeuronTypeDescriptor{NeuronTypeId::LIF, "LIF", false, &integrate_lif, &spike_lif, {}});
        NeuronTypeParameters alif_defaults;
        alif_defaults.tau_adaptation = 200.0F;
        alif_defaults.beta = 0.05F;
        types.emplace(static_cast<std::uint16_t>(NeuronTypeId::ALIF),
            NeuronTypeDescriptor{NeuronTypeId::ALIF, "ALIF", true, &integrate_alif, &spike_alif, alif_defaults});
    }
};

RegistryStorage& storage() {
    static RegistryStorage instance;
    return instance;
}
} // namespace

bool NeuronTypeRegistry::register_type(NeuronTypeDescriptor descriptor) {
    const auto id = static_cast<std::uint16_t>(descriptor.id);
    if (id == 0 || descriptor.name.empty() || descriptor.integrate == nullptr || descriptor.on_spike == nullptr ||
        !std::isfinite(descriptor.default_parameters.tau_adaptation) ||
        !std::isfinite(descriptor.default_parameters.beta) ||
        !std::isfinite(descriptor.default_parameters.threshold_gain) ||
        descriptor.default_parameters.tau_adaptation <= 0.0F ||
        descriptor.default_parameters.beta < 0.0F || descriptor.default_parameters.threshold_gain <= 0.0F) {
        throw std::invalid_argument("Descriptor de tipo neuronal inválido");
    }
    auto& registry = storage();
    std::unique_lock lock(registry.mutex);
    return registry.types.emplace(id, std::move(descriptor)).second;
}

const NeuronTypeDescriptor* NeuronTypeRegistry::find(NeuronTypeId id) noexcept {
    auto& registry = storage();
    std::shared_lock lock(registry.mutex);
    const auto it = registry.types.find(static_cast<std::uint16_t>(id));
    return it == registry.types.end() ? nullptr : &it->second;
}

bool NeuronTypeRegistry::supports(std::uint16_t id) noexcept {
    return find(static_cast<NeuronTypeId>(id)) != nullptr;
}

NeuronTypeParameters NeuronTypeRegistry::defaults(NeuronTypeId id) {
    const auto* descriptor = find(id);
    if (descriptor == nullptr) throw std::invalid_argument("Tipo neuronal no registrado");
    return descriptor->default_parameters;
}
} // namespace drhen
