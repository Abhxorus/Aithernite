#pragma once

// DRHEN Neural Architecture Lab — motor de inferencia por eventos.
//
// Simula una red CONGELADA (sin plasticidad, homeostasis ni trazas) reproduciendo la dinámica de
// Network::tick pero solo procesa las neuronas que reciben corriente: una neurona sin entrada
// solo decae, así que su potencial se actualiza de golpe cuando vuelve a recibir un pulso
// (decaimiento exacto membrane_decay^k). Las neuronas ruidosas (salidas) se evalúan en cada tick
// porque consumen ruido aleatorio. Mantiene el orden de integración, de propagación y de entrega de
// pulsos retardados de Network::tick, de modo que da las mismas decisiones salvo diferencias de
// redondeo de punto flotante (el decaimiento usa una tabla de potencias en vez de k productos).
//
// Solo admite neuronas LIF sin adaptación; otro tipo hace que `supported()` devuelva false.

#include "drhen/network.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace drhen::lab {

class FrozenEventNet {
public:
    // Toma una instantánea de `net` (estructura, pesos, retardos y estado en ejecución).
    explicit FrozenEventNet(const Network& net);

    [[nodiscard]] bool supported() const noexcept { return supported_; }

    // Avanza un tick. `input_spikes` son ids de neuronas de entrada. Devuelve los spikes de este tick
    // (primero las neuronas no-entrada por índice, luego las entradas), igual que Network::last_spikes.
    [[nodiscard]] std::span<const std::uint32_t> tick(std::span<const std::uint32_t> input_spikes);

    [[nodiscard]] std::size_t fan_out(std::uint32_t id) const { return out_end_[id] - out_begin_[id]; }
    [[nodiscard]] std::uint32_t neuron_count() const noexcept { return n_; }
    [[nodiscard]] std::uint64_t neuron_updates() const noexcept { return neuron_updates_; }  // integraciones realizadas

private:
    struct OutSynapse {
        std::uint32_t post;
        float weight;          // con el signo de la neurona presináptica
        std::uint8_t delay;
    };
    struct Transit {
        std::uint32_t post;
        float weight;
    };
    static constexpr std::size_t kSlots = 256;

    bool supported_ = true;
    std::uint32_t n_ = 0;
    std::uint64_t now_ = 0;
    float decay_m_ = 0.0F, v_th_ = 1.0F, v_reset_ = 0.0F, v_min_ = -1.0F, noise_sigma_ = 0.0F;
    std::uint16_t refractory_ = 2;

    std::vector<std::uint8_t> alive_, is_input_, noisy_, marked_;
    std::vector<float> threshold_, v_, acc_;
    std::vector<std::uint64_t> last_tick_, refr_end_;   // refr_end_: último tick refractario (inclusive)
    std::vector<std::uint32_t> out_begin_, out_end_;
    std::vector<OutSynapse> out_;
    std::vector<std::uint32_t> noisy_ids_, touched_, candidates_, spiked_;
    std::vector<std::vector<Transit>> ring_;
    std::vector<float> decay_pow_;                       // membrane_decay^k
    Rng rng_;
    std::uint64_t neuron_updates_ = 0;

    [[nodiscard]] float decay_pow(std::uint64_t k);
    void touch(std::uint32_t id);
};

} // namespace drhen::lab
