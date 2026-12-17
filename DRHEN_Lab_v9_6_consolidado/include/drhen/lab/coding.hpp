#pragma once

// DRHEN Neural Architecture Lab — estímulos, codificación de entrada y
// decodificación de salida.
//
// La codificación es un eje independiente del modelo de neurona: el mismo
// cerebro LIF puede recibir la información por frecuencia, por latencia o como
// tren binario regular, y su decisión puede leerse por conteo o por primer
// disparo. Separar estos ejes permite atribuir cada resultado a un mecanismo.

#include "drhen/rng.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace drhen::lab {

// Estímulo que una tarea presenta durante una ventana de decisión.
//  - `intensities`: un valor [0, 1] por canal (lo que hoy entrega SkillWorld).
//  - `spike_times`: opcional. Si existe, la tarea entrega pulsos ya formados
//    (tick dentro de la ventana, por canal) y ningún codificador interviene:
//    todas las arquitecturas de pulsos reciben exactamente el mismo patrón.
struct Stimulus {
    std::vector<float> intensities;
    std::vector<std::vector<std::uint16_t>> spike_times;
    [[nodiscard]] bool has_timing() const noexcept { return !spike_times.empty(); }
};

enum class EncoderKind : std::uint8_t {
    Rate,     // Bernoulli por tick con p = intensidad * max_rate (Baseline histórico)
    Binary,   // tren regular: canal activo dispara cada `period` ticks, sin azar
    Latency   // un pulso por ciclo; cuanto mayor la intensidad, antes dentro del ciclo
};

enum class DecoderKind : std::uint8_t {
    Count,      // acción = grupo con más spikes en la ventana (Baseline histórico)
    FirstSpike  // acción = primer grupo que dispara; desempate por spikes en ese tick
};

struct EncoderConfig {
    EncoderKind kind = EncoderKind::Rate;
    float max_rate = 0.25F;        // Rate
    int period = 8;                // Binary y Latency: longitud del ciclo en ticks
    int max_latency = 7;           // Latency: retraso para intensidad mínima (< period)
    float binary_threshold = 0.5F; // Binary: intensidad mínima para considerar el canal activo
};

// Perturbaciones aplicadas a los pulsos de entrada, después de codificar.
// Usan un RNG propio: con todo en cero la ejecución es idéntica a no tener ruido.
struct InputNoise {
    float drop_prob = 0.0F;        // probabilidad de perder cada pulso
    int jitter = 0;                // desplazamiento uniforme en [-jitter, +jitter] ticks
    float background_rate = 0.0F;  // probabilidad por canal y tick de un pulso espurio
    [[nodiscard]] bool active() const noexcept {
        return drop_prob > 0.0F || jitter > 0 || background_rate > 0.0F;
    }
};

// Plan de pulsos de una ventana: para cada tick, los canales que disparan.
using SpikeSchedule = std::vector<std::vector<std::uint32_t>>;

[[nodiscard]] const char* encoder_name(EncoderKind kind) noexcept;
[[nodiscard]] const char* decoder_name(DecoderKind kind) noexcept;
[[nodiscard]] EncoderKind parse_encoder(const std::string& name);
[[nodiscard]] DecoderKind parse_decoder(const std::string& name);

// Construye el plan de pulsos de una ventana. Para EncoderKind::Rate consume el
// RNG exactamente en el mismo orden que drhen::Agent::act (tick, luego canal).
void encode(const EncoderConfig& config, const Stimulus& stimulus, int window_ticks, Rng& rng,
            SpikeSchedule& schedule);

// Aplica ruido de entrada sobre un plan ya codificado.
void apply_noise(const InputNoise& noise, std::size_t channels, Rng& rng, SpikeSchedule& schedule);

// Acumula los spikes de salida durante la ventana y decide la acción.
class ActionDecoder {
public:
    ActionDecoder(DecoderKind kind, std::uint32_t n_actions);

    void reset();
    void observe(int tick, std::uint32_t action_group);
    // Desempates con el RNG del cerebro, con el mismo algoritmo que Agent::act.
    [[nodiscard]] int decide(Rng& rng);

    [[nodiscard]] const std::vector<int>& counts() const noexcept { return counts_; }
    [[nodiscard]] int first_spike_tick() const noexcept { return first_tick_; }
    [[nodiscard]] DecoderKind kind() const noexcept { return kind_; }

private:
    DecoderKind kind_;
    std::vector<int> counts_;
    std::vector<int> first_counts_;  // spikes por grupo en el primer tick con salida
    int first_tick_ = -1;

    [[nodiscard]] static int argmax_with_ties(const std::vector<int>& values, Rng& rng);
};

} // namespace drhen::lab
