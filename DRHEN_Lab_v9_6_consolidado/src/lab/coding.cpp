#include "drhen/lab/coding.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace drhen::lab {

const char* encoder_name(EncoderKind kind) noexcept {
    switch (kind) {
        case EncoderKind::Rate: return "rate";
        case EncoderKind::Binary: return "binary";
        case EncoderKind::Latency: return "latency";
    }
    return "?";
}

const char* decoder_name(DecoderKind kind) noexcept {
    switch (kind) {
        case DecoderKind::Count: return "count";
        case DecoderKind::FirstSpike: return "first_spike";
    }
    return "?";
}

EncoderKind parse_encoder(const std::string& name) {
    if (name == "rate") return EncoderKind::Rate;
    if (name == "binary") return EncoderKind::Binary;
    if (name == "latency") return EncoderKind::Latency;
    throw std::invalid_argument("Codificador desconocido: " + name);
}

DecoderKind parse_decoder(const std::string& name) {
    if (name == "count") return DecoderKind::Count;
    if (name == "first_spike") return DecoderKind::FirstSpike;
    throw std::invalid_argument("Decodificador desconocido: " + name);
}

namespace {

void prepare(SpikeSchedule& schedule, int window_ticks) {
    schedule.resize(static_cast<std::size_t>(window_ticks));
    for (auto& tick : schedule) tick.clear();
}

void dedupe(SpikeSchedule& schedule) {
    for (auto& tick : schedule) {
        std::sort(tick.begin(), tick.end());
        tick.erase(std::unique(tick.begin(), tick.end()), tick.end());
    }
}

} // namespace

void encode(const EncoderConfig& config, const Stimulus& stimulus, int window_ticks, Rng& rng,
            SpikeSchedule& schedule) {
    if (window_ticks <= 0) throw std::invalid_argument("La ventana debe tener al menos un tick");
    prepare(schedule, window_ticks);
    const auto channels = static_cast<std::uint32_t>(stimulus.intensities.size());

    if (stimulus.has_timing()) {
        // Pulsos ya formados por la tarea: idénticos para todas las arquitecturas.
        for (std::uint32_t c = 0; c < stimulus.spike_times.size(); ++c) {
            for (const auto t : stimulus.spike_times[c]) {
                if (t < schedule.size()) schedule[t].push_back(c);
            }
        }
        dedupe(schedule);
        return;
    }

    switch (config.kind) {
        case EncoderKind::Rate:
            // Mismo orden de consumo del RNG que Agent::act: tick externo, canal interno.
            for (int t = 0; t < window_ticks; ++t) {
                for (std::uint32_t i = 0; i < channels; ++i) {
                    const float intensity = stimulus.intensities[i];
                    if (intensity > 0.0F && rng.chance(intensity * config.max_rate)) {
                        schedule[static_cast<std::size_t>(t)].push_back(i);
                    }
                }
            }
            break;
        case EncoderKind::Binary: {
            const int period = std::max(1, config.period);
            for (std::uint32_t i = 0; i < channels; ++i) {
                if (stimulus.intensities[i] < config.binary_threshold) continue;
                for (int t = 0; t < window_ticks; t += period) schedule[static_cast<std::size_t>(t)].push_back(i);
            }
            dedupe(schedule);
            break;
        }
        case EncoderKind::Latency: {
            const int period = std::max(1, config.period);
            const int max_latency = std::clamp(config.max_latency, 0, period - 1);
            for (std::uint32_t i = 0; i < channels; ++i) {
                const float intensity = std::clamp(stimulus.intensities[i], 0.0F, 1.0F);
                if (intensity <= 0.0F) continue;
                const int latency = static_cast<int>(std::lround((1.0F - intensity) * static_cast<float>(max_latency)));
                for (int t = latency; t < window_ticks; t += period) schedule[static_cast<std::size_t>(t)].push_back(i);
            }
            dedupe(schedule);
            break;
        }
    }
}

void apply_noise(const InputNoise& noise, std::size_t channels, Rng& rng, SpikeSchedule& schedule) {
    if (!noise.active()) return;
    const int window = static_cast<int>(schedule.size());
    SpikeSchedule out(schedule.size());
    for (int t = 0; t < window; ++t) {
        for (const auto channel : schedule[static_cast<std::size_t>(t)]) {
            if (noise.drop_prob > 0.0F && rng.chance(noise.drop_prob)) continue;
            int target = t;
            if (noise.jitter > 0) {
                const auto span = static_cast<std::uint32_t>(2 * noise.jitter + 1);
                target = std::clamp(t + static_cast<int>(rng.below(span)) - noise.jitter, 0, window - 1);
            }
            out[static_cast<std::size_t>(target)].push_back(channel);
        }
    }
    if (noise.background_rate > 0.0F) {
        for (int t = 0; t < window; ++t) {
            for (std::uint32_t c = 0; c < channels; ++c) {
                if (rng.chance(noise.background_rate)) out[static_cast<std::size_t>(t)].push_back(c);
            }
        }
    }
    dedupe(out);
    schedule.swap(out);
}

ActionDecoder::ActionDecoder(DecoderKind kind, std::uint32_t n_actions)
    : kind_(kind), counts_(n_actions, 0), first_counts_(n_actions, 0) {
    if (n_actions == 0) throw std::invalid_argument("Se requiere al menos una acción");
}

void ActionDecoder::reset() {
    std::fill(counts_.begin(), counts_.end(), 0);
    std::fill(first_counts_.begin(), first_counts_.end(), 0);
    first_tick_ = -1;
}

void ActionDecoder::observe(int tick, std::uint32_t action_group) {
    if (action_group >= counts_.size()) return;
    ++counts_[action_group];
    if (first_tick_ < 0) first_tick_ = tick;
    if (tick == first_tick_) ++first_counts_[action_group];
}

int ActionDecoder::argmax_with_ties(const std::vector<int>& values, Rng& rng) {
    // Copia literal del desempate de Agent::act para conservar el consumo del RNG.
    int best = -1;
    int ties = 0;
    for (std::size_t a = 0; a < values.size(); ++a) {
        if (best < 0 || values[a] > values[static_cast<std::size_t>(best)]) {
            best = static_cast<int>(a);
            ties = 1;
        } else if (values[a] == values[static_cast<std::size_t>(best)]) {
            ++ties;
            if (rng.below(static_cast<std::uint32_t>(ties)) == 0) best = static_cast<int>(a);
        }
    }
    return best;
}

int ActionDecoder::decide(Rng& rng) {
    if (kind_ == DecoderKind::FirstSpike && first_tick_ >= 0) return argmax_with_ties(first_counts_, rng);
    // Count, o FirstSpike sin ninguna salida en la ventana (todo en cero: azar uniforme).
    return argmax_with_ties(counts_, rng);
}

} // namespace drhen::lab
