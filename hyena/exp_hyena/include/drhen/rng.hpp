#pragma once

#include <array>
#include <cstdint>

namespace drhen {

// Generador xoshiro256** con semilla splitmix64.
// Implementación propia (no std::*_distribution) para que las secuencias
// no dependan de la biblioteca estándar usada al compilar.
class Rng {
public:
    using State = std::array<std::uint64_t, 4>;

    explicit Rng(std::uint64_t seed = 1) { reseed(seed); }

    void reseed(std::uint64_t seed) {
        std::uint64_t x = seed;
        for (auto& s : state_) {
            s = splitmix(x);
        }
    }

    [[nodiscard]] State state() const noexcept { return state_; }
    void set_state(const State& state) noexcept { state_ = state; }

    std::uint64_t next_u64() noexcept {
        const std::uint64_t result = rotl(state_[1] * 5U, 7) * 9U;
        const std::uint64_t t = state_[1] << 17U;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);
        return result;
    }

    // Uniforme en [0, 1).
    float uniform() noexcept {
        return static_cast<float>(next_u64() >> 40U) * (1.0F / 16777216.0F);
    }

    float uniform(float low, float high) noexcept { return low + (high - low) * uniform(); }

    // Entero uniforme en [0, n). n debe ser > 0.
    std::uint32_t below(std::uint32_t n) noexcept {
        return static_cast<std::uint32_t>(((next_u64() >> 32U) * static_cast<std::uint64_t>(n)) >> 32U);
    }

    bool chance(float probability) noexcept { return uniform() < probability; }

    // Aproximación a N(0,1) (Irwin-Hall con 4 uniformes): solo aritmética
    // básica, por lo que es reproducible entre plataformas.
    float normal() noexcept {
        const float sum = uniform() + uniform() + uniform() + uniform();
        return (sum - 2.0F) * 1.7320508F;
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }

    static std::uint64_t splitmix(std::uint64_t& x) noexcept {
        std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    State state_{};
};

}  // namespace drhen
