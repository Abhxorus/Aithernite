#pragma once

// DRHEN Neural Architecture Lab — cerebro de control sin pulsos.
//
// Usa las neuronas típicas de un LLM: el bloque feed-forward de un transformer
//   x -> LayerNorm -> Linear(d, h) -> GELU -> Linear(h, acciones)
// más una cabeza de valor (crítico) sobre la capa oculta. No incluye atención:
// las tareas presentan una sola ventana por decisión, no una secuencia de tokens.
//
// Para que la comparación sea justa:
//  - Aprende solo de la recompensa, como los cerebros de pulsos. Se entrena con
//    gradientes (actor-crítico, retornos Monte Carlo, optimizador Adam), que es
//    la forma estándar de entrenar estas neuronas cuando no hay etiquetas.
//  - Lee los mismos pulsos que el Baseline (codificador de frecuencia y el mismo
//    ruido de entrada), resumidos como características:
//      Counts         pulsos por canal en la ventana (lo que transmite la frecuencia)
//      CountsAndRaster lo anterior + el raster completo canal x tick (ve el tiempo)
//      CountsAndTimes  conteos + instante del primer pulso de cada canal (ve el tiempo con 2 x canales entradas)
//  - En evaluación congelada elige la acción más probable (greedy).

#include "drhen/lab/brain.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace drhen::lab {

enum class MlpFeatures : std::uint8_t { Counts, CountsAndRaster, CountsAndTimes };

[[nodiscard]] const char* mlp_features_name(MlpFeatures f) noexcept;

struct MlpBrainConfig {
    int n_inputs = 8;
    int n_actions = 4;
    int window_ticks = 40;
    EncoderConfig encoder;              // por defecto: frecuencia, igual que el Baseline
    MlpFeatures features = MlpFeatures::Counts;
    int hidden = 64;
    float learning_rate = 1.0e-3F;      // Adam
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float adam_eps = 1.0e-8F;
    float gamma = 0.9F;                 // descuento de los retornos
    float value_coef = 0.5F;
    float entropy_coef = 0.01F;
    float grad_clip = 1.0F;             // norma global máxima del gradiente
};

// Paso de un episodio guardado para el aprendizaje.
struct MlpTransition {
    std::vector<float> features;
    int action = 0;
    float reward = 0.0F;
};

class MlpBrain final : public IBrain {
public:
    MlpBrain(std::string name, const MlpBrainConfig& config, std::uint64_t seed);

    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    int act(const Stimulus& stimulus) override;
    void reward(float r) override;
    void end_episode(bool success) override;
    void set_learning(bool enabled) override;
    bool set_input_noise(const InputNoise& noise) override { noise_ = noise; return true; }
    [[nodiscard]] std::unique_ptr<IBrain> clone() const override { return std::make_unique<MlpBrain>(*this); }
    [[nodiscard]] const DecisionStats& last_decision() const noexcept override { return stats_; }
    [[nodiscard]] ResourceSnapshot resources() const override;
    [[nodiscard]] const std::vector<float>* policy() const noexcept override { return last_probs_.empty() ? nullptr : &last_probs_; }

    // --- Acceso para pruebas -------------------------------------------------
    [[nodiscard]] int feature_size() const noexcept { return d_; }
    [[nodiscard]] std::vector<float> features_of(const Stimulus& stimulus);
    [[nodiscard]] std::vector<float>& parameters() noexcept { return theta_; }
    // Pérdida media de un episodio (actor + crítico - entropía) y su gradiente.
    // La ventaja del actor usa el valor como constante (stop-gradient). Para
    // comprobar el gradiente numéricamente, `fixed_values` congela esos valores.
    [[nodiscard]] double episode_loss(const std::vector<MlpTransition>& episode,
                                      const std::vector<float>* fixed_values = nullptr) const;
    [[nodiscard]] std::vector<float> episode_values(const std::vector<MlpTransition>& episode) const;
    [[nodiscard]] std::vector<float> episode_gradient(const std::vector<MlpTransition>& episode) const;
    [[nodiscard]] std::uint64_t macs_per_decision() const noexcept;
    [[nodiscard]] std::size_t parameter_count() const noexcept { return theta_.size(); }

private:
    std::string name_;
    MlpBrainConfig cfg_;
    int d_ = 0;   // tamaño de las características
    int h_ = 0;
    int a_ = 0;
    // Todos los parámetros en un vector plano (facilita Adam y el recorte):
    // [ln_gain d][ln_bias d][W1 h*d][b1 h][W2 a*h][b2 a][Wv h][bv 1]
    std::vector<float> last_probs_;  // política de la última decisión
    std::vector<float> theta_;
    std::vector<float> adam_m_, adam_v_;
    std::uint64_t adam_t_ = 0;
    std::size_t o_gain_ = 0, o_bias_ = 0, o_w1_ = 0, o_b1_ = 0, o_w2_ = 0, o_b2_ = 0, o_wv_ = 0, o_bv_ = 0;

    Rng rng_;        // codificación y muestreo de acciones
    Rng noise_rng_;
    InputNoise noise_{};
    bool learning_ = true;
    SpikeSchedule schedule_;
    std::vector<MlpTransition> episode_;
    DecisionStats stats_{};

    struct Forward {
        std::vector<float> xhat, xn, z1, a1, logits, probs;
        float mean = 0.0F, inv_std = 0.0F, value = 0.0F;
    };
    void forward(const std::vector<float>& x, Forward& f) const;
    void build_features(const Stimulus& stimulus, std::vector<float>& out);
    void accumulate_gradient(const std::vector<MlpTransition>& episode, std::vector<float>& grad, double* loss,
                             const std::vector<float>* fixed_values = nullptr) const;
    void adam_step(std::vector<float>& grad);
};

} // namespace drhen::lab
