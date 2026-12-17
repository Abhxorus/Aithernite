#pragma once

// DRHEN Neural Architecture Lab — tareas comunes.
//
// Familias:
//  - skill:    las cuatro tareas de SkillWorld sin cambios (navigate, avoid,
//              collect_return, moving_hazard). Sus observaciones son binarias:
//              miden si una arquitectura sigue sabiendo actuar, no su capacidad
//              temporal.
//  - logic:    and, or, nand, not, xor, xor_and ((A xor B) and C). Cada bit usa
//              dos canales (uno para 0 y otro para 1), así la entrada (0,0)
//              también produce pulsos: la red no tiene actividad espontánea.
//  - temporal: temporal_order (A antes que B o al revés) y temporal_interval
//              (intervalo corto o largo). Ambas clases tienen exactamente los
//              mismos pulsos por canal; solo cambia el momento. Se entregan como
//              pulsos ya formados, iguales para todas las arquitecturas.

#include "drhen/lab/coding.hpp"
#include "drhen/rng.hpp"
#include "drhen/skill_world.hpp"

#include <memory>
#include <string>
#include <vector>

namespace drhen::lab {

struct TaskOutcome {
    float reward = 0.0F;
    bool done = false;
    bool success = false;
};

class ITask {
public:
    virtual ~ITask() = default;
    [[nodiscard]] virtual const std::string& name() const noexcept = 0;
    [[nodiscard]] virtual const char* family() const noexcept = 0;
    [[nodiscard]] virtual int n_inputs() const noexcept = 0;
    [[nodiscard]] virtual int n_actions() const noexcept = 0;
    // Acierto de la mejor política constante (para interpretar resultados).
    [[nodiscard]] virtual float majority_rate() const noexcept = 0;
    virtual void reset() = 0;
    [[nodiscard]] virtual Stimulus observe() const = 0;
    virtual TaskOutcome step(int action) = 0;
    // Acción correcta para la observación actual (-1 si la tarea no la define).
    [[nodiscard]] virtual int target() const noexcept { return -1; }
};

[[nodiscard]] std::vector<std::string> known_tasks();
[[nodiscard]] bool is_known_task(const std::string& name);
// Tareas de lenguaje (aparte de known_tasks para que 'all' siga siendo igual).
[[nodiscard]] std::vector<std::string> language_tasks();
// `window_ticks` define la ventana en la que caben los patrones temporales.
[[nodiscard]] std::unique_ptr<ITask> make_task(const std::string& name, std::uint64_t seed, int window_ticks,
                                               const SkillWorldConfig& world = {});

// --- Implementaciones expuestas para pruebas ---------------------------------

class SkillTaskAdapter final : public ITask {
public:
    SkillTaskAdapter(SkillTask task, std::uint64_t seed, const SkillWorldConfig& world);
    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    [[nodiscard]] const char* family() const noexcept override { return "skill"; }
    [[nodiscard]] int n_inputs() const noexcept override { return SkillWorld::kObservations; }
    [[nodiscard]] int n_actions() const noexcept override { return SkillWorld::kActions; }
    [[nodiscard]] float majority_rate() const noexcept override { return 0.0F; }  // no aplica
    void reset() override { world_.reset(); }
    [[nodiscard]] Stimulus observe() const override;
    TaskOutcome step(int action) override;

private:
    std::string name_;
    SkillWorld world_;
};

enum class LogicOp { And, Or, Nand, Not, Xor, XorAnd };

class LogicTask final : public ITask {
public:
    // `replicas`: canales por valor de bit (codificación poblacional).
    LogicTask(LogicOp op, std::uint64_t seed, int replicas = kDefaultReplicas);
    static constexpr int kDefaultReplicas = 1;
    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    [[nodiscard]] const char* family() const noexcept override { return "logic"; }
    [[nodiscard]] int n_inputs() const noexcept override { return 2 * bits_ * replicas_; }
    [[nodiscard]] int n_actions() const noexcept override { return 2; }
    [[nodiscard]] float majority_rate() const noexcept override;
    void reset() override;
    [[nodiscard]] Stimulus observe() const override;
    TaskOutcome step(int action) override;

    void set_case(std::uint32_t row) { row_ = row; }  // pruebas
    [[nodiscard]] int expected() const noexcept;
    [[nodiscard]] int bits() const noexcept { return bits_; }

private:
    LogicOp op_;
    std::string name_;
    int bits_;
    int replicas_;
    Rng rng_;
    std::uint32_t row_ = 0;
};

enum class TemporalKind { Order, Interval };

class TemporalTask final : public ITask {
public:
    TemporalTask(TemporalKind kind, std::uint64_t seed, int window_ticks);
    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    [[nodiscard]] const char* family() const noexcept override { return "temporal"; }
    [[nodiscard]] int n_inputs() const noexcept override { return 8; }
    [[nodiscard]] int n_actions() const noexcept override { return 2; }
    [[nodiscard]] float majority_rate() const noexcept override { return 0.5F; }
    void reset() override;
    [[nodiscard]] Stimulus observe() const override;
    TaskOutcome step(int action) override;

    void set_case(int label, int offset) { label_ = label; offset_ = offset; }  // pruebas
    [[nodiscard]] int label() const noexcept { return label_; }

private:
    TemporalKind kind_;
    std::string name_;
    Rng rng_;
    int window_;
    int label_ = 0;
    int offset_ = 0;
};

// Predicción del siguiente carácter sobre un corpus sintético en español (generado de forma
// determinista con un vocabulario y una gramática propios; no es texto natural). Alfabeto de 27
// símbolos (a-z y espacio, sin acentos). La entrada son los k caracteres anteriores en one-hot
// (27 * k canales, el más antiguo primero); las acciones son los 27 símbolos posibles.
// Cada episodio muestrea una posición del corpus de forma uniforme.
class NextCharTask final : public ITask {
public:
    static constexpr int kSymbols = 27;
    NextCharTask(int context, std::uint64_t seed);
    [[nodiscard]] const std::string& name() const noexcept override { return name_; }
    [[nodiscard]] const char* family() const noexcept override { return "language"; }
    [[nodiscard]] int n_inputs() const noexcept override { return kSymbols * context_; }
    [[nodiscard]] int n_actions() const noexcept override { return kSymbols; }
    [[nodiscard]] float majority_rate() const noexcept override;
    void reset() override;
    [[nodiscard]] Stimulus observe() const override;
    TaskOutcome step(int action) override;
    [[nodiscard]] int target() const noexcept override { return target_; }

    void set_position(std::size_t position);  // pruebas
    [[nodiscard]] int context() const noexcept { return context_; }

private:
    int context_;
    std::string name_;
    Rng rng_;
    std::size_t position_ = 0;
    int target_ = 0;
};

// Corpus como índices 0-26 (0 = espacio, 1-26 = a-z).
[[nodiscard]] const std::vector<std::uint8_t>& nextchar_corpus();
[[nodiscard]] std::string nextchar_text(std::size_t first, std::size_t count);

// Referencias sobre el propio corpus (en muestra, sin suavizado: son techos optimistas para
// un cerebro que solo ve k caracteres de contexto).
struct NextCharReference {
    double majority_accuracy = 0.0;  // mejor respuesta constante
    double unigram_bits = 0.0;       // entropía de los símbolos
    double lookup_accuracy = 0.0;    // mejor respuesta dado el contexto de k símbolos
    double lookup_bits = 0.0;        // entropía condicional dado el contexto
    std::size_t contexts = 0;        // contextos distintos observados
};
[[nodiscard]] NextCharReference nextchar_reference(int context);

} // namespace drhen::lab
