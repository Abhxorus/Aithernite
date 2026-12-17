#include "drhen/lab/tasks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace drhen::lab {

namespace {

constexpr int kTemporalPeriod = 10;  // ticks por repetición del patrón
constexpr int kOrderGap = 3;         // A -> B separados 3 ticks
constexpr int kShortInterval = 2;
constexpr int kLongInterval = 6;

const char* logic_name(LogicOp op) {
    switch (op) {
        case LogicOp::And: return "and";
        case LogicOp::Or: return "or";
        case LogicOp::Nand: return "nand";
        case LogicOp::Not: return "not";
        case LogicOp::Xor: return "xor";
        case LogicOp::XorAnd: return "xor_and";
    }
    return "?";
}

int logic_bits(LogicOp op) {
    switch (op) {
        case LogicOp::Not: return 1;
        case LogicOp::XorAnd: return 3;
        default: return 2;
    }
}

int evaluate(LogicOp op, std::uint32_t row) {
    const int a = static_cast<int>(row & 1U);
    const int b = static_cast<int>((row >> 1U) & 1U);
    const int c = static_cast<int>((row >> 2U) & 1U);
    switch (op) {
        case LogicOp::And: return a & b;
        case LogicOp::Or: return a | b;
        case LogicOp::Nand: return 1 - (a & b);
        case LogicOp::Not: return 1 - a;
        case LogicOp::Xor: return a ^ b;
        case LogicOp::XorAnd: return (a ^ b) & c;
    }
    return 0;
}

} // namespace

std::vector<std::string> known_tasks() {
    return {"navigate", "avoid", "collect_return", "moving_hazard",
            "and", "or", "nand", "not", "xor", "xor_and",
            "temporal_order", "temporal_interval"};
}

std::vector<std::string> language_tasks() { return {"nextchar", "nextchar3"}; }

bool is_known_task(const std::string& name) {
    const auto all = known_tasks();
    const auto lang = language_tasks();
    return std::find(all.begin(), all.end(), name) != all.end() ||
           std::find(lang.begin(), lang.end(), name) != lang.end();
}

std::unique_ptr<ITask> make_task(const std::string& name, std::uint64_t seed, int window_ticks,
                                 const SkillWorldConfig& world) {
    if (name == "navigate" || name == "avoid" || name == "collect_return" || name == "moving_hazard") {
        return std::make_unique<SkillTaskAdapter>(parse_skill_task(name), seed, world);
    }
    if (name == "and") return std::make_unique<LogicTask>(LogicOp::And, seed);
    if (name == "or") return std::make_unique<LogicTask>(LogicOp::Or, seed);
    if (name == "nand") return std::make_unique<LogicTask>(LogicOp::Nand, seed);
    if (name == "not") return std::make_unique<LogicTask>(LogicOp::Not, seed);
    if (name == "xor") return std::make_unique<LogicTask>(LogicOp::Xor, seed);
    if (name == "xor_and") return std::make_unique<LogicTask>(LogicOp::XorAnd, seed);
    if (name == "temporal_order") return std::make_unique<TemporalTask>(TemporalKind::Order, seed, window_ticks);
    if (name == "temporal_interval") return std::make_unique<TemporalTask>(TemporalKind::Interval, seed, window_ticks);
    if (name == "nextchar") return std::make_unique<NextCharTask>(2, seed);
    if (name == "nextchar3") return std::make_unique<NextCharTask>(3, seed);
    throw std::invalid_argument("Tarea desconocida: " + name);
}

// --- SkillTaskAdapter --------------------------------------------------------

SkillTaskAdapter::SkillTaskAdapter(SkillTask task, std::uint64_t seed, const SkillWorldConfig& world)
    : name_(skill_task_name(task)), world_(task, world, seed) {}

Stimulus SkillTaskAdapter::observe() const {
    Stimulus s;
    s.intensities = world_.observe();
    return s;
}

TaskOutcome SkillTaskAdapter::step(int action) {
    const auto r = world_.step(action);
    return {r.reward, r.done, r.success};
}

// --- LogicTask ---------------------------------------------------------------

LogicTask::LogicTask(LogicOp op, std::uint64_t seed, int replicas)
    : op_(op), name_(logic_name(op)), bits_(logic_bits(op)), replicas_(replicas), rng_(seed ^ 0x3C6EF372FE94F82BULL) {
    if (replicas < 1) throw std::invalid_argument("Se requiere al menos un canal por valor de bit");
}

float LogicTask::majority_rate() const noexcept {
    const std::uint32_t rows = 1U << static_cast<std::uint32_t>(bits_);
    std::uint32_t ones = 0;
    for (std::uint32_t r = 0; r < rows; ++r) ones += static_cast<std::uint32_t>(evaluate(op_, r));
    return static_cast<float>(std::max(ones, rows - ones)) / static_cast<float>(rows);
}

void LogicTask::reset() { row_ = rng_.below(1U << static_cast<std::uint32_t>(bits_)); }

int LogicTask::expected() const noexcept { return evaluate(op_, row_); }

Stimulus LogicTask::observe() const {
    Stimulus s;
    s.intensities.assign(static_cast<std::size_t>(n_inputs()), 0.0F);
    for (int b = 0; b < bits_; ++b) {
        const int value = static_cast<int>((row_ >> static_cast<std::uint32_t>(b)) & 1U);
        // Bloque del bit b: [replicas canales "0"][replicas canales "1"].
        const int first = (2 * b + value) * replicas_;
        for (int r = 0; r < replicas_; ++r) s.intensities[static_cast<std::size_t>(first + r)] = 1.0F;
    }
    return s;
}

TaskOutcome LogicTask::step(int action) {
    const bool correct = action == expected();
    return {correct ? 1.0F : -1.0F, true, correct};
}

// --- TemporalTask --------------------------------------------------------------

TemporalTask::TemporalTask(TemporalKind kind, std::uint64_t seed, int window_ticks)
    : kind_(kind),
      name_(kind == TemporalKind::Order ? "temporal_order" : "temporal_interval"),
      rng_(seed ^ 0xA54FF53A5F1D36F1ULL),
      window_(window_ticks) {
    if (window_ticks < kTemporalPeriod) {
        throw std::invalid_argument("Las tareas temporales requieren una ventana de al menos 10 ticks");
    }
}

void TemporalTask::reset() {
    label_ = static_cast<int>(rng_.below(2));
    const int span = kind_ == TemporalKind::Order ? kOrderGap : kLongInterval;
    offset_ = static_cast<int>(rng_.below(static_cast<std::uint32_t>(kTemporalPeriod - span)));
}

Stimulus TemporalTask::observe() const {
    Stimulus s;
    s.intensities.assign(8, 0.0F);
    s.spike_times.assign(8, {});
    const int repetitions = window_ / kTemporalPeriod;
    for (int k = 0; k < repetitions; ++k) {
        const int base = k * kTemporalPeriod + offset_;
        if (kind_ == TemporalKind::Order) {
            // Clase 0: grupo A (0-3) y luego B (4-7). Clase 1: B y luego A.
            const int a_tick = base + (label_ == 0 ? 0 : kOrderGap);
            const int b_tick = base + (label_ == 0 ? kOrderGap : 0);
            for (int c = 0; c < 4; ++c) s.spike_times[static_cast<std::size_t>(c)].push_back(static_cast<std::uint16_t>(a_tick));
            for (int c = 4; c < 8; ++c) s.spike_times[static_cast<std::size_t>(c)].push_back(static_cast<std::uint16_t>(b_tick));
        } else {
            // Todos los canales disparan un par; clase 0 = intervalo corto, 1 = largo.
            const int gap = label_ == 0 ? kShortInterval : kLongInterval;
            for (int c = 0; c < 8; ++c) {
                s.spike_times[static_cast<std::size_t>(c)].push_back(static_cast<std::uint16_t>(base));
                s.spike_times[static_cast<std::size_t>(c)].push_back(static_cast<std::uint16_t>(base + gap));
            }
        }
    }
    // Intensidad equivalente (igual en ambas clases): pulsos por tick del canal.
    for (std::size_t c = 0; c < 8; ++c) {
        s.intensities[c] = static_cast<float>(s.spike_times[c].size()) / static_cast<float>(window_);
    }
    return s;
}

TaskOutcome TemporalTask::step(int action) {
    const bool correct = action == label_;
    return {correct ? 1.0F : -1.0F, true, correct};
}

// --- NextCharTask ----------------------------------------------------------------

namespace {

// Gramática propia: sujeto + verbo + complemento + circunstancia, separadas por espacios.
// Sin puntuación ni acentos para quedarse en 27 símbolos.
const std::array<const char*, 12> kSubjects = {"el gato", "la nina", "mi padre", "el perro", "la maestra", "un amigo",
                                               "el sol", "la luna", "mi hermana", "el viejo", "una vecina", "el cartero"};
const std::array<const char*, 12> kVerbs = {"come", "mira", "busca", "canta", "lleva", "abre",
                                            "cuenta", "guarda", "pinta", "sigue", "toca", "deja"};
const std::array<const char*, 12> kObjects = {"una flor", "el libro", "la mesa", "un barco", "la puerta", "el pan",
                                              "una carta", "el rio", "la casa", "un arbol", "la sopa", "el jardin"};
const std::array<const char*, 8> kPlaces = {"en la tarde", "por la manana", "con calma", "sin prisa",
                                            "cerca del mar", "junto al fuego", "de noche", "otra vez"};

constexpr std::size_t kCorpusLength = 40000;

std::vector<std::uint8_t> build_corpus() {
    Rng rng(0x5EED2026C0FFEEULL);  // fijo: el corpus es el mismo para todas las semillas y arquitecturas
    std::string text;
    text.reserve(kCorpusLength + 64);
    while (text.size() < kCorpusLength) {
        text += kSubjects[rng.below(static_cast<std::uint32_t>(kSubjects.size()))];
        text += ' ';
        text += kVerbs[rng.below(static_cast<std::uint32_t>(kVerbs.size()))];
        text += ' ';
        text += kObjects[rng.below(static_cast<std::uint32_t>(kObjects.size()))];
        if (rng.below(3) != 0) {
            text += ' ';
            text += kPlaces[rng.below(static_cast<std::uint32_t>(kPlaces.size()))];
        }
        text += ' ';
    }
    text.resize(kCorpusLength);
    std::vector<std::uint8_t> symbols(text.size());
    for (std::size_t i = 0; i < text.size(); ++i)
        symbols[i] = text[i] == ' ' ? 0 : static_cast<std::uint8_t>(text[i] - 'a' + 1);
    return symbols;
}

} // namespace

const std::vector<std::uint8_t>& nextchar_corpus() {
    static const std::vector<std::uint8_t> corpus = build_corpus();
    return corpus;
}

std::string nextchar_text(std::size_t first, std::size_t count) {
    const auto& c = nextchar_corpus();
    std::string out;
    for (std::size_t i = first; i < std::min(c.size(), first + count); ++i)
        out += c[i] == 0 ? ' ' : static_cast<char>('a' + c[i] - 1);
    return out;
}

NextCharTask::NextCharTask(int context, std::uint64_t seed)
    : context_(context), name_(context == 2 ? "nextchar" : "nextchar" + std::to_string(context)),
      rng_(seed ^ 0x9E3779B97F4A7C15ULL) {
    if (context < 1 || context > 8) throw std::invalid_argument("El contexto de nextchar debe estar entre 1 y 8");
}

float NextCharTask::majority_rate() const noexcept {
    const auto& c = nextchar_corpus();
    std::array<std::size_t, kSymbols> count{};
    for (std::size_t i = static_cast<std::size_t>(context_); i < c.size(); ++i) ++count[c[i]];
    const auto best = *std::max_element(count.begin(), count.end());
    return static_cast<float>(best) / static_cast<float>(c.size() - static_cast<std::size_t>(context_));
}

void NextCharTask::set_position(std::size_t position) {
    const auto& c = nextchar_corpus();
    if (position < static_cast<std::size_t>(context_) || position >= c.size())
        throw std::out_of_range("Posición fuera del corpus");
    position_ = position;
    target_ = c[position];
}

void NextCharTask::reset() {
    const auto& c = nextchar_corpus();
    const auto span = static_cast<std::uint32_t>(c.size() - static_cast<std::size_t>(context_));
    set_position(static_cast<std::size_t>(context_) + rng_.below(span));
}

Stimulus NextCharTask::observe() const {
    const auto& c = nextchar_corpus();
    Stimulus s;
    s.intensities.assign(static_cast<std::size_t>(n_inputs()), 0.0F);
    for (int j = 0; j < context_; ++j) {
        const std::uint8_t symbol = c[position_ - static_cast<std::size_t>(context_) + static_cast<std::size_t>(j)];
        s.intensities[static_cast<std::size_t>(j * kSymbols + symbol)] = 1.0F;
    }
    return s;
}

TaskOutcome NextCharTask::step(int action) {
    const bool correct = action == target_;
    return {correct ? 1.0F : -1.0F, true, correct};
}

NextCharReference nextchar_reference(int context) {
    const auto& c = nextchar_corpus();
    const auto k = static_cast<std::size_t>(context);
    NextCharReference ref;
    std::array<std::size_t, NextCharTask::kSymbols> unigram{};
    std::unordered_map<std::uint64_t, std::array<std::size_t, NextCharTask::kSymbols>> table;
    for (std::size_t i = k; i < c.size(); ++i) {
        std::uint64_t key = 0;
        for (std::size_t j = 0; j < k; ++j) key = key * NextCharTask::kSymbols + c[i - k + j];
        ++table[key][c[i]];
        ++unigram[c[i]];
    }
    const auto total = static_cast<double>(c.size() - k);
    ref.majority_accuracy = static_cast<double>(*std::max_element(unigram.begin(), unigram.end())) / total;
    for (const auto n : unigram)
        if (n > 0) ref.unigram_bits -= static_cast<double>(n) / total * std::log2(static_cast<double>(n) / total);
    double hits = 0.0, bits = 0.0;
    for (const auto& entry : table) {
        double row = 0.0;
        for (const auto n : entry.second) row += static_cast<double>(n);
        hits += static_cast<double>(*std::max_element(entry.second.begin(), entry.second.end()));
        for (const auto n : entry.second)
            if (n > 0) bits -= static_cast<double>(n) * std::log2(static_cast<double>(n) / row);
    }
    ref.lookup_accuracy = hits / total;
    ref.lookup_bits = bits / total;
    ref.contexts = table.size();
    return ref;
}

} // namespace drhen::lab
