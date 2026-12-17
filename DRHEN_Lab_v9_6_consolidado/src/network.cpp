#include "drhen/network.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace drhen {

namespace {

constexpr char kMagic[4] = {'D', 'R', 'H', 'N'};
constexpr std::uint32_t kLegacyVersion = 5;
constexpr std::uint32_t kV6Version = 6;
constexpr std::uint32_t kVersion = 7;  // DRHN v7: retardos y compartimentos por sinapsis
constexpr std::size_t kDelaySlots = 256;  // > kMaxSynapticDelay

static_assert(std::is_trivially_copyable_v<Params>);
static_assert(sizeof(Params) % 4 == 0);

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void write_vec(std::ofstream& out, const std::vector<T>& values) {
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    }
}

template <typename T>
T read_pod(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("Archivo de cerebro truncado");
    }
    return value;
}

template <typename T>
void read_vec(std::ifstream& in, std::vector<T>& values, std::size_t count) {
    values.resize(count);
    if (count > 0) {
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(T)));
        if (!in) {
            throw std::runtime_error("Archivo de cerebro truncado");
        }
    }
}

void require_finite(float value, const char* what) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(std::string("Valor no finito en el archivo: ") + what);
    }
}

}  // namespace

Network::Network(const Params& params, std::uint64_t seed) : p_(params), rng_(seed) {
    if (p_.tau_m <= 0.0F || p_.tau_pre <= 0.0F || p_.tau_post <= 0.0F || p_.tau_elig <= 0.0F ||
        p_.tau_theta <= 0.0F || p_.w_max <= 0.0F || p_.theta_min > p_.theta_max ||
        p_.target_hz_hidden < 0.0F || p_.rate_tau <= 0.0F || p_.rate_tau > 1.0F || p_.bias_lr < 0.0F || p_.target_hz_output < 0.0F || p_.refractory < 0 || p_.refractory > 1000) {
        throw std::invalid_argument("Parámetros de red inválidos");
    }
    rebuild_tables();
    delayed_.assign(kDelaySlots, {});
}

void Network::rebuild_tables() {
    decay_m_ = std::exp(-1.0F / p_.tau_m);
    decay_pre_ = std::exp(-1.0F / p_.tau_pre);
    decay_post_ = std::exp(-1.0F / p_.tau_post);
    decay_theta_ = std::exp(-1.0F / p_.tau_theta);
    const auto size = static_cast<std::size_t>(8.0F * p_.tau_elig) + 2U;
    elig_table_.assign(size, 0.0F);
    for (std::size_t k = 0; k + 1 < size; ++k) {
        elig_table_[k] = std::exp(-static_cast<float>(k) / p_.tau_elig);
    }
}

std::uint32_t Network::add_neuron(Role role, Layer layer, bool homeostasis, bool noisy,
                                 NeuronTypeId type, const NeuronTypeParameters& type_params) {
    if (!NeuronTypeRegistry::find(type) || !std::isfinite(type_params.tau_adaptation) ||
        !std::isfinite(type_params.beta) || !std::isfinite(type_params.threshold_gain) ||
        type_params.tau_adaptation <= 0.0F || type_params.beta < 0.0F || type_params.threshold_gain <= 0.0F) {
        throw std::invalid_argument("Tipo o parámetros neuronales inválidos");
    }
    const auto id = static_cast<std::uint32_t>(v_.size());
    role_.push_back(static_cast<std::uint8_t>(role));
    layer_.push_back(static_cast<std::uint8_t>(layer));
    homeo_.push_back(homeostasis ? 1 : 0);
    noisy_.push_back(noisy ? 1 : 0);
    neuron_alive_.push_back(1);
    type_id_.push_back(static_cast<std::uint16_t>(type));
    type_params_.push_back(type_params);
    adaptation_.push_back(0.0F);
    neuron_uid_.push_back(next_neuron_uid_++);
    birth_tick_.push_back(now_);
    last_spike_tick_.push_back(now_);
    neuron_growth_count_.push_back(0);
    neuron_prune_count_.push_back(0);
    ++active_neuron_count_;
    v_.push_back(0.0F);
    theta_.push_back(0.0F);
    acc_.push_back(0.0F);
    x_pre_.push_back(0.0F);
    y_post_.push_back(0.0F);
    refr_.push_back(0);
    spike_total_.push_back(0);
    rate_.push_back(0.0F);
    target_in_.push_back(0.0F);
    out_.emplace_back();
    in_.emplace_back();
    return id;
}

std::int64_t Network::add_synapse(std::uint32_t pre, std::uint32_t post, float weight, bool plastic,
                                  std::uint8_t delay, std::uint8_t compartment) {
    if (delay < kMinSynapticDelay || compartment != kSomaCompartment) {
        return -1;  // compartimentos dendríticos: reservados en el formato, aún sin dinámica
    }
    if (pre >= v_.size() || post >= v_.size() || pre == post || neuron_alive_[pre] == 0 || neuron_alive_[post] == 0) {
        return -1;
    }
    if (role_[post] == static_cast<std::uint8_t>(Role::Input) || !std::isfinite(weight)) {
        return -1;
    }
    for (const std::uint32_t existing : in_[post]) {
        if (syn_[existing].pre == pre) {
            return -1;  // sin sinapsis duplicadas
        }
    }
    Synapse s;
    s.pre = pre;
    s.post = post;
    s.weight = std::clamp(weight, 0.0F, p_.w_max);
    s.peak = s.weight;
    s.elig = 0.0F;
    s.last_t = now_;
    s.plastic = plastic ? 1 : 0;
    s.alive = 1;
    s.created_tick = now_;
    s.last_contribution_tick = now_;
    s.protected_io = (role_[pre] == static_cast<std::uint8_t>(Role::Input) &&
                      layer_[post] == static_cast<std::uint8_t>(Layer::Output)) ? 1 : 0;
    s.delay = delay;
    s.compartment = compartment;
    s.arrival_trace = 0.0F;
    s.arrival_trace_t = now_;

    std::uint32_t id;
    if (!free_.empty()) {
        id = free_.back();
        free_.pop_back();
        syn_[id] = s;
    } else {
        id = static_cast<std::uint32_t>(syn_.size());
        syn_.push_back(s);
    }
    out_[pre].push_back(id);
    in_[post].push_back(id);
    if (plastic) {
        target_in_[post] += s.weight;
    }
    ++alive_count_;
    return id;
}

void Network::remove_synapse(std::uint32_t id) {
    if (id >= syn_.size() || syn_[id].alive == 0 || syn_[id].protected_io != 0) {
        return;
    }
    Synapse& s = syn_[id];
    auto drop = [id](std::vector<std::uint32_t>& list) {
        const auto it = std::find(list.begin(), list.end(), id);
        if (it != list.end()) {
            *it = list.back();
            list.pop_back();
        }
    };
    drop(out_[s.pre]);
    drop(in_[s.post]);
    if (s.plastic != 0) {
        target_in_[s.post] = std::max(0.0F, target_in_[s.post] - s.weight);
    }
    s.alive = 0;
    free_.push_back(id);
    --alive_count_;
    // Los spikes en tránsito por esta sinapsis se descartan al entregarse:
    // deliver_delayed() comprueba que siga viva y que no sea un id reutilizado.
}

bool Network::set_synapse_delay(std::uint32_t id, std::uint8_t delay) {
    if (id >= syn_.size() || syn_[id].alive == 0 || delay < kMinSynapticDelay) return false;
    Synapse& s = syn_[id];
    if (s.delay <= 1 && delay > 1) {
        // Hasta ahora la llegada coincidía con la traza presináptica neuronal.
        s.arrival_trace = x_pre_[s.pre];
        s.arrival_trace_t = now_;
    }
    s.delay = delay;
    return true;
}

std::uint8_t Network::max_synaptic_delay() const noexcept {
    std::uint8_t result = 0;
    for (const Synapse& s : syn_) {
        if (s.alive != 0) result = std::max(result, s.delay);
    }
    return result;
}

float Network::arrival_trace_now(const Synapse& s) const noexcept {
    if (s.arrival_trace == 0.0F) return 0.0F;
    const auto dt = now_ - s.arrival_trace_t;
    return s.arrival_trace * std::pow(decay_pre_, static_cast<float>(dt));
}

void Network::schedule_delayed(std::uint32_t sid, const Synapse& s) {
    // Un spike emitido en t por una sinapsis con retardo d se procesa en la fase
    // de propagación del tick t + d - 1, exactamente como si la presináptica
    // hubiera disparado entonces con retardo 1: llega a la membrana en t + d.
    const std::uint64_t deliver = now_ + static_cast<std::uint64_t>(s.delay) - 1U;
    delayed_[deliver % kDelaySlots].push_back({sid, now_, deliver});
    ++pending_delayed_;
}

void Network::deliver_delayed(bool plasticity_enabled) {
    auto& slot = delayed_[now_ % kDelaySlots];
    if (slot.empty()) return;
    for (const DelayedSpike& event : slot) {
        if (event.deliver_tick != now_) throw std::logic_error("Anillo de retardos desincronizado");
        if (event.synapse >= syn_.size()) continue;
        Synapse& s = syn_[event.synapse];
        // Descarta sinapsis podadas o ids reutilizados después de la emisión.
        if (s.alive == 0 || s.created_tick >= event.emit_tick) continue;
        const bool inhibitory = role_[s.pre] == static_cast<std::uint8_t>(Role::Inhibitory);
        s.last_contribution_tick = now_;
        acc_[s.post] += inhibitory ? -s.weight : s.weight;
        if (plasticity_enabled && s.plastic != 0) {
            // Depresión: la llegada ocurre después del último spike post.
            s.elig = s.elig * elig_decay(now_ - s.last_t) - p_.a_minus * y_post_[s.post];
            s.last_t = now_;
            s.arrival_trace = arrival_trace_now(s) + 1.0F;
            s.arrival_trace_t = now_;
        }
    }
    pending_delayed_ -= slot.size();
    slot.clear();
}

void Network::tick(std::span<const std::uint32_t> input_spikes, bool plasticity_enabled) {
    ++now_;
    spiked_.clear();
    const std::size_t n = v_.size();

    for (std::size_t i = 0; i < n; ++i) {
        x_pre_[i] *= decay_pre_;
        y_post_[i] *= decay_post_;
    }

    // 1) Integración. Los spikes llegan con un tick de retardo (acc_ se llenó
    //    en el tick anterior), así no hay dependencia del orden de las neuronas.
    for (std::size_t i = 0; i < n; ++i) {
        if (neuron_alive_[i] == 0 || role_[i] == static_cast<std::uint8_t>(Role::Input)) {
            continue;
        }
        if (plasticity_enabled && homeo_[i] != 0) {
            if (p_.homeo_mode == 0) {
                theta_[i] *= decay_theta_;
            } else if (p_.homeo_mode == 2) {
                rate_[i] *= 1.0F - p_.rate_tau;
                theta_[i] = std::clamp(theta_[i] + p_.bias_lr * (rate_[i] - p_.rate_target), p_.theta_min, p_.theta_max);
            } else {
                const float hz = layer_[i] == static_cast<std::uint8_t>(Layer::Output) ? p_.target_hz_output
                                                                                         : p_.target_hz_hidden;
                theta_[i] = std::max(theta_[i] - p_.theta_plus * hz * 0.001F, p_.theta_min);
            }
        }
        const auto* descriptor = NeuronTypeRegistry::find(static_cast<NeuronTypeId>(type_id_[i]));
        if (descriptor == nullptr) throw std::logic_error("Tipo neuronal no registrado en ejecución");
        if (refr_[i] > 0) {
            --refr_[i];
            acc_[i] = 0.0F;
            if (descriptor->adaptive) adaptation_[i] *= std::exp(-1.0F / type_params_[i].tau_adaptation);
            continue;
        }
        float input = acc_[i];
        acc_[i] = 0.0F;
        if (noisy_[i] != 0) input += p_.noise_sigma * rng_.normal();
        NeuronDynamics dynamics{v_[i], adaptation_[i], input, decay_m_, theta_[i], p_.v_th};
        descriptor->integrate(dynamics, type_params_[i]);
        adaptation_[i] = dynamics.adaptation; // conservar la decaída también cuando no hay spike
        float v = std::max(dynamics.voltage, p_.v_min);
        if (v >= p_.v_th * type_params_[i].threshold_gain + theta_[i] + dynamics.adaptation) {
            v = p_.v_reset;
            dynamics.voltage = v;
            descriptor->on_spike(dynamics, type_params_[i]);
            adaptation_[i] = dynamics.adaptation;
            refr_[i] = static_cast<std::uint16_t>(p_.refractory);
            if (plasticity_enabled && homeo_[i] != 0) {
                if (p_.homeo_mode == 2) rate_[i] += p_.rate_tau;
                else theta_[i] = std::min(theta_[i] + p_.theta_plus, p_.theta_max);
            }
            spiked_.push_back(static_cast<std::uint32_t>(i));
            ++spike_total_[i];
            last_spike_tick_[i] = now_;
        }
        v_[i] = v;
    }

    // 2) Entradas externas
    for (const std::uint32_t id : input_spikes) {
        if (id < n && neuron_alive_[id] != 0 && role_[id] == static_cast<std::uint8_t>(Role::Input)) {
            spiked_.push_back(id);
            ++spike_total_[id];
            last_spike_tick_[id] = now_;
        }
    }

    // 3) Propagación y plasticidad. Las trazas aún no incluyen los spikes de
    //    este tick, de modo que un par pre/post simultáneo no cuenta.
    for (const std::uint32_t id : spiked_) {
        const bool inhibitory = role_[id] == static_cast<std::uint8_t>(Role::Inhibitory);

        // La propagación siempre ocurre. Las trazas STDP solo se actualizan
        // cuando el agente está aprendiendo; así una evaluación congelada no
        // altera las reglas ni deja nuevas trazas para recompensas futuras.
        if (plasticity_enabled) {
            // Postsináptica: potenciación causal (pre antes que post).
            for (const std::uint32_t sid : in_[id]) {
                Synapse& s = syn_[sid];
                if (s.plastic != 0) {
                    const float pre_trace = s.delay <= 1 ? x_pre_[s.pre] : arrival_trace_now(s);
                    s.elig = s.elig * elig_decay(now_ - s.last_t) + p_.a_plus * pre_trace;
                    s.last_t = now_;
                }
            }
        }
        // Presináptica: entrega sináptica, independientemente del aprendizaje.
        for (const std::uint32_t sid : out_[id]) {
            Synapse& s = syn_[sid];
            if (s.delay > 1) {
                schedule_delayed(sid, s);
                continue;
            }
            s.last_contribution_tick = now_;
            acc_[s.post] += inhibitory ? -s.weight : s.weight;
            if (plasticity_enabled && s.plastic != 0) {
                s.elig = s.elig * elig_decay(now_ - s.last_t) - p_.a_minus * y_post_[s.post];
                s.last_t = now_;
            }
        }
    }

    // 3b) Spikes retardados cuyo momento de entrega es este tick. Se procesan
    //     después de la potenciación de este tick para que un par simultáneo
    //     no cuente, y antes de sumar los spikes de este tick a las trazas.
    deliver_delayed(plasticity_enabled);

    ++observed_ticks_;
    if (spiked_.size() > 1) ++multi_spike_ticks_;
    if (plasticity_enabled) update_coactivation();

    if (plasticity_enabled) {
        for (const std::uint32_t id : spiked_) {
            x_pre_[id] += 1.0F;
            y_post_[id] += 1.0F;
        }
    }
}

void Network::apply_modulation(float dopamine) {
    // Ruta histórica de STDP + dopamina. Aunque dopamine sea cero, la llamada
    // sirve como frontera de decisión para ejecutar poda/homeostasis estructural.
    if (!std::isfinite(dopamine)) dopamine = 0.0F;
    for (Synapse& s : syn_) {
        if (s.alive == 0 || s.plastic == 0) {
            continue;
        }
        const float e = s.elig * elig_decay(now_ - s.last_t);
        s.elig = e;
        s.last_t = now_;
        if (dopamine == 0.0F || std::fabs(e) < 1.0e-6F) {
            s.elig = 0.0F;
            continue;
        }
        const float next = std::clamp(s.weight + p_.lr * dopamine * e, 0.0F, p_.w_max);
        plasticity_delta_accum_ += std::fabs(next - s.weight);
        s.weight = next;
    }
    if (dopamine != 0.0F && p_.normalize != 0) {
        normalize_incoming();
    }
    structural_step(dopamine);
}

void Network::apply_modulation(float dopamine, std::span<const float> post_credit, bool clear_eligibility) {
    if (!post_credit.empty() && post_credit.size() != v_.size()) {
        throw std::invalid_argument("El vector de crédito debe tener una entrada por neurona");
    }
    const bool valid_dopamine = std::isfinite(dopamine) && dopamine != 0.0F;
    bool changed = false;
    for (Synapse& s : syn_) {
        if (s.alive == 0 || s.plastic == 0) {
            continue;
        }
        const float e = s.elig * elig_decay(now_ - s.last_t);
        const float credit = post_credit.empty() ? 1.0F : std::clamp(post_credit[s.post], 0.0F, 1.0F);
        if (valid_dopamine && credit > 0.0F && std::fabs(e) >= 1.0e-6F) {
            const float next = std::clamp(s.weight + p_.lr * dopamine * e * credit, 0.0F, p_.w_max);
            changed = changed || next != s.weight;
            plasticity_delta_accum_ += std::fabs(next - s.weight);
            s.weight = next;
        }
        // Cuando la recompensa se consume, una traza vieja no debe volver a
        // recibir crédito en la siguiente acción. Las trazas pre/post STDP
        // neuronales se conservan; solo se consume la elegibilidad modulada.
        s.elig = clear_eligibility ? 0.0F : e;
        s.last_t = now_;
    }
    if (changed && p_.normalize != 0) {
        normalize_incoming();
    }
    structural_step(valid_dopamine ? dopamine : 0.0F);
}

Network::RuntimeSnapshot Network::runtime_snapshot() const {
    RuntimeSnapshot snap;
    snap.now = now_;
    snap.v = v_;
    snap.adaptation = adaptation_;
    snap.acc = acc_;
    snap.refractory = refr_;
    for (const auto& slot : delayed_) {
        for (const DelayedSpike& event : slot) {
            if (event.synapse >= syn_.size()) continue;
            const Synapse& s = syn_[event.synapse];
            if (s.alive == 0 || s.created_tick >= event.emit_tick) continue;  // igual que deliver_delayed
            const bool inhibitory = role_[s.pre] == static_cast<std::uint8_t>(Role::Inhibitory);
            snap.transit.push_back({event.deliver_tick, s.post, inhibitory ? -s.weight : s.weight});
        }
    }
    return snap;
}

float Network::adjust_weight(std::uint32_t id, float delta) {
    if (id >= syn_.size()) return 0.0F;
    Synapse& s = syn_[id];
    if (s.alive == 0 || s.plastic == 0) return 0.0F;
    const float next = std::clamp(s.weight + delta, 0.0F, p_.w_max);
    const float applied = next - s.weight;
    plasticity_delta_accum_ += std::fabs(applied);
    s.weight = next;
    s.peak = std::max(s.peak, next);
    return applied;
}

void Network::normalize_incoming() {
    for (std::size_t i = 0; i < in_.size(); ++i) {
        const float target = target_in_[i];
        if (target <= 0.0F) {
            continue;
        }
        float sum = 0.0F;
        for (const std::uint32_t sid : in_[i]) {
            if (syn_[sid].plastic != 0) {
                sum += syn_[sid].weight;
            }
        }
        if (sum <= 1.0e-9F) {
            continue;
        }
        const float scale = target / sum;
        for (const std::uint32_t sid : in_[i]) {
            Synapse& s = syn_[sid];
            if (s.plastic != 0) {
                s.weight = std::min(s.weight * scale, p_.w_max);
            }
        }
    }
}

void Network::set_evolution_config(const EvolutionConfig& config) {
    const auto finite = [](float value) { return std::isfinite(value); };
    constexpr std::uint32_t known_policy = StructuralFull;
    if ((config.policy & ~known_policy) != 0 ||
        !finite(config.w_error) || !finite(config.w_saturation) || !finite(config.w_competition) ||
        !finite(config.w_plateau) || config.w_error < 0.0F || config.w_saturation < 0.0F ||
        config.w_competition < 0.0F || config.w_plateau < 0.0F ||
        !finite(config.g_threshold) || config.g_threshold < 0.0F || config.g_threshold > 1.0F ||
        config.required_consecutive == 0 || config.evaluation_window == 0 ||
        config.structural_interval_ticks == 0 ||
        !finite(config.minimum_plasticity_delta) || config.minimum_plasticity_delta < 0.0F ||
        !finite(config.correlation_threshold) || config.correlation_threshold < 0.0F ||
        !finite(config.correlation_decay) || config.correlation_decay < 0.0F || config.correlation_decay > 1.0F ||
        config.max_synapses_total == 0 || config.max_incoming == 0 || config.max_outgoing == 0 ||
        config.max_neurons_total == 0 || config.max_new_synapses_per_event == 0 ||
        config.max_new_neurons_per_event > config.max_neurons_total ||
        config.neuron_min_age_ticks > config.neuron_inactive_ticks ||
        !finite(config.new_synapse_weight) || config.new_synapse_weight <= 0.0F ||
        !finite(config.neuron_activity_threshold) || config.neuron_activity_threshold < 0.0F) {
        throw std::invalid_argument("EvolutionConfig fuera de rango");
    }
    evolution_ = config;
    // Una selección explícita de política v6 sustituye el interruptor legacy.
    // Los archivos v5 se migran sin llamar a este setter cuando deben conservar
    // el adaptador estructural histórico.
    p_.structural = 0;
}

void Network::push_structural_event(StructuralEventType type, std::uint64_t uid,
                                    std::uint64_t related, float value) {
    structural_history_.push_back({type, now_, uid, related, value});
    constexpr std::size_t kMaxHistory = 200000;
    if (structural_history_.size() > kMaxHistory) {
        structural_history_.erase(structural_history_.begin(), structural_history_.begin() + 10000);
    }
}

void Network::update_coactivation() {
    // Correlación dirigida: pre -> post, usando coincidencia temporal dentro del tick.
    // Se excluyen salidas como presinápticas y entradas como postsinápticas.
    const auto spikes = spiked_;
    for (const std::uint32_t pre : spikes) {
        if (neuron_alive_[pre] == 0 || layer_[pre] == static_cast<std::uint8_t>(Layer::Output) ||
            (role_[pre] != static_cast<std::uint8_t>(Role::Input) &&
             role_[pre] != static_cast<std::uint8_t>(Role::Excitatory))) continue;
        for (const std::uint32_t post : spikes) {
            if (pre == post || neuron_alive_[post] == 0 ||
                role_[post] != static_cast<std::uint8_t>(Role::Excitatory) ||
                layer_[post] == static_cast<std::uint8_t>(Layer::Input) ||
                (layer_[pre] == static_cast<std::uint8_t>(Layer::Input) &&
                 layer_[post] == static_cast<std::uint8_t>(Layer::Output))) continue;
            const std::uint64_t key = (static_cast<std::uint64_t>(pre) << 32U) | post;
            const auto found = coactivation_index_.find(key);
            if (found != coactivation_index_.end()) {
                auto& c = coactivation_[found->second];
                c.score = c.score * evolution_.correlation_decay + 1.0F;
                c.last_tick = now_;
            } else if (coactivation_.size() < 100000U) {
                const auto index = static_cast<std::uint32_t>(coactivation_.size());
                coactivation_.push_back({pre, post, 1.0F, now_});
                coactivation_index_.emplace(key, index);
            }
        }
    }
    // Decaimiento perezoso y compactación periódica de correlaciones obsoletas.
    if ((now_ % 2048U) == 0U) {
        std::vector<CoactivationRecord> compact;
        compact.reserve(coactivation_.size());
        coactivation_index_.clear();
        for (auto c : coactivation_) {
            const auto dt = now_ - c.last_tick;
            c.score *= std::pow(evolution_.correlation_decay, static_cast<float>(dt));
            c.last_tick = now_;
            if (c.score >= 0.05F && neuron_alive_[c.pre] != 0 && neuron_alive_[c.post] != 0) {
                const auto idx = static_cast<std::uint32_t>(compact.size());
                coactivation_index_[(static_cast<std::uint64_t>(c.pre) << 32U) | c.post] = idx;
                compact.push_back(c);
            }
        }
        coactivation_.swap(compact);
    }
}

void Network::record_episode_result(bool success) {
    episode_success_.push_back(success ? 1U : 0U);
    const std::size_t window = evolution_.evaluation_window;
    if (episode_success_.size() > window) episode_success_.erase(episode_success_.begin());
    ++episodes_seen_;
    if (episodes_seen_ % window != 0U || episode_success_.size() < window) return;

    std::size_t successes = 0;
    for (const auto value : episode_success_) successes += value;
    const float success_rate = static_cast<float>(successes) / static_cast<float>(episode_success_.size());
    structural_metrics_.error = 1.0F - success_rate;
    std::size_t near_limits = 0, monitored = 0;
    for (std::size_t i = 0; i < v_.size(); ++i) {
        if (neuron_alive_[i] == 0 || homeo_[i] == 0) continue;
        ++monitored;
        const float threshold = p_.v_th * type_params_[i].threshold_gain + theta_[i] + adaptation_[i];
        const bool near_threshold = threshold > 0.0F && v_[i] >= 0.9F * threshold;
        const bool near_homeostatic_bound = theta_[i] >= 0.9F * p_.theta_max || theta_[i] <= p_.theta_min + 0.02F;
        if (near_threshold || near_homeostatic_bound) ++near_limits;
    }
    structural_metrics_.saturation = monitored == 0 ? 0.0F :
        static_cast<float>(near_limits) / static_cast<float>(monitored);
    structural_metrics_.competition = observed_ticks_ == 0 ? 0.0F :
        static_cast<float>(multi_spike_ticks_) / static_cast<float>(observed_ticks_);
    structural_metrics_.plateau = previous_window_success_ < 0.0F ? 0.0F :
        (std::fabs(success_rate - previous_window_success_) < 0.02F ? 1.0F : 0.0F);
    // La falta de progreso funcional durante una ventana persistente también
    // cuenta como estancamiento, aunque STDP siga moviendo pesos microscópicamente.
    structural_metrics_.plasticity_stalled =
        plasticity_delta_accum_ < evolution_.minimum_plasticity_delta ||
        (structural_metrics_.plateau >= 1.0F && structural_metrics_.error >= 0.20F);
    structural_metrics_.g = std::clamp(
        evolution_.w_error * structural_metrics_.error +
        evolution_.w_saturation * structural_metrics_.saturation +
        evolution_.w_competition * structural_metrics_.competition +
        evolution_.w_plateau * structural_metrics_.plateau, 0.0F, 1.0F);
    if (structural_metrics_.g >= evolution_.g_threshold) ++structural_metrics_.consecutive_high_g;
    else structural_metrics_.consecutive_high_g = 0;
    structural_metrics_.growth_authorized =
        structural_metrics_.consecutive_high_g >= evolution_.required_consecutive &&
        structural_metrics_.plasticity_stalled;

    previous_window_success_ = success_rate;
    plasticity_delta_accum_ = 0.0F;
    multi_spike_ticks_ = 0;
    observed_ticks_ = 0;
}

bool Network::remove_neuron(std::uint32_t id) {
    if (id >= v_.size() || neuron_alive_[id] == 0 || layer_[id] != static_cast<std::uint8_t>(Layer::Hidden) ||
        role_[id] != static_cast<std::uint8_t>(Role::Excitatory)) return false;
    std::size_t hidden_e = 0;
    for (std::size_t i = 0; i < v_.size(); ++i) {
        if (neuron_alive_[i] != 0 && layer_[i] == static_cast<std::uint8_t>(Layer::Hidden) &&
            role_[i] == static_cast<std::uint8_t>(Role::Excitatory)) ++hidden_e;
    }
    if (hidden_e <= evolution_.min_hidden_excitatory ||
        now_ - birth_tick_[id] < evolution_.neuron_min_age_ticks ||
        now_ - last_spike_tick_[id] < evolution_.neuron_inactive_ticks) return false;
    // Los puertos I/O y las conexiones directas entrada->salida son inmutables.
    // La eliminación tampoco puede dejar sin salida a una presináptica ni
    // bajar del fan-in mínimo a una postsináptica vecina.
    for (const auto sid : in_[id]) {
        if (syn_[sid].protected_io != 0 || out_[syn_[sid].pre].size() <= 1U) return false;
    }
    for (const auto sid : out_[id]) {
        if (syn_[sid].protected_io != 0 ||
            in_[syn_[sid].post].size() <= static_cast<std::size_t>(std::max(0, p_.min_in))) return false;
    }
    while (!in_[id].empty()) {
        const auto sid = in_[id].back();
        const auto post = syn_[sid].post;
        syn_[sid].protected_io = 0;
        remove_synapse(sid);
        ++pruned_total_;
        push_structural_event(StructuralEventType::SynapsePruned, neuron_uid_[id], neuron_uid_[post], 0.0F);
    }
    while (!out_[id].empty()) {
        const auto sid = out_[id].back();
        const auto pre = syn_[sid].pre;
        syn_[sid].protected_io = 0;
        remove_synapse(sid);
        ++pruned_total_;
        push_structural_event(StructuralEventType::SynapsePruned, neuron_uid_[pre], neuron_uid_[id], 0.0F);
    }
    neuron_alive_[id] = 0;
    --active_neuron_count_;
    ++neurons_pruned_total_;
    ++neuron_prune_count_[id];
    push_structural_event(StructuralEventType::NeuronPruned, neuron_uid_[id], 0, 0.0F);
    return true;
}

void Network::attempt_neurogenesis(std::uint32_t& event_synapses) {
    if ((evolution_.policy & Neurogenesis) == 0 ||
        v_.size() >= evolution_.max_neurons_total) return;
    // max_neurons_total limita slots asignados, incluidos tombstones, porque
    // los IDs históricos no se reutilizan y también consumen memoria.
    const auto births = std::min<std::uint32_t>(evolution_.max_new_neurons_per_event,
        static_cast<std::uint32_t>(evolution_.max_neurons_total - v_.size()));
    for (std::uint32_t birth = 0; birth < births; ++birth) {
        // Selecciona neuronas ocultas con umbral alto o baja contribución reciente.
        std::uint32_t candidate = UINT32_MAX;
        float worst = -1.0F;
        for (std::uint32_t i = 0; i < v_.size(); ++i) {
            if (neuron_alive_[i] == 0 || layer_[i] != static_cast<std::uint8_t>(Layer::Hidden) ||
                role_[i] != static_cast<std::uint8_t>(Role::Excitatory)) continue;
            const float score = std::clamp((theta_[i] - p_.theta_min) /
                std::max(0.001F, p_.theta_max - p_.theta_min), 0.0F, 1.0F) +
                std::clamp(x_pre_[i], 0.0F, 1.0F) * 0.25F;
            if (score > worst) { worst = score; candidate = i; }
        }
        if (candidate == UINT32_MAX) return;

        NeuronTypeParameters type_params;
        type_params.tau_adaptation = 250.0F;
        type_params.beta = 0.035F;
        const auto newborn = add_neuron(Role::Excitatory, Layer::Hidden, true, false,
                                        NeuronTypeId::ALIF, type_params);
        std::uint32_t made = 0;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> created_edges;
        // Filtrado de coactividad: las entradas se limitan por fan-out, fan-in,
        // presupuesto por evento y presupuesto total de la red.
        std::vector<std::pair<float, std::uint32_t>> pres;
        for (const auto& c : coactivation_) {
            if (c.post == candidate && c.pre < v_.size() && neuron_alive_[c.pre] != 0 &&
                c.score >= evolution_.correlation_threshold) pres.emplace_back(c.score, c.pre);
        }
        std::sort(pres.begin(), pres.end(), std::greater<>());
        for (const auto& [score, pre] : pres) {
            (void)score;
            if (made >= 3 || event_synapses >= evolution_.max_new_synapses_per_event ||
                alive_count_ >= evolution_.max_synapses_total || in_[newborn].size() >= evolution_.max_incoming ||
                out_[pre].size() >= evolution_.max_outgoing) break;
            if (role_[pre] != static_cast<std::uint8_t>(Role::Input) &&
                role_[pre] != static_cast<std::uint8_t>(Role::Excitatory)) continue;
            if (add_synapse(pre, newborn, evolution_.new_synapse_weight, true) >= 0) {
                ++made; ++event_synapses; ++grown_total_;
                created_edges.emplace_back(pre, newborn);
            }
        }
        // Una conexión saliente se elige entre unidades que coactivan con el candidato.
        std::vector<std::pair<float, std::uint32_t>> posts;
        for (const auto& c : coactivation_) {
            if (c.pre == candidate && c.post < v_.size() && neuron_alive_[c.post] != 0 &&
                c.score >= evolution_.correlation_threshold) posts.emplace_back(c.score, c.post);
        }
        std::sort(posts.begin(), posts.end(), std::greater<>());
        for (const auto& [score, post] : posts) {
            (void)score;
            if (made >= 6 || event_synapses >= evolution_.max_new_synapses_per_event ||
                alive_count_ >= evolution_.max_synapses_total || out_[newborn].size() >= evolution_.max_outgoing ||
                in_[post].size() >= evolution_.max_incoming) break;
            if (role_[post] != static_cast<std::uint8_t>(Role::Excitatory) ||
                layer_[post] == static_cast<std::uint8_t>(Layer::Output)) continue;
            if (add_synapse(newborn, post, evolution_.new_synapse_weight, true) >= 0) {
                ++made; ++event_synapses; ++grown_total_;
                created_edges.emplace_back(newborn, post);
            }
        }
        if (made < 2) {
            // Reversión segura; contadores/eventos reflejan solo conexiones efectivas.
            while (!in_[newborn].empty()) { const auto sid = in_[newborn].back(); remove_synapse(sid); }
            while (!out_[newborn].empty()) { const auto sid = out_[newborn].back(); remove_synapse(sid); }
            grown_total_ -= made;
            event_synapses -= made;
            neuron_alive_[newborn] = 0;
            --active_neuron_count_;
            continue;
        }
        ++neurogenesis_total_;
        ++neuron_growth_count_[newborn];
        for (const auto& [pre, post] : created_edges)
            push_structural_event(StructuralEventType::SynapseCreated, neuron_uid_[pre], neuron_uid_[post],
                                  evolution_.new_synapse_weight);
        push_structural_event(StructuralEventType::NeuronBorn, neuron_uid_[newborn], neuron_uid_[candidate],
                              static_cast<float>(made));
    }
}

void Network::prune_neurons() {
    if ((evolution_.policy & PruneNeurons) == 0) return;
    for (std::uint32_t i = 0; i < v_.size(); ++i) {
        if (neuron_alive_[i] == 0 || layer_[i] != static_cast<std::uint8_t>(Layer::Hidden) ||
            role_[i] != static_cast<std::uint8_t>(Role::Excitatory)) continue;
        if (now_ - birth_tick_[i] >= evolution_.neuron_min_age_ticks &&
            now_ - last_spike_tick_[i] >= evolution_.neuron_inactive_ticks) remove_neuron(i);
    }
}

void Network::structural_step(float dopamine) {
    if (now_ <= last_structural_step_tick_ ||
        now_ - last_structural_step_tick_ < evolution_.structural_interval_ticks) return;
    last_structural_step_tick_ = now_;
    const bool legacy_structural = p_.structural != 0 && evolution_.policy == StructuralNone;
    const bool prune_enabled = legacy_structural || (evolution_.policy & PruneSynapses) != 0;
    const bool grow_enabled = legacy_structural || (evolution_.policy & GrowSynapses) != 0;
    if (!prune_enabled && !grow_enabled && (evolution_.policy & (Neurogenesis | PruneNeurons)) == 0) return;

    // Poda sináptica conservadora: conexiones consolidadas y puertos protegidos no se tocan.
    if (prune_enabled) {
        const float threshold = p_.prune_below * p_.w_max;
        std::vector<std::uint32_t> doomed;
        for (std::size_t sid = 0; sid < syn_.size(); ++sid) {
            Synapse& s = syn_[sid];
            if (s.alive == 0 || s.plastic == 0 || s.protected_io != 0) continue;
            s.peak = std::max(s.peak, s.weight);
            const bool consolidated = s.peak >= p_.consolidate_above * p_.w_max;
            const bool functionally_idle = evolution_.neuron_inactive_ticks == 0 ||
                now_ - s.last_contribution_tick >= evolution_.neuron_inactive_ticks;
            if (s.weight <= threshold && !consolidated && functionally_idle) {
                if (s.low_count < 65535U) ++s.low_count;
                if (p_.prune_after > 0 && s.low_count >= p_.prune_after &&
                    static_cast<std::int32_t>(in_[s.post].size()) > p_.min_in && out_[s.pre].size() > 1U)
                    doomed.push_back(static_cast<std::uint32_t>(sid));
            } else s.low_count = 0;
        }
        for (const auto sid : doomed) {
            if (syn_[sid].alive == 0 || syn_[sid].protected_io != 0 ||
                static_cast<std::int32_t>(in_[syn_[sid].post].size()) <= p_.min_in ||
                out_[syn_[sid].pre].size() <= 1U) continue;
            const auto pre = syn_[sid].pre, post = syn_[sid].post;
            const float old_weight = syn_[sid].weight;
            remove_synapse(sid);
            ++pruned_total_;
            push_structural_event(StructuralEventType::SynapsePruned, neuron_uid_[pre], neuron_uid_[post], old_weight);
        }
    }

    const bool growth_gate = legacy_structural || !evolution_.require_gating || structural_metrics_.growth_authorized;
    if (legacy_structural && dopamine > 0.0F && alive_count_ < evolution_.max_synapses_total) {
        // Adaptador de comportamiento v5: crecimiento reforzado inmediato para
        // proyectos que todavía usan Params::structural, sin activar neurogénesis.
        const float chance = std::min(1.0F, p_.grow_prob * dopamine);
        const auto n = static_cast<std::uint32_t>(v_.size());
        for (std::int32_t trial = 0; trial < p_.grow_trials && n > 1; ++trial) {
            if (!rng_.chance(chance)) continue;
            const auto pre = rng_.below(n), post = rng_.below(n);
            if (pre == post || neuron_alive_[pre] == 0 || neuron_alive_[post] == 0 ||
                role_[pre] != static_cast<std::uint8_t>(Role::Excitatory) ||
                role_[post] != static_cast<std::uint8_t>(Role::Excitatory) ||
                layer_[pre] == static_cast<std::uint8_t>(Layer::Output) ||
                layer_[post] == static_cast<std::uint8_t>(Layer::Input) ||
                x_pre_[pre] < p_.grow_min_pre || y_post_[post] < p_.grow_min_post ||
                in_[post].size() >= static_cast<std::size_t>(p_.max_in) ||
                out_[pre].size() >= evolution_.max_outgoing) continue;
            if (add_synapse(pre, post, p_.grow_weight, true) >= 0) ++grown_total_;
        }
    }
    std::uint32_t event_synapses = 0;
    if (grow_enabled && growth_gate && dopamine >= 0.0F && alive_count_ < evolution_.max_synapses_total) {
        std::vector<CoactivationRecord> candidates = coactivation_;
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        std::uint32_t created = 0;
        for (const auto& c : candidates) {
            if (event_synapses >= evolution_.max_new_synapses_per_event || alive_count_ >= evolution_.max_synapses_total) break;
            if (c.score < evolution_.correlation_threshold || c.pre >= v_.size() || c.post >= v_.size() ||
                neuron_alive_[c.pre] == 0 || neuron_alive_[c.post] == 0) continue;
            if (role_[c.pre] != static_cast<std::uint8_t>(Role::Input) &&
                role_[c.pre] != static_cast<std::uint8_t>(Role::Excitatory)) continue;
            if (role_[c.post] != static_cast<std::uint8_t>(Role::Excitatory)) continue;
            if (out_[c.pre].size() >= evolution_.max_outgoing || in_[c.post].size() >= evolution_.max_incoming) continue;
            if (add_synapse(c.pre, c.post, std::min(evolution_.new_synapse_weight, p_.w_max), true) >= 0) {
                ++created; ++event_synapses; ++grown_total_;
                push_structural_event(StructuralEventType::SynapseCreated, neuron_uid_[c.pre], neuron_uid_[c.post],
                                      evolution_.new_synapse_weight);
            }
        }
    }
    if ((evolution_.policy & Neurogenesis) != 0 && growth_gate)
        attempt_neurogenesis(event_synapses);
    if (!legacy_structural && growth_gate &&
        (grow_enabled || (evolution_.policy & Neurogenesis) != 0))
        structural_metrics_.growth_authorized = false; // un evento G por ventana de evaluación
    prune_neurons();
}

WeightStats Network::weight_stats() const {
    WeightStats stats;
    double sum = 0.0;
    std::size_t saturated = 0;
    for (const Synapse& s : syn_) {
        if (s.alive == 0 || s.plastic == 0) {
            continue;
        }
        ++stats.plastic_count;
        sum += s.weight;
        if (s.weight <= 0.01F * p_.w_max || s.weight >= 0.99F * p_.w_max) {
            ++saturated;
        }
    }
    if (stats.plastic_count > 0) {
        stats.mean = sum / static_cast<double>(stats.plastic_count);
        stats.saturated_fraction = static_cast<double>(saturated) / static_cast<double>(stats.plastic_count);
    }
    return stats;
}

bool Network::check_invariants(std::string* reason) const {
    auto fail = [reason](const std::string& why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    const std::size_t n = v_.size();
    std::size_t alive = 0;
    for (std::size_t sid = 0; sid < syn_.size(); ++sid) {
        const Synapse& s = syn_[sid];
        if (s.alive == 0) {
            continue;
        }
        ++alive;
        if (s.pre >= n || s.post >= n) {
            return fail("sinapsis con extremos fuera de rango");
        }
        if (role_[s.post] == static_cast<std::uint8_t>(Role::Input)) {
            return fail("sinapsis hacia una neurona de entrada");
        }
        if (!std::isfinite(s.weight) || s.weight < 0.0F || s.weight > p_.w_max) {
            return fail("peso fuera de [0, w_max]");
        }
        if (!std::isfinite(s.elig)) {
            return fail("elegibilidad no finita");
        }
        if (s.delay < kMinSynapticDelay || s.compartment != kSomaCompartment || !std::isfinite(s.arrival_trace)) {
            return fail("retardo, compartimento o traza de llegada inválidos");
        }
        const auto id = static_cast<std::uint32_t>(sid);
        if (std::count(out_[s.pre].begin(), out_[s.pre].end(), id) != 1 ||
            std::count(in_[s.post].begin(), in_[s.post].end(), id) != 1) {
            return fail("sinapsis ausente o repetida en las listas de entrada/salida");
        }
    }
    if (alive != alive_count_) {
        return fail("contador de sinapsis incorrecto");
    }
    std::size_t listed = 0, active = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (neuron_alive_[i] != 0) ++active;
        else if (!out_[i].empty() || !in_[i].empty()) return fail("neurona inactiva conserva sinapsis");
        listed += out_[i].size();
        for (const std::uint32_t sid : out_[i]) {
            if (sid >= syn_.size() || syn_[sid].alive == 0 || syn_[sid].pre != i) {
                return fail("lista de salida inconsistente");
            }
        }
        for (const std::uint32_t sid : in_[i]) {
            if (sid >= syn_.size() || syn_[sid].alive == 0 || syn_[sid].post != i) {
                return fail("lista de entrada inconsistente");
            }
        }
        if (!std::isfinite(v_[i]) || !std::isfinite(theta_[i])) {
            return fail("estado de neurona no finito");
        }
    }
    if (listed != alive_count_) return fail("las listas no coinciden con el contador");
    if (active != active_neuron_count_) return fail("contador de neuronas activas incorrecto");
    for (const std::uint32_t sid : free_) {
        if (sid >= syn_.size() || syn_[sid].alive != 0) {
            return fail("lista libre inconsistente");
        }
    }
    if (delayed_.size() != kDelaySlots) return fail("anillo de retardos con tamaño incorrecto");
    std::size_t pending = 0;
    for (const auto& slot : delayed_) {
        pending += slot.size();
        for (const DelayedSpike& e : slot) {
            if (e.deliver_tick <= now_ || e.deliver_tick - now_ >= kDelaySlots || e.emit_tick > now_ ||
                &slot != &delayed_[e.deliver_tick % kDelaySlots])
                return fail("spike retardado fuera de su ventana");
        }
    }
    if (pending != pending_delayed_) return fail("contador de spikes retardados incorrecto");
    return true;
}

MemoryBreakdown Network::memory_breakdown() const noexcept {
    MemoryBreakdown m;
    const auto bytes = [](std::size_t capacity, std::size_t element_size) -> std::uint64_t {
        return static_cast<std::uint64_t>(capacity) * static_cast<std::uint64_t>(element_size);
    };

    // SoA neuronal: cuenta capacidad reservada, no solo elementos vivos.
    m.neuron_storage_bytes =
        bytes(role_.capacity(), sizeof(role_[0])) + bytes(layer_.capacity(), sizeof(layer_[0])) +
        bytes(homeo_.capacity(), sizeof(homeo_[0])) + bytes(noisy_.capacity(), sizeof(noisy_[0])) +
        bytes(neuron_alive_.capacity(), sizeof(neuron_alive_[0])) + bytes(type_id_.capacity(), sizeof(type_id_[0])) +
        bytes(type_params_.capacity(), sizeof(type_params_[0])) + bytes(adaptation_.capacity(), sizeof(adaptation_[0])) +
        bytes(neuron_uid_.capacity(), sizeof(neuron_uid_[0])) + bytes(birth_tick_.capacity(), sizeof(birth_tick_[0])) +
        bytes(last_spike_tick_.capacity(), sizeof(last_spike_tick_[0])) +
        bytes(neuron_growth_count_.capacity(), sizeof(neuron_growth_count_[0])) +
        bytes(neuron_prune_count_.capacity(), sizeof(neuron_prune_count_[0])) +
        bytes(v_.capacity(), sizeof(v_[0])) + bytes(theta_.capacity(), sizeof(theta_[0])) +
        bytes(acc_.capacity(), sizeof(acc_[0])) + bytes(x_pre_.capacity(), sizeof(x_pre_[0])) +
        bytes(y_post_.capacity(), sizeof(y_post_[0])) + bytes(refr_.capacity(), sizeof(refr_[0])) +
        bytes(spike_total_.capacity(), sizeof(spike_total_[0])) + bytes(rate_.capacity(), sizeof(rate_[0])) +
        bytes(target_in_.capacity(), sizeof(target_in_[0]));

    m.synapse_storage_bytes = bytes(syn_.capacity(), sizeof(Synapse));
    m.adjacency_storage_bytes = bytes(out_.capacity(), sizeof(out_[0])) + bytes(in_.capacity(), sizeof(in_[0])) +
                                bytes(free_.capacity(), sizeof(free_[0]));
    for (const auto& v : out_) m.adjacency_storage_bytes += bytes(v.capacity(), sizeof(std::uint32_t));
    for (const auto& v : in_) m.adjacency_storage_bytes += bytes(v.capacity(), sizeof(std::uint32_t));

    m.structural_history_bytes = bytes(structural_history_.capacity(), sizeof(StructuralEvent)) +
                                 bytes(episode_success_.capacity(), sizeof(std::uint8_t));
    m.plasticity_auxiliary_bytes = bytes(coactivation_.capacity(), sizeof(CoactivationRecord)) +
                                   bytes(spiked_.capacity(), sizeof(std::uint32_t)) +
                                   bytes(elig_table_.capacity(), sizeof(float)) +
                                   bytes(delayed_.capacity(), sizeof(delayed_[0]));
    for (const auto& slot : delayed_) m.plasticity_auxiliary_bytes += bytes(slot.capacity(), sizeof(DelayedSpike));
    // unordered_map: buckets + payload aproximado; allocator metadata no es portable ni exacto.
    m.plasticity_auxiliary_bytes += bytes(coactivation_index_.bucket_count(), sizeof(void*)) +
        static_cast<std::uint64_t>(coactivation_index_.size()) *
        static_cast<std::uint64_t>(sizeof(std::pair<const std::uint64_t, std::uint32_t>) + 2 * sizeof(void*));
    m.rng_and_parameters_bytes = sizeof(p_) + sizeof(rng_) + sizeof(evolution_) + sizeof(structural_metrics_);
    m.total_reserved_bytes = m.neuron_storage_bytes + m.synapse_storage_bytes + m.adjacency_storage_bytes +
                             m.structural_history_bytes + m.plasticity_auxiliary_bytes + m.rng_and_parameters_bytes;
    return m;
}

void Network::save(const std::filesystem::path& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("No se pudo abrir para escribir: " + path.string());
    out.write(kMagic, 4);
    write_pod(out, kVersion);
    write_pod(out, p_);                 // bloque Params legado sin cambios
    write_pod(out, evolution_);
    write_pod(out, now_);
    write_pod(out, rng_.state());
    write_pod(out, static_cast<std::uint32_t>(v_.size()));

    write_vec(out, role_); write_vec(out, layer_); write_vec(out, homeo_); write_vec(out, noisy_);
    write_vec(out, v_); write_vec(out, theta_); write_vec(out, acc_); write_vec(out, x_pre_); write_vec(out, y_post_);
    write_vec(out, refr_); write_vec(out, spike_total_); write_vec(out, target_in_);
    write_vec(out, neuron_alive_); write_vec(out, type_id_); write_vec(out, type_params_); write_vec(out, adaptation_);
    write_vec(out, neuron_uid_); write_vec(out, birth_tick_); write_vec(out, last_spike_tick_);
    write_vec(out, neuron_growth_count_); write_vec(out, neuron_prune_count_);

    write_pod(out, static_cast<std::uint64_t>(alive_count_));
    for (const Synapse& s : syn_) {
        if (s.alive == 0) continue;
        write_pod(out, s.pre); write_pod(out, s.post); write_pod(out, s.weight); write_pod(out, s.elig);
        write_pod(out, s.peak); write_pod(out, s.last_t); write_pod(out, s.low_count); write_pod(out, s.plastic);
        write_pod(out, s.created_tick); write_pod(out, s.last_contribution_tick); write_pod(out, s.protected_io);
        write_pod(out, s.delay); write_pod(out, s.compartment);
        write_pod(out, s.arrival_trace); write_pod(out, s.arrival_trace_t);
    }
    write_pod(out, grown_total_); write_pod(out, pruned_total_);
    write_pod(out, neurogenesis_total_); write_pod(out, neurons_pruned_total_);
    write_pod(out, next_neuron_uid_);
    write_pod(out, structural_metrics_);
    write_pod(out, episodes_seen_); write_pod(out, last_structural_step_tick_); write_pod(out, previous_window_success_);
    write_pod(out, plasticity_delta_accum_); write_pod(out, multi_spike_ticks_); write_pod(out, observed_ticks_);
    write_pod(out, static_cast<std::uint32_t>(episode_success_.size()));
    write_vec(out, episode_success_);
    write_pod(out, static_cast<std::uint64_t>(structural_history_.size()));
    write_vec(out, structural_history_);
    write_pod(out, static_cast<std::uint64_t>(coactivation_.size()));
    write_vec(out, coactivation_);

    // v7: spikes en tránsito. Las sinapsis se guardan compactadas (solo vivas),
    // así que los ids de evento se traducen al índice que tendrán al cargar.
    std::vector<std::uint32_t> remap(syn_.size(), std::numeric_limits<std::uint32_t>::max());
    std::uint32_t next = 0;
    for (std::size_t sid = 0; sid < syn_.size(); ++sid) {
        if (syn_[sid].alive != 0) remap[sid] = next++;
    }
    // Se recorre el anillo desde el próximo tick para conservar el orden exacto
    // de entrega (el orden de suma en acc_ afecta al redondeo en coma flotante).
    std::vector<DelayedSpike> pending;
    for (std::size_t k = 1; k < kDelaySlots; ++k) {
        for (const DelayedSpike& e : delayed_[(now_ + k) % kDelaySlots]) {
            if (e.synapse >= syn_.size() || remap[e.synapse] == std::numeric_limits<std::uint32_t>::max() ||
                syn_[e.synapse].created_tick >= e.emit_tick) continue;  // se descartaría al entregarse
            pending.push_back({remap[e.synapse], e.emit_tick, e.deliver_tick});
        }
    }
    write_pod(out, static_cast<std::uint64_t>(pending.size()));
    for (const DelayedSpike& e : pending) {
        write_pod(out, e.synapse); write_pod(out, e.emit_tick); write_pod(out, e.deliver_tick);
    }
    if (!out) throw std::runtime_error("Error al escribir el cerebro DRHN v7");
}

Network Network::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("No se pudo abrir: " + path.string());
    char magic[4]{};
    in.read(magic, 4);
    if (!in || std::memcmp(magic, kMagic, 4) != 0)
        throw std::runtime_error("No es un archivo de cerebro D.R.H.E.N.");
    const std::uint32_t version = read_pod<std::uint32_t>(in);
    if (version != kLegacyVersion && version != kV6Version && version != kVersion)
        throw std::runtime_error("Versión de cerebro no soportada: " + std::to_string(version));

    // DRHN v5: leer exactamente el layout histórico, sin modificar Params ni inferir
    // bytes de los campos nuevos. v6 añade metadatos neuronales y estructurales;
    // v7 añade retardo/compartimento por sinapsis y spikes en tránsito.
    // Al guardar, cualquier versión se escribe como v7.
    const bool has_v6 = version >= kV6Version;
    const bool has_v7 = version >= kVersion;
    const Params params = read_pod<Params>(in);
    Network net(params, 1);
    if (has_v6) {
        const EvolutionConfig saved_evolution = read_pod<EvolutionConfig>(in);
        net.set_evolution_config(saved_evolution);
        // La lectura no es una selección explícita de política: preservar el
        // flag legacy serializado permite continuar un cerebro v5 migrado.
        net.p_.structural = params.structural;
    }
    net.now_ = read_pod<std::uint64_t>(in);
    net.rng_.set_state(read_pod<Rng::State>(in));
    const std::uint32_t n = read_pod<std::uint32_t>(in);
    if (n > 10'000'000U) throw std::runtime_error("Número de neuronas inverosímil");

    read_vec(in, net.role_, n); read_vec(in, net.layer_, n); read_vec(in, net.homeo_, n); read_vec(in, net.noisy_, n);
    read_vec(in, net.v_, n); read_vec(in, net.theta_, n); read_vec(in, net.acc_, n); read_vec(in, net.x_pre_, n);
    read_vec(in, net.y_post_, n); read_vec(in, net.refr_, n); read_vec(in, net.spike_total_, n); read_vec(in, net.target_in_, n);

    if (has_v6) {
        read_vec(in, net.neuron_alive_, n); read_vec(in, net.type_id_, n); read_vec(in, net.type_params_, n);
        read_vec(in, net.adaptation_, n); read_vec(in, net.neuron_uid_, n); read_vec(in, net.birth_tick_, n);
        read_vec(in, net.last_spike_tick_, n); read_vec(in, net.neuron_growth_count_, n); read_vec(in, net.neuron_prune_count_, n);
    } else {
        // Migración automática v5 -> v6: cada neurona histórica se identifica como LIF.
        net.neuron_alive_.assign(n, 1);
        net.type_id_.assign(n, static_cast<std::uint16_t>(NeuronTypeId::LIF));
        net.type_params_.assign(n, NeuronTypeRegistry::defaults(NeuronTypeId::LIF));
        net.adaptation_.assign(n, 0.0F);
        net.neuron_uid_.resize(n); net.birth_tick_.assign(n, 0); net.last_spike_tick_.assign(n, 0);
        net.neuron_growth_count_.assign(n, 0); net.neuron_prune_count_.assign(n, 0);
        for (std::uint32_t i = 0; i < n; ++i) net.neuron_uid_[i] = static_cast<std::uint64_t>(i) + 1;
        net.next_neuron_uid_ = static_cast<std::uint64_t>(n) + 1;
        net.last_structural_step_tick_ = 0;
        if (params.structural != 0) {
            net.evolution_.policy = StructuralNone;
            net.evolution_.require_gating = false; // activa el adaptador estructural v5
        }
    }
    net.active_neuron_count_ = 0;
    net.rate_.assign(n, 0.0F);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (net.role_[i] > 2 || net.layer_[i] > 2 || !NeuronTypeRegistry::supports(net.type_id_[i]))
            throw std::runtime_error("Rol, capa o tipo neuronal inválido en el archivo");
        if (net.neuron_alive_[i] != 0) ++net.active_neuron_count_;
        require_finite(net.v_[i], "v"); require_finite(net.theta_[i], "theta");
        require_finite(net.acc_[i], "acc"); require_finite(net.x_pre_[i], "traza pre");
        require_finite(net.y_post_[i], "traza post"); require_finite(net.target_in_[i], "objetivo de normalización");
        require_finite(net.adaptation_[i], "adaptación");
        if (net.type_params_[i].tau_adaptation <= 0.0F || net.type_params_[i].beta < 0.0F ||
            net.type_params_[i].threshold_gain <= 0.0F) throw std::runtime_error("Parámetros de tipo neuronal inválidos");
    }
    net.out_.assign(n, {}); net.in_.assign(n, {});

    const auto count = read_pod<std::uint64_t>(in);
    if (count > static_cast<std::uint64_t>(n) * n || count > 100'000'000ULL)
        throw std::runtime_error("Número de sinapsis inverosímil");
    for (std::uint64_t k = 0; k < count; ++k) {
        Synapse syn;
        syn.pre = read_pod<std::uint32_t>(in); syn.post = read_pod<std::uint32_t>(in);
        syn.weight = read_pod<float>(in); syn.elig = read_pod<float>(in); syn.peak = read_pod<float>(in);
        syn.last_t = read_pod<std::uint64_t>(in); syn.low_count = read_pod<std::uint16_t>(in);
        syn.plastic = read_pod<std::uint8_t>(in); syn.alive = 1;
        if (has_v6) {
            syn.created_tick = read_pod<std::uint64_t>(in);
            syn.last_contribution_tick = read_pod<std::uint64_t>(in);
            syn.protected_io = read_pod<std::uint8_t>(in);
        } else {
            syn.created_tick = 0; syn.last_contribution_tick = syn.last_t;
            syn.protected_io = (syn.pre < n && syn.post < n &&
                net.role_[syn.pre] == static_cast<std::uint8_t>(Role::Input) &&
                net.layer_[syn.post] == static_cast<std::uint8_t>(Layer::Output)) ? 1 : 0;
        }
        if (has_v7) {
            syn.delay = read_pod<std::uint8_t>(in);
            syn.compartment = read_pod<std::uint8_t>(in);
            syn.arrival_trace = read_pod<float>(in);
            syn.arrival_trace_t = read_pod<std::uint64_t>(in);
            if (syn.delay < kMinSynapticDelay) throw std::runtime_error("Retardo sináptico inválido en el archivo");
            if (syn.compartment != kSomaCompartment)
                throw std::runtime_error("El archivo usa compartimentos dendríticos, no soportados por esta versión");
            require_finite(syn.arrival_trace, "traza de llegada");
            if (syn.arrival_trace < 0.0F || syn.arrival_trace_t > net.now_)
                throw std::runtime_error("Traza de llegada inválida en el archivo");
        } else {
            syn.delay = kMinSynapticDelay; syn.compartment = kSomaCompartment;
            syn.arrival_trace = 0.0F; syn.arrival_trace_t = net.now_;
        }
        require_finite(syn.weight, "peso"); require_finite(syn.elig, "elegibilidad"); require_finite(syn.peak, "peso máximo");
        if (syn.pre >= n || syn.post >= n || net.role_[syn.post] == static_cast<std::uint8_t>(Role::Input) ||
            net.neuron_alive_[syn.pre] == 0 || net.neuron_alive_[syn.post] == 0 ||
            syn.weight < 0.0F || syn.weight > params.w_max || syn.last_t > net.now_ || syn.created_tick > net.now_)
            throw std::runtime_error("Sinapsis inválida en el archivo");
        const auto id = static_cast<std::uint32_t>(net.syn_.size());
        net.syn_.push_back(syn); net.out_[syn.pre].push_back(id); net.in_[syn.post].push_back(id); ++net.alive_count_;
    }
    if (has_v6) {
        net.grown_total_ = read_pod<std::uint64_t>(in); net.pruned_total_ = read_pod<std::uint64_t>(in);
        net.neurogenesis_total_ = read_pod<std::uint64_t>(in); net.neurons_pruned_total_ = read_pod<std::uint64_t>(in);
        net.next_neuron_uid_ = read_pod<std::uint64_t>(in);
        net.structural_metrics_ = read_pod<StructuralMetrics>(in);
        net.episodes_seen_ = read_pod<std::uint64_t>(in);
        net.last_structural_step_tick_ = read_pod<std::uint64_t>(in);
        net.previous_window_success_ = read_pod<float>(in);
        net.plasticity_delta_accum_ = read_pod<float>(in); net.multi_spike_ticks_ = read_pod<std::uint64_t>(in);
        net.observed_ticks_ = read_pod<std::uint64_t>(in);
        const auto successes_count = read_pod<std::uint32_t>(in);
        if (successes_count > 100000U) throw std::runtime_error("Ventana de episodios inválida");
        read_vec(in, net.episode_success_, successes_count);
        const auto history_count = read_pod<std::uint64_t>(in);
        if (history_count > 200000U) throw std::runtime_error("Historial estructural demasiado grande");
        read_vec(in, net.structural_history_, static_cast<std::size_t>(history_count));
        const auto coactivation_count = read_pod<std::uint64_t>(in);
        if (coactivation_count > 100000U) throw std::runtime_error("Tabla de coactivación demasiado grande");
        read_vec(in, net.coactivation_, static_cast<std::size_t>(coactivation_count));
        for (std::uint32_t i = 0; i < net.coactivation_.size(); ++i) {
            const auto& c = net.coactivation_[i];
            if (c.pre >= n || c.post >= n || !std::isfinite(c.score) || c.score < 0.0F)
                throw std::runtime_error("Registro de coactivación inválido");
            net.coactivation_index_[(static_cast<std::uint64_t>(c.pre) << 32U) | c.post] = i;
        }
    }
    if (has_v7) {
        const auto pending_count = read_pod<std::uint64_t>(in);
        if (pending_count > 100'000'000ULL) throw std::runtime_error("Demasiados spikes retardados");
        for (std::uint64_t k = 0; k < pending_count; ++k) {
            DelayedSpike e;
            e.synapse = read_pod<std::uint32_t>(in);
            e.emit_tick = read_pod<std::uint64_t>(in);
            e.deliver_tick = read_pod<std::uint64_t>(in);
            if (e.synapse >= net.syn_.size() || e.emit_tick > net.now_ || e.deliver_tick <= net.now_ ||
                e.deliver_tick - net.now_ >= kDelaySlots || net.syn_[e.synapse].created_tick >= e.emit_tick)
                throw std::runtime_error("Spike retardado inválido en el archivo");
            net.delayed_[e.deliver_tick % kDelaySlots].push_back(e);
            ++net.pending_delayed_;
        }
    }
    std::string why;
    if (!net.check_invariants(&why)) throw std::runtime_error("Cerebro inconsistente: " + why);
    return net;
}

}  // namespace drhen
