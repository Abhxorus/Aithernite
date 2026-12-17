#include "drhen/lab/architectures.hpp"

#include <stdexcept>

namespace drhen::lab {

namespace {

// Presupuesto de entrada común: con frecuencia, un canal activo dispara con
// p = 0.25 por tick (~10 pulsos en 40 ticks). Los trenes regulares usan
// periodo 4 para entregar el mismo número de pulsos por ventana.
constexpr int kRegularPeriod = 4;

ArchitectureSpec baseline() {
    ArchitectureSpec s;
    s.name = "baseline";
    s.description = "Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual";
    s.encoder.kind = EncoderKind::Rate;
    s.encoder.max_rate = 0.25F;
    s.decoder = DecoderKind::Count;
    return s;
}

DelayRange temporal_in() { return {1, 4}; }
DelayRange temporal_hidden() { return {1, 8}; }
DelayRange temporal_out() { return {1, 4}; }

} // namespace

std::vector<std::string> known_architectures() {
    return {"baseline", "binary_pulse", "temporal_pulse", "delays_only", "first_spike_only",
            "ann_counts", "ann_raster", "ann_times", "readout_reservoir", "readout_plastic",
            "baseline_noisytrain", "binary_pulse_noisytrain", "readout_binned", "readout_binned_delays",
            "stab_entropy", "stab_lrdecay", "stab_netanneal", "stab_all", "eprop_symmetric", "eprop_random",
            "eprop_sup_symmetric", "eprop_sup_random",
            "legacy_agent"};
}

ArchitectureSpec architecture_by_name(const std::string& name) {
    if (name == "baseline") return baseline();
    if (name == "binary_pulse") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.description = "Tren binario regular (periodo 4, sin azar) + conteo, retardo 1";
        s.encoder.kind = EncoderKind::Binary;
        s.encoder.period = kRegularPeriod;
        return s;
    }
    if (name == "temporal_pulse") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.description = "Latencia (periodo 4) + primer disparo + retardos 1-4 / 1-8 / 1-4";
        s.encoder.kind = EncoderKind::Latency;
        s.encoder.period = kRegularPeriod;
        s.encoder.max_latency = kRegularPeriod - 1;
        s.decoder = DecoderKind::FirstSpike;
        s.in_hidden = temporal_in();
        s.hidden_hidden = temporal_hidden();
        s.hidden_output = temporal_out();
        return s;
    }
    if (name == "delays_only") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.description = "Ablación: baseline con los retardos de temporal_pulse";
        s.in_hidden = temporal_in();
        s.hidden_hidden = temporal_hidden();
        s.hidden_output = temporal_out();
        return s;
    }
    if (name == "first_spike_only") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.description = "Ablación: baseline con decodificador de primer disparo";
        s.decoder = DecoderKind::FirstSpike;
        return s;
    }
    if (name == "ann_counts" || name == "ann_raster" || name == "ann_times") {
        ArchitectureSpec s = baseline();  // mismos pulsos de entrada que el Baseline
        s.name = name;
        s.mlp = true;
        s.mlp_features = name == "ann_counts" ? MlpFeatures::Counts
                       : name == "ann_times" ? MlpFeatures::CountsAndTimes : MlpFeatures::CountsAndRaster;
        s.description = name == "ann_counts"
            ? "Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal; actor-crítico + Adam"
            : name == "ann_times"
            ? "Control sin pulsos: LayerNorm-Linear-GELU-Linear, lee pulsos por canal y el instante del primer pulso; actor-crítico + Adam"
            : "Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam";
        return s;
    }
    if (name == "readout_reservoir" || name == "readout_plastic") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.readout = true;
        s.freeze_network = name == "readout_reservoir";
        s.description = s.freeze_network
            ? "Red de pulsos fija (reservorio) + capa de lectura entrenada sobre los pulsos de todas las neuronas"
            : "Red de pulsos que sigue aprendiendo (crédito enrutado a la acción leída) + capa de lectura entrenada";
        return s;
    }
    if (name == "readout_binned" || name == "readout_binned_delays") {
        ArchitectureSpec s = architecture_by_name("readout_plastic");
        s.name = name;
        s.readout_bins = 8;
        s.description = "Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana";
        if (name == "readout_binned_delays") {
            s.in_hidden = temporal_in();
            s.hidden_hidden = temporal_hidden();
            s.hidden_output = temporal_out();
            s.description += " + retardos 1-4 / 1-8 / 1-4";
        }
        return s;
    }
    if (name == "stab_entropy" || name == "stab_lrdecay" || name == "stab_netanneal" || name == "stab_all") {
        // Base: la mejor arquitectura del paso 2, con su configuración ajustada.
        ArchitectureSpec s = architecture_by_name("readout_binned_delays");
        s.name = name;
        s.readout_bins = 4;
        s.readout_lr = 0.01F;
        const bool all = name == "stab_all";
        if (all || name == "stab_entropy") s.readout_entropy = 0.01F;
        if (all || name == "stab_lrdecay") s.readout_lr_decay = 1000.0F;
        if (all || name == "stab_netanneal") s.network_anneal = 1000.0F;
        s.description = all ? "readout_binned_delays + entropía + tasa de lectura y plasticidad de red decrecientes"
                      : name == "stab_entropy" ? "readout_binned_delays + regularización de entropía en la lectura"
                      : name == "stab_lrdecay" ? "readout_binned_delays + tasa de lectura decreciente"
                                               : "readout_binned_delays + plasticidad de la red decreciente";
        return s;
    }
    if (name == "eprop_symmetric" || name == "eprop_random") {
        // Misma lectura y estabilización que stab_all con su configuración ajustada;
        // solo cambia la regla con la que aprende la red.
        ArchitectureSpec s = architecture_by_name("stab_all");
        s.name = name;
        s.readout_entropy = 0.03F;
        s.readout_lr_decay = 1000.0F;
        s.network_anneal = 1000.0F;
        s.network_rule = NetworkRule::Eprop;
        s.eprop_feedback = name == "eprop_symmetric" ? EpropFeedback::Symmetric : EpropFeedback::Random;
        s.description = name == "eprop_symmetric"
            ? "stab_all con la red aprendiendo por e-prop (señal por neurona con los pesos de la lectura)"
            : "stab_all con la red aprendiendo por e-prop (retroalimentación aleatoria fija)";
        return s;
    }
    if (name == "eprop_sup_symmetric" || name == "eprop_sup_random") {
        ArchitectureSpec s = architecture_by_name(name == "eprop_sup_symmetric" ? "eprop_symmetric" : "eprop_random");
        s.name = name;
        s.eprop_supervised = true;
        s.description = "e-prop con error exacto contra la acción correcta en la red (tareas de 2 acciones); lectura sin cambios";
        return s;
    }
    if (name == "baseline_noisytrain" || name == "binary_pulse_noisytrain") {
        ArchitectureSpec s = architecture_by_name(name == "baseline_noisytrain" ? "baseline" : "binary_pulse");
        s.name = name;
        s.train_noise.drop_prob = 0.2F;
        s.description += "; entrenado perdiendo el 20 % de los pulsos";
        return s;
    }
    if (name == "legacy_agent") {
        ArchitectureSpec s = baseline();
        s.name = name;
        s.description = "drhen::Agent original sin cambios (referencia de equivalencia)";
        s.legacy_agent = true;
        return s;
    }
    throw std::invalid_argument("Arquitectura desconocida: " + name);
}

std::unique_ptr<IBrain> make_brain(const ArchitectureSpec& spec, const AgentConfig& base,
                                   int n_inputs, int n_actions, std::uint64_t seed) {
    AgentConfig agent = base;
    agent.topology.n_inputs = n_inputs;
    agent.topology.n_actions = n_actions;
    agent.topology.delay_in_hid_min = spec.in_hidden.min;
    agent.topology.delay_in_hid_max = spec.in_hidden.max;
    agent.topology.delay_hid_hid_min = spec.hidden_hidden.min;
    agent.topology.delay_hid_hid_max = spec.hidden_hidden.max;
    agent.topology.delay_hid_out_min = spec.hidden_output.min;
    agent.topology.delay_hid_out_max = spec.hidden_output.max;
    agent.max_rate = spec.encoder.max_rate;
    if (spec.lr > 0.0F) agent.params.lr = spec.lr;
    if (spec.target_hz > 0.0F) {
        agent.params.target_hz_hidden = spec.target_hz;
        agent.params.target_hz_output = spec.target_hz;
    }
    if (spec.mlp) {
        MlpBrainConfig mlp;
        mlp.n_inputs = n_inputs;
        mlp.n_actions = n_actions;
        mlp.window_ticks = base.window_ticks;
        mlp.encoder = spec.encoder;
        mlp.features = spec.mlp_features;
        mlp.hidden = spec.mlp_hidden;
        mlp.learning_rate = spec.mlp_learning_rate;
        return std::make_unique<MlpBrain>(spec.name, mlp, seed);
    }
    if (spec.legacy_agent) {
        return std::make_unique<LegacyAgentBrain>(spec.name, agent, seed);
    }
    SpikingBrainConfig config;
    config.agent = agent;
    config.encoder = spec.encoder;
    config.decoder = spec.decoder;
    config.readout = spec.readout;
    config.freeze_network = spec.freeze_network;
    config.readout_lr = spec.readout_lr;
    config.readout_bins = spec.readout_bins;
    config.readout_entropy = spec.readout_entropy;
    config.readout_lr_decay = spec.readout_lr_decay;
    config.network_anneal = spec.network_anneal;
    config.network_rule = spec.network_rule;
    config.eprop_feedback = spec.eprop_feedback;
    config.eprop_lr = spec.eprop_lr;
    config.eprop_adam = spec.eprop_adam;
    config.eprop_supervised = spec.eprop_supervised;
    config.event_driven = spec.event_driven;
    return std::make_unique<SpikingBrain>(spec.name, config, seed);
}

void apply_overrides(ArchitectureSpec& spec, const std::string& assignments) {
    std::size_t start = 0;
    while (start < assignments.size()) {
        const std::size_t end = std::min(assignments.find(',', start), assignments.size());
        const std::string item = assignments.substr(start, end - start);
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("Ajuste sin '=': " + item);
        const std::string key = item.substr(0, eq);
        const float value = std::stof(item.substr(eq + 1));
        if (key == "lr") spec.lr = value;
        else if (key == "hz") spec.target_hz = value;
        else if (key == "readout_lr") spec.readout_lr = value;
        else if (key == "bins") spec.readout_bins = static_cast<int>(value);
        else if (key == "entropy") spec.readout_entropy = value;
        else if (key == "decay") spec.readout_lr_decay = value;
        else if (key == "anneal") spec.network_anneal = value;
        else if (key == "eprop_lr") spec.eprop_lr = value;
        else if (key == "eprop_adam") spec.eprop_adam = value != 0.0F;
        else if (key == "eprop_sup") spec.eprop_supervised = value != 0.0F;
        else if (key == "events") spec.event_driven = value != 0.0F;
        else if (key == "delays") {
            const bool on = value != 0.0F;
            spec.in_hidden = on ? temporal_in() : DelayRange{};
            spec.hidden_hidden = on ? temporal_hidden() : DelayRange{};
            spec.hidden_output = on ? temporal_out() : DelayRange{};
        }
        else if (key == "mlp_lr") spec.mlp_learning_rate = value;
        else if (key == "mlp_hidden") spec.mlp_hidden = static_cast<int>(value);
        else if (key == "train_drop") spec.train_noise.drop_prob = value;
        else throw std::invalid_argument("Clave de ajuste desconocida: " + key);
        start = end + 1;
    }
}

} // namespace drhen::lab
