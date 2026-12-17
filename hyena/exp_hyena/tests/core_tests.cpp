// Pruebas del núcleo: dinámica de neuronas, entrega de spikes, aprendizaje,
// estabilidad, determinismo y persistencia.
#include "check.hpp"
#include "drhen/agent.hpp"
#include "drhen/network.hpp"
#include "drhen/topology.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace drhen;

namespace {

void custom_type_integrate(NeuronDynamics& state, const NeuronTypeParameters&) noexcept {
    state.voltage = state.voltage * state.membrane_decay + state.input;
}
void custom_type_spike(NeuronDynamics&, const NeuronTypeParameters&) noexcept {}

Params plain_params() {
    Params p;
    p.normalize = 0;
    return p;
}

std::uint32_t total_spikes(const Network& net, std::uint32_t first, std::uint32_t last) {
    std::uint32_t sum = 0;
    for (std::uint32_t i = first; i < last; ++i) sum += net.spike_totals()[i];
    return sum;
}

// Cuenta spikes de una neurona objetivo alimentada por un input Poisson.
std::uint32_t driven_spikes(float rate, float weight, int ticks, std::uint64_t seed) {
    Network net(plain_params(), seed);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(in, out, weight, false);
    Rng source(seed + 1);
    std::vector<std::uint32_t> spikes;
    for (int t = 0; t < ticks; ++t) {
        spikes.clear();
        if (source.chance(rate)) spikes.push_back(in);
        net.tick(spikes);
    }
    return net.spike_totals()[out];
}

}  // namespace

// --- Dinámica -------------------------------------------------------------

TEST(el_adaptador_skill_lab_acepta_neuronas_evolutivas_y_tombstones) {
    Params params = plain_params();
    TopologySpec original;
    original.n_inputs = 8;
    original.n_hidden_e = 16;
    original.n_hidden_i = 4;
    original.n_actions = 4;
    original.group_size = 3;
    Network net = build_network(params, original, 91);
    const auto baseCount = net.neuron_count();

    // Simular neurogénesis: el nuevo Hidden-E se añade después de los puertos.
    const auto newborn = net.add_neuron(Role::Excitatory, Layer::Hidden, true, false,
                                        NeuronTypeId::ALIF);
    CHECK(newborn == baseCount);
    auto inferred = infer_skill_topology(net);
    CHECK(inferred.n_inputs == original.n_inputs);
    CHECK(inferred.n_hidden_e == original.n_hidden_e);
    CHECK(inferred.n_hidden_i == original.n_hidden_i);
    CHECK(inferred.group_size == original.group_size);
    CHECK(make_layout(inferred).total() == baseCount);

    // Un slot podado conserva rol/capa y UID: también debe ser compatible.
    EvolutionConfig evolution;
    evolution.min_hidden_excitatory = 8;
    evolution.neuron_min_age_ticks = 0;
    evolution.neuron_inactive_ticks = 0;
    net.set_evolution_config(evolution);
    CHECK(net.remove_neuron(newborn));
    inferred = infer_skill_topology(net);
    CHECK(inferred.n_hidden_e == original.n_hidden_e);
    CHECK(make_layout(inferred).total() == baseCount);

    const auto path = std::filesystem::temp_directory_path() / "drhen_skill_adapter_evolution.bin";
    net.save(path);
    const auto loaded = Network::load(path);
    std::filesystem::remove(path);
    const auto afterLoad = infer_skill_topology(loaded);
    CHECK(afterLoad.n_inputs == original.n_inputs);
    CHECK(afterLoad.n_hidden_e == original.n_hidden_e);
    CHECK(afterLoad.group_size == original.group_size);
}

TEST(el_adaptador_carga_modelos_reales_del_skill_lab_y_de_evolucion) {
    const std::filesystem::path root = DRHEN_SOURCE_DIR;
    const std::vector<std::filesystem::path> fixtures{
        root / "reports/model_a.bin",
        root / "reports/model_b.bin",
        root / "reports/growth_exploratory_smoke/model_A.bin",
        root / "reports/growth_exploratory_smoke/model_B.bin",
        root / "reports/growth_exploratory_smoke/model_C.bin",
        root / "reports/growth_exploratory_smoke/model_D.bin"
    };
    for (const auto& path : fixtures) {
        CHECK(std::filesystem::exists(path));
        auto network = Network::load(path);
        const auto topology = infer_skill_topology(network);
        CHECK(topology.n_inputs == 8);
        CHECK(topology.n_actions == 4);
        CHECK(topology.n_hidden_e == 120);
        CHECK(make_layout(topology).total() <= network.neuron_count());
        AgentConfig config;
        config.params = network.params();
        config.topology = topology;
        Agent adapter(config, std::move(network), 1234);
        const int action = adapter.act(std::vector<float>(8, 0.5F));
        CHECK(action >= 0 && action < 4);
    }
}

TEST(sin_entrada_no_hay_actividad_espontanea) {
    // El motor anterior disparaba a ~140 Hz sin recibir nada.
    Network net(plain_params(), 1);
    for (int i = 0; i < 50; ++i) net.add_neuron(Role::Excitatory, Layer::Hidden, true, false);
    for (int i = 0; i < 10; ++i) net.add_neuron(Role::Inhibitory, Layer::Hidden);
    for (int t = 0; t < 5000; ++t) net.tick({});
    CHECK(total_spikes(net, 0, 60) == 0);
    for (std::uint32_t i = 0; i < 60; ++i) CHECK_NEAR(net.potential(i), 0.0, 1e-6);
}

TEST(el_ruido_de_membrana_da_tasas_bajas) {
    Network net(plain_params(), 3);
    for (int i = 0; i < 40; ++i) net.add_neuron(Role::Excitatory, Layer::Output, false, true);
    for (int t = 0; t < 10000; ++t) net.tick({});
    const double hz = total_spikes(net, 0, 40) / 40.0 / 10.0;
    CHECK(hz < 10.0);
}

TEST(la_tasa_de_disparo_crece_con_la_entrada) {
    const auto low = driven_spikes(0.05F, 0.3F, 20000, 1);
    const auto mid = driven_spikes(0.20F, 0.3F, 20000, 1);
    const auto high = driven_spikes(0.50F, 0.3F, 20000, 1);
    CHECK(low < mid);
    CHECK(mid < high);
    CHECK(high > 0);
}

TEST(un_spike_llega_con_un_tick_de_retardo) {
    Network net(plain_params(), 1);
    const auto a = net.add_neuron(Role::Input, Layer::Input);
    const auto b = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(a, b, 1.0F, false);
    const std::uint32_t input[] = {a};
    net.tick(input);  // tick 1: a dispara
    CHECK(net.last_spikes().size() == 1);
    net.tick({});     // tick 2: b recibe y dispara
    CHECK(net.last_spikes().size() == 1 && net.last_spikes()[0] == b);
    net.tick({});
    CHECK(net.last_spikes().empty());
}

TEST(los_spikes_internos_se_propagan_sin_ayuda_del_host) {
    // El motor anterior solo leía el vector externo de entradas: una neurona
    // conectada a otra neurona nunca la afectaba.
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    std::uint32_t chain[4];
    for (auto& c : chain) c = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(in, chain[0], 1.0F, false);
    for (int i = 0; i < 3; ++i) net.add_synapse(chain[i], chain[i + 1], 1.0F, false);
    const std::uint32_t input[] = {in};
    net.tick(input);
    for (int i = 0; i < 4; ++i) {
        net.tick({});
        CHECK(net.last_spikes().size() == 1 && net.last_spikes()[0] == chain[i]);
    }
}

TEST(la_inhibicion_resta_potencial) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto inh = net.add_neuron(Role::Inhibitory, Layer::Hidden);
    const auto target = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(in, inh, 1.0F, false);
    net.add_synapse(inh, target, 0.5F, false);
    const std::uint32_t input[] = {in};
    net.tick(input);
    net.tick({});  // inh dispara
    net.tick({});  // target recibe -0.5
    CHECK_NEAR(net.potential(target), -0.5, 1e-5);
}

TEST(el_periodo_refractario_impide_disparar_de_nuevo) {
    Params p = plain_params();
    p.refractory = 5;
    Network net(p, 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(in, out, 1.0F, false);
    const std::uint32_t input[] = {in};
    for (int t = 0; t < 60; ++t) net.tick(input);  // entrada constante
    // Máximo: un spike cada (1 + refractario) ticks.
    CHECK(net.spike_totals()[out] <= 60U / 6U + 1U);
    CHECK(net.spike_totals()[out] >= 5U);
}

TEST(la_homeostasis_baja_la_tasa_bajo_excitacion_sostenida) {
    Params p = plain_params();
    p.tau_theta = 2000.0F;
    Network net(p, 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden, /*homeostasis=*/true, false);
    net.add_synapse(in, out, 0.5F, false);
    Rng source(2);
    std::vector<std::uint32_t> spikes;
    std::uint32_t first = 0;
    for (int t = 0; t < 20000; ++t) {
        spikes.clear();
        if (source.chance(0.3F)) spikes.push_back(in);
        net.tick(spikes);
        if (t == 4999) first = net.spike_totals()[out];
    }
    const std::uint32_t late = net.spike_totals()[out] - first;  // spikes en los ticks 5000..20000
    CHECK(first > 0);
    CHECK(net.threshold_offset(out) > 0.1F);
    // Tasa en el último tramo < tasa del primer tramo.
    CHECK(static_cast<double>(late) / 15000.0 < static_cast<double>(first) / 5000.0);
}

// --- Aprendizaje por refuerzo (tres factores) ---------------------------------

namespace {

struct Pairing {
    Network net;
    std::uint32_t pre, teacher, post;
    std::int64_t syn;
    Pairing() : net(plain_params(), 1) {
        pre = net.add_neuron(Role::Input, Layer::Input);
        teacher = net.add_neuron(Role::Input, Layer::Input);
        post = net.add_neuron(Role::Excitatory, Layer::Hidden);
        syn = net.add_synapse(pre, post, 0.1F, true);
        net.add_synapse(teacher, post, 1.0F, false);  // fuerza a post a disparar
    }
    void causal(int repeats) {  // pre -> post
        for (int r = 0; r < repeats; ++r) {
            const std::uint32_t p[] = {pre};
            const std::uint32_t t[] = {teacher};
            net.tick(p);
            net.tick(t);
            for (int i = 0; i < 30; ++i) net.tick({});
        }
    }
    void anticausal(int repeats) {  // post -> pre
        for (int r = 0; r < repeats; ++r) {
            const std::uint32_t p[] = {pre};
            const std::uint32_t t[] = {teacher};
            net.tick(t);
            net.tick({});  // post dispara aquí
            net.tick(p);
            for (int i = 0; i < 30; ++i) net.tick({});
        }
    }
    [[nodiscard]] float weight() const { return net.synapses()[static_cast<std::size_t>(syn)].weight; }
};

}  // namespace

TEST(el_credito_enrutado_solo_modula_la_salida_seleccionada) {
    Params prm = plain_params();
    prm.lr = 0.05F;
    Network net(prm, 17);
    const auto pre = net.add_neuron(Role::Input, Layer::Input);
    const auto teacher = net.add_neuron(Role::Input, Layer::Input);
    const auto selected = net.add_neuron(Role::Excitatory, Layer::Output);
    const auto other = net.add_neuron(Role::Excitatory, Layer::Output);
    const auto selected_syn = net.add_synapse(pre, selected, 0.1F, true);
    const auto other_syn = net.add_synapse(pre, other, 0.1F, true);
    net.add_synapse(teacher, selected, 1.0F, false);
    net.add_synapse(teacher, other, 1.0F, false);

    for (int r = 0; r < 10; ++r) {
        const std::uint32_t p[] = {pre};
        const std::uint32_t t[] = {teacher};
        net.tick(p);
        net.tick(t);
        for (int i = 0; i < 30; ++i) net.tick({});
    }
    const float before_selected = net.synapses()[static_cast<std::size_t>(selected_syn)].weight;
    const float before_other = net.synapses()[static_cast<std::size_t>(other_syn)].weight;
    std::vector<float> credit(net.neuron_count(), 0.0F);
    credit[selected] = 1.0F;
    net.apply_modulation(1.0F, credit, true);

    CHECK(net.synapses()[static_cast<std::size_t>(selected_syn)].weight > before_selected);
    CHECK_NEAR(net.synapses()[static_cast<std::size_t>(other_syn)].weight, before_other, 1e-9);
    CHECK_NEAR(net.synapses()[static_cast<std::size_t>(selected_syn)].elig, 0.0, 1e-9);
    CHECK_NEAR(net.synapses()[static_cast<std::size_t>(other_syn)].elig, 0.0, 1e-9);
}

TEST(el_vector_de_credito_debe_corresponder_a_las_neuronas) {
    Network net(plain_params(), 3);
    net.add_neuron(Role::Input, Layer::Input);
    std::vector<float> invalid(2, 1.0F);
    bool threw = false;
    try { net.apply_modulation(1.0F, invalid, true); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(sin_dopamina_los_pesos_no_cambian) {
    Pairing p;
    p.causal(20);
    const float w = p.weight();
    p.net.apply_modulation(0.0F);
    CHECK_NEAR(p.weight(), w, 1e-9);
    CHECK_NEAR(w, 0.1, 1e-6);
}

TEST(consumir_elegibilidad_no_impide_aplicar_la_recompensa_actual) {
    Pairing p;
    p.causal(10);
    const float before = p.weight();
    std::vector<float> no_filter;
    p.net.apply_modulation(1.0F, no_filter, true);
    CHECK(p.weight() > before);
    CHECK_NEAR(p.net.synapses()[static_cast<std::size_t>(p.syn)].elig, 0.0, 1e-9);
}

TEST(par_causal_mas_dopamina_positiva_refuerza) {
    Pairing p;
    p.causal(10);
    p.net.apply_modulation(+1.0F);
    CHECK(p.weight() > 0.1F);
}

TEST(par_causal_mas_dopamina_negativa_debilita) {
    Pairing p;
    p.causal(10);
    p.net.apply_modulation(-1.0F);
    CHECK(p.weight() < 0.1F);
}

TEST(par_anticausal_invierte_el_signo) {
    Pairing p;
    p.anticausal(10);
    p.net.apply_modulation(+1.0F);
    CHECK(p.weight() < 0.1F);
}

TEST(la_elegibilidad_caduca_con_el_tiempo) {
    Pairing p;
    p.causal(10);
    for (int i = 0; i < 1000; ++i) p.net.tick({});  // >> tau_elig
    p.net.apply_modulation(+1.0F);
    CHECK_NEAR(p.weight(), 0.1, 1e-4);
}

TEST(la_normalizacion_conserva_la_suma_de_pesos_entrantes) {
    Params prm;
    prm.normalize = 1;
    Network net(prm, 1);
    const auto a = net.add_neuron(Role::Input, Layer::Input);
    const auto b = net.add_neuron(Role::Input, Layer::Input);
    const auto c = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto teacher = net.add_neuron(Role::Input, Layer::Input);
    net.add_synapse(a, post, 0.2F, true);
    net.add_synapse(b, post, 0.2F, true);
    net.add_synapse(c, post, 0.2F, true);
    net.add_synapse(teacher, post, 1.0F, false);
    const double before = 0.6;
    for (int r = 0; r < 20; ++r) {
        const std::uint32_t p[] = {a};
        const std::uint32_t t[] = {teacher};
        net.tick(p);
        net.tick(t);
        for (int i = 0; i < 30; ++i) net.tick({});
        net.apply_modulation(+1.0F);
    }
    double sum = 0.0, wa = 0.0, wb = 0.0;
    for (const auto& s : net.synapses()) {
        if (s.plastic != 0) {
            sum += s.weight;
            if (s.pre == a) wa = s.weight;
            if (s.pre == b) wb = s.weight;
        }
    }
    CHECK_NEAR(sum, before, 1e-3);  // la suma se conserva...
    CHECK(wa > wb);                 // ...pero se reparte: gana la entrada que predice
}

// --- Estabilidad y consistencia -----------------------------------------------

TEST(los_pesos_siguen_acotados_y_sin_saturar_bajo_estres) {
    TopologySpec spec;
    Network net = build_network(Params{}, spec, 5);
    const Layout l = make_layout(spec);
    Rng rng(11);
    std::vector<std::uint32_t> spikes;
    for (int t = 0; t < 40000; ++t) {
        spikes.clear();
        for (std::uint32_t i = 0; i < l.n_inputs; ++i) {
            if (rng.chance(0.2F)) spikes.push_back(i);
        }
        net.tick(spikes);
        if (t % 40 == 39) net.apply_modulation(rng.uniform(-1.0F, 1.0F));
    }
    std::string why;
    CHECK(net.check_invariants(&why));
    const WeightStats ws = net.weight_stats();
    CHECK(ws.plastic_count > 1000);
    CHECK(ws.saturated_fraction < 0.5);  // la saturación masiva era el fallo del STDP anterior
    CHECK(ws.mean > 0.01 && ws.mean < 0.9);
}

TEST(altas_tasas_de_entrada_no_producen_nan) {
    TopologySpec spec;
    Network net = build_network(Params{}, spec, 9);
    std::vector<std::uint32_t> all(spec.n_inputs);
    for (int i = 0; i < spec.n_inputs; ++i) all[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    for (int t = 0; t < 5000; ++t) {
        net.tick(all);
        if (t % 10 == 0) net.apply_modulation(5.0F);
    }
    std::string why;
    CHECK(net.check_invariants(&why));
}

TEST(sinapsis_duplicadas_o_invalidas_se_rechazan) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto a = net.add_neuron(Role::Excitatory, Layer::Hidden);
    CHECK(net.add_synapse(in, a, 0.3F, false) >= 0);
    CHECK(net.add_synapse(in, a, 0.3F, false) == -1);   // duplicada
    CHECK(net.add_synapse(a, in, 0.3F, false) == -1);   // hacia una entrada
    CHECK(net.add_synapse(a, a, 0.3F, false) == -1);    // autoconexión
    CHECK(net.add_synapse(a, 99, 0.3F, false) == -1);   // fuera de rango
}

TEST(altas_y_bajas_de_sinapsis_mantienen_las_listas_consistentes) {
    Network net(plain_params(), 1);
    std::vector<std::uint32_t> ids;
    for (int i = 0; i < 30; ++i) ids.push_back(net.add_neuron(i < 5 ? Role::Input : Role::Excitatory, Layer::Hidden));
    Rng rng(4);
    std::vector<std::uint32_t> live;
    for (int step = 0; step < 4000; ++step) {
        if (live.empty() || rng.chance(0.6F)) {
            const auto id = net.add_synapse(rng.below(30), 5 + rng.below(25), 0.2F, rng.chance(0.5F));
            if (id >= 0) live.push_back(static_cast<std::uint32_t>(id));
        } else {
            const auto k = rng.below(static_cast<std::uint32_t>(live.size()));
            net.remove_synapse(live[k]);
            live[k] = live.back();
            live.pop_back();
        }
        if (step % 500 == 0) {
            std::string why;
            CHECK(net.check_invariants(&why));
        }
    }
    CHECK(net.synapse_count() == live.size());
    std::string why;
    CHECK(net.check_invariants(&why));
}

// --- Determinismo y persistencia ----------------------------------------------

namespace {

std::vector<std::uint32_t> run_random(Network& net, const Layout& l, std::uint64_t seed, int ticks) {
    Rng rng(seed);
    std::vector<std::uint32_t> spikes;
    for (int t = 0; t < ticks; ++t) {
        spikes.clear();
        for (std::uint32_t i = 0; i < l.n_inputs; ++i) {
            if (rng.chance(0.15F)) spikes.push_back(i);
        }
        net.tick(spikes);
        if (t % 40 == 39) net.apply_modulation(rng.uniform(-0.5F, 1.0F));
    }
    return std::vector<std::uint32_t>(net.spike_totals().begin(), net.spike_totals().end());
}

}  // namespace

TEST(misma_semilla_misma_historia_distinta_semilla_distinta) {
    TopologySpec spec;
    const Layout l = make_layout(spec);
    Network a = build_network(Params{}, spec, 21);
    Network b = build_network(Params{}, spec, 21);
    Network c = build_network(Params{}, spec, 22);
    const auto ra = run_random(a, l, 1, 3000);
    const auto rb = run_random(b, l, 1, 3000);
    const auto rc = run_random(c, l, 1, 3000);
    CHECK(ra == rb);
    CHECK(ra != rc);
}

TEST(guardar_y_cargar_conserva_el_estado_y_el_aprendizaje_continua_igual) {
    TopologySpec spec;
    const Layout l = make_layout(spec);
    Network a = build_network(Params{}, spec, 31);
    run_random(a, l, 5, 4000);
    const auto path = std::filesystem::temp_directory_path() / "drhen_test_brain.bin";
    a.save(path);
    Network b = Network::load(path);
    CHECK(b.synapse_count() == a.synapse_count());
    CHECK(b.now() == a.now());
    const auto ra = run_random(a, l, 6, 2000);  // misma continuación
    const auto rb = run_random(b, l, 6, 2000);
    CHECK(ra == rb);
    CHECK_NEAR(a.weight_stats().mean, b.weight_stats().mean, 1e-9);
    std::filesystem::remove(path);
}

TEST(un_archivo_danado_se_rechaza_sin_romper_nada) {
    TopologySpec spec;
    Network a = build_network(Params{}, spec, 41);
    const auto path = std::filesystem::temp_directory_path() / "drhen_test_bad.bin";
    a.save(path);

    // 1) truncado
    {
        std::ifstream in(path, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), {});
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
    }
    bool threw = false;
    try { (void)Network::load(path); } catch (const std::exception&) { threw = true; }
    CHECK(threw);

    // 2) magia incorrecta
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "NOPE and some more bytes";
    }
    threw = false;
    try { (void)Network::load(path); } catch (const std::exception&) { threw = true; }
    CHECK(threw);

    // 3) archivo inexistente
    threw = false;
    try { (void)Network::load(path.string() + ".missing"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    std::filesystem::remove(path);
}

// --- Autocalibración y estructura ---------------------------------------------

TEST(el_controlador_de_tasa_lleva_la_neurona_a_su_objetivo) {
    Params p = plain_params();
    p.homeo_mode = 1;
    p.target_hz_hidden = 5.0F;
    // Esta excitación extrema (potencial medio ~4.8) necesita un techo de umbral
    // mayor que el del aprendizaje (theta_max = 3, que rinde mejor en el agente).
    p.theta_max = 6.0F;
    Network net(p, 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden, /*homeostasis=*/true, false);
    net.add_synapse(in, out, 0.6F, false);
    Rng source(3);
    std::vector<std::uint32_t> spikes;
    std::uint32_t mark = 0;
    for (int t = 0; t < 150000; ++t) {
        spikes.clear();
        if (source.chance(0.4F)) spikes.push_back(in);  // excitación muy fuerte
        net.tick(spikes);
        if (t == 129999) mark = net.spike_totals()[out];
    }
    const double hz = (net.spike_totals()[out] - mark) / 20.0;  // últimos 20 000 ticks = 20 s
    CHECK(hz > 2.0 && hz < 10.0);  // sin control, esta neurona dispararía a >100 Hz
}

TEST(el_controlador_despierta_neuronas_con_poca_entrada) {
    Params p = plain_params();
    p.homeo_mode = 1;
    p.target_hz_hidden = 5.0F;
    Network net(p, 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden, true, false);
    net.add_synapse(in, out, 0.08F, false);  // entrada demasiado débil para llegar al umbral
    Rng source(4);
    std::vector<std::uint32_t> spikes;
    for (int t = 0; t < 100000; ++t) {
        spikes.clear();
        if (source.chance(0.25F)) spikes.push_back(in);
        net.tick(spikes);
    }
    CHECK(net.threshold_offset(out) < 0.0F);   // bajó el umbral
    CHECK(net.spike_totals()[out] > 0U);       // y la neurona participa
}

TEST(la_plasticidad_estructural_mantiene_consistencia_y_se_guarda) {
    TopologySpec spec;
    Params prm;
    prm.structural = 1;
    Network net = build_network(prm, spec, 17);
    const Layout l = make_layout(spec);
    Rng rng(9);
    std::vector<std::uint32_t> spikes;
    for (int step = 0; step < 4000; ++step) {
        for (int t = 0; t < 40; ++t) {
            spikes.clear();
            for (std::uint32_t i = 0; i < l.n_inputs; ++i) {
                if (rng.chance(0.15F)) spikes.push_back(i);
            }
            net.tick(spikes);
        }
        const float d = rng.uniform(-1.0F, 1.5F);
        net.apply_modulation(d);
        net.structural_step(d);
    }
    std::string why;
    CHECK(net.check_invariants(&why));
    CHECK(net.grown_total() > 0);

    const auto path = std::filesystem::temp_directory_path() / "drhen_test_struct.bin";
    net.save(path);
    Network loaded = Network::load(path);
    CHECK(loaded.synapse_count() == net.synapse_count());
    CHECK(loaded.check_invariants(&why));
    for (const auto& s : loaded.synapses()) {
        if (s.alive != 0) CHECK(s.peak >= s.weight - 1e-6F);  // la memoria de consolidación persiste
    }
    std::filesystem::remove(path);
}

TEST(la_poda_respeta_el_minimo_de_entradas_y_las_conexiones_consolidadas) {
    Params prm;
    prm.structural = 1;
    prm.normalize = 0;
    prm.prune_after = 3;
    prm.min_in = 2;
    Network net(prm, 1);
    const auto in0 = net.add_neuron(Role::Input, Layer::Input);
    const auto in1 = net.add_neuron(Role::Input, Layer::Input);
    const auto in2 = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto weak_a = net.add_synapse(in0, post, 0.001F, true);
    const auto weak_b = net.add_synapse(in1, post, 0.001F, true);
    const auto strong_then_weak = net.add_synapse(in2, post, 0.9F, true);  // alcanzó un peso alto
    for (int i = 0; i < 10; ++i) net.structural_step(0.0F);
    // La consolidada nunca se poda aunque se debilite...
    CHECK(net.synapses()[static_cast<std::size_t>(strong_then_weak)].alive == 1);
    // ...y como máximo se poda hasta dejar `min_in` entradas.
    CHECK(net.incoming(post).size() >= 2);
    (void)weak_a;
    (void)weak_b;
}


TEST(el_modo_2_regula_a_la_misma_tasa_con_entrada_debil_o_fuerte) {
    // Propuesta de Gemini (controlador proporcional sobre la tasa estimada):
    // con excitación 4 veces distinta la neurona converge a ~5 Hz en ambos casos.
    for (const float p_in : {0.1F, 0.4F}) {
        Params p = plain_params();
        p.homeo_mode = 2;
        p.rate_target = 0.005F;
        Network net(p, 1);
        const auto in = net.add_neuron(Role::Input, Layer::Input);
        const auto out = net.add_neuron(Role::Excitatory, Layer::Hidden, /*homeostasis=*/true, false);
        net.add_synapse(in, out, 0.3F, false);
        Rng source(3);
        std::vector<std::uint32_t> spikes;
        std::uint32_t mark = 0;
        for (int t = 0; t < 150000; ++t) {
            spikes.clear();
            if (source.chance(p_in)) spikes.push_back(in);
            net.tick(spikes);
            if (t == 129999) mark = net.spike_totals()[out];
        }
        const double hz = (net.spike_totals()[out] - mark) / 20.0;
        CHECK(hz > 3.5 && hz < 6.5);
    }
}

TEST(la_tasa_objetivo_por_defecto_es_5_hz) {
    // Valor medido (40 semillas); 2-3 Hz dejaba la decisión en ~1 spike por ventana.
    Params p;
    CHECK_NEAR(p.target_hz_hidden, 5.0, 1e-6);
    CHECK_NEAR(p.target_hz_output, 5.0, 1e-6);
}



TEST(el_registro_admite_tipos_neuronales_extensionables) {
    const auto custom = static_cast<NeuronTypeId>(77);
    NeuronTypeDescriptor descriptor{custom, "TEST_LIF", false,
        &custom_type_integrate, &custom_type_spike, {}};
    CHECK(NeuronTypeRegistry::register_type(std::move(descriptor)));
    CHECK(NeuronTypeRegistry::supports(77));
    CHECK(NeuronTypeRegistry::find(custom) != nullptr);
    CHECK(NeuronTypeRegistry::defaults(custom).tau_adaptation > 0.0F);
    Network net(plain_params(), 13);
    const auto id = net.add_neuron(Role::Excitatory, Layer::Hidden, false, false, custom);
    CHECK(net.neuron_type(id) == custom);
    net.tick({});
    CHECK(net.check_invariants());
}

TEST(registro_de_tipos_y_estado_alif_se_conservan_en_drhn_v6) {
    CHECK(NeuronTypeRegistry::supports(static_cast<std::uint16_t>(NeuronTypeId::LIF)));
    CHECK(NeuronTypeRegistry::supports(static_cast<std::uint16_t>(NeuronTypeId::ALIF)));
    Network net(plain_params(), 31);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    NeuronTypeParameters alif;
    alif.tau_adaptation = 100.0F;
    alif.beta = 0.4F;
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden, false, false,
                                     NeuronTypeId::ALIF, alif);
    CHECK(net.add_synapse(in, post, 1.0F, false) >= 0);
    std::vector<std::uint32_t> spikes{in};
    net.tick(spikes);
    spikes.clear();
    net.tick(spikes);
    CHECK(net.neuron_type(post) == NeuronTypeId::ALIF);
    CHECK(net.adaptation(post) > 0.0F);
    const float adaptation_after_spike = net.adaptation(post);
    for (int tick = 0; tick < 20; ++tick) net.tick(spikes);
    CHECK(net.adaptation(post) < adaptation_after_spike);
    const auto path = std::filesystem::temp_directory_path() / "drhen_test_alif_v6.bin";
    net.save(path);
    Network loaded = Network::load(path);
    CHECK(loaded.neuron_type(post) == NeuronTypeId::ALIF);
    CHECK(loaded.neuron_uid(post) == net.neuron_uid(post));
    CHECK(loaded.adaptation(post) > 0.0F);
    std::string why;
    CHECK(loaded.check_invariants(&why));
    std::filesystem::remove(path);
}

TEST(el_evaluador_g_requiere_ventanas_consecutivas_y_estancamiento) {
    Network net(plain_params(), 4);
    EvolutionConfig config;
    config.policy = static_cast<std::uint32_t>(GrowSynapses | Neurogenesis);
    config.g_threshold = 0.50F;
    config.required_consecutive = 2;
    config.evaluation_window = 2;
    config.minimum_plasticity_delta = 1000.0F;
    net.set_evolution_config(config);
    for (int i = 0; i < 2; ++i) net.record_episode_result(false);
    CHECK(!net.structural_metrics().growth_authorized);
    for (int i = 0; i < 4; ++i) net.record_episode_result(false);
    CHECK(net.structural_metrics().g >= config.g_threshold);
    CHECK(net.structural_metrics().consecutive_high_g >= 2);
    CHECK(net.structural_metrics().plasticity_stalled);
    CHECK(net.structural_metrics().growth_authorized);
}





TEST(la_sinaptogenesis_v6_crea_conexiones_correlacionadas_con_presupuesto) {
    Params params = plain_params();
    params.v_th = 0.1F;
    Network net(params, 321);
    const auto input = net.add_neuron(Role::Input, Layer::Input);
    const auto h1 = net.add_neuron(Role::Excitatory, Layer::Hidden, false, false);
    const auto h2 = net.add_neuron(Role::Excitatory, Layer::Hidden, false, false);
    net.add_synapse(input, h1, 2.0F, false);
    net.add_synapse(input, h2, 2.0F, false);
    EvolutionConfig config;
    config.policy = GrowSynapses;
    config.structural_interval_ticks = 1;
    config.require_gating = false;
    config.correlation_threshold = 2.0F;
    config.max_new_synapses_per_event = 4;
    net.set_evolution_config(config);
    std::vector<std::uint32_t> external{input};
    for (int tick = 0; tick < 10; ++tick) net.tick(external);
    const auto before = net.synapse_count();
    net.apply_modulation(0.0F);
    CHECK(net.synapse_count() > before);
    CHECK(net.grown_total() > 0);
    CHECK(net.synapses().size() <= 4U);
    CHECK(net.check_invariants());
}

TEST(la_neurogenesis_v6_crea_alif_oculta_con_enlaces_de_coactividad) {
    Params params = plain_params();
    params.v_th = 0.1F;
    Network net(params, 654);
    const auto input = net.add_neuron(Role::Input, Layer::Input);
    for (int i = 0; i < 4; ++i) {
        const auto hidden = net.add_neuron(Role::Excitatory, Layer::Hidden, false, false);
        net.add_synapse(input, hidden, 2.0F, false);
    }
    EvolutionConfig config;
    config.policy = Neurogenesis;
    config.structural_interval_ticks = 1;
    config.require_gating = false;
    config.correlation_threshold = 2.0F;
    config.max_new_neurons_per_event = 1;
    config.max_new_synapses_per_event = 12;
    net.set_evolution_config(config);
    std::vector<std::uint32_t> external{input};
    for (int tick = 0; tick < 10; ++tick) net.tick(external);
    const auto before = net.neuron_count();
    net.apply_modulation(0.0F);
    CHECK(net.neuron_count() == before + 1U);
    CHECK(net.neurogenesis_total() == 1U);
    CHECK(net.neuron_type(static_cast<std::uint32_t>(before)) == NeuronTypeId::ALIF);
    CHECK(net.neuron_alive(static_cast<std::uint32_t>(before)));
    CHECK(net.incoming(static_cast<std::uint32_t>(before)).size() +
          net.outgoing(static_cast<std::uint32_t>(before)).size() >= 2U);
    CHECK(net.check_invariants());
}

TEST(la_poda_v6_respeta_fanin_minimo_y_conserva_conexiones_io) {
    Params params = plain_params();
    params.w_max = 1.0F;
    params.prune_below = 0.1F;
    params.consolidate_above = 0.8F;
    params.prune_after = 1;
    params.min_in = 1;
    Network net(params, 777);
    const auto in1 = net.add_neuron(Role::Input, Layer::Input);
    const auto in2 = net.add_neuron(Role::Input, Layer::Input);
    const auto hidden = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto output = net.add_neuron(Role::Excitatory, Layer::Output);
    net.add_synapse(in1, hidden, 0.01F, true);
    net.add_synapse(in2, hidden, 0.5F, true);
    net.add_synapse(in1, output, 0.01F, true); // atajo I/O protegido
    EvolutionConfig config;
    config.policy = PruneSynapses;
    config.structural_interval_ticks = 1;
    config.neuron_min_age_ticks = 0;
    config.neuron_inactive_ticks = 0;
    net.set_evolution_config(config);
    net.tick({});
    net.apply_modulation(0.0F);
    CHECK(net.incoming(hidden).size() == 1U);
    CHECK(net.incoming(output).size() == 1U);
    CHECK(net.synapse_count() == 2U);
    CHECK(net.check_invariants());
}

TEST(la_poda_neuronal_v6_conserva_el_minimo_de_poblacion_oculta) {
    Network net(plain_params(), 888);
    net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_neuron(Role::Excitatory, Layer::Hidden);
    EvolutionConfig config;
    config.policy = PruneNeurons;
    config.structural_interval_ticks = 1;
    config.min_hidden_excitatory = 1;
    config.neuron_min_age_ticks = 0;
    config.neuron_inactive_ticks = 1;
    net.set_evolution_config(config);
    net.tick({});
    net.apply_modulation(0.0F);
    CHECK(net.active_neuron_count() == 1U);
    CHECK(net.neuron_count() == 2U); // UID/slots históricos no se reutilizan
    CHECK(net.check_invariants());
}

TEST(el_motor_estructural_se_ejecuta_al_modular_dopamina) {
    Params params = plain_params();
    params.structural = 1;
    params.v_th = 0.1F;
    params.v_min = -100000.0F;
    params.noise_sigma = 100000.0F;
    params.grow_prob = 1.0F;
    params.grow_trials = 64;
    params.grow_min_pre = 0.0F;
    params.grow_min_post = 0.0F;
    params.max_in = 64;
    Network net(params, 123);
    net.add_neuron(Role::Excitatory, Layer::Hidden, false, true);
    net.add_neuron(Role::Excitatory, Layer::Hidden, false, true);
    for (int tick = 0; tick < 48; ++tick) net.tick({});
    CHECK(net.spike_totals()[0] + net.spike_totals()[1] > 0);
    net.apply_modulation(1.0F);
    CHECK(net.grown_total() > 0);
    CHECK(net.synapse_count() > 0);
}

TEST(al_seleccionar_politica_v6_se_desactiva_el_interruptor_estructural_legacy) {
    Params params = plain_params();
    params.structural = 1;
    Network net(params, 7);
    EvolutionConfig config;
    config.policy = StructuralNone;
    net.set_evolution_config(config);
    CHECK(net.params().structural == 0);
}

TEST(topologia_inicial_permita_seleccionar_tipo_alif_por_capa) {
    Params params = plain_params();
    TopologySpec spec;
    spec.n_inputs = 2;
    spec.n_hidden_e = 3;
    spec.n_hidden_i = 0;
    spec.n_actions = 1;
    spec.group_size = 1;
    spec.winner_take_all = false;
    spec.hidden_excitatory_type = NeuronTypeId::ALIF;
    spec.hidden_excitatory_parameters.beta = 0.12F;
    const Network net = build_network(params, spec, 99);
    const auto layout = make_layout(spec);
    CHECK(net.neuron_type(layout.first_hidden_e) == NeuronTypeId::ALIF);
    CHECK(net.neuron_type(layout.first_hidden_e + 2) == NeuronTypeId::ALIF);
    CHECK(net.neuron_type(layout.first_output) == NeuronTypeId::LIF);
}

TEST(el_perfilador_de_memoria_desglosa_capacidades_de_network) {
    Params params = plain_params();
    Network net(params, 1234);
    const auto a = net.add_neuron(Role::Input, Layer::Input);
    const auto b = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(a, b, 0.25F, true);
    const auto m = net.memory_breakdown();
    const auto sum = m.neuron_storage_bytes + m.synapse_storage_bytes + m.adjacency_storage_bytes +
                     m.structural_history_bytes + m.plasticity_auxiliary_bytes + m.rng_and_parameters_bytes;
    CHECK(m.total_reserved_bytes == sum);
    CHECK(m.neuron_storage_bytes > 0);
    CHECK(m.synapse_storage_bytes > 0);
    CHECK(m.adjacency_storage_bytes > 0);
}

TEST(un_cerebro_drhn_v5_real_se_migra_a_v7_y_sigue_abriendo) {
#ifdef DRHEN_SOURCE_DIR
    const auto legacy = std::filesystem::path(DRHEN_SOURCE_DIR) / "reports" / "model_a.bin";
    CHECK(std::filesystem::exists(legacy));
    Network migrated = Network::load(legacy);
    CHECK(migrated.neuron_count() > 0);
    CHECK(migrated.neuron_type(0) == NeuronTypeId::LIF);
    const auto converted = std::filesystem::temp_directory_path() / "drhen_test_v5_to_v7.bin";
    migrated.save(converted);
    std::ifstream in(converted, std::ios::binary);
    char magic[4]{}; std::uint32_t version = 0;
    in.read(magic, 4); in.read(reinterpret_cast<char*>(&version), sizeof(version));
    CHECK(std::string(magic, 4) == "DRHN");
    CHECK(version == 7U);
    in.close();
    Network roundtrip = Network::load(converted);
    CHECK(roundtrip.neuron_count() == migrated.neuron_count());
    CHECK(roundtrip.synapse_count() == migrated.synapse_count());
    CHECK(roundtrip.params().structural == migrated.params().structural);
    std::string why;
    CHECK(roundtrip.check_invariants(&why));
    std::filesystem::remove(converted);
#endif
}

int main() { return check::run_all(); }
