// Pruebas de DRHN v7: retardos sinápticos, compartimentos reservados,
// STDP referida al momento de llegada y persistencia de spikes en tránsito.
#include "check.hpp"
#include "drhen/agent.hpp"
#include "drhen/network.hpp"
#include "drhen/skill_world.hpp"
#include "drhen/topology.hpp"

#include <filesystem>
#include <fstream>
#include <vector>

using namespace drhen;

namespace {

Params plain_params() {
    Params p;
    p.normalize = 0;
    return p;
}

std::uint32_t read_version(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4]{};
    std::uint32_t version = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    return version;
}

bool spiked(const Network& net, std::uint32_t id) {
    for (const auto s : net.last_spikes()) {
        if (s == id) return true;
    }
    return false;
}

// Tick en el que dispara `post` tras un único spike de entrada en el tick 1.
std::int64_t first_spike_tick(std::uint8_t delay) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    CHECK(net.add_synapse(in, post, 1.0F, false, delay) >= 0);
    const std::uint32_t fire[] = {in};
    for (int t = 1; t <= 300; ++t) {
        if (t == 1) net.tick(fire);
        else net.tick({});
        if (spiked(net, post)) return static_cast<std::int64_t>(net.now());
    }
    return -1;
}

// Detector de coincidencia: A llega con retardo 5 y B con retardo 1. Cada
// entrada sola no alcanza el umbral; juntas sí. Devuelve si `post` disparó.
bool coincidence_fires(int a_tick, int b_tick) {
    Params p = plain_params();
    p.tau_m = 2.0F;  // membrana rápida: solo cuenta la llegada casi simultánea
    Network net(p, 3);
    const auto a = net.add_neuron(Role::Input, Layer::Input);
    const auto b = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    net.add_synapse(a, post, 0.55F, false, 5);
    net.add_synapse(b, post, 0.55F, false, 1);
    bool fired = false;
    for (int t = 1; t <= 40; ++t) {
        std::vector<std::uint32_t> inputs;
        if (t == a_tick) inputs.push_back(a);
        if (t == b_tick) inputs.push_back(b);
        net.tick(inputs);
        fired = fired || spiked(net, post);
    }
    return fired;
}

// pre -> post plástica con retardo `delay`; un input fuerte hace disparar a post
// 5 ticks después del spike pre. Devuelve la elegibilidad resultante.
float eligibility_after_pair(std::uint8_t delay, bool plasticity) {
    Network net(plain_params(), 5);
    const auto pre = net.add_neuron(Role::Input, Layer::Input);
    const auto driver = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto sid = net.add_synapse(pre, post, 0.05F, true, delay);
    net.add_synapse(driver, post, 1.0F, false);
    CHECK(sid >= 0);
    for (int t = 1; t <= 30; ++t) {
        std::vector<std::uint32_t> inputs;
        if (t == 2) inputs.push_back(pre);
        if (t == 6) inputs.push_back(driver);  // post dispara en t = 7
        net.tick(inputs, plasticity);
    }
    return net.synapses()[static_cast<std::size_t>(sid)].elig;
}

// Red pequeña con retardos heterogéneos y aprendizaje activo.
Network delayed_network(std::uint64_t seed) {
    TopologySpec spec;
    spec.n_hidden_e = 30;
    spec.n_hidden_i = 8;
    spec.delay_in_hid_min = 1; spec.delay_in_hid_max = 6;
    spec.delay_hid_hid_min = 2; spec.delay_hid_hid_max = 20;
    spec.delay_hid_out_min = 1; spec.delay_hid_out_max = 4;
    return build_network(Params{}, spec, seed);
}

void drive(Network& net, Rng& source, int ticks, std::vector<std::uint32_t>* trace) {
    for (int t = 0; t < ticks; ++t) {
        std::vector<std::uint32_t> inputs;
        for (std::uint32_t i = 0; i < 8; ++i) {
            if (source.chance(0.25F)) inputs.push_back(i);
        }
        net.tick(inputs, true);
        if (trace != nullptr) {
            for (const auto id : net.last_spikes()) trace->push_back(id);
            trace->push_back(0xFFFFFFFFU);
        }
        if (t % 40 == 39) net.apply_modulation(source.chance(0.5F) ? 1.0F : -0.5F);
    }
}

} // namespace

TEST(el_retardo_por_defecto_es_1_y_no_agenda_eventos) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto sid = net.add_synapse(in, post, 0.5F, true);
    CHECK(sid >= 0);
    CHECK(net.synapses()[static_cast<std::size_t>(sid)].delay == 1);
    CHECK(net.synapses()[static_cast<std::size_t>(sid)].compartment == kSomaCompartment);
    const std::uint32_t fire[] = {in};
    net.tick(fire);
    CHECK(net.pending_delayed_spikes() == 0);
    CHECK(net.max_synaptic_delay() == 1);
}

TEST(el_spike_llega_a_la_membrana_exactamente_delay_ticks_despues) {
    for (const std::uint8_t d : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{5},
                                 std::uint8_t{40}, std::uint8_t{255}}) {
        CHECK(first_spike_tick(d) == 1 + static_cast<std::int64_t>(d));
    }
}

TEST(una_neurona_con_retardos_detecta_el_orden_temporal_de_dos_entradas) {
    // A en t=3 (retardo 5) y B en t=7 (retardo 1) llegan juntas en t=8.
    CHECK(coincidence_fires(3, 7));
    // Mismo par en orden inverso o simultáneo: llegan separadas y no dispara.
    CHECK(!coincidence_fires(7, 3));
    CHECK(!coincidence_fires(5, 5));
    // Cada entrada sola tampoco basta.
    CHECK(!coincidence_fires(3, -1));
    CHECK(!coincidence_fires(-1, 7));
}

TEST(stdp_compara_el_spike_post_con_la_llegada_no_con_la_emision) {
    // Retardo 1: pre llega en t=3, post dispara en t=7 -> causal (potenciación).
    CHECK(eligibility_after_pair(1, true) > 0.0F);
    // Retardo 10: pre llega en t=12, después del spike post -> depresión.
    CHECK(eligibility_after_pair(10, true) < 0.0F);
    // Evaluación congelada: la entrega ocurre, pero no se crean trazas.
    CHECK(eligibility_after_pair(10, false) == 0.0F);
}

TEST(retardo_cero_y_compartimentos_dendriticos_se_rechazan) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    CHECK(net.add_synapse(in, post, 0.5F, true, 0) == -1);
    CHECK(net.add_synapse(in, post, 0.5F, true, 1, 1) == -1);
    CHECK(net.synapse_count() == 0);
}

TEST(cambiar_el_retardo_conserva_los_spikes_ya_emitidos) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto sid = static_cast<std::uint32_t>(net.add_synapse(in, post, 1.0F, false, 10));
    const std::uint32_t fire[] = {in};
    net.tick(fire);                       // emitido en t=1, llega en t=11
    CHECK(net.set_synapse_delay(sid, 3)); // los nuevos spikes llegarán con 3
    CHECK(!net.set_synapse_delay(sid, 0));
    std::int64_t arrival = -1;
    for (int t = 2; t <= 20 && arrival < 0; ++t) {
        net.tick({});
        if (spiked(net, post)) arrival = static_cast<std::int64_t>(net.now());
    }
    CHECK(arrival == 11);
}

TEST(una_sinapsis_podada_descarta_sus_spikes_en_transito_aunque_se_reutilice_su_id) {
    Network net(plain_params(), 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto other = net.add_neuron(Role::Input, Layer::Input);
    const auto sid = net.add_synapse(in, post, 1.0F, false, 8);
    const std::uint32_t fire[] = {in};
    net.tick(fire);
    CHECK(net.pending_delayed_spikes() == 1);
    net.remove_synapse(static_cast<std::uint32_t>(sid));
    const auto reused = net.add_synapse(other, post, 1.0F, false, 8);
    CHECK(reused == sid);  // la lista libre reutiliza el id
    bool fired = false;
    for (int t = 0; t < 20; ++t) {
        net.tick({});
        fired = fired || spiked(net, post);
    }
    CHECK(!fired);
    CHECK(net.pending_delayed_spikes() == 0);
    std::string why;
    CHECK(net.check_invariants(&why));
}

TEST(guardar_y_cargar_v7_con_spikes_en_transito_continua_identico) {
    Network original = delayed_network(42);
    Rng warmup(7);
    drive(original, warmup, 500, nullptr);
    // Podar algunas sinapsis para que el guardado tenga que compactar ids.
    std::uint32_t removed = 0;
    for (std::uint32_t sid = 0; sid < original.synapses().size() && removed < 15; sid += 7) {
        if (original.synapses()[sid].alive != 0 && original.synapses()[sid].protected_io == 0) {
            original.remove_synapse(sid);
            ++removed;
        }
    }
    drive(original, warmup, 3, nullptr);
    CHECK(original.pending_delayed_spikes() > 0);

    const auto path = std::filesystem::temp_directory_path() / "drhen_test_v7_pending.bin";
    original.save(path);
    CHECK(read_version(path) == 7U);
    Network loaded = Network::load(path);
    std::filesystem::remove(path);
    std::string why;
    CHECK(loaded.check_invariants(&why));
    CHECK(loaded.synapse_count() == original.synapse_count());
    CHECK(loaded.max_synaptic_delay() == original.max_synaptic_delay());

    Rng a(99), b(99);
    std::vector<std::uint32_t> trace_original, trace_loaded;
    drive(original, a, 400, &trace_original);
    drive(loaded, b, 400, &trace_loaded);
    CHECK(trace_original == trace_loaded);

    // Mismos pesos al final (comparando en orden de sinapsis vivas).
    std::vector<float> w_original, w_loaded;
    for (const auto& s : original.synapses()) if (s.alive != 0) w_original.push_back(s.weight);
    for (const auto& s : loaded.synapses()) if (s.alive != 0) w_loaded.push_back(s.weight);
    CHECK(w_original == w_loaded);
}

TEST(cerebros_v5_y_v6_reales_se_cargan_con_retardo_1_y_se_guardan_como_v7) {
#ifdef DRHEN_SOURCE_DIR
    const std::filesystem::path root(DRHEN_SOURCE_DIR);
    for (const char* name : {"reports/model_a.bin", "reports/growth_exploratory_smoke/model_D.bin"}) {
        const auto source = root / name;
        CHECK(std::filesystem::exists(source));
        const std::uint32_t version = read_version(source);
        CHECK(version == 5U || version == 6U);
        Network net = Network::load(source);
        CHECK(net.max_synaptic_delay() == 1);
        CHECK(net.pending_delayed_spikes() == 0);
        const auto converted = std::filesystem::temp_directory_path() / "drhen_test_legacy_to_v7.bin";
        net.save(converted);
        CHECK(read_version(converted) == 7U);
        Network again = Network::load(converted);
        std::filesystem::remove(converted);
        CHECK(again.neuron_count() == net.neuron_count());
        CHECK(again.synapse_count() == net.synapse_count());
        std::string why;
        CHECK(again.check_invariants(&why));
    }
#endif
}

TEST(el_rango_de_retardos_de_la_topologia_no_altera_el_cableado) {
    TopologySpec plain;
    plain.n_hidden_e = 40;
    plain.n_hidden_i = 10;
    TopologySpec delayed = plain;
    delayed.delay_hid_hid_min = 2;
    delayed.delay_hid_hid_max = 12;
    const Network a = build_network(Params{}, plain, 17);
    const Network b = build_network(Params{}, delayed, 17);
    CHECK(a.synapses().size() == b.synapses().size());
    bool some_delayed = false;
    for (std::size_t i = 0; i < a.synapses().size(); ++i) {
        const auto& sa = a.synapses()[i];
        const auto& sb = b.synapses()[i];
        CHECK(sa.pre == sb.pre && sa.post == sb.post && sa.weight == sb.weight);
        CHECK(sa.delay == 1);
        const bool hid_hid = a.layer(sa.pre) == Layer::Hidden && a.layer(sa.post) == Layer::Hidden &&
                             a.role(sa.pre) == Role::Excitatory && a.role(sa.post) == Role::Excitatory;
        if (hid_hid) {
            CHECK(sb.delay >= 2 && sb.delay <= 12);
            some_delayed = some_delayed || sb.delay > 2;
        } else {
            CHECK(sb.delay == 1);
        }
    }
    CHECK(some_delayed);

    TopologySpec invalid = plain;
    invalid.delay_in_hid_min = 5;
    invalid.delay_in_hid_max = 2;
    bool threw = false;
    try { (void)build_network(Params{}, invalid, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(un_agente_con_retardos_heterogeneos_entrena_sin_romper_invariantes) {
    AgentConfig cfg;
    cfg.topology.n_hidden_e = 60;
    cfg.topology.n_hidden_i = 15;
    cfg.topology.delay_in_hid_max = 4;
    cfg.topology.delay_hid_hid_min = 2;
    cfg.topology.delay_hid_hid_max = 15;
    cfg.topology.delay_hid_out_max = 3;
    Agent agent(cfg, 11);
    SkillWorld world(SkillTask::Navigate, {}, 3);
    for (int episode = 0; episode < 30; ++episode) {
        world.reset();
        bool done = false;
        while (!done) {
            const auto result = world.step(agent.act(world.observe()));
            agent.reward(result.reward);
            done = result.done;
            if (done) agent.network().record_episode_result(result.success);
        }
        std::string why;
        CHECK(agent.network().check_invariants(&why));
    }
    CHECK(agent.network().max_synaptic_delay() > 1);
}

int main() { return check::run_all(); }
