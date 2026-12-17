// Pruebas estadísticas de aprendizaje (más lentas). Son deterministas por
// semilla; los umbrales dejan margen frente al azar (~18 % de éxito).
#include "check.hpp"
#include "drhen/agent.hpp"
#include "drhen/gridworld.hpp"

#include <filesystem>
#include <vector>

using namespace drhen;

namespace {

AgentConfig legacy_config() {
    AgentConfig cfg;
    cfg.action_specific_credit = false;
    return cfg;
}

struct Tally {
    int episodes = 0, good = 0;
    [[nodiscard]] double rate() const { return episodes == 0 ? 0.0 : static_cast<double>(good) / episodes; }
};

// Juega episodios; devuelve el éxito de los últimos `measure` episodios.
Tally play(Agent& agent, GridWorld& world, int episodes, int measure) {
    Tally t;
    for (int e = 0; e < episodes; ++e) {
        world.reset();
        StepResult last;
        do {
            const int a = agent.act(world.observe());
            last = world.step(a);
            agent.reward(last.reward);
        } while (!last.done);
        if (e >= episodes - measure) {
            ++t.episodes;
            t.good += last.good ? 1 : 0;
        }
    }
    return t;
}

}  // namespace

TEST(el_agente_aprende_muy_por_encima_del_azar) {
    // Medido con 12 semillas (config. por defecto): 71 %-87 %, media ~80 %; el
    // azar da ~18 %. Se exige que todas superen con claridad el azar.
    double sum = 0.0;
    const int seeds = 6;
    for (std::uint64_t seed = 1; seed <= seeds; ++seed) {
        Agent agent(legacy_config(), seed);
        GridWorld world(GridConfig{}, seed + 100);
        const double rate = play(agent, world, 1500, 300).rate();
        CHECK(rate > 0.60);
        sum += rate;
    }
    CHECK(sum / seeds > 0.72);
}

TEST(el_credito_enrutado_es_la_configuracion_predeterminada) {
    CHECK(AgentConfig{}.action_specific_credit);
}

TEST(el_credito_enrutado_aprende_de_forma_estable) {
    double sum = 0.0;
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        AgentConfig cfg;
        cfg.action_specific_credit = true;
        Agent agent(cfg, seed);
        GridWorld world(GridConfig{}, seed + 100);
        const double rate = play(agent, world, 1500, 300).rate();
        CHECK(rate > 0.75);
        sum += rate;
    }
    CHECK(sum / 4.0 > 0.82);
}

TEST(sigue_aprendiendo_cuando_cambian_las_reglas) {
    for (std::uint64_t seed : {1ULL, 2ULL}) {
        Agent agent(legacy_config(), seed);
        GridWorld world(GridConfig{}, seed + 100);
        CHECK(play(agent, world, 1500, 300).rate() > 0.60);

        world.set_season(Season::MirroredActions);
        const Tally just_after = play(agent, world, 60, 60);
        CHECK(just_after.rate() < 0.35);                       // el cambio rompe lo aprendido...
        const Tally recovered = play(agent, world, 1500, 300);
        CHECK(recovered.rate() > 0.55);                        // ...y se readapta sin intervención

        world.set_season(Season::Normal);
        CHECK(play(agent, world, 1500, 300).rate() > 0.55);    // y puede volver a la regla anterior
    }
}

TEST(la_escala_de_la_recompensa_se_autocalibra) {
    // La dopamina se normaliza por la desviación típica móvil del error de
    // predicción: recompensas 10x menores o mayores deben dar lo mismo.
    for (const float scale : {0.1F, 10.0F}) {
        GridConfig grid;
        grid.good_reward *= scale;
        grid.bad_reward *= scale;
        grid.step_cost *= scale;
        grid.shaping *= scale;
        Agent agent(legacy_config(), 1);
        GridWorld world(grid, 101);
        CHECK(play(agent, world, 1500, 300).rate() > 0.55);
    }
}

TEST(la_red_se_autocalibra_ante_distintos_tamanos) {
    // Antes del controlador de tasa, con 300 ocultas algunas semillas no aprendían.
    for (const int hidden : {60, 300}) {
        AgentConfig cfg = legacy_config();
        cfg.topology.n_hidden_e = hidden;
        Agent agent(cfg, 1);
        GridWorld world(GridConfig{}, 101);
        CHECK(play(agent, world, 1500, 300).rate() > 0.50);
    }
}

TEST(con_el_aprendizaje_congelado_los_pesos_no_cambian) {
    Agent agent(legacy_config(), 4);
    GridWorld world(GridConfig{}, 5);
    play(agent, world, 200, 1);
    agent.set_learning(false);
    // La normalización conserva la media, así que se compara la suma de cuadrados.
    auto fingerprint = [&agent] {
        double sum = 0.0;
        for (const auto& s : agent.network().synapses()) {
            if (s.alive != 0) sum += static_cast<double>(s.weight) * s.weight;
        }
        return sum;
    };
    const double before = fingerprint();
    play(agent, world, 100, 1);
    CHECK_NEAR(fingerprint(), before, 1e-12);
    agent.set_learning(true);
    play(agent, world, 100, 1);
    CHECK(std::fabs(fingerprint() - before) > 1e-6);
}

TEST(un_cerebro_guardado_se_comporta_igual_al_cargarlo) {
    Agent a(legacy_config(), 7);
    GridWorld train_world(GridConfig{}, 8);
    play(a, train_world, 800, 1);
    const auto path = std::filesystem::temp_directory_path() / "drhen_test_agent.bin";
    a.network().save(path);
    Agent b(legacy_config(), Network::load(path), 7);

    // Mismas semillas del agente (ruido de acciones) y del entorno: misma conducta.
    GridWorld wa(GridConfig{}, 99), wb(GridConfig{}, 99);
    Agent a2(legacy_config(), Network::load(path), 7);
    const Tally ta = play(a2, wa, 300, 300);
    const Tally tb = play(b, wb, 300, 300);
    CHECK(ta.good == tb.good);
    CHECK(ta.rate() > 0.6);
    std::filesystem::remove(path);
}

TEST(con_ruta_directa_aprende_con_recompensa_dispersa) {
    // LIMITACIÓN CONOCIDA: con la configuración por defecto (sin ruta directa
    // entrada->salida) el agente casi no aprende sin moldeado (~22 %, azar 18 %).
    // La ruta directa lo permite (~59 % medio) a costa de más varianza entre semillas.
    AgentConfig cfg = legacy_config();
    cfg.topology.p_in_out = 0.35F;
    GridConfig sparse;
    sparse.shaping = 0.0F;
    Agent agent(cfg, 1);
    GridWorld world(sparse, 101);
    play(agent, world, 1500, 1);
    CHECK(play(agent, world, 1000, 300).rate() > 0.35);  // azar ~0.18
}

int main() { return check::run_all(); }
