// Pruebas del entorno gridworld.
#include "check.hpp"
#include "drhen/gridworld.hpp"

#include <set>

using namespace drhen;

namespace {
GridConfig plain() {
    GridConfig c;
    c.shaping = 0.0F;
    return c;
}
}  // namespace

TEST(la_observacion_indica_la_direccion_de_cada_objeto) {
    GridWorld w(plain(), 1);
    w.place(3, 3, 5, 1, 1, 6);  // A arriba-derecha, B abajo-izquierda
    const auto o = w.observe();
    CHECK(o.size() == 8);
    CHECK(o[0] == 1.0F && o[1] == 0.0F && o[2] == 0.0F && o[3] == 1.0F);  // A: arriba, derecha
    CHECK(o[4] == 0.0F && o[5] == 1.0F && o[6] == 1.0F && o[7] == 0.0F);  // B: abajo, izquierda
}

TEST(los_movimientos_y_los_muros_funcionan) {
    GridWorld w(plain(), 1);
    w.place(0, 0, 7, 7, 6, 7);
    w.step(0);  // arriba contra el muro: no se mueve
    CHECK(w.agent_x() == 0 && w.agent_y() == 0);
    w.step(2);
    CHECK(w.agent_x() == 0 && w.agent_y() == 0);
    w.step(1);
    CHECK(w.agent_y() == 1);
    w.step(3);
    CHECK(w.agent_x() == 1);
}

TEST(alcanzar_a_da_recompensa_y_alcanzar_b_castiga) {
    GridWorld w(plain(), 1);
    w.place(2, 2, 3, 2, 2, 3);
    auto r = w.step(3);  // hacia A
    CHECK(r.done && r.good && !r.bad);
    CHECK_NEAR(r.reward, 1.0 - 0.01, 1e-6);
    w.place(2, 2, 3, 2, 2, 3);
    r = w.step(1);  // hacia B
    CHECK(r.done && r.bad && !r.good);
    CHECK_NEAR(r.reward, -1.0 - 0.01, 1e-6);
}

TEST(el_episodio_termina_por_tiempo) {
    GridConfig c = plain();
    c.max_steps = 5;
    GridWorld w(c, 1);
    w.place(0, 0, 7, 7, 7, 6);
    StepResult r;
    for (int i = 0; i < 5; ++i) r = w.step(0);  // choca con el muro
    CHECK(r.done && r.timeout && !r.good && !r.bad);
}

TEST(estacion_acciones_invertidas) {
    GridWorld w(plain(), 1);
    w.set_season(Season::MirroredActions);
    w.place(3, 3, 7, 7, 7, 6);
    w.step(0);  // "arriba" ahora baja
    CHECK(w.agent_y() == 4);
    w.step(3);  // "derecha" ahora va a la izquierda
    CHECK(w.agent_x() == 2);
}

TEST(estacion_valencia_intercambiada) {
    GridWorld w(plain(), 1);
    w.set_season(Season::SwappedValence);
    w.place(2, 2, 3, 2, 2, 3);
    auto r = w.step(3);  // hacia A, que ahora castiga
    CHECK(r.bad && !r.good && r.reward < 0.0F);
    w.place(2, 2, 3, 2, 2, 3);
    r = w.step(1);  // hacia B, que ahora premia
    CHECK(r.good && r.reward > 0.0F);
}

TEST(el_moldeado_premia_acercarse_y_castiga_alejarse) {
    GridConfig c;
    c.shaping = 0.1F;
    GridWorld w(c, 1);
    w.place(2, 2, 6, 2, 0, 7);
    const auto closer = w.step(3);
    CHECK_NEAR(closer.reward, c.step_cost + 0.1, 1e-6);
    const auto farther = w.step(2);
    CHECK_NEAR(farther.reward, c.step_cost - 0.1, 1e-6);
}

TEST(los_objetos_y_el_agente_nunca_empiezan_superpuestos) {
    GridWorld w(plain(), 7);
    std::set<int> seen_agent_x;
    for (int i = 0; i < 2000; ++i) {
        w.reset();
        CHECK(!(w.agent_x() == w.a_x() && w.agent_y() == w.a_y()));
        CHECK(!(w.agent_x() == w.b_x() && w.agent_y() == w.b_y()));
        CHECK(!(w.a_x() == w.b_x() && w.a_y() == w.b_y()));
        seen_agent_x.insert(w.agent_x());
    }
    CHECK(seen_agent_x.size() == 8);
}

TEST(el_entorno_es_determinista_por_semilla) {
    GridWorld a(plain(), 5), b(plain(), 5);
    for (int i = 0; i < 100; ++i) {
        a.reset();
        b.reset();
        CHECK(a.agent_x() == b.agent_x() && a.a_y() == b.a_y() && a.b_x() == b.b_x());
    }
}

TEST(acciones_invalidas_y_estaciones_desconocidas_se_rechazan) {
    GridWorld w(plain(), 1);
    bool threw = false;
    try { w.step(9); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)parse_season("otoño"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    CHECK(parse_season("mirrored") == Season::MirroredActions);
}

TEST(la_senal_de_contexto_es_un_one_hot_de_la_estacion) {
    GridConfig c = plain();
    GridWorld w(c, 1);
    CHECK(w.observation_size() == 8);
    CHECK(w.observe().size() == 8);

    c.context_cue = true;
    GridWorld cued(c, 1);
    CHECK(cued.observation_size() == 11);
    cued.set_season(Season::MirroredActions);
    const auto o = cued.observe();
    CHECK(o.size() == 11);
    CHECK(o[8] == 0.0F && o[9] == 1.0F && o[10] == 0.0F);
    cued.set_season(Season::SwappedValence);
    CHECK(cued.observe()[10] == 1.0F);
}

int main() { return check::run_all(); }
