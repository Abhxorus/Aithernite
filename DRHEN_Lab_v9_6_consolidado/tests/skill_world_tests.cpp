#include "check.hpp"
#include "drhen/skill_world.hpp"

using namespace drhen;

namespace {
SkillWorldConfig plain() {
    SkillWorldConfig cfg;
    cfg.shaping = 0.0F;
    cfg.hazard_move_every = 1;
    cfg.max_steps = 20;
    return cfg;
}
}

TEST(skill_world_mantiene_la_interfaz_sensorial_de_ocho_canales) {
    SkillWorld world(SkillTask::AvoidHazard, plain(), 1);
    CHECK(world.observe().size() == SkillWorld::kObservations);
}

TEST(navegacion_no_emite_sensores_de_peligro) {
    SkillWorld world(SkillTask::Navigate, plain(), 1);
    const auto obs = world.observe();
    CHECK(obs.size() == 8);
    CHECK(obs[4] == 0.0F && obs[5] == 0.0F && obs[6] == 0.0F && obs[7] == 0.0F);
    CHECK(!world.has_hazard());
}

TEST(evitar_peligro_termina_con_colision) {
    SkillWorld world(SkillTask::AvoidHazard, plain(), 1);
    world.place(1, 1, 4, 1, 2, 1);
    const auto result = world.step(3);
    CHECK(result.done && result.hazard_hit && !result.success);
}

TEST(recoger_y_regresar_es_una_tarea_de_dos_etapas) {
    SkillWorld world(SkillTask::CollectReturn, plain(), 2);
    world.place(1, 1, 2, 1, 4, 4);
    const auto pickup = world.step(3);
    CHECK(pickup.collected && !pickup.done && !pickup.success);
    CHECK(world.has_collected());
    CHECK(world.goal_x() == 1 && world.goal_y() == 1);
    const auto home = world.step(2);
    CHECK(home.done && home.success && !home.hazard_hit);
}

TEST(el_peligro_movil_cambia_de_posicion) {
    SkillWorld world(SkillTask::MovingHazard, plain(), 7);
    world.place(0, 0, 5, 5, 2, 2);
    const int old_x = world.hazard_x();
    const int old_y = world.hazard_y();
    (void)world.step(0); // acción contra el borde; el peligro se mueve después
    CHECK(world.hazard_x() != old_x || world.hazard_y() != old_y);
}

TEST(el_limite_de_pasos_produce_timeout) {
    SkillWorldConfig cfg = plain();
    cfg.max_steps = 2;
    SkillWorld world(SkillTask::Navigate, cfg, 4);
    world.place(0, 0, 7, 7);
    const auto first = world.step(0);
    CHECK(!first.done);
    const auto second = world.step(0);
    CHECK(second.done && second.timeout && !second.success);
}

TEST(skill_world_es_reproducible_por_semilla) {
    SkillWorld a(SkillTask::MovingHazard, plain(), 99);
    SkillWorld b(SkillTask::MovingHazard, plain(), 99);
    for (int episode = 0; episode < 50; ++episode) {
        a.reset();
        b.reset();
        CHECK(a.agent_x() == b.agent_x() && a.agent_y() == b.agent_y());
        CHECK(a.goal_x() == b.goal_x() && a.goal_y() == b.goal_y());
        CHECK(a.hazard_x() == b.hazard_x() && a.hazard_y() == b.hazard_y());
        for (int step = 0; step < 4; ++step) {
            const int action = step % 4;
            const auto ra = a.step(action);
            const auto rb = b.step(action);
            CHECK(ra.done == rb.done && ra.reward == rb.reward);
            CHECK(a.agent_x() == b.agent_x() && a.agent_y() == b.agent_y());
            CHECK(a.hazard_x() == b.hazard_x() && a.hazard_y() == b.hazard_y());
            if (ra.done) break;
        }
    }
}

TEST(los_nombres_de_tareas_se_validan) {
    CHECK(parse_skill_task("navigate") == SkillTask::Navigate);
    CHECK(parse_skill_task("collect_return") == SkillTask::CollectReturn);
    bool threw = false;
    try { (void)parse_skill_task("teleport"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

int main() { return check::run_all(); }
