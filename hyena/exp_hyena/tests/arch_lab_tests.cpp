// Pruebas del DRHEN Neural Architecture Lab: equivalencia del Baseline con el
// Agent original, codificadores, decodificadores, tareas y Experiment Manager.
#include "check.hpp"
#include "drhen/lab/experiment_manager.hpp"
#include "drhen/lab/mlp_brain.hpp"

#include <cmath>

#include <filesystem>
#include <fstream>
#include <sstream>

using namespace drhen;
using namespace drhen::lab;

namespace {

struct Fingerprint {
    std::uint64_t h = 1469598103934665603ULL;
    void add(const void* p, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    template <class T> void v(const T& x) { add(&x, sizeof(T)); }
};

std::uint64_t network_fingerprint(const Network& net) {
    Fingerprint f;
    for (const auto& s : net.synapses()) {
        if (s.alive == 0) continue;
        f.v(s.pre); f.v(s.post); f.v(s.weight); f.v(s.elig);
    }
    for (const auto t : net.spike_totals()) f.v(t);
    f.v(net.now());
    return f.h;
}

// Entrena dos cerebros con los mismos episodios y devuelve si coinciden en
// todas las acciones y en el estado final de la red.
bool same_trajectory(IBrain& a, IBrain& b, const std::string& task_name, int window, int episodes) {
    auto ta = make_task(task_name, 31, window);
    auto tb = make_task(task_name, 31, window);
    for (int e = 0; e < episodes; ++e) {
        ta->reset();
        tb->reset();
        for (int guard = 0; guard < 1000; ++guard) {
            Stimulus sa; sa.intensities = ta->observe().intensities;
            Stimulus sb; sb.intensities = tb->observe().intensities;
            const int xa = a.act(sa);
            const int xb = b.act(sb);
            if (xa != xb) return false;
            const auto ra = ta->step(xa);
            const auto rb = tb->step(xb);
            a.reward(ra.reward);
            b.reward(rb.reward);
            if (ra.done) { a.end_episode(ra.success); b.end_episode(rb.success); break; }
        }
    }
    return network_fingerprint(*a.network()) == network_fingerprint(*b.network());
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

ExperimentPlan tiny_plan(const std::filesystem::path& out) {
    ExperimentPlan plan;
    plan.output_dir = out;
    plan.architectures = {"baseline", "temporal_pulse", "ann_raster"};
    plan.tasks = {"navigate", "xor", "temporal_order"};
    plan.seeds = 2;
    plan.skill_train_episodes = 8;
    plan.skill_eval_episodes = 4;
    plan.decision_train_episodes = 20;
    plan.decision_eval_episodes = 10;
    plan.decision_window_ticks = 40;
    plan.curve_points = 2;
    plan.curve_eval_episodes = 4;
    plan.rolling_window = 5;
    plan.base.topology.n_hidden_e = 30;
    plan.base.topology.n_hidden_i = 8;
    return plan;
}

std::filesystem::path fresh_dir(const std::string& name) {
    const auto dir = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(dir);
    return dir;
}

// Filas de per_run.csv de una tarea concreta.
std::string rows_of(const std::string& csv, const std::string& task) {
    std::stringstream in(csv), out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(task + ",", 0) == 0) out << line << '\n';
    }
    return out.str();
}

} // namespace

TEST(el_baseline_del_laboratorio_reproduce_al_agent_bit_a_bit) {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    for (const std::string task : {"navigate", "moving_hazard", "xor"}) {
        const auto probe = make_task(task, 1, base.window_ticks);
        auto legacy = make_brain(architecture_by_name("legacy_agent"), base, probe->n_inputs(), probe->n_actions(), 5);
        auto lab = make_brain(architecture_by_name("baseline"), base, probe->n_inputs(), probe->n_actions(), 5);
        CHECK(same_trajectory(*legacy, *lab, task, base.window_ticks, task == "xor" ? 200 : 25));
    }
}

TEST(el_baseline_reproduce_al_agent_con_un_cerebro_v5_cargado) {
#ifdef DRHEN_SOURCE_DIR
    const auto path = std::filesystem::path(DRHEN_SOURCE_DIR) / "reports" / "model_a.bin";
    Network legacy_net = Network::load(path);
    Network lab_net = Network::load(path);
    AgentConfig cfg;
    cfg.topology = infer_skill_topology(legacy_net);
    cfg.params = legacy_net.params();
    LegacyAgentBrain legacy("legacy", cfg, 3);
    legacy.agent() = Agent(cfg, std::move(legacy_net), 3);
    SpikingBrainConfig lab_cfg;
    lab_cfg.agent = cfg;
    SpikingBrain lab("baseline", lab_cfg, std::move(lab_net), 3);
    CHECK(same_trajectory(legacy, lab, "avoid", cfg.window_ticks, 20));
#endif
}

TEST(el_codificador_binario_es_regular_y_sin_azar) {
    EncoderConfig cfg;
    cfg.kind = EncoderKind::Binary;
    cfg.period = 4;
    Stimulus s;
    s.intensities = {1.0F, 0.0F, 0.6F, 0.4F};
    Rng rng(1);
    const auto before = rng.state();
    SpikeSchedule schedule;
    encode(cfg, s, 40, rng, schedule);
    CHECK(rng.state() == before);  // no consume azar
    int count0 = 0, count1 = 0, count2 = 0, count3 = 0;
    for (std::size_t t = 0; t < schedule.size(); ++t) {
        for (const auto c : schedule[t]) {
            CHECK(t % 4 == 0);
            count0 += c == 0; count1 += c == 1; count2 += c == 2; count3 += c == 3;
        }
    }
    CHECK(count0 == 10 && count2 == 10);  // mismo presupuesto que frecuencia 0.25
    CHECK(count1 == 0 && count3 == 0);    // por debajo del umbral 0.5
}

TEST(el_codificador_de_latencia_adelanta_las_entradas_intensas) {
    EncoderConfig cfg;
    cfg.kind = EncoderKind::Latency;
    cfg.period = 4;
    cfg.max_latency = 3;
    Stimulus s;
    s.intensities = {1.0F, 0.5F, 0.0F};
    Rng rng(1);
    SpikeSchedule schedule;
    encode(cfg, s, 12, rng, schedule);
    std::vector<int> first(3, -1);
    for (std::size_t t = 0; t < schedule.size(); ++t)
        for (const auto c : schedule[t]) if (first[c] < 0) first[c] = static_cast<int>(t);
    CHECK(first[0] == 0);
    CHECK(first[1] == 2);  // round(0.5 * 3)
    CHECK(first[2] == -1);
}

TEST(los_pulsos_formados_por_la_tarea_no_pasan_por_el_codificador) {
    Stimulus s;
    s.intensities = {0.1F, 0.1F};
    s.spike_times = {{3, 7}, {5}};
    for (const auto kind : {EncoderKind::Rate, EncoderKind::Binary, EncoderKind::Latency}) {
        EncoderConfig cfg;
        cfg.kind = kind;
        Rng rng(9);
        SpikeSchedule schedule;
        encode(cfg, s, 10, rng, schedule);
        CHECK(schedule[3] == std::vector<std::uint32_t>{0});
        CHECK(schedule[5] == std::vector<std::uint32_t>{1});
        CHECK(schedule[7] == std::vector<std::uint32_t>{0});
        std::size_t total = 0;
        for (const auto& t : schedule) total += t.size();
        CHECK(total == 3);
    }
}

TEST(el_ruido_inactivo_no_toca_los_pulsos_ni_el_rng) {
    SpikeSchedule schedule{{0, 1}, {}, {2}};
    const auto copy = schedule;
    Rng rng(4);
    const auto before = rng.state();
    apply_noise(InputNoise{}, 3, rng, schedule);
    CHECK(schedule == copy);
    CHECK(rng.state() == before);
}

TEST(el_ruido_pierde_desplaza_y_agrega_pulsos) {
    SpikeSchedule base(40);
    for (std::size_t t = 0; t < 40; t += 4) base[t] = {0, 1};
    Rng rng(5);
    {
        auto s = base;
        InputNoise n; n.drop_prob = 1.0F;
        apply_noise(n, 2, rng, s);
        for (const auto& t : s) CHECK(t.empty());
    }
    {
        auto s = base;
        InputNoise n; n.jitter = 1;
        apply_noise(n, 2, rng, s);
        std::size_t total = 0;
        for (const auto& t : s) total += t.size();
        CHECK(total == 20);  // separación 4 > 2*jitter: no se fusionan pulsos
        CHECK(s != base);
    }
    {
        auto s = base;
        InputNoise n; n.background_rate = 0.5F;
        apply_noise(n, 2, rng, s);
        std::size_t total = 0;
        for (const auto& t : s) total += t.size();
        CHECK(total > 20);
    }
}

TEST(los_decodificadores_leen_conteo_o_primer_disparo) {
    Rng rng(1);
    ActionDecoder count(DecoderKind::Count, 3);
    ActionDecoder first(DecoderKind::FirstSpike, 3);
    for (auto* d : {&count, &first}) {
        d->reset();
        d->observe(2, 1);            // el grupo 1 dispara primero
        d->observe(5, 2);
        d->observe(6, 2);
        d->observe(7, 2);            // el grupo 2 dispara más
    }
    CHECK(count.decide(rng) == 2);
    CHECK(first.decide(rng) == 1);
    CHECK(first.first_spike_tick() == 2);
}

TEST(las_tareas_logicas_tienen_tablas_correctas_y_siempre_hay_entrada) {
    LogicTask xor_task(LogicOp::Xor, 1);
    const int expected_xor[] = {0, 1, 1, 0};
    for (std::uint32_t row = 0; row < 4; ++row) {
        xor_task.set_case(row);
        CHECK(xor_task.expected() == expected_xor[row]);
        const auto s = xor_task.observe();
        int active = 0;
        for (const float v : s.intensities) active += v > 0.0F;
        CHECK(active == 2);  // un canal por bit, también en (0,0)
    }
    CHECK_NEAR(LogicTask(LogicOp::And, 1).majority_rate(), 0.75, 1e-6);
    CHECK_NEAR(LogicTask(LogicOp::Xor, 1).majority_rate(), 0.5, 1e-6);
    CHECK_NEAR(LogicTask(LogicOp::Not, 1).majority_rate(), 0.5, 1e-6);
    CHECK_NEAR(LogicTask(LogicOp::XorAnd, 1).majority_rate(), 0.75, 1e-6);
    LogicTask not_task(LogicOp::Not, 1);
    not_task.set_case(0);
    CHECK(not_task.expected() == 1);
    CHECK(not_task.step(1).success);
}

TEST(las_clases_temporales_solo_difieren_en_el_momento_de_los_pulsos) {
    for (const auto kind : {TemporalKind::Order, TemporalKind::Interval}) {
        TemporalTask task(kind, 1, 40);
        task.set_case(0, 1);
        const auto a = task.observe();
        task.set_case(1, 1);
        const auto b = task.observe();
        CHECK(a.has_timing() && b.has_timing());
        CHECK(a.intensities == b.intensities);
        bool differ = false;
        for (std::size_t c = 0; c < 8; ++c) {
            CHECK(a.spike_times[c].size() == b.spike_times[c].size());
            differ = differ || a.spike_times[c] != b.spike_times[c];
            for (const auto t : a.spike_times[c]) CHECK(t < 40);
        }
        CHECK(differ);
    }
}

TEST(la_evaluacion_congelada_sobre_una_copia_no_altera_el_original) {
    AgentConfig base;
    base.topology.n_hidden_e = 30;
    base.topology.n_hidden_i = 8;
    auto brain = make_brain(architecture_by_name("temporal_pulse"), base, 8, 4, 2);
    auto task = make_task("navigate", 3, base.window_ticks);
    task->reset();
    brain->reward(0.0F);
    const auto before = network_fingerprint(*brain->network());
    auto copy = brain->clone();
    copy->set_learning(false);
    InputNoise noise; noise.drop_prob = 0.3F;
    CHECK(copy->set_input_noise(noise));
    for (int i = 0; i < 20; ++i) copy->act(task->observe());
    CHECK(network_fingerprint(*brain->network()) == before);
}

TEST(todas_las_arquitecturas_comparten_cableado_con_la_misma_semilla) {
    AgentConfig base;
    base.topology.n_hidden_e = 40;
    base.topology.n_hidden_i = 10;
    auto a = make_brain(architecture_by_name("baseline"), base, 8, 4, 12);
    auto b = make_brain(architecture_by_name("temporal_pulse"), base, 8, 4, 12);
    const auto& sa = a->network()->synapses();
    const auto& sb = b->network()->synapses();
    CHECK(sa.size() == sb.size());
    bool any_delay = false;
    for (std::size_t i = 0; i < sa.size(); ++i) {
        CHECK(sa[i].pre == sb[i].pre && sa[i].post == sb[i].post && sa[i].weight == sb[i].weight);
        any_delay = any_delay || sb[i].delay > 1;
    }
    CHECK(any_delay);
    CHECK(a->resources().max_delay == 1);
}

TEST(el_experiment_manager_es_determinista_y_genera_todos_los_informes) {
    const auto d1 = fresh_dir("drhen_arch_lab_test_1");
    const auto d2 = fresh_dir("drhen_arch_lab_test_2");
    const auto r1 = run_experiment(tiny_plan(d1));
    auto parallel = tiny_plan(d2);
    parallel.threads = 3;  // mismo resultado con varios hilos
    run_experiment(parallel);
    // 3 tareas x 2 semillas x (3 arquitecturas + política aleatoria)
    CHECK(r1.size() == 24);
    for (const char* f : {"per_run.csv", "timing.csv", "learning_curve.csv", "aggregates.csv",
                          "paired_vs_baseline.csv", "summary.md", "experiment_manifest.json"}) {
        CHECK(std::filesystem::exists(d1 / f));
    }
    CHECK(read_file(d1 / "per_run.csv") == read_file(d2 / "per_run.csv"));
    CHECK(read_file(d1 / "learning_curve.csv") == read_file(d2 / "learning_curve.csv"));
    // La carpeta ya usada se rechaza para no mezclar informes.
    bool threw = false;
    try { run_experiment(tiny_plan(d1)); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    std::filesystem::remove_all(d1);
    std::filesystem::remove_all(d2);
}

TEST(los_resultados_de_una_tarea_no_dependen_de_las_demas_tareas_del_plan) {
    const auto d1 = fresh_dir("drhen_arch_lab_order_1");
    const auto d2 = fresh_dir("drhen_arch_lab_order_2");
    auto p1 = tiny_plan(d1);
    p1.tasks = {"xor", "not"};
    auto p2 = tiny_plan(d2);
    p2.tasks = {"not", "temporal_interval", "xor"};
    run_experiment(p1);
    run_experiment(p2);
    const auto xor1 = rows_of(read_file(d1 / "per_run.csv"), "xor");
    CHECK(!xor1.empty());
    CHECK(xor1 == rows_of(read_file(d2 / "per_run.csv"), "xor"));
    std::filesystem::remove_all(d1);
    std::filesystem::remove_all(d2);
}

TEST(el_gradiente_del_control_sin_pulsos_coincide_con_el_numerico) {
    for (const auto features : {MlpFeatures::Counts, MlpFeatures::CountsAndRaster}) {
        MlpBrainConfig cfg;
        cfg.n_inputs = 4;
        cfg.n_actions = 3;
        cfg.window_ticks = 6;
        cfg.hidden = 5;
        cfg.features = features;
        MlpBrain brain("ann", cfg, 7);
        // Episodio sintético de 3 pasos con características y recompensas variadas.
        Rng rng(3);
        std::vector<MlpTransition> episode;
        for (int t = 0; t < 3; ++t) {
            MlpTransition step;
            step.features.resize(static_cast<std::size_t>(brain.feature_size()));
            for (auto& v : step.features) v = rng.uniform(-1.0F, 1.0F);
            step.action = t % 3;
            step.reward = t == 2 ? 1.0F : -0.2F;
            episode.push_back(step);
        }
        // Parámetros de salida no diminutos para que el gradiente sea informativo.
        auto& theta = brain.parameters();
        for (auto& w : theta) w += rng.uniform(-0.3F, 0.3F);
        const auto analytic = brain.episode_gradient(episode);
        const auto frozen_values = brain.episode_values(episode);  // stop-gradient de la ventaja
        double max_rel = 0.0;
        for (std::size_t i = 0; i < theta.size(); i += 3) {
            const float saved = theta[i];
            const float eps = 1.0e-3F;
            theta[i] = saved + eps;
            const double up = brain.episode_loss(episode, &frozen_values);
            theta[i] = saved - eps;
            const double down = brain.episode_loss(episode, &frozen_values);
            theta[i] = saved;
            const double numeric = (up - down) / (2.0 * eps);
            const double denom = std::max(1.0e-3, std::abs(numeric) + std::abs(static_cast<double>(analytic[i])));
            max_rel = std::max(max_rel, std::abs(numeric - analytic[i]) / denom);
        }
        CHECK(max_rel < 2.0e-2);
    }
}

TEST(el_control_sin_pulsos_aprende_not_y_xor_solo_con_recompensa) {
    for (const std::string task_name : {"not", "xor"}) {
        MlpBrainConfig cfg;
        auto task = make_task(task_name, 5, 120);
        cfg.n_inputs = task->n_inputs();
        cfg.n_actions = task->n_actions();
        cfg.window_ticks = 120;
        MlpBrain brain("ann", cfg, 2);
        for (int e = 0; e < 1500; ++e) {
            task->reset();
            const auto outcome = task->step(brain.act(task->observe()));
            brain.reward(outcome.reward);
            brain.end_episode(outcome.success);
        }
        auto frozen = brain.clone();
        frozen->set_learning(false);
        auto eval = make_task(task_name, 99, 120);
        int correct = 0;
        for (int e = 0; e < 200; ++e) {
            eval->reset();
            correct += eval->step(frozen->act(eval->observe())).success ? 1 : 0;
        }
        CHECK(correct >= 180);
    }
}

TEST(el_control_por_conteos_no_ve_el_tiempo_y_el_de_raster_si) {
    TemporalTask task(TemporalKind::Order, 1, 40);
    for (const auto features : {MlpFeatures::Counts, MlpFeatures::CountsAndRaster}) {
        MlpBrainConfig cfg;
        cfg.n_inputs = 8;
        cfg.n_actions = 2;
        cfg.window_ticks = 40;
        cfg.features = features;
        MlpBrain brain("ann", cfg, 1);
        task.set_case(0, 2);
        const auto a = brain.features_of(task.observe());
        task.set_case(1, 2);
        const auto b = brain.features_of(task.observe());
        if (features == MlpFeatures::Counts) CHECK(a == b);  // mismas cuentas: indistinguibles
        else CHECK(a != b);
    }
}

TEST(el_control_sin_pulsos_recibe_el_mismo_ruido_de_entrada) {
    MlpBrainConfig cfg;
    cfg.n_inputs = 4;
    cfg.n_actions = 2;
    MlpBrain brain("ann", cfg, 1);
    Stimulus s;
    s.intensities = {1.0F, 0.0F, 1.0F, 0.0F};
    const auto clean = brain.features_of(s);
    InputNoise lose_all;
    lose_all.drop_prob = 1.0F;
    CHECK(brain.set_input_noise(lose_all));
    const auto silent = brain.features_of(s);
    CHECK(clean[0] > 0.0F);
    for (const float v : silent) CHECK(v == 0.0F);
}

TEST(el_control_sin_pulsos_cuenta_operaciones_y_no_pulsos) {
    AgentConfig base;
    auto brain = make_brain(architecture_by_name("ann_counts"), base, 8, 4, 3);
    auto task = make_task("navigate", 1, base.window_ticks);
    task->reset();
    brain->set_learning(false);
    brain->act(task->observe());
    const auto& d = brain->last_decision();
    CHECK(d.network_spikes == 0 && d.synaptic_events == 0);
    CHECK(d.dense_macs == 8U + 64U * 8U + 4U * 64U);
    CHECK(brain->network() == nullptr);
    CHECK(brain->resources().synapses == 8U * 2U + 64U * 8U + 64U + 4U * 64U + 4U + 64U + 1U);
}

namespace {
std::unique_ptr<IBrain> train_on(const std::string& arch, const std::string& task_name, int episodes,
                                 std::uint64_t seed, const std::string& overrides = "") {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    base.window_ticks = 120;
    auto spec = architecture_by_name(arch);
    if (!overrides.empty()) apply_overrides(spec, overrides);
    auto task = make_task(task_name, seed + 50, base.window_ticks);
    auto brain = make_brain(spec, base, task->n_inputs(), task->n_actions(), seed);
    if (spec.train_noise.active()) CHECK(brain->set_input_noise(spec.train_noise));
    for (int e = 0; e < episodes; ++e) {
        task->reset();
        const auto outcome = task->step(brain->act(task->observe()));
        brain->reward(outcome.reward);
        brain->end_episode(outcome.success);
    }
    return brain;
}

int frozen_correct(const IBrain& brain, const std::string& task_name, int episodes) {
    auto copy = brain.clone();
    copy->set_learning(false);
    copy->set_input_noise({});
    auto task = make_task(task_name, 999, 120);
    int correct = 0;
    for (int e = 0; e < episodes; ++e) {
        task->reset();
        correct += task->step(copy->act(task->observe())).success ? 1 : 0;
    }
    return correct;
}
} // namespace

TEST(el_reservorio_congelado_no_cambia_la_red_y_solo_aprende_la_lectura) {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    base.window_ticks = 120;
    auto fresh = make_brain(architecture_by_name("readout_reservoir"), base, 2, 2, 4);  // NOT: 2 canales
    auto trained = train_on("readout_reservoir", "not", 400, 4);
    // Mismos pesos que un cerebro nuevo con la misma semilla.
    const auto& a = fresh->network()->synapses();
    const auto& b = trained->network()->synapses();
    CHECK(a.size() == b.size());
    bool same = true;
    for (std::size_t i = 0; i < a.size(); ++i) same = same && a[i].weight == b[i].weight;
    CHECK(same);
    CHECK(frozen_correct(*trained, "not", 100) >= 90);
}

TEST(la_red_plastica_con_lectura_entrenada_aprende_not) {
    auto trained = train_on("readout_plastic", "not", 600, 6);
    CHECK(frozen_correct(*trained, "not", 100) >= 90);
    CHECK(trained->last_decision().dense_macs > 0);  // la lectura cuenta como operaciones densas
}

TEST(el_ruido_de_entrenamiento_cambia_lo_aprendido_pero_no_la_evaluacion_limpia) {
    auto clean = train_on("baseline", "not", 200, 8);
    auto noisy = train_on("baseline_noisytrain", "not", 200, 8);
    CHECK(architecture_by_name("baseline_noisytrain").train_noise.drop_prob == 0.2F);
    CHECK(network_fingerprint(*clean->network()) != network_fingerprint(*noisy->network()));
    // Sin ruido de entrenamiento explícito, la variante coincide con su padre.
    auto noisy_off = train_on("baseline_noisytrain", "not", 200, 8, "train_drop=0");
    CHECK(network_fingerprint(*clean->network()) == network_fingerprint(*noisy_off->network()));
}

TEST(los_ajustes_por_arquitectura_se_aplican_y_validan) {
    auto spec = architecture_by_name("baseline");
    apply_overrides(spec, "lr=0.016,hz=10");
    CHECK(spec.lr == 0.016F && spec.target_hz == 10.0F);
    AgentConfig base;
    auto brain = make_brain(spec, base, 8, 4, 1);
    CHECK(brain->network()->params().lr == 0.016F);
    CHECK(brain->network()->params().target_hz_output == 10.0F);
    bool bad_key = false;
    try { apply_overrides(spec, "velocidad=3"); } catch (const std::invalid_argument&) { bad_key = true; }
    CHECK(bad_key);
    const auto dir = fresh_dir("drhen_arch_lab_override");
    auto plan = tiny_plan(dir);
    plan.overrides.emplace_back("readout_plastic", "readout_lr=0.03");  // no está en el plan
    bool rejected = false;
    try { run_experiment(plan); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
    std::filesystem::remove_all(dir);
}

TEST(la_lectura_por_tramos_con_un_tramo_es_la_lectura_original) {
    auto plain = train_on("readout_plastic", "xor", 150, 3);
    auto one_bin = train_on("readout_binned", "xor", 150, 3, "bins=1");
    CHECK(network_fingerprint(*plain->network()) == network_fingerprint(*one_bin->network()));
    CHECK(plain->last_decision().dense_macs == one_bin->last_decision().dense_macs);
}

TEST(la_lectura_por_tramos_multiplica_las_caracteristicas_y_aprende) {
    auto binned = train_on("readout_binned", "not", 600, 6);
    CHECK(frozen_correct(*binned, "not", 100) >= 90);
    auto plain = train_on("readout_plastic", "not", 10, 6);
    CHECK(binned->last_decision().dense_macs == 8U * plain->last_decision().dense_macs);
    CHECK(architecture_by_name("readout_binned_delays").hidden_hidden.max == 8);
    auto spec = architecture_by_name("readout_binned_delays");
    apply_overrides(spec, "delays=0,bins=4");
    CHECK(spec.hidden_hidden.max == 1 && spec.readout_bins == 4);
    bool threw = false;
    try { (void)train_on("readout_binned", "not", 1, 1, "bins=500"); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(la_estabilizacion_en_cero_reproduce_la_arquitectura_base) {
    auto base = train_on("readout_binned_delays", "xor", 150, 4, "readout_lr=0.01,bins=4");
    auto off = train_on("stab_all", "xor", 150, 4, "entropy=0,decay=0,anneal=0");
    CHECK(network_fingerprint(*base->network()) == network_fingerprint(*off->network()));
    auto spec = architecture_by_name("stab_all");
    CHECK(spec.readout_entropy > 0.0F && spec.readout_lr_decay > 0.0F && spec.network_anneal > 0.0F);
    CHECK(architecture_by_name("stab_entropy").network_anneal == 0.0F);
}

TEST(el_recocido_de_la_red_reduce_cuanto_cambian_sus_pesos) {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    base.window_ticks = 120;
    auto initial = make_brain(architecture_by_name("stab_netanneal"), base, 4, 2, 5);
    auto free_net = train_on("stab_netanneal", "xor", 400, 5, "anneal=0");
    auto annealed = train_on("stab_netanneal", "xor", 400, 5, "anneal=20");
    auto drift = [&](const IBrain& b) {
        double total = 0.0;
        const auto& w0 = initial->network()->synapses();
        const auto& w1 = b.network()->synapses();
        for (std::size_t i = 0; i < w0.size(); ++i) total += std::abs(w1[i].weight - w0[i].weight);
        return total;
    };
    CHECK(drift(*annealed) < 0.5 * drift(*free_net));
}

TEST(la_entropia_mantiene_la_exploracion_de_la_lectura) {
    // Con recompensa siempre positiva para la acción 0 y entropía alta, la
    // política no colapsa por completo; sin entropía sí se concentra más.
    auto make = [](float entropy) {
        AgentConfig base;
        base.topology.n_hidden_e = 30;
        base.topology.n_hidden_i = 8;
        base.window_ticks = 40;
        auto spec = architecture_by_name("stab_entropy");
        spec.readout_entropy = entropy;
        spec.readout_lr = 0.05F;
        return make_brain(spec, base, 2, 2, 3);
    };
    auto count_zero = [](IBrain& brain) {
        Stimulus s;
        s.intensities = {1.0F, 0.0F};
        int zeros = 0;
        for (int i = 0; i < 300; ++i) {
            const int a = brain.act(s);
            brain.reward(a == 0 ? 1.0F : 0.0F);
            if (i >= 200) zeros += a == 0 ? 1 : 0;
        }
        return zeros;
    };
    auto greedy = make(0.0F);
    auto exploring = make(0.5F);
    const int z_greedy = count_zero(*greedy);
    const int z_exploring = count_zero(*exploring);
    CHECK(z_exploring < z_greedy);
    CHECK(z_exploring < 100);  // sigue probando la otra acción
}

TEST(eprop_con_tasa_cero_no_cambia_pesos_y_con_tasa_positiva_si) {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    base.window_ticks = 120;
    auto initial = make_brain(architecture_by_name("eprop_symmetric"), base, 4, 2, 7);
    auto frozen_rule = train_on("eprop_symmetric", "xor", 120, 7, "eprop_lr=0");
    auto learning = train_on("eprop_symmetric", "xor", 120, 7, "eprop_lr=0.001,eprop_adam=1");
    const auto& w0 = initial->network()->synapses();
    const auto& wz = frozen_rule->network()->synapses();
    const auto& wl = learning->network()->synapses();
    bool unchanged = true, changed = false;
    for (std::size_t i = 0; i < w0.size(); ++i) {
        unchanged = unchanged && w0[i].weight == wz[i].weight;
        changed = changed || w0[i].weight != wl[i].weight;
    }
    CHECK(unchanged);
    CHECK(changed);
}

TEST(eprop_simetrico_y_aleatorio_aprenden_distinto_y_requieren_lectura) {
    auto sym = train_on("eprop_symmetric", "not", 300, 9, "eprop_lr=0.001,eprop_adam=1");
    auto rnd = train_on("eprop_random", "not", 300, 9, "eprop_lr=0.001,eprop_adam=1");
    CHECK(network_fingerprint(*sym->network()) != network_fingerprint(*rnd->network()));
    CHECK(frozen_correct(*sym, "not", 100) >= 90);
    CHECK(frozen_correct(*rnd, "not", 100) >= 90);
    SpikingBrainConfig cfg;
    cfg.network_rule = NetworkRule::Eprop;  // sin capa de lectura
    bool threw = false;
    try { SpikingBrain brain("x", cfg, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(eprop_supervisado_aprende_distinto_y_con_tasa_cero_no_cambia_pesos) {
    AgentConfig base;
    base.topology.n_hidden_e = 60;
    base.topology.n_hidden_i = 15;
    base.window_ticks = 120;
    auto initial = make_brain(architecture_by_name("eprop_sup_symmetric"), base, 4, 2, 7);
    auto frozen_rule = train_on("eprop_sup_symmetric", "xor", 120, 7, "eprop_lr=0");
    auto reward_based = train_on("eprop_symmetric", "xor", 120, 7, "eprop_lr=0.001,eprop_adam=1");
    auto supervised = train_on("eprop_sup_symmetric", "xor", 120, 7, "eprop_lr=0.001,eprop_adam=1");
    const auto& w0 = initial->network()->synapses();
    const auto& wz = frozen_rule->network()->synapses();
    bool unchanged = true;
    for (std::size_t i = 0; i < w0.size(); ++i) unchanged = unchanged && w0[i].weight == wz[i].weight;
    CHECK(unchanged);
    CHECK(network_fingerprint(*supervised->network()) != network_fingerprint(*reward_based->network()));
    CHECK(network_fingerprint(*supervised->network()) != network_fingerprint(*initial->network()));
}

TEST(nextchar_codifica_el_contexto_y_la_accion_correcta) {
    NextCharTask task(2, 5);
    CHECK(task.n_inputs() == 54 && task.n_actions() == 27);
    const auto& corpus = nextchar_corpus();
    CHECK(corpus.size() == 40000);
    task.set_position(10);
    const Stimulus s = task.observe();
    int ones = 0;
    for (const float v : s.intensities) ones += v == 1.0F ? 1 : 0;
    CHECK(ones == 2);
    CHECK(s.intensities[corpus[8]] == 1.0F);
    CHECK(s.intensities[27 + corpus[9]] == 1.0F);
    CHECK(task.target() == corpus[10]);
    CHECK(task.step(corpus[10]).success);
    CHECK(!task.step((corpus[10] + 1) % 27).success);
    // Determinista por semilla y distinta entre semillas.
    NextCharTask a(2, 7), b(2, 7), c(2, 8);
    int same_ab = 0, same_ac = 0;
    for (int i = 0; i < 50; ++i) {
        a.reset(); b.reset(); c.reset();
        same_ab += a.target() == b.target() ? 1 : 0;
        same_ac += a.target() == c.target() ? 1 : 0;
    }
    CHECK(same_ab == 50);
    CHECK(same_ac < 50);
}

TEST(nextchar_referencias_crecen_con_el_contexto) {
    const auto r1 = nextchar_reference(1);
    const auto r2 = nextchar_reference(2);
    const auto r3 = nextchar_reference(3);
    CHECK(r1.majority_accuracy < r1.lookup_accuracy);
    CHECK(r1.lookup_accuracy < r2.lookup_accuracy && r2.lookup_accuracy < r3.lookup_accuracy);
    CHECK(r1.lookup_bits > r2.lookup_bits && r2.lookup_bits > r3.lookup_bits);
    CHECK(r2.lookup_bits < r2.unigram_bits);
    NextCharTask task(2, 1);
    CHECK(std::fabs(task.majority_rate() - static_cast<float>(r2.majority_accuracy)) < 1.0e-4F);
}

TEST(la_politica_de_los_cerebros_se_expone_solo_si_existe) {
    AgentConfig base;
    base.topology.n_hidden_e = 40;
    base.topology.n_hidden_i = 10;
    base.window_ticks = 60;
    NextCharTask task(2, 3);
    task.reset();
    auto plain = make_brain(architecture_by_name("baseline"), base, task.n_inputs(), task.n_actions(), 3);
    plain->act(task.observe());
    CHECK(plain->policy() == nullptr);
    for (const char* name : {"readout_reservoir", "ann_counts"}) {
        auto brain = make_brain(architecture_by_name(name), base, task.n_inputs(), task.n_actions(), 3);
        brain->act(task.observe());
        const auto* policy = brain->policy();
        CHECK(policy != nullptr && policy->size() == 27);
        float sum = 0.0F;
        for (const float p : *policy) sum += p;
        CHECK(std::fabs(sum - 1.0F) < 1.0e-3F);
    }
}

TEST(el_gestor_agrega_bits_solo_con_tareas_de_lenguaje) {
    ExperimentPlan plan;
    plan.architectures = {"ann_counts"};
    plan.tasks = {"nextchar"};
    plan.seeds = 1;
    plan.decision_train_episodes = 200;
    plan.decision_eval_episodes = 50;
    plan.curve_points = 2;
    plan.curve_eval_episodes = 10;
    plan.noise_conditions = {{"clean", {}}};
    plan.include_random_policy = false;
    plan.threads = 1;
    const auto dir_bits = std::filesystem::temp_directory_path() / "drhen_nextchar_bits";
    const auto dir_plain = std::filesystem::temp_directory_path() / "drhen_nextchar_nobits";
    std::filesystem::remove_all(dir_bits);
    std::filesystem::remove_all(dir_plain);
    plan.output_dir = dir_bits.string();
    run_experiment(plan);
    std::ifstream in(std::filesystem::path(plan.output_dir) / "per_run.csv");
    std::string header;
    std::getline(in, header);
    CHECK(header.find("eval_clean_bits") != std::string::npos);
    plan.tasks = {"xor"};
    plan.output_dir = dir_plain.string();
    run_experiment(plan);
    std::ifstream in2(std::filesystem::path(plan.output_dir) / "per_run.csv");
    std::getline(in2, header);
    CHECK(header.find("eval_clean_bits") == std::string::npos);
    std::filesystem::remove_all(dir_bits);
    std::filesystem::remove_all(dir_plain);
}

// Compara la evaluación congelada densa con la de eventos sobre el mismo cerebro entrenado.
void compare_dense_and_events(const std::string& arch, const std::string& task_name, int train_episodes) {
    auto dense = train_on(arch, task_name, train_episodes, 5);
    auto events = train_on(arch, task_name, train_episodes, 5, "events=1");
    auto d = dense->clone();
    auto e = events->clone();
    d->set_learning(false);
    e->set_learning(false);
    auto task_d = make_task(task_name, 777, 120);
    auto task_e = make_task(task_name, 777, 120);
    int same_action = 0, same_spikes = 0, total = 200;
    double ev_dense = 0.0, ev_event = 0.0;
    for (int i = 0; i < total; ++i) {
        task_d->reset();
        task_e->reset();
        const int ad = d->act(task_d->observe());
        const int ae = e->act(task_e->observe());
        same_action += ad == ae ? 1 : 0;
        same_spikes += d->last_decision().network_spikes == e->last_decision().network_spikes ? 1 : 0;
        ev_dense += static_cast<double>(d->last_decision().synaptic_events + d->last_decision().dense_macs);
        ev_event += static_cast<double>(e->last_decision().synaptic_events + e->last_decision().dense_macs);
    }
    CHECK(same_action >= total * 99 / 100);
    CHECK(same_spikes >= total * 99 / 100);
    CHECK(ev_event > 0.0 && ev_dense > 0.0);
}

TEST(la_inferencia_por_eventos_da_las_mismas_decisiones_que_la_simulacion_densa) {
    compare_dense_and_events("stab_all", "xor_and", 300);
    compare_dense_and_events("stab_all", "temporal_interval", 300);   // con retardos sinápticos
    compare_dense_and_events("readout_reservoir", "not", 200);
}

TEST(la_inferencia_por_eventos_declara_no_soportar_neuronas_con_adaptacion) {
    Params p;
    Network net(p, 1);
    net.add_neuron(Role::Input, Layer::Input);
    net.add_neuron(Role::Excitatory, Layer::Hidden, false, false, NeuronTypeId::ALIF);
    drhen::lab::FrozenEventNet engine(net);
    CHECK(!engine.supported());
}

TEST(adjust_weight_recorta_y_respeta_sinapsis_fijas) {
    Params p;
    p.normalize = 0;
    Network net(p, 1);
    const auto in = net.add_neuron(Role::Input, Layer::Input);
    const auto in2 = net.add_neuron(Role::Input, Layer::Input);
    const auto post = net.add_neuron(Role::Excitatory, Layer::Hidden);
    const auto plastic_id = net.add_synapse(in, post, 0.5F, true);
    const auto fixed_id = net.add_synapse(in2, post, 0.5F, false);  // un par distinto: no se admiten duplicados
    CHECK(plastic_id >= 0 && fixed_id >= 0);
    const auto plastic = static_cast<std::uint32_t>(plastic_id);
    const auto fixed = static_cast<std::uint32_t>(fixed_id);
    CHECK_NEAR(net.adjust_weight(plastic, 10.0F), p.w_max - 0.5F, 1e-6);
    CHECK(net.synapses()[plastic].weight == p.w_max);
    CHECK(net.adjust_weight(plastic, -10.0F) < 0.0F);
    CHECK(net.synapses()[plastic].weight == 0.0F);
    CHECK(net.adjust_weight(fixed, 0.3F) == 0.0F);
    CHECK(net.synapses()[fixed].weight == 0.5F);
    CHECK(net.effective_threshold(post) == p.v_th);
}

TEST(nombres_desconocidos_se_rechazan) {
    bool threw_arch = false, threw_task = false;
    try { (void)architecture_by_name("cerebro_magico"); } catch (const std::invalid_argument&) { threw_arch = true; }
    try { (void)make_task("ajedrez", 1, 40); } catch (const std::invalid_argument&) { threw_task = true; }
    CHECK(threw_arch && threw_task);
}

int main() { return check::run_all(); }
