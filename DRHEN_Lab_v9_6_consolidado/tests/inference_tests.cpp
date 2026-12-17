#include "check.hpp"
#include "drhen/agent.hpp"

#include <vector>

using namespace drhen;

TEST(evaluacion_congelada_no_modifica_pesos_elegibilidad_ni_homeostasis) {
    AgentConfig cfg;
    Agent trained(cfg, 123);
    const std::vector<float> observation{1, 0, 0, 1, 0, 1, 0, 0};

    // Genera trazas y actividad antes de copiar el cerebro para evaluación.
    for (int episode = 0; episode < 30; ++episode) {
        const int action = trained.act(observation);
        trained.reward(action == 0 ? 1.0F : -0.1F);
    }

    Agent evaluator(cfg, Network(trained.network()), 456);
    evaluator.set_learning(false);

    std::vector<float> weights_before;
    std::vector<float> elig_before;
    for (const Synapse& syn : evaluator.network().synapses()) {
        weights_before.push_back(syn.weight);
        elig_before.push_back(syn.elig);
    }
    std::vector<float> theta_before;
    std::vector<float> rate_before;
    for (std::uint32_t id = 0; id < evaluator.network().neuron_count(); ++id) {
        theta_before.push_back(evaluator.network().threshold_offset(id));
        rate_before.push_back(evaluator.network().firing_rate(id));
    }

    const float expected_before = evaluator.expected_reward();
    const float scale_before = evaluator.reward_scale();
    for (int i = 0; i < 40; ++i) {
        (void)evaluator.act((i % 2 == 0) ? observation : std::vector<float>{0, 1, 1, 0, 0, 0, 0, 1});
        evaluator.reward(0.75F); // también debe ignorarse durante evaluación congelada
    }
    CHECK_NEAR(evaluator.expected_reward(), expected_before, 0.0);
    CHECK_NEAR(evaluator.reward_scale(), scale_before, 0.0);

    const auto& synapses_after = evaluator.network().synapses();
    CHECK(synapses_after.size() == weights_before.size());
    for (std::size_t i = 0; i < synapses_after.size(); ++i) {
        CHECK_NEAR(synapses_after[i].weight, weights_before[i], 0.0);
        CHECK_NEAR(synapses_after[i].elig, elig_before[i], 0.0);
    }
    for (std::uint32_t id = 0; id < evaluator.network().neuron_count(); ++id) {
        CHECK_NEAR(evaluator.network().threshold_offset(id), theta_before[id], 0.0);
        CHECK_NEAR(evaluator.network().firing_rate(id), rate_before[id], 0.0);
    }
}

TEST(la_evaluacion_solo_modifica_la_copia_del_cerebro) {
    AgentConfig cfg;
    Agent original(cfg, 789);
    Agent evaluator(cfg, Network(original.network()), 790);
    evaluator.set_learning(false);
    const std::vector<float> obs{1, 0, 0, 0, 0, 0, 1, 0};
    for (int i = 0; i < 10; ++i) (void)evaluator.act(obs);
    CHECK(original.network().now() == 0);
    CHECK(evaluator.network().now() > 0);
}

int main() { return check::run_all(); }
