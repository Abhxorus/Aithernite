// Huella de regresión: entrena y evalúa cerebros y emite un hash FNV de todos
// los spikes por tick, acciones y pesos finales.
#include "drhen/agent.hpp"
#include "drhen/skill_world.hpp"
#include "drhen/topology.hpp"
#include <cstdio>
#include <cstring>
#include <string>
using namespace drhen;
struct H { std::uint64_t h = 1469598103934665603ULL;
  void add(const void* p, std::size_t n) { auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; } }
  template <class T> void v(const T& x) { add(&x, sizeof(T)); } };
std::uint64_t run(Agent& agent, SkillTask task, int episodes, std::uint64_t seed) {
  H h; SkillWorld world(task, {}, seed);
  for (int e = 0; e < episodes; ++e) {
    world.reset(); bool done = false;
    while (!done) {
      int a = agent.act(world.observe()); h.v(a);
      auto r = world.step(a); agent.reward(r.reward); done = r.done;
      for (auto id : agent.network().last_spikes()) h.v(id);
      if (done) agent.network().record_episode_result(r.success);
    }
  }
  for (const auto& s : agent.network().synapses()) if (s.alive) { h.v(s.pre); h.v(s.post); h.v(s.weight); h.v(s.elig); }
  for (auto t : agent.network().spike_totals()) h.v(t);
  h.v(agent.network().now());
  return h.h;
}
int main(int argc, char** argv) {
  const std::string root = argv[1];
  const char* models[] = {"reports/model_a.bin", "reports/growth_exploratory_smoke/model_D.bin",
                          "reports/size_evolution_gated_5seeds/models/model_seed_003_large.bin"};
  for (auto m : models) {
    Network net = Network::load(root + "/" + m);
    AgentConfig cfg; cfg.topology = infer_skill_topology(net); cfg.params = net.params();
    Agent agent(cfg, std::move(net), 7);
    unsigned long long a = run(agent, SkillTask::Navigate, 25, 11);
    agent.set_learning(false);
    unsigned long long b = run(agent, SkillTask::MovingHazard, 10, 12);
    std::printf("%s train=%016llx eval=%016llx\n", m, a, b);
  }
  AgentConfig cfg; Agent fresh(cfg, 3);
  unsigned long long c = run(fresh, SkillTask::CollectReturn, 40, 5);
  std::printf("fresh train=%016llx\n", c);
  // Evolución estructural completa en un cerebro nuevo
  AgentConfig cfg2; Agent evo(cfg2, 4);
  EvolutionConfig ev; ev.policy = StructuralFull; ev.require_gating = false; ev.structural_interval_ticks = 256;
  ev.correlation_threshold = 1.5F; evo.network().set_evolution_config(ev);
  unsigned long long d = run(evo, SkillTask::Navigate, 60, 6);
  std::printf("evo train=%016llx neurons=%zu syn=%zu\n", d, evo.network().neuron_count(), evo.network().synapse_count());
}
