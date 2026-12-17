// Verifica que la inferencia incremental (step) reproduce la pasada completa (forward) del SSM.
#include "drhen/ssm/ssm_lm.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace drhen;

static int check(int layers, int dm, int H, int P, int N, int K, int L, int seed, int temporal_scale_init = 0) {
    ssm::LMConfig c; c.vocab = 12; c.d_model = dm; c.layers = layers; c.heads = H; c.head_dim = P; c.state = N; c.conv = K; c.seed = seed;
    c.temporal_scale_init = temporal_scale_init;
    ssm::SSMLM<double> m(c);
    // Pesos aleatorios algo mayores que el inicio, para que el estado importe.
    tf::Rng r(99 + seed);
    for (auto& w : m.params()) w = w + 0.05 * r.normal();
    std::vector<int> tok(L);
    for (auto& t : tok) t = int(r.below(12));
    std::vector<int> tgt(L, 0);
    m.forward(tok.data(), tgt.data(), 1, L);
    const std::vector<double> full = m.logits();
    auto st = m.new_state();
    std::vector<double> lg(12);
    double maxd = 0;
    for (int t = 0; t < L; ++t) {
        m.step(tok[t], st, lg.data());
        for (int v = 0; v < 12; ++v) maxd = std::max(maxd, std::fabs(lg[v] - full[std::size_t(t) * 12 + v]));
    }
    std::printf("capas=%d d=%d H=%d P=%d N=%d K=%d L=%d  max|diff|=%.3e  %s\n", layers, dm, H, P, N, K, L, maxd, maxd < 1e-9 ? "OK" : "FALLA");
    return maxd < 1e-9 ? 0 : 1;
}
int main() {
    int bad = 0;
    bad += check(1, 16, 2, 4, 4, 3, 40, 1);
    bad += check(3, 64, 4, 8, 16, 3, 60, 2);
    bad += check(2, 32, 4, 4, 8, 1, 30, 3);   // K=1: sin memoria de convolución
    bad += check(2, 32, 4, 4, 8, 2, 30, 4);
    bad += check(2, 32, 4, 4, 8, 4, 30, 5);
    bad += check(3, 64, 4, 8, 16, 3, 1, 6);   // un solo token
    bad += check(3, 64, 4, 8, 16, 3, 60, 7, 1); // multiescala con atenuación dr
    bad += check(3, 64, 4, 8, 16, 3, 60, 8, 2); // multiescala sin atenuación dr
    std::printf(bad ? "%d prueba(s) fallida(s)\n" : "step == forward en todas las pruebas\n", bad);
    return bad;
}
