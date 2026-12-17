#include "drhen/lab/event_engine.hpp"

#include <algorithm>
#include <cmath>

namespace drhen::lab {

FrozenEventNet::FrozenEventNet(const Network& net) : rng_(net.rng_copy()) {
    const Params& p = net.params();
    n_ = static_cast<std::uint32_t>(net.neuron_count());
    now_ = net.now();
    decay_m_ = std::exp(-1.0F / p.tau_m);
    v_th_ = p.v_th;
    v_reset_ = p.v_reset;
    v_min_ = p.v_min;
    noise_sigma_ = p.noise_sigma;
    refractory_ = static_cast<std::uint16_t>(p.refractory);

    const auto snap = net.runtime_snapshot();
    alive_.assign(n_, 0);
    is_input_.assign(n_, 0);
    noisy_.assign(n_, 0);
    marked_.assign(n_, 0);
    threshold_.assign(n_, 0.0F);
    v_ = snap.v;
    acc_ = snap.acc;
    last_tick_.assign(n_, now_);
    refr_end_.assign(n_, 0);
    out_begin_.assign(n_, 0);
    out_end_.assign(n_, 0);
    ring_.resize(kSlots);

    for (std::uint32_t i = 0; i < n_; ++i) {
        alive_[i] = net.neuron_alive(i) ? 1 : 0;
        is_input_[i] = net.role(i) == Role::Input ? 1 : 0;
        noisy_[i] = net.is_noisy(i) ? 1 : 0;
        threshold_[i] = net.effective_threshold(i);
        if (alive_[i] != 0 && (net.neuron_type(i) != NeuronTypeId::LIF || snap.adaptation[i] != 0.0F)) supported_ = false;
        // El contador refractario restante r > 0 cubre los ticks now+1 .. now+r.
        if (snap.refractory[i] > 0) refr_end_[i] = now_ + snap.refractory[i];
        if (noisy_[i] != 0 && alive_[i] != 0) noisy_ids_.push_back(i);
    }
    for (std::uint32_t i = 0; i < n_; ++i) {
        out_begin_[i] = static_cast<std::uint32_t>(out_.size());
        if (alive_[i] != 0) {
            const bool inhibitory = net.role(i) == Role::Inhibitory;
            for (const std::uint32_t sid : net.outgoing(i)) {
                const Synapse& s = net.synapses()[sid];
                if (s.alive == 0) continue;
                out_.push_back({s.post, inhibitory ? -s.weight : s.weight, s.delay});
            }
        }
        out_end_[i] = static_cast<std::uint32_t>(out_.size());
    }
    for (const auto& t : snap.transit) ring_[t.deliver_tick % kSlots].push_back({t.post, t.signed_weight});
    decay_pow_.push_back(1.0F);
    for (std::uint32_t i = 0; i < n_; ++i)
        if (acc_[i] != 0.0F) touch(i);
}

float FrozenEventNet::decay_pow(std::uint64_t k) {
    while (decay_pow_.size() <= k) decay_pow_.push_back(decay_pow_.back() * decay_m_);
    return decay_pow_[k];
}

void FrozenEventNet::touch(std::uint32_t id) {
    if (marked_[id] == 0) {
        marked_[id] = 1;
        touched_.push_back(id);
    }
}

std::span<const std::uint32_t> FrozenEventNet::tick(std::span<const std::uint32_t> input_spikes) {
    ++now_;
    spiked_.clear();

    // Candidatas: neuronas con corriente pendiente + neuronas ruidosas (siempre), en orden de índice.
    candidates_.assign(touched_.begin(), touched_.end());
    for (const std::uint32_t id : noisy_ids_)
        if (marked_[id] == 0) candidates_.push_back(id);
    std::sort(candidates_.begin(), candidates_.end());
    for (const std::uint32_t id : touched_) marked_[id] = 0;
    touched_.clear();

    for (const std::uint32_t i : candidates_) {
        if (alive_[i] == 0 || is_input_[i] != 0) { acc_[i] = 0.0F; continue; }
        if (now_ <= refr_end_[i]) { acc_[i] = 0.0F; continue; }   // refractaria: descarta la corriente
        float input = acc_[i];
        acc_[i] = 0.0F;
        if (noisy_[i] != 0) input += noise_sigma_ * rng_.normal();
        // Ticks sin corriente desde la última actualización: solo decaimiento.
        const std::uint64_t idle = now_ - last_tick_[i] - 1;
        float v = v_[i];
        if (idle > 0) v *= decay_pow(idle);
        v = v * decay_m_ + input;
        ++neuron_updates_;
        v = std::max(v, v_min_);
        if (v >= threshold_[i]) {
            v = v_reset_;
            refr_end_[i] = now_ + refractory_;
            spiked_.push_back(i);
        }
        v_[i] = v;
        last_tick_[i] = now_;
    }

    for (const std::uint32_t id : input_spikes)
        if (id < n_ && alive_[id] != 0 && is_input_[id] != 0) spiked_.push_back(id);

    for (const std::uint32_t id : spiked_) {
        for (std::uint32_t k = out_begin_[id]; k < out_end_[id]; ++k) {
            const OutSynapse& s = out_[k];
            if (s.delay > 1) {
                ring_[(now_ + s.delay - 1) % kSlots].push_back({s.post, s.weight});
            } else {
                acc_[s.post] += s.weight;
                touch(s.post);
            }
        }
    }
    auto& slot = ring_[now_ % kSlots];
    for (const Transit& t : slot) {
        acc_[t.post] += t.weight;
        touch(t.post);
    }
    slot.clear();
    return spiked_;
}

} // namespace drhen::lab
