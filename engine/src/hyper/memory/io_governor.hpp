// Device-independent control metadata only. Weight storage, pinning and reads belong to Engine.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
namespace hyperstrata::memory {
struct ReadLane {
    std::atomic<uint64_t> bytes{0}, ns{0}, samples{0}, errors{0}, active_bytes{0};
    std::atomic<uint64_t> ns_per_byte_q16{0}; // successful service time; excludes waiting in the FIFO
    void finish(uint64_t n, uint64_t dt, bool ok) noexcept {
        if (!ok) {
            errors.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        bytes.fetch_add(n, std::memory_order_relaxed);
        if (!n || !dt || dt > 30000000000ull)
            return;
        ns.fetch_add(dt, std::memory_order_relaxed);
        const uint64_t value = std::max<uint64_t>(1, (dt << 16) / n);
        auto old = ns_per_byte_q16.load(std::memory_order_relaxed);
        while (!ns_per_byte_q16.compare_exchange_weak(old, old ? (7 * old + value) / 8 : value,
                                                      std::memory_order_relaxed)) {
        }
        samples.fetch_add(1, std::memory_order_relaxed);
    }
    double cost_ns(uint64_t n) const noexcept {
        if (!n)
            return 0;
        if (samples.load(std::memory_order_relaxed) < 8)
            return -1;
        return double(n) * double(ns_per_byte_q16.load(std::memory_order_relaxed)) / 65536.0;
    }
};
class FileGovernor {
    struct Forecast {
        int32_t expert = -1, slot = -1;
        uint8_t rank = 0;
        bool needed = false, ready = false;
    };
    struct Band {
        uint32_t count = 0, ready = 0, used = 0;
    };
    struct Layer {
        std::array<Band, 16> band{};
        std::array<Forecast, 16> pending{};
        uint8_t n = 0;
        int64_t pos = -1;
        uint64_t born = 0, lead_ns = 0;
        uint32_t lead_samples = 0, turns = 0, fresh = 0;
        bool visited = false;
    };
    std::array<Layer, 256> layer_{};
    uint64_t dequeue_turn_ = 0; // accessed only under the pool's queue lock
    static double prob(const Band &b) { return double(b.ready + 2u) / double(b.count + 4u); }

  public:
    bool predict = false, observe = false, multi = false;
    bool live_trace=false; uint64_t next_trace_ns=0; // optional stderr snapshots; engine-thread only
    int volumes = 0; // immutable once worker jobs become visible
    uint64_t byte_cap = 32ull << 20;
    uint64_t last_pressure_check = 0, pressure_skips = 0;
    bool low_memory = false; // engine-thread only; affects speculative reads, never a demand

    static constexpr int lanes =
        17; // zero=unknown. Different mounted volumes need not mean different hardware.
    std::array<ReadLane, lanes> lane{};
    std::atomic<uint64_t> spec_bytes{0};
    uint64_t proposals = 0, labels = 0, used = 0, ready = 0, unknown = 0, limited = 0, hard_limit = 0,
             probes = 0, reordered = 0;
    std::atomic<uint64_t> lane_picks{0};
    // Three 8-bit aggregate counts per layer/rank; histories are read only as a weak prior.
    // Time/byte service calibration and per-expert state are never serialized.
    void export_history(uint8_t *b) const noexcept {
        for (const auto &l : layer_)
            for (const auto &r : l.band) {
                *b++ = (uint8_t)r.count;
                *b++ = (uint8_t)r.used;
                *b++ = (uint8_t)r.ready;
            }
    }
    void import_history(const uint8_t *b) noexcept {
        for (auto &l : layer_)
            for (auto &r : l.band) {
                const unsigned n = *b++, used = *b++, timely = *b++;
                if (!n || n > 128 || used > n || timely > used)
                    continue;
                const unsigned weak = (std::min)(n, 4u);
                r.count = weak;
                r.used = (used * weak + n / 2) / n;
                r.ready = (timely * weak + n / 2) / n;
            }
    }
    void boundary() noexcept {
        for (auto &l : layer_) {
            l.pos = -1;
            l.n = 0;
            l.visited = false;
        }
    }
    void enter(int il, int64_t pos, uint64_t now) noexcept {
        if (il < 0 || (size_t)il >= layer_.size())
            return;
        Layer &l = layer_[(size_t)il];
        if (l.pos != pos)
            return;
        if (!l.visited && now > l.born && now - l.born < 1000000000ull) {
            uint64_t dt = now - l.born;
            l.lead_ns = l.lead_ns ? (7 * l.lead_ns + dt) / 8 : dt;
            l.lead_samples = (std::min)(l.lead_samples + 1u, 1000000u);
        }
        l.visited = true;
    }
    void request(int il, int64_t pos, int e, int32_t slot, bool available) noexcept {
        if (il < 0 || (size_t)il >= layer_.size())
            return;
        Layer &l = layer_[(size_t)il];
        if (l.pos != pos || !l.visited)
            return;
        for (uint8_t i = 0; i < l.n; i++) {
            Forecast &p = l.pending[i];
            if (p.expert == e && p.slot == slot && !p.needed) {
                p.needed = true;
                p.ready = available;
            }
        }
    }
    // Close only a consecutive completed token. An unvisited layer is not evidence that no guess was used.
    void begin(int il, int64_t pos, uint64_t now) noexcept {
        if (il < 0 || (size_t)il >= layer_.size())
            return;
        auto &l = layer_[(size_t)il];
        if (l.visited && l.pos >= 0 && pos > 0 && l.pos == pos - 1)
            for (uint8_t i = 0; i < l.n; i++) {
                const auto &p = l.pending[i];
                auto &b = l.band[p.rank];
                if (b.count >= 128) {
                    b.count /= 2;
                    b.ready /= 2;
                    b.used /= 2;
                }
                ++b.count;
                b.ready += p.ready;
                b.used += p.needed;
                l.fresh = (std::min)(l.fresh + 1u, 1000000u);
                ++labels;
                ready += p.ready;
                used += p.needed;
            }
        l.n = 0;
        l.born = now;
        l.visited = false;
        l.pos = pos;
        ++l.turns;
    }
    void published_guess(int il, int e, int32_t slot, int rank) noexcept {
        if (il < 0 || (size_t)il >= layer_.size() || rank < 0 || rank >= 16)
            return;
        auto &l = layer_[(size_t)il];
        if (l.n < l.pending.size())
            l.pending[l.n++] = {e, slot, (uint8_t)rank, false, false};
    }
    bool fits(uint64_t payload, int queued) const noexcept {
        const auto reserved = spec_bytes.load(std::memory_order_relaxed);
        return payload && reserved <= byte_cap && payload <= byte_cap - reserved && queued >= 0 &&
               queued <= 960;
    }
    // One layer ahead; dynamically changes the WIDTH of that layer's speculative window [0, original k].
    // Exposed service time is a conservative serial-reader estimate (parallelism is not assumed).
    int width(int il, int base, double copy_ns, bool &calibrated) noexcept {
        calibrated = false;
        ++proposals;
        if (il < 0 || (size_t)il >= layer_.size() || base < 1)
            return base;
        auto &l = layer_[(size_t)il];
        uint64_t trials = 0, timely = 0, needed = 0;
        for (auto &b : l.band) {
            trials += b.count;
            timely += b.ready;
            needed += b.used;
        }
        if (trials < 16 || l.fresh < 8 || l.lead_samples < 8 || !std::isfinite(copy_ns) || copy_ns <= 0) {
            ++unknown;
            return base;
        }
        calibrated = true;
        int cap = 0;
        if (timely * 8 >= trials) {
            const double rate = double(timely) / trials;
            const double slots = std::min<double>(base, double(l.lead_ns) / copy_ns);
            cap = std::clamp(int(std::floor(slots * (0.5 + 0.5 * rate))), 0, base);
        }
        // Bad or late predictions stop; one periodically admitted probe can recover on a new topic.
        // Observe continues the old policy, so all of its predictions are already probes.
        if (cap == 0 && l.turns % (needed ? 8u : 16u) == 0) {
            cap = 1;
            ++probes;
        }
        if (cap < base)
            ++limited;
        return cap;
    }
    // Subsequent visits use observed P(ready and used | candidate rank). The secondary weight uses only
    // already-collected profile+use counts (e.g. the opt-in persisted --profile), never modifies router
    // logits.
    template <class Frequency>
    void order(int il, int n, const int32_t *ids, std::array<int, 16> &out, Frequency freq) {
        for (int i = 0; i < n; ++i)
            out[(size_t)i] = i;
        if (il < 0 || (size_t)il >= layer_.size() || n < 2)
            return;
        auto &l = layer_[(size_t)il];
        uint32_t total = 0;
        for (auto &b : l.band)
            total += b.count;
        if (total < 24)
            return;
        std::array<double, 16> scores{}, prior{};
        double best = 1;
        for (int i = 0; i < n; ++i) {
            prior[i] = std::log1p((std::max)(0., freq(ids[i])));
            best = (std::max)(best, prior[i]);
        }
        for (int i = 0; i < n; ++i) {
            // Keep an unobserved rank's original preference instead of treating ignorance as failure;
            // sort only observed positions below, so unsupported ranks cannot jump near the front.
            scores[i] = prob(l.band[i]) * (0.8 + 0.2 * prior[i] / best);
        }
        std::array<int, 16> positions{}, entries{};
        int m = 0;
        for (int i = 0; i < n; ++i)
            if (l.band[i].count >= 4) {
                positions[m] = i;
                entries[m++] = i;
            }
        std::sort(entries.begin(), entries.begin() + m,
                  [&](int a, int b) { return scores[a] != scores[b] ? scores[a] > scores[b] : a < b; });
        for (int i = 0; i < m; ++i) {
            out[positions[i]] = entries[i];
            if (entries[i] != positions[i])
                ++reordered;
        }
    }
    // Called with the queue mutex held. Never cross the demand/speculative boundary or touch a page job.
    // Charge active bytes before unlock. On every fourth pick retain FIFO even on a permanently busy volume.
    template <class Queue> typename Queue::value_type take(Queue &q) {
        auto first = q.begin(), chosen = first;
        if (multi && volumes >= 2 && ++dequeue_turn_ % 4 != 0 && first->lane && first->lane < lanes) {
            auto score = [&](const auto &job) {
                auto &s = lane[job.lane];
                return s.cost_ns(s.active_bytes.load(std::memory_order_relaxed) + job.n);
            };
            const double fifo = score(*first);
            double best = fifo;
            if (fifo > 0)
                for (auto p = first + 1; p != q.end() && p - first < 32 && p->demand == first->demand; ++p) {
                    if (!p->lane || p->lane == first->lane || p->lane >= lanes)
                        continue;
                    const double c = score(*p);
                    if (c > 0 && c < best && c <= 0.8 * fifo) {
                        best = c;
                        chosen = p;
                    }
                }
        }
        auto job = *chosen;
        if (chosen == first)
            q.pop_front();
        else {
            q.erase(chosen);
            lane_picks.fetch_add(1, std::memory_order_relaxed);
        }
        lane[job.lane].active_bytes.fetch_add(job.n, std::memory_order_relaxed);
        return job;
    }
};
} // namespace hyperstrata::memory
