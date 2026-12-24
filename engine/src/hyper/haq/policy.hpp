#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace hyperstrata_internal::haq {
// Per tensor/expert key, external monotonically increasing samples. Decisions concern
// precomputation, never change the pointers being used by an in-flight inference.
enum class Advice { hold, prepare, prefer_original };
struct Observation {
    std::uint64_t time_ms = 0, free_bytes = 0, budget_bytes = 0, original_bytes = 0, packed_bytes = 0;
    double bandwidth_mib_s = 0, conversion_ms = 0, predicted_reads = 0, sensitivity = 0;
};
class Hysteresis {
    bool compact_ = false, seen_ = false, switched_ = false;
    std::uint64_t last_ = 0, switch_ms_ = 0;
    unsigned votes_ = 0;

  public:
    Advice observe(const Observation &o) {
        if ((seen_ && o.time_ms <= last_) || !o.budget_bytes || o.free_bytes > o.budget_bytes ||
            !o.original_bytes || !o.packed_bytes || o.packed_bytes >= o.original_bytes ||
            !(std::isfinite(o.bandwidth_mib_s) && o.bandwidth_mib_s > 0) ||
            !(std::isfinite(o.conversion_ms) && o.conversion_ms >= 0) ||
            !(std::isfinite(o.predicted_reads) && o.predicted_reads >= 0 && o.predicted_reads <= 1.e9) ||
            !(std::isfinite(o.sensitivity) && o.sensitivity >= 0 && o.sensitivity <= 1))
            throw std::invalid_argument("invalid HAQ telemetry/monotonic clock");
        seen_ = true;
        last_ = o.time_ms;
        const double headroom = static_cast<double>(o.free_bytes) / o.budget_bytes;
        const double saved_ms = static_cast<double>(o.original_bytes - o.packed_bytes) / (1024. * 1024.) /
                                o.bandwidth_mib_s * 1000. * o.predicted_reads;
        // A sensitive matrix needs more expected savings; even under pressure a
        // costly one-time conversion is not scheduled without a reuse horizon.
        const bool good = std::isfinite(saved_ms) &&
                          saved_ms >= (1.25 + 3. * o.sensitivity) * o.conversion_ms && o.predicted_reads >= 1;
        const bool desire = compact_ ? (headroom >= .28 || o.sensitivity >= .95)
                                     : (headroom <= .12 && o.sensitivity < .80 && good);
        if (!desire) {
            votes_ = 0;
            return Advice::hold;
        }
        if (votes_ < 3)
            ++votes_;
        if (votes_ < 3 || (switched_ && o.time_ms - switch_ms_ < 5000))
            return Advice::hold;
        compact_ = !compact_;
        switched_ = true;
        switch_ms_ = o.time_ms;
        votes_ = 0;
        return compact_ ? Advice::prepare : Advice::prefer_original;
    }
};
} // namespace hyperstrata_internal::haq
