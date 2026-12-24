// HyperStrata: a veto on existing speculative cache swaps, never on a demand read.
// Only the engine thread owns this state. Transfer timing is published with Swap::kSent.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hyperstrata::memory {
struct CopyShape {
    uint64_t h2d = 0, d2h = 0; // exact payload bytes, never assumed equal
    bool operator==(const CopyShape &r) const { return h2d == r.h2d && d2h == r.d2h; }
};
enum class Admission { unmeasured, admitted, deferred };
// Is every transfer for this pair accounted for on the measured follower stream?
// Unknown sources/bounded read pools, outstanding loan/refill and alternate formats stay on baseline.
inline bool timed_direct_pair(bool compute_stream_d2h, bool pinned, bool has_spare, bool read_pool,
                              bool alternate_format, bool loan, bool demand_refill) noexcept {
    return !compute_stream_d2h && pinned && has_spare && !read_pool && !alternate_format && !loan &&
           !demand_refill;
}

// A single-owner, fixed-size model. Time is microseconds everywhere. No allocation,
// synchronization or dependency on CUDA. Samples in each bucket describe the same
// byte counts and direction. An unknown shape never inherits another shape's timing.
class HepAdmission {
  public:
    static constexpr int horizon = 8, minimum = 8;
    static constexpr size_t expiry_buckets = 17, tickets_per_bucket = 32;
    static constexpr size_t max_tickets = expiry_buckets * tickets_per_bucket;
    bool adaptive_horizon = false;
    struct Counts {
        uint64_t completed = 0, labels = 0, useful = 0, missed_labels = 0;
        uint64_t unmeasured = 0, admitted = 0, deferred = 0;
        uint64_t window4 = 0, window8 = 0, window16 = 0, cooldown = 0;
        uint64_t sampled_h2d = 0, sampled_d2h = 0;
        double sampled_copy_us = 0;
    } counts;
    struct Route {
        int64_t uses;
        bool resident;
    };
    uint64_t epoch() const { return epoch_; }
    uint64_t steps() const { return step_; }
    double credit_us() const { return credit_; }
    bool live = false; // eligible one-token eval scope, never read by background threads
    // A discontinuity must not transfer read-ahead credit or future-use labels to another request.
    // Copy timings for the identical geometry/device remain valid; outcome calibration starts fresh.
    void boundary() {
        ++epoch_;
        step_ = 0;
        credit_ = carry_for_ = spent_ = 0;
        eval_time_ = {};
        for (auto &ring : cohorts_)
            ring.n = 0;
        for (auto &t : timings_) {
            t.labels = {};
            t.next_probe = 0;
        }
    }

    void transfer(CopyShape shape, double elapsed_us) {
        if (!shape.h2d || !valid(elapsed_us))
            return;
        auto *slot = find(shape, true);
        if (!slot)
            return;
        slot->service.insert(elapsed_us);
        ++counts.completed;
        counts.sampled_h2d += shape.h2d;
        counts.sampled_d2h += shape.d2h;
        counts.sampled_copy_us += elapsed_us;
    }

    // Register only *published* weights. The caller supplies real routed counts at publication.
    void publish(CopyShape shape, size_t in, size_t out, int64_t from, int64_t to) {
        auto *slot = find(shape, false);
        if (!slot || in == out || from < 0 || to < 0)
            return;
        int look = horizon;
        if (adaptive_horizon && slot->labels.n >= minimum && slot->service.n >= minimum &&
            eval_time_.n >= minimum) {
            const auto frac = slot->service.mean() / eval_time_.mean();
            if (slot->labels.mean() >= 0.75 && frac <= 0.15)
                look = 4;
            else if (slot->labels.mean() < 0.25 || frac >= 0.35)
                look = 16;
        }
        auto &cohort = cohorts_[(step_ + (uint64_t)look) % expiry_buckets];
        if (cohort.n == cohort.a.size()) {
            ++counts.missed_labels;
            return;
        }
        if (look == 4)
            ++counts.window4;
        else if (look == 16)
            ++counts.window16;
        else
            ++counts.window8;
        cohort.a[cohort.n++] = {in, out, from, to, 0, 0, static_cast<uint8_t>(slot - timings_.data()), true};
    }

    // Route counters are read only for promoted/victim pairs in the recent horizon, not every expert.
    // Count exact resident-demand hits and hypothetical victim hits while the victim remains absent.
    // Treat any residency change as censored, not a miss (avoids measuring a different pair).
    template <class Lookup> void finish_eval(double elapsed_us, Lookup lookup) {
        if (!valid(elapsed_us)) {
            boundary();
            return;
        }
        eval_time_.insert(elapsed_us);
        for (auto &c : cohorts_) {
            for (size_t j = 0; j < c.n; ++j) {
                auto &t = c.a[j];
                if (!t.valid)
                    continue;
                const Route in = lookup(t.in), out = lookup(t.out);
                if (!in.resident || out.resident || in.uses < t.a || out.uses < t.b) {
                    t.valid = false;
                    continue;
                }
                // Compare counts in the whole horizon. This form cannot overflow addition for
                // valid monotonically growing int64 counters (individual deltas telescope).
                t.hits += in.uses - t.a;
                t.loss += out.uses - t.b;
                t.a = in.uses;
                t.b = out.uses;
            }
        }
        ++step_;
        auto &done = cohorts_[step_ % expiry_buckets];
        for (size_t j = 0; j < done.n; ++j) {
            const auto &t = done.a[j];
            if (!t.valid) {
                ++counts.missed_labels;
                continue;
            }
            const bool useful = t.hits > t.loss;
            timings_[t.cls].labels.insert(useful ? 1.0 : 0.0);
            ++counts.labels;
            counts.useful += useful;
        }
        done.n = 0;
        // Credit accrues only for completed, measured single-token inference, never user idle time.
        // Normally two shares can be banked; an expensive, recurring pair may save for one copy. The fraction
        // is a policy parameter (not a fitted cost); cost and demand outcomes below are actual measurements.
        const double share = 0.20 * eval_time_.mean();
        credit_ = (std::min)(credit_ + share, (std::max)(2.0 * share, carry_for_));
        spent_ = 0;
        carry_for_ = 0; // a costly candidate must recur to reserve more than two ordinary shares
    }

    Admission decide(CopyShape shape) {
        auto *t = find(shape, false);
        if (!t || eval_time_.n < minimum || t->service.n < minimum || t->labels.n < minimum) {
            ++counts.unmeasured;
            return Admission::unmeasured;
        }
        // Positive net route-demand rate discounts the available bandwidth of speculative work.
        // Conservative floor prevents deadlock after a run of bad guesses; demand never spends credit.
        const double rate = (std::max)(0.125, t->labels.mean());
        const double debit = t->service.mean() / rate;
        if (!std::isfinite(debit) || debit <= 0) {
            ++counts.unmeasured;
            return Admission::unmeasured;
        }
        const bool poor = adaptive_horizon && t->labels.n >= 24 && t->labels.mean() < 0.125;
        if (poor && step_ < t->next_probe) {
            carry_for_ = (std::max)(carry_for_, debit);
            ++counts.cooldown;
            ++counts.deferred;
            return Admission::deferred;
        }
        const double regular = 0.4 * eval_time_.mean();
        if (debit > credit_ || (debit <= regular && regular - spent_ < debit)) {
            carry_for_ = (std::max)(carry_for_, debit);
            ++counts.deferred;
            return Admission::deferred;
        }
        if (poor)
            t->next_probe = step_ + 16;
        credit_ -= debit;
        spent_ += debit;
        ++counts.admitted;
        return Admission::admitted;
    }

  private:
    // A small rolling window permits recovery after other workloads or a subject change.
    template <size_t N> struct Mean {
        std::array<double, N> x{};
        size_t n = 0, next = 0;
        double sum = 0;
        void insert(double v) {
            if (n < N)
                ++n;
            else
                sum -= x[next];
            x[next] = v;
            next = (next + 1) % N;
            sum += v;
        }
        double mean() const { return n ? sum / n : 0; }
    };
    static bool valid(double v) { return std::isfinite(v) && v > 0 && v <= 1000000.0; }
    struct Cost {
        CopyShape shape;
        Mean<32> service;
        Mean<64> labels;
        uint64_t next_probe = 0;
    };
    struct Ticket {
        size_t in, out;
        int64_t a, b, hits, loss;
        uint8_t cls;
        bool valid;
    };
    struct Cohort {
        std::array<Ticket, tickets_per_bucket> a{};
        size_t n = 0;
    };
    std::array<Cost, 8> timings_{};
    std::array<Cohort, expiry_buckets> cohorts_{};
    Mean<16> eval_time_;
    uint64_t step_ = 0, epoch_ = 1;
    double credit_ = 0, carry_for_ = 0, spent_ = 0;
    Cost *find(CopyShape shape, bool create) {
        if (!shape.h2d)
            return nullptr;
        for (auto &t : timings_) {
            if (t.shape == shape)
                return &t;
            if (create && t.shape.h2d == 0) {
                t.shape = shape;
                return &t;
            }
        }
        return nullptr;
    }
};
} // namespace hyperstrata::memory
