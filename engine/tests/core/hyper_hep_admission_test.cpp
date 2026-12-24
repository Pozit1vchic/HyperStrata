#include "../../src/hyper/memory/hep_admission.hpp"
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
using namespace hyperstrata::memory;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x);                                   \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (false)

static constexpr CopyShape payload{3342336, 3342336}; // 3.1875 MiB each way, not observed GPU time.
struct Fixture {
    HepAdmission p;
    std::array<HepAdmission::Route, 4> r{{{0, true}, {0, false}, {0, true}, {0, false}}};
    void step(double us) {
        p.finish_eval(us, [&](size_t k) { return r.at(k); });
    }
    void prime(double us_copy, int positive, double eval_us = 1000.0) {
        for (int i = 0; i < 8; i++) {
            p.transfer(payload, us_copy);
            p.publish(payload, 0, 1, r[0].uses, r[1].uses);
        }
        // Publish the exact same ids eight times only to make a controlled calibration population.
        if (positive)
            ++r[0].uses;
        else
            ++r[1].uses;
        for (int i = 0; i < 8; i++)
            step(eval_us);
        CHECK(p.counts.labels == 8 && p.counts.useful == (positive ? 8u : 0u));
    }
};
static void eligibility() {
    for (unsigned i = 0; i < 128; i++) {
        const bool ok = timed_direct_pair(i & 1, i & 2, i & 4, i & 8, i & 16, i & 32, i & 64);
        CHECK(ok == (i == 6)); // direct pinned, spare ready; nothing unobserved, no demand ahead
    }
}
static void missing_measurement() {
    Fixture f;
    for (double us :
         {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1.1e6})
        f.p.transfer(payload, us);
    f.p.transfer({0, 0}, 123);
    CHECK(!f.p.counts.completed);
    CHECK(f.p.decide(payload) == Admission::unmeasured);
    for (int i = 0; i < 8; i++) {
        f.p.transfer(payload, 300);
        f.step(1000);
    }
    CHECK(f.p.decide(payload) == Admission::unmeasured); // measured copy and eval alone are insufficient
    for (int i = 0; i < 8; i++)
        f.p.publish(payload, 0, 1, 0, 0);
    ++f.r[0].uses;
    for (int i = 0; i < 7; i++)
        f.step(1000);
    CHECK(!f.p.counts.labels);
    f.step(1000);
    CHECK(f.p.decide({payload.h2d, 0}) == Admission::unmeasured);
    CHECK(f.p.decide({payload.h2d + 1, payload.d2h}) == Admission::unmeasured);
    CHECK(f.p.counts.sampled_h2d == 8 * payload.h2d && f.p.counts.sampled_d2h == 8 * payload.d2h);
    CHECK(f.p.counts.sampled_copy_us == 2400.);
}
static void budget_and_recovery() {
    Fixture p;
    p.prime(100, 1); // 100 us with eight net-positive labels; budgets use measured 1 ms/eval
    double initial = p.p.credit_us();
    int accepted = 0;
    for (int i = 0; i < 10; i++)
        accepted += p.p.decide(payload) == Admission::admitted;
    CHECK(initial == 400 && accepted == 4 && p.p.credit_us() == 0.);
    p.step(1000);
    CHECK(p.p.credit_us() == 200 && p.p.decide(payload) == Admission::admitted);
    Fixture n;
    n.prime(100, 0);
    CHECK(n.p.decide(payload) ==
          Admission::deferred); // discount grows debit to 800 us, but real transfer stays 100 us
    n.step(1000);
    CHECK(n.p.decide(payload) == Admission::deferred);
    n.step(1000);
    CHECK(n.p.decide(payload) == Admission::admitted); // no starvation, no extra device slots
    CHECK(n.p.credit_us() == 0);
    Fixture cold;
    cold.prime(8000, 1); // repeated large but measured trade can earn one transfer; no burst
    int issued = 0;
    for (int k = 0; k < 200; k++) {
        issued += cold.p.decide(payload) == Admission::admitted;
        cold.step(1000);
    }
    CHECK(issued <= 5 && issued >= 4);
    cold.p.boundary();
    CHECK(cold.p.credit_us() == 0 && cold.p.steps() == 0);
    CHECK(cold.p.decide(payload) == Admission::unmeasured);
}
static void resident_and_epoch() {
    Fixture f;
    f.p.transfer(payload, 99);
    for (int i = 0; i < 35; i++)
        f.p.publish(payload, 0, 1, 0, 0);
    CHECK(f.p.counts.missed_labels == 3); // bounded even with more concurrent completions than cohort slots
    f.step(1000);
    ++f.r[0].uses;
    f.r[0].resident = false;
    f.step(1000);
    f.r[0].resident = true;
    for (int i = 0; i < 6; i++)
        f.step(1000);
    CHECK(f.p.counts.labels == 0 && f.p.counts.missed_labels == 35);
    f.p.publish(payload, 0, 1, 1, 0);
    f.r[1].resident = true;
    for (int i = 0; i < 8; i++)
        f.step(1000);
    CHECK(f.p.counts.missed_labels == 36); // victim reintroduced independently: cannot attribute outcome
    f.r[1].resident = false;
    f.p.publish(payload, 0, 1, 2, 0);
    for (int i = 0; i < 8; i++)
        f.step(1000);
    CHECK(f.p.counts.missed_labels == 37); // reset/non-monotone counters are censored
    uint64_t gen = f.p.epoch();
    f.p.publish(payload, 0, 1, 1, 0);
    f.step(0);
    CHECK(gen != f.p.epoch() && !f.p.steps());
    for (int i = 0; i < 8; i++)
        f.step(1000);
    CHECK(!f.p.counts.labels); // no label leaks across request/prefill discontinuity
    for (int i = 1; i <= 16; i++)
        f.p.transfer({(uint64_t)i, 0}, 5);
    CHECK(f.p.counts.completed == 8); // eighth shape is last, full table does not grow
}
static void observed_budgets() {
    uint32_t seed = 12345678;
    auto random = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return seed;
    };
    for (int run = 0; run < 100; run++) {
        Fixture f;
        const double us = 20 + random() % 4000, eval = 100 + random() % 15000;
        const int positive = run % 2;
        f.prime(us, positive, eval);
        const double debit = us / (positive ? 1. : 0.125);
        const double start = f.p.credit_us();
        int n = 0;
        for (int j = 0; j < 100; j++) {
            for (int i = 0; i < 1 + (int)(seed % 16); i++)
                n += f.p.decide(payload) == Admission::admitted;
            f.step(eval);
            random();
            CHECK(f.p.credit_us() >= 0);
        }
        CHECK(n * debit <= start + 100 * eval * 0.2 + 1e-5);
    }
}
int main() {
    eligibility();
    missing_measurement();
    budget_and_recovery();
    resident_and_epoch();
    observed_budgets();
    std::puts("HEP admission OK: eligibility, byte/direction-sensitive timing, future-only demand labels, "
              "bounded ownership, calibrated budgets and 100 seeded traces");
}
