// src/poly/cpu_experts.hpp - routed experts computed on the CPU from their GGUF bytes.
//
// The dot products and the activation quantizers are Strata's quant layer's (strata/quant), which gives the bits of
// ggml-cpu's for the same rows, so an expert here still computes what llama.cpp's CPU backend computes for the same
// tensor.  (Float tensors are the exception: cpu_experts.cpp.)  The workers are this file's own: the pool
// in strata/kernels/cpu/pool.hpp is built around the other model's expert blob.
#pragma once

#include "strata/quant/dot.hpp"
#include "strata/quant/tmac.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {

/// Runs fn(0..n-1) on the workers and the calling thread, and returns when all of them are done.  A call from
/// inside fn does its work on the thread it is on.
class Workers {
public:
    explicit Workers(int threads);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    void run(int n, const std::function<void(int)>& fn);
    // Explicitly independent indices; callback may not await another index.
    void run_independent(int n, const std::function<void(int)>& fn);
    // Existing ordinary path when the new hybrid scheduler is not actually
    // admitted; opt-in may use guided independent claims.
    void run_hybrid_independent(int n,const std::function<void(int)>& fn);
    bool hybrid_ready() const noexcept { return hybrid_ready_.load(std::memory_order_acquire); }
    int64_t hybrid_batches() const noexcept {return hybrid_batches_.load(std::memory_order_relaxed);}
    int64_t hybrid_p_tasks() const noexcept {return hybrid_p_tasks_.load(std::memory_order_relaxed);}
    int64_t hybrid_e_tasks() const noexcept {return hybrid_e_tasks_.load(std::memory_order_relaxed);}
    int64_t hybrid_saved_claims() const noexcept {return hybrid_saved_claims_.load(std::memory_order_relaxed);}
    int threads() const { return (int) th_.size() + 1; }
    int64_t adaptive_batches() const noexcept { return adaptive_batches_.load(std::memory_order_relaxed); }
    int64_t adaptive_chunked_batches() const noexcept { return adaptive_chunked_batches_.load(std::memory_order_relaxed); }
    /// --pin-workers: worker i (not the calling thread) runs on CPU cpus[i % size] from now on.  The workers pinned;
    /// 0 if unsupported (Linux and single-group Windows are supported).
    int pin(const std::vector<int>& cpus,bool transactional=false);

private:
    // Every thread takes tasks from next and counts what it ran down from left once, when it finds no more: with a
    // count down a task, and both counts in one cache line, an empty batch of 32 tasks took 11 us of 32 threads.
    struct Batch {
        const std::function<void(int)>* fn;
        int n;
        int chunk = 1;
        bool bounded_claim = false;
        bool hybrid_guided=false;
        int participants=1;
        int performance_chunk=1, efficiency_chunk=1;
        alignas(64) std::atomic<int> next{0};
        alignas(64) std::atomic<int> left{0};
        alignas(64) std::atomic<int64_t> p_tasks{0}, e_tasks{0}, saved_claims{0};
        // Exception path only: the first failing task publishes its exception.
        // Batch storage and callable cannot go away before all already-taken
        // tasks finish. Reading failed happens after left and Busy are drained.
        std::atomic_flag failure_claimed=ATOMIC_FLAG_INIT;
        std::exception_ptr failed;

    };
    // A worker's mark that it may hold a Batch pointer, on a line of its own: run() waits for every one of them to
    // be down before its Batch goes.  One count of them all was two writes a worker to the same line, every batch.
    struct alignas(64) Busy {
        std::atomic<int> on{0};
        std::atomic<int> kind{0}; // 0 caller/unverified, 1 pinned P, 2 pinned E
    };
    void loop(int i);
    void run_impl(int n, const std::function<void(int)>& fn, bool independent);
    static bool drain(Batch& b,int kind=0);
    void classify_pins(const std::vector<int>& cpus,int pinned);

    std::vector<std::thread> th_;
    std::vector<Busy> busy_;                     ///< a worker's Busy
    alignas(64) std::atomic<Batch*> cur_{nullptr};   ///< every idle worker reads it in a loop
    alignas(64) std::atomic<int> sleepers_{0};
    std::mutex one_;                             ///< one batch at a time: on several cards, each card's thread posts
    alignas(64) std::atomic<uint32_t> posted_{0};   ///< counts the batches: what a sleeping worker waits on
    std::atomic<bool> quit_{false};
    alignas(64) std::atomic<int> adaptive_spin_us_{256};
    std::chrono::steady_clock::time_point adaptive_finished_{};
    std::atomic<int64_t> adaptive_batches_{0}, adaptive_chunked_batches_{0};
    std::atomic<bool> hybrid_ready_{false};
    std::atomic<int64_t> hybrid_batches_{0},hybrid_p_tasks_{0},hybrid_e_tasks_{0},hybrid_saved_claims_{0};
};

/// A logical CPU for --pin-workers: its number, its physical core (package and core), and whether it is an
/// efficiency core of a hybrid CPU.
struct CpuSlot {
    int cpu = 0;
    int core = 0;
    bool efficient = false;
};

/// The order --pin-workers auto gives the workers the CPUs in: one thread of each performance core but the first,
/// then the efficiency cores, then the performance cores' second threads, then the first core's.  While the
/// workers are fewer, the first core and the second threads stay to the calling thread and the GPU driver's threads,
/// and two workers do not share a core.  (Measured on an i9-12900H: workers on both threads of the P-cores were
/// slower than one a core.)
std::vector<int> worker_cpu_order(std::vector<CpuSlot> cpus);
/// The CPUs this process may run on, with core and kind: Linux sysfs or single-group Win32; empty elsewhere.
std::vector<CpuSlot> cpu_slots();
/// Explicit opt-in; auto pin only a known permissible mixed-core CPU topology.
bool hybrid_claims_requested() noexcept;
bool hybrid_auto_pin_allowed();
std::vector<int> hybrid_worker_order(int workers);
/// Optional HYPERSTRATA_CPU_POLICY=physical|pcores; default uses the legacy recommendation.
/// Uses the *permitted* CPUs (sched affinity/single-group Win32), not all installed CPUs.
/// Never raises the supplied NUMA/quota-bounded ceiling. Includes the calling thread.
int policy_threads(const char* policy, int legacy_or_quota_ceiling);
/// Auto pin order corresponding to the policy. Empty/default retains worker_cpu_order.
std::vector<int> policy_cpu_order(const char* policy,const std::vector<CpuSlot>& slots);
/// A CPU list such as "2,4,6-9" into its numbers; false on anything else.
bool parse_cpu_list(const std::string& s, std::vector<int>& out);

/// A thread of its own that runs one function at a time beside the caller: start() hands it over, finish() returns
/// once it has run and throws what it threw.  Workers::run() returns when every task of a batch is done, so work
/// handed to one of its tasks held the whole batch up while it ran.
class Aside {
public:
    Aside();
    ~Aside();
    Aside(const Aside&) = delete;
    Aside& operator=(const Aside&) = delete;

    void start(const std::function<void()>& fn);
    // The borrowed callback must live through finish(); disallow accidental
    // implicit temporaries/rvalue functions without paying a copy per layer.
    void start(std::function<void()>&&) = delete;
    void start(const std::function<void()>&&) = delete;
    void finish();
    // Wait cooperatively after GPU submissions, when many CPU workers are
    // already competing for host bandwidth. Existing overlap users keep spin.
    void finish_parked();

private:
    void loop();

    const std::function<void()>* fn_ = nullptr;
    std::exception_ptr failed_;
    alignas(64) std::atomic<uint32_t> posted_{0};
    alignas(64) std::atomic<uint32_t> done_{0};
    std::atomic<bool> sleeping_{false}, quit_{false};
    std::thread th_;   ///< last: the constructor starts it, and loop() reads the members above
};

/// One routed expert of a token: its three matrices in the GGUF, its router weight, and which of the call's tokens
/// it is for.
struct CpuExpert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float weight;
    int row = 0;
    float gate_scale = 1.f, up_scale = 1.f;   ///< NVFP4's global scales (ExpertScales), on the products
    // Optional T-MAC repacked bit-plane cold-expert weights (null when inactive or evicted from VRAM).
    const uint8_t* tmac_gate = nullptr;
    const uint8_t* tmac_up = nullptr;
    const uint8_t* tmac_down = nullptr;
    strata::quant::TmacFormat tmac_gu_fmt{};
    strata::quant::TmacFormat tmac_u_fmt{};
    strata::quant::TmacFormat tmac_d_fmt{};
};

/// Checks that ggml-cpu has a dot product for both types.  Call once per layer format at load.
bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err);

/// The product cpu_experts() takes four weight rows at a time with for weights of `type`, one activation row against
/// rows w, w + row_bytes, ... (`four`), and the one-row product whose bits each of its values is (`one`); both null where
/// it takes one row at a time.  For cpu_x4_test.
struct CpuDotX4 {
    void (*one)(int n, float* s, const void* w, const void* a) = nullptr;
    void (*four)(int n, float out[4], const void* w, size_t row_bytes, const void* a) = nullptr;
};
CpuDotX4 cpu_dot_x4(int type);

/// The several-activation-rows dot selected for CPU experts, including PolyStrata's own kernels.
quant::DotRowsFn cpu_dot_rows(quant::Type type, quant::Arith arith) noexcept;

/// PolyStrata's MXFP4 AVX-512 expert kernels (cpu_mxfp4_avx512.cpp); null on other CPU ISAs.
using Mxfp4RowsScalesFn = void (*)(int n, int rows, float* s, const void* w, const void* const* a,
                                  const float* const* dy);
using Mxfp4X2RowsPrepFn = void (*)(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                                  const void* const* qpack, const float* const* dy, const void* const* seeds);
using Mxfp4PrepFn = void (*)(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy,
                             void* const* seeds);
using Mxfp4X2RowsSignFn = void (*)(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                                    const void* const* qpack, const float* const* dy);
using Mxfp4PrepSignFn = void (*)(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy);

/// A weight row against several Q8_0 activation rows with precomputed float block scales.
Mxfp4RowsScalesFn cpu_dot_rows_scales(quant::Type type, quant::Arith arith) noexcept;
/// Two weight rows sharing prepared Q8_0 activations (+12 bias seed kernel).
Mxfp4X2RowsPrepFn cpu_x2_rows_prep(quant::Type type, quant::Arith arith) noexcept;
Mxfp4PrepFn cpu_mxfp4_prep(quant::Arith arith) noexcept;
/// Two weight rows with the sign trick (packed codes and scales only).
Mxfp4X2RowsSignFn cpu_x2_rows_sign(quant::Type type, quant::Arith arith) noexcept;
Mxfp4PrepSignFn cpu_mxfp4_prep_sign(quant::Arith arith) noexcept;

/// For each of `rows` tokens, with n_embd values of x and of out each:
/// out = sum over the token's experts of weight * down(silu(min(gate x, limit)) * clamp(up x, -limit, limit)),
/// or with `gelu` of weight * down(gelu(gate x) * up x), in the tanh form of GELU the GPU experts compute, or with
/// situ_beta above 0 of weight * down(beta * tanh(gate x / beta) * sigmoid(gate x) * lb * tanh(up x / lb)) (lb 0: up x).
/// The n experts come token after token, a token's together.  An expert that several of the tokens use is read
/// once for all of them: reading it is most of the work.  A token's result is the one it has in a call of its own.
/// `meanwhile`, when given, is run once by one of the threads, beside the first products.  It must not throw.
/// u_type is up's type: gate's in every file but the few that quantize the two apart.
/// `late`, when given, marks the experts whose weights are still being read: their products come after the others',
/// and `wait(j)` is called before experts[j]'s are read.  The sums are as without them.
void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile = nullptr, const uint8_t* late = nullptr,
                 const std::function<void(int)>* wait = nullptr, float situ_beta = 0.f, float situ_lb = 0.f,
                 bool ungated_sqrelu = false);

}  // namespace strata::poly
