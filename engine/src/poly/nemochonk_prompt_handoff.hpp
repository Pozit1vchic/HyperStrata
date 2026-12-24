// Grouped prompt CPU input handoff. No change to expert assignment or arithmetic.
// Keep this independent of CUDA so the exact issue/wait policy can be exercised on CPU.
#pragma once
#include <cstddef>

namespace strata::poly {
constexpr bool nemo_prompt_late_handoff(bool event_available, bool pipeline, bool draft, int rows) {
    return event_available && pipeline && !draft && rows >= 64;
}
constexpr bool nemo_prompt_router_ahead_eligible(bool pipeline, bool draft, bool recording, int batch, int rows,
                                                 int experts, int latent, std::size_t capacity, bool pinned, bool plain) {
    return pipeline && !draft && !recording && batch == 0 && rows >= 64 && experts > 0 && experts <= latent &&
           (std::size_t) rows <= capacity && pinned && plain;
}
// Do not infer the role of this pass from rows alone. Four target-prefill rows
// and four rows verifying a draft are numerically different operations.
struct NemoShortPrompt {
    bool enabled, sm120, draft_loaded, pipe, target_read, solo, ordinary;
    bool mx_shape, buffers;
    int rows;
    constexpr bool grouped() const noexcept {
        return enabled && sm120 && draft_loaded && pipe && target_read && solo &&
               ordinary && mx_shape && buffers && rows >= 2 && rows < 64;
    }
};
struct NemoRouterHandoff {
    bool early;
    template<class Issue, class Record> void before_mixer(Issue issue, Record record) const {
        if (early) { issue(); record(); }
    }
    template<class Issue, class StreamWait, class EventWait>
    void ready(Issue issue, StreamWait wait_stream, EventWait wait_event) const {
        if (early) wait_event();
        else { issue(); wait_stream(); }
    }
};
struct NemoPromptHandoff {
    bool late;

    template<class Copy, class StreamWait> void start(Copy copy, StreamWait wait) const {
        if (!late) { copy(); wait(); }
    }
    template<class Copy, class Record> void partitioned(bool has_cpu, Copy copy, Record record) const {
        if (late && has_cpu) { copy(); record(); }
    }
    template<class EventWait> void before_cpu(bool has_cpu, EventWait wait) const {
        if (late && has_cpu) wait();
    }
};
}  // namespace strata::poly
