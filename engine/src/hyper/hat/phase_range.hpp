// Optional NVTX3 markers from the installed CUDA Toolkit. No external runtime,
// no synchronization and no timing queries on the ordinary serving path.
#pragma once
// NVTX on Windows can include windows.h before the engine's own guards.
// Set these *before* that first include, so Win32 cannot replace std::min/max.
#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#endif
#include <cstdlib>
#include <cstring>
#if defined(__has_include)
#  if __has_include(<nvtx3/nvToolsExt.h>)
#    include <nvtx3/nvToolsExt.h>
#    define HYPERSTRATA_HAS_OPTIONAL_NVTX3 1
#  endif
#endif
// A third-party include may have included Win32 before this header.
#if defined(_WIN32)
#  ifdef min
#    undef min
#  endif
#  ifdef max
#    undef max
#  endif
#endif
namespace hyperstrata_internal::hat {
class PhaseRange final {
    bool active_ = false;
public:
    explicit PhaseRange(const char* label) noexcept {
#if defined(HYPERSTRATA_HAS_OPTIONAL_NVTX3)
        static const bool enabled = [] { const auto* v = std::getenv("HYPERSTRATA_NVTX"); return v && std::strcmp(v,"1")==0; }();
        if (enabled) { nvtxRangePushA(label); active_ = true; }
#else
        (void)label;
#endif
    }
    void end() noexcept {
#if defined(HYPERSTRATA_HAS_OPTIONAL_NVTX3)
        if (active_) { nvtxRangePop(); active_ = false; }
#endif
    }
    ~PhaseRange() noexcept { end(); }
    PhaseRange(const PhaseRange&) = delete;
    PhaseRange& operator=(const PhaseRange&) = delete;
};
}
