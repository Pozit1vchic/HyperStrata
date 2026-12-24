#pragma once
// HyperStrata exact startup-only staging. No persistent weight copies, format
// changes, expert membership changes or model warm-up. Multiple adjacent source
// spans share bounded, aligned SSD requests; scatter fills the original mirror.
#include "../../poly/win_direct_io.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace hyperstrata::memory {
struct StartupCoalesced {
    uint64_t payload = 0, submitted = 0, requests = 0, fallback = 0;
    bool unbuffered = true;
};

// Caller opens a stable/immutable source with queue depth FOUR, checks its
// handle identity before/after, and replaces all partial output using the
// ordinary reader on failure. No pointer is published before this returns.
inline bool startup_coalesced(strata::poly::DirectIoReader& reader,
                              const std::vector<strata::poly::DirectReadSpan>& sorted,
                              StartupCoalesced& result, std::string& err) {
    constexpr uint32_t window = 8u << 20;
    constexpr size_t nslots = 4;
    const uint64_t align = reader.alignment(), size = reader.file_size();
    if (!reader.bypasses_cache() || !align || align > (1u << 20) || (align & (align-1)) || window%align ||
        sorted.empty()) return false;
    uint64_t last = 0;
    for (const auto& s : sorted) {
        // Only disjoint ascending file intervals, no reinterpretation of
        // repeated or overlapping weights. Each destination is the caller's.
        if (!s.dst || !s.length || s.length > SIZE_MAX || s.offset < last || s.offset > size ||
            s.length > size-s.offset) return false;
        last=s.offset+s.length;
    }
    auto free=[](uint8_t* p) { strata::poly::DirectIoReader::free_aligned(p); };
    std::unique_ptr<uint8_t,decltype(free)> scratch(
        static_cast<uint8_t*>(strata::poly::DirectIoReader::alloc_aligned(window*nslots,(size_t)align)),free);
    if (!scratch) return false;
    struct Scatter { uint8_t* dst; size_t off, count; };
    std::vector<Scatter> scatter;
    scatter.reserve(std::min<size_t>(sorted.size(), 4096));
    size_t i=0;
    uint64_t used=0;
    while (i<sorted.size()) {
        scatter.clear();
        std::array<strata::poly::DirectReadSpan,nslots> reads{};
        size_t active=0;
        for (;active<nslots && i<sorted.size();++active) {
            const uint64_t at=sorted[i].offset+used;
            const uint64_t base=at/align*align;
            const uint64_t limit=base+std::min<uint64_t>(window,size-base);
            uint64_t end=at;
            for (;i<sorted.size();) {
                const auto& s=sorted[i];
                const uint64_t lo=s.offset+used;
                if (lo>=limit || (lo>end && lo-end>align)) break;
                const uint64_t take=std::min(s.length-used,limit-lo);
                if (!take || scatter.size()>=4096) return false;
                scatter.push_back({s.dst+(size_t)used,active*window+(size_t)(lo-base),(size_t)take});
                end=lo+take;
                result.payload+=take;
                used+=take;
                if (used==s.length) { ++i;used=0; }
                else break;  // remaining portion begins at the next window
            }
            if (end<=base) return false;
            const uint64_t want_pad=(align-end%align)%align;
            const uint64_t read_end=end+std::min(want_pad,size-end);
            reads[active]={base,read_end-base,scratch.get()+active*window};
            result.submitted+=read_end-base;
        }
        // Large bounded aligned requests land into scratch (32 MiB at depth
        // four). End-of-file tails retain DirectIoReader's checked fallback.
        strata::poly::DirectReadStats st{};
        if (!reader.read_batch(reads.data(),active,err,&st,window)) return false;
        result.requests+=active;
        result.fallback+=st.fallback_bytes;
        result.unbuffered=result.unbuffered && st.unbuffered && !st.fallback_bytes;
        for (const auto& part : scatter)
            std::memcpy(part.dst,scratch.get()+part.off,part.count);
    }
    return true;
}
}  // namespace hyperstrata::memory
