// CPU bookkeeping only: no slot, staging, memory budget or transfer policy changes.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly::expert_cache_host {

// Inactive layers need no slot storage. Always overwrite each output byte exactly once,
// including false entries, so a warm buffer does not need a preceding memset.
template <class Layers>
void snapshot(const Layers& layers, std::size_t ne, std::vector<std::uint8_t>& out,
              std::vector<int>* trade = nullptr) {
    out.resize(layers.size() * ne);
    if (trade) trade->resize(layers.size());
    if (!ne) {
        if (trade)
            for (std::size_t il = 0; il < layers.size(); ++il) (*trade)[il] = layers[il].trade;
        return;
    }
    for (std::size_t il = 0; il < layers.size(); ++il) {
        const auto& layer = layers[il];
        if (trade) (*trade)[il] = layer.trade;
        auto* const dst = out.data() + il * ne;
        if (layer.trade < 0) std::fill_n(dst, ne, std::uint8_t{0});
        else {
            const auto* const slots = layer.slot.data();
            for (std::size_t e = 0; e < ne; ++e) dst[e] = static_cast<std::uint8_t>(slots[e] != nullptr);
        }
    }
}

// The Nemo prefill ring is consumed only by calls with at least 64 real rows. For
// a 32..63-row call, cap at 63 rather than the generic 256-row capacity bucket.
// A larger live layout remains in place. Unknown/full-size requests retain the
// existing capacity, so a grouped read which requests rows_ is never undersized.
inline int prompt_loan_rows(bool short_nemo, int requested, int rounded, int old_rows,
                            bool lent, int stage_min) {
    constexpr int stream_start = 64;
    const int wanted = short_nemo && requested >= stage_min && requested < stream_start
                           ? std::min(rounded, stream_start - 1) : rounded;
    return lent ? wanted : std::max(wanted, old_rows);
}

// grow_cache enumerates candidates layer-major, then expert-major. Its legacy stable
// comparator uses score/e, so equal score and expert index are finally ordered by layer.
// Return false without modifying candidates if a bounded prefix isn't worthwhile/applicable.
template <class Cand>
bool limit_uniform_growth(std::vector<Cand>& cands, int sizes, std::size_t stride, std::size_t room) {
    if (sizes != 1 || !stride || cands.empty()) return false;
    const auto k = room / stride;
    if (k > cands.size() / 2) return false;
    if (k) {
        const auto first = cands.begin(), split = first + static_cast<std::ptrdiff_t>(k);
        const auto before = [](const Cand& a, const Cand& b) {
            if (a.value != b.value) return a.value > b.value;
            return a.e != b.e ? a.e < b.e : a.il < b.il;
        };
        std::nth_element(first, split, cands.end(), before);
        std::sort(first, split, before);
    }
    cands.resize(k);
    return true;
}

} // namespace strata::poly::expert_cache_host
