// Existing host read queue, no new I/O engine. Call under the same queue mutex as the workers.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace hyperstrata::memory {
struct PromotedReads {
    size_t pieces = 0;
    uint64_t bytes = 0;
};
template <class Queue> PromotedReads prioritize_demanded_reads(Queue &q, const int32_t *ids, size_t count) {
    // At most the existing 64-piece group per expert, and a bounded pass over the shared
    // queue. Under extreme pressure leave the original queue untouched rather than doing
    // unbounded work under the lock. Other real demand already at the front stays first.
    if (!ids || !count || count > 16 || q.empty() || q.size() > 4096)
        return {};
    auto boundary = q.begin(), end = q.end();
    while (boundary != end && boundary->demand)
        ++boundary;
    PromotedReads promoted;
    for (auto scan = boundary; scan != end;) {
        if (!std::binary_search(ids, ids + count, scan->s)) {
            ++scan;
            continue;
        }
        const auto first = scan;
        do {
            scan->demand = true;
            ++promoted.pieces;
            promoted.bytes += scan->n;
            ++scan;
        } while (scan != end && std::binary_search(ids, ids + count, scan->s));
        const auto n = scan - first;
        if (boundary != first)
            std::rotate(boundary, first, scan); // same pieces and addresses, stable on both sides
        boundary += n;
    }
    return promoted;
}
} // namespace hyperstrata::memory
