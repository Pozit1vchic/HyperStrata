// Copyright (c) HyperStrata contributors. SPDX-License-Identifier: MIT
// A bounded graph rewrite for one proven input ABI. No allocation, state or CUDA dependency.
#pragma once
#include <cstddef>
#include <cstdint>

namespace hyperstrata::hgc {
enum class Q8Reason : uint8_t { off, phase, backend, layout, workspace, shape, cost, reuse };
inline constexpr const char* name(Q8Reason r) noexcept {
    switch (r) {
    case Q8Reason::off: return "off"; case Q8Reason::phase: return "phase";
    case Q8Reason::backend: return "backend"; case Q8Reason::layout: return "layout";
    case Q8Reason::workspace: return "workspace"; case Q8Reason::shape: return "shape";
    case Q8Reason::cost: return "cost"; case Q8Reason::reuse: return "reuse";
    }
    return "invalid";
}

struct Q8Facts {
    bool enabled, single_prompt_read, grouped_pipeline, sm120, aligned_workspace;
    int up_type, down_type, tokens, width, max_used, resident_routes, stream_routes, chunks;
    size_t max_prompt_rows, scratch_bytes;
};
struct Q8Plan {
    Q8Reason reason = Q8Reason::off;
    uint64_t saved_quant_bytes = 0; // logical input/output of removed quantizer rows; not measured DRAM bytes
    constexpr bool reuse() const noexcept { return reason == Q8Reason::reuse; }
};
inline constexpr Q8Plan plan_q8(const Q8Facts& f) noexcept {
    if (!f.enabled) return {Q8Reason::off};
    if (!f.single_prompt_read) return {Q8Reason::phase};
    if (!f.grouped_pipeline || !f.sm120) return {Q8Reason::backend};
    // Type 39 (GGUF MXFP4) consumes only int8 codes and scales. Other types can require sums.
    if (f.up_type != 39 || f.down_type != 39 || f.width != 768) return {Q8Reason::layout};
    if (f.tokens < 256 || f.tokens > 4096 || f.max_used <= 0 || f.max_used > 256 ||
        f.resident_routes < 0 || f.stream_routes < 0 || f.chunks <= 0) return {Q8Reason::shape};
    const uint64_t n = static_cast<uint64_t>(f.tokens), k = static_cast<uint64_t>(f.width);
    const uint64_t routes = static_cast<uint64_t>(f.resident_routes) + static_cast<uint64_t>(f.stream_routes);
    if (routes > n * static_cast<uint64_t>(f.max_used) || static_cast<uint64_t>(f.chunks) > routes)
        return {Q8Reason::shape};
    // Reserve room for the complete backend ABI (5/4), even though this type reads just codes and scales.
    if (!f.aligned_workspace || n > f.max_prompt_rows || n * k * 5 / 4 > f.scratch_bytes)
        return {Q8Reason::workspace};
    const uint64_t bytes_per_row = 4*k + k + (k/32)*4;
    const uint64_t saved = routes > n ? (routes-n) * bytes_per_row : 0;
    if (f.chunks < 2 || routes < 3*n || saved < 2*1024*1024) return {Q8Reason::cost};
    return {Q8Reason::reuse, saved};
}

struct Q8View {
    const void* packed;
    int plane_rows;           // the number of source rows in the packed X buffer, NOT the number of output rows
    const int32_t* from;      // route row -> input token; nullptr for an already materialized route row
};
inline constexpr Q8View up_view(Q8Plan p, const void* per_token, int tokens,
                                const void* per_route, int routes, const int32_t* rtok) noexcept {
    return p.reuse() ? Q8View{per_token, tokens, rtok} : Q8View{per_route, routes, nullptr};
}
} // namespace hyperstrata::hgc
