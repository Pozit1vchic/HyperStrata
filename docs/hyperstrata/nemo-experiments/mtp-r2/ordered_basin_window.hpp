#pragma once
#include "basinkv.hpp"
#include "nemochonk_kernels.hpp"
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace nemo_experiment {
// Enqueue a WINDOW of causal queries over the *same* sparse attention view as
// scalar decode, not exact dense attention. Do not elide the inter-row selection.
// All inputs and outputs are contiguous device rows. No per-row host copies.
// Pool is a private transaction, at logical pos, ready to append. Caller owns
// preprojected inputs and temporary reduction scratch until the stream drains.
// This is NOT a complete target verifier (GDP/MoE, projections, acceptance etc).
inline void ordered_basin_window(strata::poly::BasinKvPool& branch, int layer,
                                 int pos, int rows, const float* q, const float* k,
                                 const float* v, float* out, float* partial, void* stream) {
    if (rows < 1 || rows > 4 || !q || !k || !v || !out || !partial)
        throw std::invalid_argument("invalid small verification window");
    const auto& c = branch.config();
    if (layer < 0 || layer >= c.n_layers || pos < 0 || pos > c.max_seq_len-rows ||
        c.head_dim != 256 || c.n_head_kv != 1 || c.hot_is_q8() || c.external_scores)
        throw std::invalid_argument("unsupported Nemo sparse attention geometry or position");
    branch.sync_host_state(stream);
    if (branch.seq_len(layer) != pos)
        throw std::logic_error("transaction is not at proposed window start");
    const size_t Q = size_t(c.n_head_q)*c.head_dim, KV = size_t(c.n_head_kv)*c.head_dim;
    const float scale = 1.f/std::sqrt(float(c.head_dim));
    for (int i=0; i<rows; ++i) {
        branch.append_decode_token_f32(layer,k+i*KV,v+i*KV,pos+i,stream);
        strata::poly::nemochonk::attend(q+i*Q,branch.hot_k(layer),branch.hot_v(layer),
            nullptr,0,0,1,branch.effective_pos(pos+i),1,c.n_head_q,c.head_dim,
            scale,out+i*Q,partial,stream);
        branch.submit_lookahead_f32(layer,q+i*Q,stream);
    }
}
}
