// src/poly/nemochonk.cpp - Mistral 5 Nano (NemoChonk 95B-A7B) on strata-poly.
#include "nemochonk.hpp"
#include "strata/kernels/mxfp4_activity.hpp"
#include "nemochonk_prompt_handoff.hpp"
#include "../hyper/hgc/nemo_prompt_q8.hpp"
#include "../hyper/hat/phase_range.hpp"
#include <optional>
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "../hyper/hgc/gdp_cuda_island.hpp"
#define HYPERSTRATA_NEMO_CUDA_ISLAND 1
#endif
#include "nemochonk_grouped_vnni.hpp"

#include "cpu_experts.hpp"
#include "nemochonk_kernels.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <new>
#include <system_error>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::poly {

namespace {
// Opt-in grouped prefill. The same row limit drives allocation and dispatch.
int nemo_chunk_rows() {
    static const int rows = [] {
        const char* v = std::getenv("STRATA_NEMO_PIPE_ROWS");
        return v && *v ? std::clamp(std::atoi(v), 0, 8192) : 0;
    }();
    return rows;
}
bool nemo_cuda_opt_in(const char* name) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) name;
    return false;
#else
    const char* v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
#endif
}
// This experimental schedule preserves routing and activation codecs. Moving
// a scalar host sum to the GPU still requires target-device numerical qualification.
bool nemo_prompt_pipeline_v3_on() {
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_NEMO_PREFILL_PIPELINE_V3");
    return enabled;
#else
    return false;
#endif
}
bool nemo_early_route_on() {
    static const bool on=nemo_cuda_opt_in("HYPERSTRATA_NEMO_EARLY_ROUTE");
    return on;
}
bool nemo_scalar_cpu_timing() {
    static const bool on=[] {
        const char* p=std::getenv("HYPERSTRATA_PERF400_TELEMETRY");
        return p && std::strcmp(p,"1")==0;
    }();
    return on;
}
bool nemo_signed_vnni_on() {
#if defined(STRATA_NEMO_NATIVE_INT8)
    static const bool on=[] {
        const char* p=std::getenv("STRATA_NEMO_VNNI_INT8");
        return p && p[0]=='1' && nemo_cpu::available();
    }();
    return on;
#else
    return false;
#endif
}
bool nemo_prompt_handoff_on() {
    static const bool enabled = nemo_cuda_opt_in("STRATA_NEMO_PREFILL_D2H_V2");
    return enabled;
}
bool nemo_prompt_router_ahead_on() {
    static const bool enabled = nemo_cuda_opt_in("STRATA_NEMO_PREFILL_ROUTER_AHEAD");
    return enabled;
}
bool hgc_wave_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_HGC_PREFILL_WAVES");
    return enabled;
}
bool hgc_class_bands_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_HGC_PREFILL_CLASS_BANDS");
    return enabled;
}
bool hgc_short_mtp_prefill_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_HGC_SHORT_MTP_PREFILL");
    return enabled;
}
bool hgc_short_mtp_stage_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_HGC_SHORT_MTP_STAGE");
    return enabled;
}
bool hgc_stage_dma_on() {
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND) && CUDART_VERSION >= 12090
    static const bool enabled=[] {
        if(!nemo_cuda_opt_in("HYPERSTRATA_NEMO_BATCH_STAGE_DMA")) return false;
        int driver=0;
        return cudaDriverGetVersion(&driver)==cudaSuccess && driver>=CUDART_VERSION;
    }();
    return enabled;
#else
    return false;
#endif
}
bool hgc_keep_stage_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_NEMO_KEEP_STAGE");
    return enabled;
}
bool hgc_transfer_budget_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_NEMO_TRANSFER_BUDGET");
    return enabled;
}
bool hgc_short_target_stream_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_NEMO_SHORT_TARGET_STREAM");
    return enabled;
}
bool hgc_verify_rows_on() {
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_HGC_VERIFY_ROWS");
    return enabled;
}
bool hgc_prompt_q8_on() {
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_HGC_NEMO_Q8_REUSE");
    return enabled;
}
bool hgc_gdp_graph_on() {
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_HGC_GDP_GRAPH");
    return enabled;
}
bool hgc_gdp_qk_fusion_on() {
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_HGC_QK_FUSION");
    return enabled;
}
bool hgc_trace_on() {
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_HGC_TRACE");
    return enabled;
}
bool hgc_profile_on() {
    static const bool enabled = nemo_cuda_opt_in("HYPERSTRATA_HGC_PROFILE");
    return enabled;
}
constexpr float kMinWeightSum = 6.103515625e-5f;

// ---------------------------------------------------------------- optional phase timing (STRATA_NEMO_PROFILE)
// 0: off; 1: sync the stream at each phase boundary for clean device phase times; 2: host-side times only.
struct NemoProfile {
    int mode = 0;
    double acc[32] = {};
    int frames = 0;
    NemoProfile() {
        const char* v = std::getenv("STRATA_NEMO_PROFILE");
        if (v && *v) mode = std::atoi(v);
    }
};
NemoProfile& nprof() {
    static NemoProfile p;
    return p;
}
const char* const kNemoProfNames[32] = {
    "pre_norm", "mixer", "ffn_pre", "ffn", "post", "gdp_proj", "gdp_conv", "gdp_recur", "gdp_wo",
    "attn_proj", "attn_idx", "attn_core", "attn_wo", "moe_router", "moe_shared", "moe_experts",
    "moe_out", "dense_ffn", "output", "cpu_host", "event_wait", "gpu_launch", "layer_host", "moe_host",
    "prompt_copy", "route_host", "layer_total", "prompt_route_host",
    "basin_materialize", "basin_piece_attn", "basin_append",
};
inline double nemo_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
void nemo_prof_add(int idx, double ms) {
    nprof().acc[idx] += ms;
}
// Timing only: no stream synchronization or clock reads in normal / host-only mode.
struct NemoSyncPhase {
    void* st;
    bool enabled;
    double begin;
    explicit NemoSyncPhase(void* stream) : st(stream), enabled(nprof().mode == 1),
                                           begin(enabled ? nemo_now_ms() : 0.0) {}
    void mark(int slot) {
        if (!enabled) return;
        ck(cudaStreamSynchronize(cs(st)), "profile");
        const double now = nemo_now_ms();
        nemo_prof_add(slot, now - begin);
        begin = now;
    }
};
void nemo_prof_frame(int n) {
    NemoProfile& p = nprof();
    if (p.mode == 0) return;
    ++p.frames;
    if (p.frames < 16) return;
    std::fprintf(stderr, "nemo prof%s n=%d frames=%d:", p.mode == 1 ? "[sync]" : "[host]", n, p.frames);
    for (int i = 0; i < 32; ++i) {
        if (kNemoProfNames[i] && p.acc[i] > 0.0) std::fprintf(stderr, " %s=%.2f", kNemoProfNames[i], p.acc[i] / p.frames);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::memset(p.acc, 0, sizeof(p.acc));
    p.frames = 0;
}
constexpr uint32_t kTypeQ8_0 = 8;
constexpr int kHc = 3;

/// Matrices of these types read the float activation directly: a Q8_1-only activation helper's output must be
/// written back to the float buffer before their lin() call.
bool float_matrix(uint32_t type) { return type == kTypeF32 || type == kTypeBF16; }

/// One launch for several Q8_0 projections sharing one already-quantized input (native_mmvq_many): the same bits
/// as the separate lin() calls, when every matrix is plain Q8_0 of the same input width.
struct DecodeMat {
    const Dev* w;
    float* y;
};
bool decode_q8_many(int n_in, const DecodeMat* mats, int count, const void* xq, void* stream) {
    if (count < 1 || count > 8 || !xq) return false;
    kernels::NativeMmvqMany m{};
    m.count = count;
    for (int i = 0; i < count; ++i) {
        const Dev* w = mats[i].w;
        if (!w || !w->p || w->type != kTypeQ8_0 || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0 || !mats[i].y)
            return false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq;
        m.y[i] = mats[i].y;
        m.n_out[i] = w->n_out;
    }
    if (!kernels::native_mmvq_many_fits((int) kTypeQ8_0, m, n_in)) return false;
    kernels::native_mmvq_many((int) kTypeQ8_0, m, n_in, stream);
    return true;
}

int64_t arr_at(const MetaValue* v, int il, const char* what) {
    if (!v) throw std::runtime_error(std::string("nemochonk: no ") + what);
    if (v->type == MetaType::ARRAY) {
        if ((size_t) il >= v->items.size())
            throw std::runtime_error(std::string("nemochonk: ") + what + " ends before layer " + std::to_string(il));
        return (int64_t) v->items[(size_t) il].u;
    }
    return (int64_t) v->u;
}
}  // namespace

// ---------------------------------------------------------------- geometry / loading

void Nemochonk::load_geometry() {
    check_tu_abi("nemochonk");
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA and HIP in this version");
#else
    load_shape();

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported model: ") + what);
    };
    const MetaValue* rbs = meta_in(*gg_, "router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space is not score or logit");
    router_bias_on_logits_ = rbs->s == "logit";
    need(!router_bias_on_logits_, "router_bias_space=logit is not supported yet");
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 3");
    need(shape_i("expert_gating_func") == 2, "the expert gate is not sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(shape_i("moe_latent_size") > 0 && shape_i("moe_latent_size") % 32 == 0, "bad moe_latent_size");
    latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    need(std::isfinite(w_scale_),"expert_weights_scale is not finite");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    const MetaValue* ff = meta_in(*gg_, "feed_forward_length");
    const MetaValue* kv = meta_in(*gg_, "attention.head_count_kv");
    const MetaValue* ef = meta_in(*gg_, "expert_feed_forward_length");
    need(ff && kv && ef, "missing per-layer geometry arrays");
    n_ff_ = 0;
    n_ff_expert_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        n_ff_ = std::max(n_ff_, (int) dff);
        if (eff > 0) {
            if (n_ff_expert_ != 0 && n_ff_expert_ != (int) eff)
                need(false, "layers use different expert_feed_forward_length values");
            n_ff_expert_ = (int) eff;
        }
    }
    n_ff_exp_ = n_ff_expert_;
    int n_dense = 0, n_moe = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (arr_at(ef, il, "expert_feed_forward_length") > 0) ++n_moe;
        else if (arr_at(ff, il, "feed_forward_length") > 0) ++n_dense;
    }
    if (const MetaValue* se = meta_in(*gg_, "expert_shared_feed_forward_length"))
        n_ff_shexp_ = (int) (se->type == MetaType::ARRAY ? se->items[0].u : se->u);
    else
        n_ff_shexp_ = n_ff_exp_;
    need((n_dense == 0 || n_ff_ > 0) && (n_moe == 0 || (n_ff_expert_ > 0 && n_ff_shexp_ > 0)),
         "bad FFN widths");

    n_head_attn_ = shape_i("attention.head_count");
    n_kv_attn_ = 1;
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "value and key widths differ");
    need(n_head_attn_ > 0 && head_dim_ > 0 && head_dim_ % 32 == 0 && head_dim_ <= 256, "bad attention geometry");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    idx_norm_eps_ = shape_f("attention.layer_norm_epsilon");
    need(idx_heads_ > 0 && idx_heads_ <= 32 && idx_dim_ == 128 && idx_top_k_ > 0,
         "bad indexer geometry (needs 128-value keys and up to 32 heads)");

    gdp_heads_ = shape_i("ssm.group_count");
    gdp_dim_ = shape_i("ssm.state_size");
    const int time_rank = shape_i("ssm.time_step_rank");
    const int inner = shape_i("ssm.inner_size");
    need(gdp_heads_ > 0 && time_rank == gdp_heads_ && inner % gdp_heads_ == 0, "bad GDP geometry");
    gdp_v_dim_ = inner / gdp_heads_;
    gdp_r_ = 3;
    need(gdp_dim_ % 32 == 0 && gdp_dim_ <= 256 && gdp_v_dim_ > 0 && gdp_v_dim_ % 32 == 0, "bad GDP dims");
    need(gdp_dim_ == 32 || gdp_dim_ == 64 || gdp_dim_ == 128 || gdp_dim_ == 256, "GDP state_size is not 32/64/128/256");
    need(n_used_ <= 32, "expert_used_count over 32 is not supported");
    need(shape_i("ssm.conv_kernel") == 4, "ssm.conv_kernel is not 4");
    gdp_channels_ = gdp_heads_ * (gdp_dim_ + gdp_r_ * (gdp_dim_ + gdp_v_dim_));
    need(shape_i("ssm.conv_kernel") == 4 && gdp_channels_ > 0, "bad GDP conv geometry");

    mixer_of_.assign((size_t) n_layer_, Mixer::kNone);
    ffn_of_.assign((size_t) n_layer_, Ffn::kNone);
    n_gdp_ = n_attn_ = 0;
    n_moe_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t k = arr_at(kv, il, "attention.head_count_kv");
        need(k == 0 || k == 1, "attention.head_count_kv is neither 0 (GDP) nor 1 (attention)");
        mixer_of_[(size_t) il] = k == 0 ? Mixer::kGdp : Mixer::kAttn;
        if (k == 0) ++n_gdp_;
        else ++n_attn_;
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        if (eff > 0) {
            ffn_of_[(size_t) il] = Ffn::kMoe;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    need(n_layer_ == (int) mixer_of_.size(), "bad layer count");
    if (draft_) {
        mixer_of_.push_back(Mixer::kAttn);
        ffn_of_.push_back(Ffn::kMoe);
        ++n_attn_;
        ++n_moe_;
    }
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    // Parallel slots: each sequence has its own state and KV/index caches (Engine binds them a row at a time).
    if (opt_.kv_resident > 0) throw std::runtime_error("nemochonk: --kv-resident is not supported yet");
#endif
}

size_t Nemochonk::recurrent_floats() const {
    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    size_t card_gdp = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && mixer_of_[(size_t) il] == Mixer::kGdp) ++card_gdp;
    }
    return card_gdp * (gdp_conv_floats + gdp_state_floats);
}

void Nemochonk::begin_pass() {
    hsd_reserved_prefix_=nullptr;hsd_reserved_prefix_bytes_=0;
    hsd_dense_cap_=0;hsd_input_tape_=nullptr;hsd_input_tape_bytes_=hsd_tape_layer_stride_=0;
    hsd_tape_layer_slot_.clear();hsd_tape_written_.clear();
    hsd_tape_written_rows_=hsd_tape_replay_rows_=0;
    hsd_dense_run_input_=hsd_dense_attn_partial_=nullptr;
    hsd_fast_pick_scratch_=nullptr;hsd_fast_pick_scratch_bytes_=0;
    hsd_fast_verify_picks_=hsd_fast_draft_picks_=0;
    hsd_dense_run_bytes_=hsd_dense_run_stride_=hsd_dense_attn_partial_floats_=0;
    hsd_dense_run_rows_=hsd_dense_run_replayed_rows_=hsd_dense_attn_rows_=0;
    hsd_dense_run_written_.clear();
    stage_layer_=-1;
    stage_phys_.clear();
    gdp_graph_cache_.reset();
    blocks_.assign(layers_.size(), Block{});
}

void Nemochonk::load_layer(int il) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) il;
#else
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.mixer = mixer_of_[(size_t) il];
    B.ffn = ffn_of_[(size_t) il];
    const bool is_draft = (il == n_layer_);

    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };

    if (!next_ && !hc_head_read_.p)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!is_draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!is_draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = mat("attn_q.weight", n_embd_, hd);
        B.wk = mat("attn_k.weight", n_embd_, rd);
        B.wv = mat("attn_v.weight", n_embd_, rv);
        B.wg = mat("attn_gate.weight", n_embd_, hv);
        B.wo = mat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = mat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = mat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = mat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = mat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        if (!is_draft) B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
        B.routed_norm = f32("ffn_routed_norm.weight", latent_, 1);
        B.latent_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.latent_up = mat("ffn_latent_up.weight", latent_, n_embd_);
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) +
                                         ", expected F32 [" + std::to_string(n_expert_) + "]");
            home(*b).payload(*b);
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
            if(!std::all_of(B.probs_b.begin(),B.probs_b.end(),[](float v){return std::isfinite(v);}))
                throw std::runtime_error(blk(il,"exp_probs_b.bias")+" has nonfinite scores");
        } else {
            B.probs_b.assign((size_t) n_expert_, 0.f);
        }
        L.exp_embd = latent_;
        L.ungated = true;
        L.sqrelu = true;
        load_moe(il, true);
    }
#endif
}

void Nemochonk::on_loaded() {
    // The whole layer has already run inside layer_head(); the base MoE dispatcher must not run a second time.
    for (Layer& L : layers_) L.moe = false;
}

int Nemochonk::widest() const {
    return std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, n_head_attn_ * head_dim_, latent_});
}

// ---------------------------------------------------------------- caches / state

void Nemochonk::alloc_caches() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA and HIP in this version");
#else
    // GDP state slices in state_ (base allocates and zeroes state_ before calling alloc_caches()).
    size_t off = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        Block& B = blocks_[il];
        if (!runs((int) il) || mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != recurrent_floats()) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        if (basinkv_on()) {
            int basin_idx = 0;
            for (size_t il = 0; il < blocks_.size(); ++il) {
                Block& B = blocks_[il];
                if (runs((int) il) && B.mixer == Mixer::kAttn) B.basin_layer = basin_idx++;
            }
            if (basin_idx > 0 && basinkvs_.empty()) {
                BasinKvConfig cfg;
                cfg.n_layers = basin_idx;
                cfg.n_head_q = n_head_attn_;
                cfg.n_head_kv = n_kv_attn_;
                cfg.head_dim = head_dim_;
                cfg.rope_dim = 0;   // NemoChonk has no RoPE
                cfg.block_size = 16;
                basinkv_partition_window(opt_.basinkv_resident, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks,
                                         cfg.local_blocks);
                cfg.max_seq_len = opt_.max_context;
                cfg.transfer_cap = opt_.basinkv_cap;
                cfg.quest_alpha = opt_.basinkv_alpha;
                cfg.sphere_beta = opt_.basinkv_beta;
                cfg.index_mode = basinkv_parse_index_mode(opt_.basinkv_index);
                cfg.host_quant = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
                cfg.hot_quant = BasinHotQuant::kF16;
                cfg.external_scores = false;
                cfg.summary_first_layer = 0;
                cfg.device_id = device_;
                const int n_seqs = std::max(1, opt_.batch + 1);
                if (opt_.basinkv_pool_mib != 0)
                    basin_store_ = BasinKvBlockStore::create(cfg, n_seqs, opt_.basinkv_pool_mib);
                basinkvs_.resize((size_t) n_seqs);
                for (int s = 0; s < n_seqs; ++s) {
                    basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
                    if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
                    else basinkvs_[(size_t) s]->init(cfg);
                    basinkvs_[(size_t) s]->set_seq_tag(s);
                }
                const size_t stage_elems = (size_t) basin_stage_rows_ * (size_t) n_kv_attn_ * (size_t) head_dim_;
                basin_stage_k_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage k");
                basin_stage_v_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage v");
                const BasinKvFootprint fp = basinkvs_[0]->footprint();
                const double mib = 1.0 / double(1024 * 1024);
                std::fprintf(stderr,
                             "HyperStrata: Nemochonk BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s, host=%s, UVA=%s | %.1f MiB VRAM, %.1f MiB host\n",
                             basin_idx, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, opt_.basinkv_index.c_str(), opt_.basinkv_kv_quant.c_str(),
                             basinkvs_[0]->is_using_uva() ? "yes" : "no",
                             (double) fp.gpu_total_bytes * mib, (double) fp.host_pinned_bytes * mib);
            }
        } else {
            const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
            const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
            for (size_t il = 0; il < blocks_.size(); ++il) {
                if (!runs((int) il) || mixer_of_[il] != Mixer::kAttn) continue;
                Block& B = blocks_[il];
                B.k_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.v_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
            }
        }
    }
    if (!moe_ev_)
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &moe_ev_, cudaEventDisableTiming), "nemochonk event");
    if (!prompt_lat_ev_ && n_expert_ > 0 &&
        (nemo_prompt_pipeline_v3_on() || ((nemo_prompt_handoff_on() || nemo_prompt_router_ahead_on()) &&
        nemo_chunk_rows() && !draft_)))
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &prompt_lat_ev_, cudaEventDisableTiming), "prompt latent event");
    if (!h_dec_log_ && n_expert_ > 0) {
        h_dec_log_ = (float*) hmalloc(((size_t) n_expert_ + (size_t) latent_) * sizeof(float), "nemochonk router");
        h_dec_lat_ = h_dec_log_ + n_expert_;
        h_dec_cpu_ = (float*) hmalloc((size_t) latent_ * sizeof(float), "nemochonk cpu latent");
    }
    if (!h_prompt_in_ && latent_ > 0) {
        const size_t max_rows = (size_t) std::max(rows_, opt_.prompt_batch);
        if (max_rows == 0) throw std::logic_error("nemochonk: no prompt rows");
        gqa_max_prompt_rows_ = max_rows;
        h_prompt_in_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt input");
        h_prompt_out_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt output");
    }
    if (!gqa_inited_) {
        gqa_inited_ = true;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
        if (nemo_cuda_opt_in("HYPERSTRATA_NEMO_BASIN_FLASH") || nemo_cuda_opt_in("HYPERSTRATA_NEMO_BASIN_QPACK") || nemo_cuda_opt_in("HYPERSTRATA_NEMO_GDP_GATEPREP") || nemo_cuda_opt_in("HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN") || nemo_cuda_opt_in("HYPER_MXFP4_TILE96") || nemo_cuda_opt_in("HYPER_MXFP4_COMPACT_GRID") || nemo_cuda_opt_in("HYPER_MXFP4_FUSED_UP") || nemo_early_route_on() || hgc_stage_dma_on() || hgc_keep_stage_on() || hgc_transfer_budget_on() || hgc_short_target_stream_on() || hgc_prompt_q8_on() || hgc_gdp_graph_on() || hgc_gdp_qk_fusion_on() || hgc_wave_on() || hgc_verify_rows_on() || hgc_short_mtp_prefill_on() || nemo_prompt_pipeline_v3_on()) {
            int major = 0, minor = 0;
            hgc_sm120_ = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_) == cudaSuccess &&
                         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_) == cudaSuccess &&
                         major == 12 && minor == 0;
        }
#endif
        bool any_gqa = false;
        for (const Layer& L : layers_) {
            kernels::gemm_iq_i8_allow((int) L.gu_type, true);
            kernels::gemm_iq_i8_allow((int) L.d_type, true);
            if (gqa_layer_ok(L)) any_gqa = true;
        }
        const char* pgpu = std::getenv("STRATA_NEMO_PROMPT_GPU");
        gqa_on_ = any_gqa && !(pgpu && pgpu[0] == '0');
        if (gqa_on_ && latent_ > 0 && n_ff_expert_ > 0) {
            const size_t chunk = (size_t) std::max(kGpuRouteChunk, nemo_chunk_rows());
            gqa_xq_in_ = dmalloc(chunk * (size_t) latent_ * 5 / 4 + 256, "nemochonk prompt xq in");
            gqa_xq_hid_ = dmalloc(chunk * (size_t) n_ff_expert_ * 5 / 4 + 256, "nemochonk prompt xq hid");
            gqa_hid_ = (float*) dmalloc(chunk * (size_t) n_ff_expert_ * sizeof(float), "nemochonk prompt hid");
            gqa_delta_ = (float*) dmalloc(chunk * (size_t) latent_ * sizeof(float), "nemochonk prompt delta");
            gqa_cpu_dev_bytes_ = gqa_max_prompt_rows_ * (size_t) latent_ * sizeof(float);
            const bool loan_meta=nemo_cuda_opt_in("HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN");
            gqa_cpu_dev_ = (float*) dmalloc(gqa_cpu_dev_bytes_+(loan_meta?gqa_max_prompt_rows_*sizeof(int32_t):0),
                                            "nemochonk prompt cpu latent");
            if(loan_meta)gqa_loan_seen_=(int32_t*)((uint8_t*)gqa_cpu_dev_+gqa_cpu_dev_bytes_);
            auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t o = 0;
            gqa_off_bounds_ = o;
            o = al(o + (size_t) (n_expert_ + 1) * sizeof(int32_t));
            gqa_off_at_up_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_at_down_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_tok_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_off_tok_off_ = o;
            o = al(o + (gqa_max_prompt_rows_ + 1) * sizeof(int32_t));
            gqa_off_pos_idx_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_pos_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_desc_chunk_bytes_ = o;
            gqa_max_chunks_ = (gqa_max_prompt_rows_ * (size_t) n_used_ + chunk - 1) / chunk + 4;
            if (gqa_max_chunks_ < 4) gqa_max_chunks_ = 4;
            gqa_desc_bytes_ = gqa_desc_chunk_bytes_ * gqa_max_chunks_;
            gqa_desc_ = (uint8_t*) dmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptors");
            gqa_desc_h_ = (uint8_t*) hmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptor staging");
            const char* sten = std::getenv("STRATA_NEMO_STREAM");
            if (sten && sten[0] == '0') stream_on_ = false;
            const char* smu = std::getenv("STRATA_NEMO_STREAM_MIN_USES");
            if (smu && *smu) stream_min_uses_ = std::atoi(smu);
            const char* smb = std::getenv("STRATA_NEMO_STAGE_MB");
            const int mb = smb && *smb ? std::atoi(smb) : 512;
            size_t stride = 0;
            for (const Layer& L : layers_) {
                if (gqa_layer_ok(L) && L.gu2() > 0) {
                    const size_t one = (L.gu2() + L.d_bytes + 255) & ~size_t(255);
                    if (one > stride) stride = one;
                }
            }
            if (stream_on_ && mb > 0 && stride > 0) {
                const size_t slots = std::min((size_t) n_expert_, ((size_t) mb << 20) / stride);
                if (slots > 0) {
                    cudaStream_t copy = nullptr;
                    try {
                        // Finish throwing host metadata allocations before publishing
                        // the stream/VRAM ring. A failed initialization must not leave
                        // a destroyed copy stream in the engine's live state.
                        stage_slot_exp_.assign(slots, -1);
                        stage_slot_epoch_.assign(slots, -1);
                        ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "nemochonk copy stream");
                        void* stage = scratch_layouts() ? nullptr :
                            dmalloc(slots * stride, "nemochonk prompt streamed expert stage");
                        gqa_slot_stride_ = stride;
                        gqa_stage_slots_ = slots;
                        gqa_stage_ = stage;
                        gqa_copy_st_ = (void*) copy;
                        if(stage) {
                            stats_.nemo_stage_loan_total_slots=(int64_t)slots;
                            stats_.nemo_stage_loan_stride_bytes=(int64_t)stride;
                        }
                    } catch (const std::exception& e) {
                        if (copy) (void) cudaStreamDestroy(copy);
                        gqa_copy_st_ = nullptr;
                        gqa_stage_ = nullptr;
                        gqa_stage_slots_ = 0;
                        gqa_slot_stride_ = 0;
                        stats_.nemo_stage_loan_total_slots=stats_.nemo_stage_loan_stride_bytes=0;
                        std::fprintf(stderr, "HyperStrata: nemochonk prompt streaming disabled: %s\n", e.what());
                    }
                }
            }
        }
    }
    caches_ready_ = true;
#endif
}

Nemochonk::~Nemochonk() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Derived pinned storage is destroyed before Engine::~Engine() drains its streams.
    // Wait here too: an interrupted prompt may still have queued H2D/D2H work.
    int previous=-1;
    const bool changed = cudaGetDevice(&previous)==cudaSuccess && previous!=device_ &&
                         cudaSetDevice(device_)==cudaSuccess;
    if (gqa_copy_st_) (void)cudaStreamSynchronize(cs(gqa_copy_st_));
    if (st_) (void)cudaStreamSynchronize(cs(st_));
    if (gqa_loan_done_ev_) cudaEventDestroy((cudaEvent_t)gqa_loan_done_ev_);
    if (prompt_lat_ev_) cudaEventDestroy((cudaEvent_t) prompt_lat_ev_);
    if (moe_ev_) cudaEventDestroy((cudaEvent_t) moe_ev_);
    if (h_dec_log_) hfree(h_dec_log_);
    if (h_dec_cpu_) hfree(h_dec_cpu_);
    if (h_prompt_in_) hfree(h_prompt_in_);
    if (h_prompt_out_) hfree(h_prompt_out_);
    if (gqa_desc_h_) hfree(gqa_desc_h_);
    if (gqa_copy_st_) cudaStreamDestroy(cs(gqa_copy_st_));
    if (changed) (void)cudaSetDevice(previous);
#endif
}

void Nemochonk::on_reset() {
    gdp_graph_cache_.reset();
    stage_layer_=-1;
    // Reset clears sequence state, not the dedicated immutable-weight staging
    // ring. Actual buffer reassignment, abort and recording teardown still invalidate it.
    if(!hgc_keep_stage_on() || scratch_layouts()) stage_phys_.clear();
}

bool Nemochonk::scratch_layouts() const {
    static const bool lend = [] {
        const char* v = std::getenv("STRATA_NEMO_LEND");
        return v && v[0] == '1';
    }();
    return lend && opt_.vram_pool && !draft_ && opt_.batch == 0;
}

size_t Nemochonk::residual_stage_capacity_floats(bool tiered) const noexcept {
    // At most the smaller half of the logical ring may be borrowed. In the
    // tiered experiment smaller original rings can still retain a full wave
    // of at least 64 experts. sc.size() <= original slots; leaving >half
    // permits at most two extra mat-limited splits including split groups,
    // covered by gqa_max_chunks_'s original four spare descriptors.
    const size_t slots=gqa_stage_slots_;
    if(!slots || slots>512 || !gqa_slot_stride_ || slots>SIZE_MAX/gqa_slot_stride_)return 0;
    const size_t keep=tiered ? (std::max)(size_t(64),slots/2+1)
                             : (std::max)(size_t(256),(slots+1)/2);
    return slots>keep ? (slots-keep)*gqa_slot_stride_/sizeof(float) : 0;
}

float* Nemochonk::borrow_prompt_residual_stage(size_t floats, bool tiered) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)floats;(void)tiered;
    ++stats_.nemo_stage_loan_attempts;++stats_.nemo_stage_loan_refused_phase;
    return nullptr;
#else
    static const bool enabled=nemo_cuda_opt_in("HYPERSTRATA_NEMO_RESIDUAL_STAGE_LOAN");
    if(!enabled)return nullptr;
    ++stats_.nemo_stage_loan_attempts;
    if(floats<=size_t(INT64_MAX)/sizeof(float))
        stats_.nemo_stage_loan_requested_bytes+=(int64_t)(floats*sizeof(float));
    if(!enabled || !nemo_compact_scratch_ || !nemo_resident_residual_ ||
       !hgc_sm120_ || !in_read_ || in_co_read_ || draft_ || split_ || next_ || bound()!=0 ||
       opt_.batch || opt_.dump || !images_.empty() || pass_ || block_pass_ || recording_ || snap_bits_ ||
       hsd_batch_active_ || ro_verify_ || step_ro_verify_ || tree_verify_ || burst_ro_verify_ ||
       scratch_layouts() || !nemo_chunk_rows() || !gqa_on_ || !stream_on_ ||
       !gqa_stage_ || !gqa_copy_st_ || !gqa_loan_seen_ || gqa_loan_physical_slots_ || !floats || floats>size_t(INT64_MAX)/sizeof(float)) {
        ++stats_.nemo_stage_loan_refused_phase;return nullptr;
    }
    // Restrict the lease to the exact uniform MXFP4 target. The original LRU
    // and route selection stay unchanged. Reserve at least half the physical
    // ring (and 256 slots on this 512-expert geometry) for grouped products.
    if(latent_!=768 || n_ff_expert_!=4096 || n_expert_!=512 || n_used_<=0 || n_used_>10 ||
       !gqa_slot_stride_ || gqa_slot_stride_%256 || gqa_stage_slots_>SIZE_MAX/gqa_slot_stride_ ||
       stage_slot_exp_.size()!=gqa_stage_slots_ || stage_slot_epoch_.size()!=gqa_stage_slots_) {
        ++stats_.nemo_stage_loan_refused_geometry;return nullptr;
    }
    for(size_t il=0;il<(size_t)n_layer_;++il) {
        if(blocks_[il].ffn!=Ffn::kMoe)continue;
        const auto& L=layers_[il];
        if(L.gu_type!=39 || L.u_type!=39 || L.d_type!=39 || !gqa_layer_ok(L) ||
           L.gu2()>gqa_slot_stride_ || L.d_bytes>gqa_slot_stride_-L.gu2()) {
            ++stats_.nemo_stage_loan_refused_geometry;return nullptr;
        }
    }
    const size_t bytes=floats*sizeof(float);
    const size_t need=bytes/gqa_slot_stride_+(bytes%gqa_slot_stride_!=0);
    if(floats>residual_stage_capacity_floats(tiered) || !need || need>=gqa_stage_slots_) {
        ++stats_.nemo_stage_loan_refused_capacity;return nullptr;
    }
    const size_t physical=gqa_stage_slots_-need;
    // Admission may allocate host bookkeeping/event, never additional device
    // memory or a mapped expert. Finish all existing stage reads and copies
    // before lending their old storage, even if a previous request ended.
    try {
        std::vector<StageTag> tags(physical);
        std::vector<uint64_t> age(physical,0);
        ck(cudaStreamSynchronize(cs(st_)),"before residual stage loan");
        ck(cudaStreamSynchronize(cs(gqa_copy_st_)),"before residual stage copy loan");
        if(!gqa_loan_done_ev_) {
            cudaEvent_t ev=nullptr;
            const auto err=cudaEventCreateWithFlags(&ev,cudaEventDisableTiming);
            if(err==cudaErrorMemoryAllocation){(void)cudaGetLastError();++stats_.nemo_stage_loan_refused_resource;return nullptr;}
            ck(err,"residual stage loan event");
            gqa_loan_done_ev_=(void*)ev;
        }
        gqa_loan_tags_.swap(tags);
        gqa_loan_age_.swap(age);
    } catch(const std::bad_alloc&) { ++stats_.nemo_stage_loan_refused_resource;return nullptr; }
    stage_layer_=-1;stage_epoch_=0;gqa_loan_epoch_=0;
    std::fill(stage_slot_exp_.begin(),stage_slot_exp_.end(),-1);
    std::fill(stage_slot_epoch_.begin(),stage_slot_epoch_.end(),-1);
    stage_phys_.clear();s_stage_pending_.clear();
    gqa_loan_physical_slots_=physical;
    ++stats_.nemo_stage_loan_admitted;
    stats_.nemo_stage_loan_reserved_slots+=(int64_t)need;
    return reinterpret_cast<float*>((uint8_t*)gqa_stage_+physical*gqa_slot_stride_);
#endif
}

void Nemochonk::release_prompt_residual_stage() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if(!gqa_loan_physical_slots_)return;
    const auto a=cudaStreamSynchronize(cs(st_));
    const auto b=cudaStreamSynchronize(cs(gqa_copy_st_));
    // Residual has overwritten the tail. Neither logical placement nor a
    // physical tag may describe these bytes as an expert after loan return.
    gqa_loan_physical_slots_=0;gqa_loan_epoch_=0;stage_layer_=-1;stage_epoch_=0;
    gqa_loan_tags_.clear();gqa_loan_age_.clear();stage_phys_.clear();s_stage_pending_.clear();
    std::fill(stage_slot_exp_.begin(),stage_slot_exp_.end(),-1);
    std::fill(stage_slot_epoch_.begin(),stage_slot_epoch_.end(),-1);
    if(a!=cudaSuccess || b!=cudaSuccess) {
        // The unwind is noexcept. With an unretired CUDA submission, refuse
        // every later stage access rather than treating stale bytes as weights.
        stream_on_=false;
        std::fprintf(stderr,"HyperStrata: stage disabled after residual loan stream error (%d/%d)\n",(int)a,(int)b);
    }
#endif
}

void Nemochonk::assign_scratch() {
    stage_layer_=-1;
    stage_phys_.clear();
    gdp_graph_cache_.reset(); // A VMM generation can change even if the virtual addresses are reused.
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
#else
    const size_t n = (size_t) buf_rows_;
    const size_t e = (size_t) n_embd_;
    auto fb = [&](size_t count) { return fbuf(count); };
    shortcut_ = fb(n * e);
    // Exactly one mixer runs per block. Its temporaries expire on st_ before
    // the next mixer, and recurrent state and KV live outside scratch.
    const size_t mixer_start = scratch_at_;
    if (n_gdp_ > 0) {
        const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
        gdp_q_ = fb(n * h * d);
        gdp_k_ = fb(n * r * h * d);
        gdp_v_ = fb(n * r * h * v);
        gdp_conv_ = fb(n * (size_t) gdp_channels_);
        gdp_gate_ = fb(n * h * v);
        gdp_alpha_ = fb(n * h);
        gdp_beta_ = fb(n * r * h);
        gdp_o_ = fb(n * h * v);
        gdp_out_ = fb(n * h * v);
    }
    const size_t gdp_end = scratch_at_;
    if (nemo_chunk_rows() && !draft_ && opt_.batch == 0) scratch_at_ = mixer_start;
    if (has_attn_) {
        const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
        const size_t kvd = (size_t) n_kv_attn_ * (size_t) head_dim_;
        q_ = fb(n * hd);
        k_ = fb(n * kvd);
        v_ = fb(n * kvd);
        att_ = fb(n * hd);
        att_part_ = fb((size_t) n_head_attn_ * 32 * ((size_t) head_dim_ + 2));
        if (basinkv_on()) {
            const int res_max = std::max(opt_.basinkv_resident, basin_stage_rows_);
            basin_score_floats_ = std::max<size_t>(
                strata::poly::attend_split_floats(basin_chunk_, n_head_attn_, std::max<int>((int) n, 64), head_dim_),
                (size_t) n * (size_t) n_head_attn_ * (size_t) res_max);
            size_t score_alloc=basin_score_floats_,work_alloc=n*hd;
            stats_.nemo_basin_scratch_saved_bytes=0;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
            // The short exact pieces use attend() with separately parked
            // transposed weights. Its legacy fallback doesn't consult the
            // advertised score_floats for this write; ensure physical backing
            // for all of its rows and the padded value tiles, without changing
            // the logical capacity passed to the dispatcher.
            const size_t H=size_t(n_head_attn_), KV=size_t(n_kv_attn_);
            const size_t keys=size_t(basin_stage_rows_);
            const size_t short_rows=(std::min)({n,size_t(kStageRows-1),size_t(basin_chunk_)});
            const size_t per=H/KV;
            const size_t lanes=size_t(strata::poly::kAttnValueQueries);
            const size_t weight_heads=KV*((short_rows*per+lanes-1)/lanes)*lanes;
            const size_t short_floor=(short_rows*H+weight_heads)*keys;
            score_alloc=(std::max)(score_alloc,short_floor);
            // attend_batch layout in work: half queries (1/2), FP32 output
            // (1), and three vectors of H floats per active row. Supplying
            // only n*hd can overwrite part_out on a small scratch layout.
            const size_t C=(std::min)({n,size_t(65535)/H,
                (std::max)(size_t(16),strata::poly::kAttnBatchResultBytes/(hd*sizeof(float)))});
            const size_t old_cells=(basin_score_floats_/3)*2;
            const size_t old_c=(std::min)(C,old_cells/H);
            const auto need_work=[&](size_t c){const size_t x=c*hd;return (x+1)/2+x+3*c*H;};
            if(n>=size_t(kStageRows))work_alloc=(std::max)(work_alloc,need_work(old_c));
            // Only 16 query heads, one KV head, D256 and 2048-row Basin
            // pieces. There is no split64/128 path and no q8 workspace.
            // If the original and new buffers both hold a complete key piece
            // for the original max C, all query chunks and all GEMMs are
            // partitioned exactly as before. No change to merge order.
            static const bool compact_basin=nemo_cuda_opt_in("HYPER_NEMO_BASIN_SCRATCH_COMPACT");
            const size_t full_cells=C*H*keys;
            const size_t full_score=3*((full_cells+1)/2);
            const size_t compact_score=(std::max)(full_score,short_floor);
            const auto aligned_bytes=[](size_t floats){return ((floats+63)&~size_t(63))*sizeof(float);};
            if(compact_basin && !draft_ && !opt_.hsd_wide8 && opt_.batch==0 && !split_ && !next_ &&
               !scratch_layouts() && H==16 && KV==1 && head_dim_==256 && keys==2048 &&
               basin_chunk_==256 && n>=size_t(kStageRows) && n<=8192 && C>0 &&
               (keys%16)==0 && old_c==C && old_cells>=full_cells && compact_score<=basin_score_floats_) {
                const size_t old_bytes=aligned_bytes(score_alloc)+aligned_bytes(work_alloc);
                // No other consumer of score/work. The FP16 hot-cache path
                // inside resident_tokens uses nemochonk::attend, not these.
                basin_score_floats_=compact_score;
                score_alloc=compact_score;
                work_alloc=need_work(C);
                const size_t used=aligned_bytes(score_alloc)+aligned_bytes(work_alloc);
                stats_.nemo_basin_scratch_saved_bytes=int64_t(old_bytes-used);
            }
#endif
            const auto basin_bytes=[](size_t f){return ((f+63)&~size_t(63))*sizeof(float);};
            stats_.nemo_basin_scratch_alloc_bytes=int64_t(basin_bytes(score_alloc)+basin_bytes(work_alloc));
            basin_score_ = fb(score_alloc);
            awork_ = fb(work_alloc);
            part_out_ = fb(n * hd);
            part_ml_ = fb(4 * n * (size_t) n_head_attn_);
        } else {
            idx_k_ = fb(n * (size_t) idx_dim_);
            idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
            idx_w_ = fb(n * (size_t) idx_heads_);
            sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
            score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, 16));
            score_ = fb((size_t) score_rows_ * (size_t) opt_.max_context);
        }
    }
    scratch_at_ = std::max(scratch_at_, gdp_end);
    if (n_moe_ > 0) {
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
        dec_rl_lat_ = fb((size_t) n_expert_ + (size_t) latent_);
        hid_ = fb((size_t) n_ff_expert_);
        expert_out_ = fb((size_t) latent_);
        const size_t xl = (kernels::native_q8_1_bytes(latent_) + 3) / 4;
        const int widest_q8 = std::max({n_ff_expert_, n_ff_shexp_, n_ff_, n_embd_});
        const size_t xh = (kernels::native_q8_1_bytes(widest_q8) + 3) / 4;
        xq_lat_ = (void*) fb(xl);
        xq_hid_ = (void*) fb(xh);
        xq_short_ = (void*) fb((kernels::native_q8_1_bytes(n_embd_) + 3) / 4);
        dec_hid_ = fb((size_t) n_used_ * (size_t) n_ff_expert_);
        dec_out_ = fb((size_t) n_used_ * (size_t) latent_);
        dec_hid_q8_ = (void*) fb(((size_t) n_used_ * kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4);
        lat_cpu_dev_ = fb((size_t) latent_);
        // The large batch-only expert ring can share the prompt's VMM lifetime.
        // A newly mapped ring contains no valid experts, even at the same address.
        if (scratch_layouts() && gqa_stage_slots_) {
            gqa_stage_ = n >= 64 ? fb(gqa_stage_slots_ * gqa_slot_stride_ / sizeof(float)) : nullptr;
            stage_layer_ = -1;
        }
    }
#endif
}

std::string Nemochonk::row_format_tag() const {
    if (!basinkv_on()) return "nemochonk-fp16kv-gdr-v1";
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    return "nemochonk:basinkv:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
}

size_t Nemochonk::card_row_bytes() const {
    size_t card_attn = 0;
    for (size_t il = 0; il < mixer_of_.size(); ++il) {
        if (runs((int) il) && mixer_of_[il] == Mixer::kAttn) ++card_attn;
    }
    if (card_attn == 0) return 0;
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        return card_attn * basinkv_packed_row_bytes(n_kv_attn_, head_dim_, hq);
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    return card_attn * (2 * kv_row + idx_row);
}

bool Nemochonk::prepare_save_rows(int64_t end) {
    if (!basinkv_on() || !basin_store_) return true;
    BasinKvPool* pool = basinkv_cur();
    if (!pool || !pool->is_paged()) return true;
    const int32_t need = pool->blocks_needed_to((int32_t) end);
    if (need <= 0) return true;
    try {
        basin_store_->reserve(need, st_);
        return true;
    } catch (const BasinKvPoolExhausted&) {
        return false;
    }
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t layer_bytes = (size_t) n * pool->packed_row_bytes();
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += layer_bytes;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (const Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.k_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.v_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.idx_keys + (size_t) first * idx_row, idx_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += idx_bytes;
    }
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t rbytes = pool->packed_row_bytes();
        const size_t layer_all = (size_t) count * rbytes;
        const size_t skip = (size_t) (first - from) * rbytes;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->import_rows_packed(B.basin_layer, src + skip, (int32_t) first, (int32_t) n, st_);
            src += layer_all;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t kv_all = (size_t) count * kv_row, idx_all = (size_t) count * idx_row;
    const size_t kv_skip = (size_t) (first - from) * kv_row, idx_skip = (size_t) (first - from) * idx_row;
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy((uint8_t*) B.k_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.v_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.idx_keys + (size_t) first * idx_row, src + idx_skip, idx_bytes,
                      cudaMemcpyHostToDevice),
           "load rows");
        src += idx_all;
    }
}

void Nemochonk::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.state_len == 0 || !state_) return;
    ck(cudaMemcpyAsync(dst + B.state_off * sizeof(float), state_ + B.state_off, B.state_len * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// ---------------------------------------------------------------- forward

void Nemochonk::layer_head(Layer& L, int il, int n) {
    if (n <= 0) return;
    const bool prof = nprof().mode != 0;
    const bool ps = nprof().mode == 1;
    const double host_start = prof ? nemo_now_ms() : 0.0;
    double t0 = host_start;
    auto mark = [&](int slot) {
        if (!prof) return;
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    Block& B = blocks_[(size_t) il];
    // Pre-mixer read (and the shortcut read from the same streams, while they are still pre-mixer), fused with the
    // RMS norm(s).
    if (B.ffn == Ffn::kMoe)
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
                                xn_, shortcut_, xq_, n_embd_, n, rms_eps_, st_, n == 1 ? xq_short_ : nullptr);
    else
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_, n_embd_,
                                n, rms_eps_, st_);
    mark(0);
    // Only the float router (read-only shortcut, no quantization cache), only regular grouped
    // prompts. The event is beyond *all* uses from the previous layer but before this mixer's work.
    const bool early_router = B.ffn == Ffn::kMoe && prompt_lat_ev_ &&
        ((prompt_pinned_eligible(il,n) && n_expert_ > 0 && n_expert_ <= latent_ &&
          L.gate_inp.type == kTypeF32 && L.gate_inp.scale == 1.0f) ||
         (n >= 64 && nemo_prompt_router_ahead_on() &&
          nemo_prompt_router_ahead_eligible(nemo_chunk_rows() > 0, draft_, recording_, opt_.batch, n, n_expert_, latent_,
                                           gqa_max_prompt_rows_, h_prompt_in_ != nullptr, L.gate_inp.type == kTypeF32 &&
                                           L.gate_inp.scale == 1.0f)));
    // Custom Nemo uses its own routing buffers; Engine's generic h_rl_ is already
    // pinned for rows_*n_expert_ floats. Borrow it only in this plain target read.
    // The pre-mixer shortcut feeds BOTH independent products; submit latent D2H
    // before the mixer too, so the slow CPU experts need not wait for the mixer.
    // Sparse CPU contributions need a router result before the latent
    // transfer is sized. Keep the early router but do not pre-send every
    // activation row for this independently qualified arm.
    static const bool sparse_latent_on=nemo_cuda_opt_in("HYPERSTRATA_NEMO_PREFILL_SPARSE_LATENT");
    const bool sparse_latent_candidate=sparse_latent_on && !draft_ && n>=256 && n<=rows_ &&
        n<=buf_rows_ && latent_==768 && gqa_cpu_dev_ && rl_ && h_rl_ &&
        size_t(n)*size_t(latent_)<=gqa_cpu_dev_bytes_/sizeof(float) && prompt_pinned_eligible(il,n);
    const bool early_pair = !sparse_latent_candidate && early_router && prompt_pinned_eligible(il,n) && h_rl_ &&
        n<=rows_ && !all_cached() && gqa_cpu_dev_ &&
        (size_t)n*(size_t)latent_<=gqa_cpu_dev_bytes_/sizeof(float) &&
        (size_t)n*(size_t)latent_<=(size_t)INT32_MAX;
    NemoRouterHandoff{early_router}.before_mixer(
        [&] {
            issue_prompt_router(L,n,early_pair ? h_rl_ : h_prompt_in_);
            if (early_pair) {
                lin(B.latent_down,shortcut_,latent_in_,n);
                ck(cudaMemcpyAsync(h_prompt_in_,latent_in_,(size_t)n*(size_t)latent_*sizeof(float),
                                   cudaMemcpyDeviceToHost,cs(st_)),"early prompt latent");
            }
        },
        [&] { ck(cudaEventRecord((cudaEvent_t) prompt_lat_ev_, cs(st_)), "early prompt router/latent ready"); });
    // The callback and output buffers are persistent, but its lifetime must be
    // scoped to THIS layer, including all exceptional exits of the mixer.
    struct EarlyFence {
        Aside* active=nullptr;
        void join() { if (auto* a=std::exchange(active,nullptr)) a->finish(); }
        ~EarlyFence() { if(active)try{join();}catch(...){/* primary exception */} }
    } early_fence;
    EarlyDecodeJob* early=nullptr;
    if (B.ffn == Ffn::kMoe && n == 1) {
        // The router logits and latent input depend only on the pre-mixer shortcut, so queue them before the mixer
        // and let the CPU route and run the uncached experts while the card runs the mixer and shared expert.
        Layer& Lm = layers_[(size_t) il];
        bool routed_latent = false;
        if (Lm.gate_inp.type == 0 && Lm.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
            B.latent_down.scale == 1.0f)
            routed_latent = nemochonk::decode_router_latent(
                Lm.gate_inp.p, B.latent_down.p, shortcut_, xq_short_, dec_rl_lat_, n_embd_, n_expert_, latent_, st_);
        if (!routed_latent) {
            lin(Lm.gate_inp, shortcut_, dec_rl_lat_, 1);
            lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1, xq_short_);
        }
        ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "router and latent");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");
        // The previously submitted H2D of h_dec_cpu_ is stream-ordered before
        // this D2H event. Pinned input/output may be reused after that fence.
        if(nemo_early_route_on() && hgc_sm120_ && !prof && !recording_ &&
           !in_read_ && !in_co_read_ && !prompt_scratch_ && !draft_ && !split_ && !next_ &&
           !pass_ && !block_pass_ && !ro_verify_ && !step_ro_verify_ && !tree_verify_ &&
           !burst_ro_verify_ && !hsd_batch_active_ && !snap_bits_ && !opt_.dump && images_.empty() &&
           opt_.batch==0 && bound()==0 && n_used_>0 && n_used_<=64 && workers_ && !all_cached()) {
            if(!dec_cpu_job_) dec_cpu_job_=std::make_unique<Aside>();
            if(!early_dec_) {
                auto job=std::make_unique<EarlyDecodeJob>();
                job->fn=[this, ptr=job.get()] { run_early_decode(*ptr); };
                early_dec_=std::move(job);
            }
            early=early_dec_.get();
            early->layer=il; early->token=tok_ ? tok_[0] : -1;
            early->cpu_ms=0.; early->pipelined=false; early->paired=false;
            early->ready.store(0,std::memory_order_relaxed);
            dec_cpu_job_->start(early->fn);
            early_fence.active=dec_cpu_job_.get();
        }
        kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);
    }
    if (B.mixer == Mixer::kGdp) {
        gdp_layer(B, il, n);
    } else {
        attn_layer(B, il, n, pos_);
    }
    mark(1);

    if (B.ffn == Ffn::kNone) {
        nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
        if (prof) {
            nemo_prof_add(22, nemo_now_ms() - host_start);
            nemo_prof_frame(n);
        }
        return;
    }
    nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                  xn_, xq_, n_embd_, n, rms_eps_, st_);
    mark(2);
    decode_wrote_hc3_ = false;
    if (B.ffn == Ffn::kDense) dense_ffn(B, il, n);
    else moe_ffn(B, il, n, early_router, early_pair, early);
    early_fence.join();
    mark(3);
    if (B.ffn == Ffn::kMoe && n == 1) {
        if (!decode_wrote_hc3_)
            nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_, h_);
    } else {
        nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
    }
    mark(4);
    if (prof) {
        nemo_prof_add(22, nemo_now_ms() - host_start);
        nemo_prof_frame(n);
    }
}

void Nemochonk::layer_tail(Layer&, int, int) {}

void Nemochonk::output_rows(int first, int rows, float* h) {
    const bool prof = nprof().mode != 0;
    const double t0 = prof ? nemo_now_ms() : 0.0;
    nemochonk::hc3_head_norm(r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_, fp(hc_head_read_),
                             fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
    if (prof) {
        if (nprof().mode == 1) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(18, nemo_now_ms() - t0);
    }
}

void Nemochonk::dense_ffn(const Block& B, int il, int n) {
    (void) il;
    const bool prof = nprof().mode == 1;
    double t0 = prof ? nemo_now_ms() : 0.0;
    lin(B.ffn_up, xn_, h_, n, xq_);
    if (n == 1) {
        if (float_matrix(B.ffn_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1, xq_hid_);
        }
    } else {
        nemochonk::sqrelu_clamp(h_, h_, n * n_ff_, 16.0f, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    if (prof) {
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(17, nemo_now_ms() - t0);
    }
}

void Nemochonk::gdp_layer(Block& B, int il, int n) {
    std::optional<hyperstrata_internal::hat::PhaseRange> prompt_range;
    if(in_read_ && !in_co_read_)prompt_range.emplace("HyperStrata/prefill/gdp");
    (void)il; // The native CUDA-only island uses the real layer ID.
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const DecodeMat proj[6] = {
        {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
        {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
    };
    if (!(n == 1 && decode_q8_many(n_embd_, proj, 6, xq_, st_))) {
        lin(B.wq, xn_, gdp_q_, n, xq_);
        lin(B.wk, xn_, gdp_k_, n, xq_);
        lin(B.wv, xn_, gdp_v_, n, xq_);
        lin(B.wg, xn_, gdp_gate_, n, xq_);
        lin(B.alpha, xn_, gdp_alpha_, n, xq_);
        lin(B.beta, xn_, gdp_beta_, n, xq_);
    }
    mark(5);

    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    float* qc = gdp_conv_;
    float* kc = qc + n * q_channels;
    float* vc = kc + n * k_channels;
    const float* conv_w = fp(B.conv1d);
    // Only the position-independent conv + row-norm segment: no router decision, CPU callback,
    // copy-stream fence, attention, weight placement or HKS-qualified recurrent kernel is captured.
    const bool simple = !draft_ && !snap_bits_ && !recording_ && !in_co_read_ && !split_ && !next_ &&
                        !opt_.dump && !ro_verify_ && !step_ro_verify_ && !tree_verify_ &&
                        !burst_ro_verify_ && opt_.batch == 0;
    const bool fuse_qk = hgc_gdp_qk_fusion_on() && hgc_sm120_ && simple && in_read_ && n >= 64 &&
                         n <= 4096 && (h + r*h) <= (size_t)INT32_MAX / (size_t)n;
    const bool tape=hsd_recurrent_tape_active();
    HsdInputTapeView tape_view{};
    if(tape) {
        if(n<2 || n!=hsd_batch_rows_ || n>hsd_dense_cap_ || !snap_bits_ ||
           snap_bits_!=((1u<<(n-1))-1u) || halves_ || recording_ || ro_verify_ || tree_verify_)
            throw std::logic_error("HSD tape: invalid writer width/mask");
        tape_view=hsd_input_tape_view(il);
    }
    auto conv_norm = [&](void* stream) {
        if (n == 1) {
            nemochonk::gdp_conv3_silu_decode(
                gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
                B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
                conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels, (int) k_channels, (int) v_channels,
                stream);
            nemochonk::l2_norm_qk_decode(qc, kc, (int) h, (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d), 1.0f,
                                         stream);
        } else {
            float* const snap_conv = tape ? tape_view.conv : (snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr);
            const size_t conv_snap_stride=tape?tape_view.conv_stride:snap_stride_;
            conv4_silu(gdp_q_, B.conv_state, conv_w, qc, (int) q_channels, n, stream, snap_conv, conv_snap_stride, snap_bits_);
            conv4_silu(gdp_k_, B.conv_state + 3 * q_channels, conv_w + 4 * q_channels, kc, (int) k_channels, n, stream,
                       snap_conv ? snap_conv + 3 * q_channels : nullptr, conv_snap_stride, snap_bits_);
            conv4_silu(gdp_v_, B.conv_state + 3 * (q_channels + k_channels), conv_w + 4 * (q_channels + k_channels),
                       vc, (int) v_channels, n, stream,
                       snap_conv ? snap_conv + 3 * (q_channels + k_channels) : nullptr, conv_snap_stride, snap_bits_);
            if (fuse_qk) {
                // Horizontal fusion: both rows kernels and this grouped dual-base kernel use 128 threads,
                // the same XOR warp reductions and sequential four-warp-partial sum. Q/K are disjoint.
                nemochonk::l2_norm_qk_decode(qc, kc, n * (int) h, n * (int) (r*h), (int) d, 1e-6f,
                                             1.0f / sqrtf((float) d), 1.0f, stream);
            } else {
                nemochonk::l2_norm_rows(qc, n * (int) h, (int) d, 1e-6f, 1.0f / sqrtf((float) d), stream);
                nemochonk::l2_norm_rows(kc, n * (int) (r*h), (int) d, 1e-6f, 1.0f, stream);
            }
        }
    };
    // The HKS-selected single kernel takes precedence: a graph replay of
    // multiple older kernels must not displace a qualified fused implementation.
    // Also use the same path on cold and warm invocations.
    const bool fused = !snap_bits_ && !recording_ &&
        nemochonk::gdp_try_conv3_norm(gdp_q_, gdp_k_, gdp_v_, B.conv_state, conv_w, qc,kc,vc,
            n,(int)h,(int)d,(int)v,(int)r,1e-6f,1.0f/sqrtf((float)d),st_);
    bool graph_enqueued = false;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
    // Decode and full regular prefill shapes have separate leases. Never make a standalone exec
    // inside an existing executor recording, or while any absolute-position snapshot is requested.
    const bool shape_ok = n == 1 || (in_read_ && n >= 64 && n <= 4096 && (n & (n-1)) == 0);
    if (!fused && hgc_gdp_graph_on() && hgc_sm120_ && simple && shape_ok && nprof().mode == 0 &&
        opt_.graphs && !rec_short_ && rec_off_ == 0 && !direct_ && il >= 0 && il < 64) {
        if (!gdp_graph_cache_)
            gdp_graph_cache_ = std::make_shared<hyperstrata::hgc::GdpCudaCache>(device_, hgc_trace_on());
        const hyperstrata::hgc::GdpKey key{
            {gdp_q_, gdp_k_, gdp_v_, B.conv_state, conv_w, qc, kc, vc, st_},
            {(size_t)n, h, d, v, r, (size_t)fuse_qk, snap_stride_}
        };
        // The raw value can be -1 in auto mode: the engine has already selected a larger reserve
        // (including the Windows WDDM floor). Do not admit graph metadata against the raw option only.
        const size_t reserve = static_cast<size_t>((std::max)({256, opt_.vram_reserve_mib, reserve_mib_})) << 20;
        graph_enqueued = gdp_graph_cache_->run(il, n, key, cs(st_), reserve, conv_norm);
    }
#endif
    if (!graph_enqueued && !fused) conv_norm(st_);
    mark(6);
    bool prep=false;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
    prep=nemo_cuda_opt_in("HYPERSTRATA_NEMO_GDP_GATEPREP") && hgc_sm120_ && simple && in_read_ && n>=64 &&
        !pass_ && !block_pass_ && images_.empty() && !hsd_batch_active_ &&
        nemochonk::gdp_recurrence_prefill_prepared(qc,kc,vc,gdp_alpha_,gdp_beta_,fp(B.ssm_dt),fp(B.ssm_a),
            B.gdp_state,gdp_o_,n,(int)h,(int)d,(int)v,(int)r,st_);
#endif
    if(prep) {
        ++stats_.nemo_gdp_gateprep_calls;stats_.nemo_gdp_gateprep_rows+=n;
    } else if(tape) {
        // Capture the exact already-convolved/normalized F32 inputs of the
        // actual writer before shared scratch is reused. Only n-1 rows can be
        // selected by rollback. Same generic recurrence for write and replay.
        const size_t p=(size_t)n-1;
        const auto save=[&](float* dst,const float* src,size_t floats) {
            ck(cudaMemcpyAsync(dst,src,floats*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"HSD GDP input tape");
        };
        save(tape_view.q,qc,p*h*d);save(tape_view.k,kc,p*r*h*d);save(tape_view.v,vc,p*r*h*v);
        save(tape_view.alpha,gdp_alpha_,p*h);save(tape_view.beta,gdp_beta_,p*r*h);
        nemochonk::gdp_recurrence(qc,kc,vc,gdp_alpha_,gdp_beta_,fp(B.ssm_dt),fp(B.ssm_a),B.gdp_state,
                                 gdp_o_,n,(int)h,(int)d,(int)v,(int)r,1e-6f,st_,nullptr,0,0,true);
        hsd_tape_written_.at((size_t)il)=1;hsd_tape_written_rows_+=(int64_t)p;
    } else {
        nemochonk::gdp_recurrence(qc,kc,vc,gdp_alpha_,gdp_beta_,fp(B.ssm_dt),fp(B.ssm_a),B.gdp_state,
                                 gdp_o_,n,(int)h,(int)d,(int)v,(int)r,1e-6f,st_,
                                 snap_bits_?snap_at_+(B.gdp_state-state_):nullptr,snap_stride_,snap_bits_);
    }
    mark(7);  // GDP recurrence: otherwise its time is charged to gdp_wo (slot 8).
    if (n == 1) {
        nemochonk::gdp_gate_norm_q8(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, xq_hid_, 1, (int) h, (int) v,
                                    rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, 1, xq_hid_);
    } else {
        nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n);
    }
    mark(8);
}

void Nemochonk::attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const Kvq8 empty_q8{};
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * (size_t) n_head_attn_;

#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
    // Only the ordinary deep prompt path: h_ expires at the previous FFN
    // and is not read again until the next HC/FFN (all on st_). Preserve q_
    // for the short pieces and the original FP32 lookahead. Check physical
    // scratch capacity independently of the prompt's public context.
    static const bool qpack_on=nemo_cuda_opt_in("HYPERSTRATA_NEMO_BASIN_QPACK");
    const size_t h_capacity=size_t(buf_rows_)*size_t((std::max)({n_ff_,n_ff_shexp_,2*n_ff_exp_}));
    static const bool flash_on=nemo_cuda_opt_in("HYPERSTRATA_NEMO_BASIN_FLASH");
    const bool flash=flash_on && hgc_sm120_ && in_read_ && !in_co_read_ && !draft_ && !split_ && !next_ &&
        !recording_ && !snap_bits_ && !hsd_batch_active_ && !pass_ && !block_pass_ && !ro_verify_ &&
        !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ && !opt_.batch && !opt_.dump && !bound() &&
        images_.empty() && n>=kStageRows && n<=buf_rows_ && basin_stage_rows_==2048 &&
        n_head_attn_==16 && n_kv_attn_==1 && head_dim_==256;
    const bool qpack=qpack_on && !flash_on && hgc_sm120_ && in_read_ && !in_co_read_ && !draft_ && !split_ && !next_ &&
        !recording_ && !snap_bits_ && !hsd_batch_active_ && !pass_ && !block_pass_ && !ro_verify_ &&
        !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ && !opt_.batch && !opt_.dump && !bound() &&
        images_.empty() && n>=kStageRows && n<=65535/16 && n<=buf_rows_ && pos>=basin_stage_rows_ &&
        n_head_attn_==16 && n_kv_attn_==1 && head_dim_==256 && h_ && q==q_ && h_!=q &&
        size_t(n)*hq/2<=h_capacity;
    uint16_t* ready_q=qpack?reinterpret_cast<uint16_t*>(h_):nullptr;
    int64_t qpack_batch_rows=0;
    if(qpack)strata::poly::attend_prepare_basin_q(q,ready_q,n,st_);
#endif
    auto run_piece = [&](const float* qp, int64_t p0, int np, bool whole, float* dst_out, float* dst_ml) {
        if (np >= kStageRows) {
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
            if(flash) {
                if(strata::poly::attend_batch_basin_flash(qp,basin_stage_k_,basin_stage_v_,p0,np,
                          dst_out,scale,st_,whole,dst_ml)) {
                    ++stats_.nemo_basin_flash_calls;stats_.nemo_basin_flash_rows+=np;
                    // Lower bound on former score/weight writes: only visible
                    // cells, excluding the masked cells materialized by GEMM.
                    const int64_t cells=whole?int64_t(np)*(p0+np):
                        int64_t(np)*(p0+1)+int64_t(np)*(np-1)/2;
                    stats_.nemo_basin_flash_score_bytes_avoided+=cells*16*6;
                    return;
                }
                ++stats_.nemo_basin_flash_fallbacks;
            }
            if(qpack) {
                strata::poly::attend_batch_basin_q(blas_,qp,ready_q+(qp-q),basin_stage_k_,basin_stage_v_,p0,np,
                    basin_score_,basin_score_floats_,awork_,dst_out,scale,st_,whole,dst_ml);
                qpack_batch_rows+=np;
                return;
            }
#endif
            strata::poly::attend_batch(blas_, qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_,
                                       basin_score_floats_, awork_, dst_out, head_dim_, n_head_attn_, n_kv_attn_,
                                       scale, st_, 0, 0, whole, empty_q8, empty_q8, nullptr, nullptr, 0, nullptr,
                                       dst_ml);
        } else {
            strata::poly::attend(qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_, basin_chunk_, dst_out,
                                 head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, whole, nullptr, 0,
                                 basin_score_floats_, empty_q8, empty_q8, nullptr, basin_score_floats_, dst_ml);
        }
    };

    // The caller's basin_append mark has retired projections and cache writes in sync profile mode.
    // These are subphases of attn_core; do not add them a second time to total layer time.
    NemoSyncPhase stages(st_);
    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);
        stages.mark(28);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (pos + t0) - r0, n_causal, false, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t0 * hq,
                                               acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_causal, n_head_attn_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (int64_t) m - n_full, n_full, true, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t1 * hq,
                                               acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_full, n_head_attn_, head_dim_, st_);
        }
        stages.mark(29);
    }
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
    if(qpack && qpack_batch_rows>n) {
        ++stats_.nemo_basin_qpack_calls;
        // Algorithmic traffic only, NOT physical HBM measurements: every
        // skipped conversion would read one FP32 and write one FP16 query.
        stats_.nemo_basin_qpack_saved_bytes+=(qpack_batch_rows-n)*int64_t(hq)*6;
    }
#endif
    if(stats_.nemo_basin_scratch_saved_bytes>0 && n>=kStageRows && !recording_)
        ++stats_.nemo_basin_compact_calls;
}

void Nemochonk::attn_basinkv(Block& B, int il, int n, int64_t pos) {
    (void) il;
    NemoSyncPhase phases(st_);
    // Only the MTP layer is redirected; never publish its guessed page selection/tail to the real pool.
    const bool isolated = hsd_in_proposal_ && il==n_layer_;
    BasinKvPool* pool = isolated ? hsd_proposal_pool_.get() : basinkv_cur();
    const int bl=isolated ? 0 : B.basin_layer;
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const DecodeMat attn_proj[3] = {{&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}};
    if (!(n == 1 && decode_q8_many(n_embd_, attn_proj, 3, xq_, st_))) {
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    }
    phases.mark(9);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (hsd_batch_active_ && n>1) {
        // Batched Q/K/V from independent rows, but identical ordered sparse
        // gather/select policy as scalar decode. Save post-lookahead slabs for
        // every potentially retained prefix; speculative future queries never
        // determine the selected pages of an earlier row.
        if(isolated || n!=hsd_batch_rows_ || pos!=pos_ || bl<0 || pool->seq_len(bl)!=pos)
            throw std::logic_error("HSD: unexpected BasinKV batch shape");
        const size_t hq=(size_t)n_head_attn_*(size_t)head_dim_;
        const size_t hk=(size_t)n_kv_attn_*(size_t)head_dim_;
        const float scale=1.f/sqrtf((float)head_dim_);
        if(hsd_dense_run_active()) {
            // Dense attention is causal: each row reads <=pos+i even after
            // all later K/V have been written. The final lookahead state is
            // the last query plus exactly n step increments; no selects run.
            const auto view=hsd_dense_run_view(bl);
            hsd_save_prefix(bl,0); // before any speculative write
            pool->append_dense_run_f32(bl,k_,v_,q_,(int32_t)pos,n,st_,view.k,view.v,view.q);
            hsd_dense_run_written_.at((size_t)bl)=1;
            hsd_dense_run_rows_+=n;
            if(nemochonk::attend_hsd_dense_rows(q_,pool->hot_k(bl),pool->hot_v(bl),pos,n,n_head_attn_,head_dim_,scale,
                                               att_,hsd_dense_attn_partial_,hsd_dense_attn_partial_floats_,st_)) {
                hsd_dense_attn_rows_+=n;
            } else for(int i=0;i<n;++i) {
                nemochonk::attend(q_+(size_t)i*hq,pool->hot_k(bl),pool->hot_v(bl),nullptr,0,0,1,
                                 pos+i,1,n_head_attn_,head_dim_,scale,att_+(size_t)i*hq,att_part_,st_);
            }
        } else for(int i=0;i<n;++i) {
            pool->append_decode_token_f32(bl,k_+(size_t)i*hk,v_+(size_t)i*hk,(int32_t)(pos+i),st_);
            nemochonk::attend(q_+(size_t)i*hq,pool->hot_k(bl),pool->hot_v(bl),nullptr,0,0,1,
                             pool->effective_pos(pos+i),1,n_head_attn_,head_dim_,scale,
                             att_+(size_t)i*hq,att_part_,st_);
            pool->submit_lookahead_f32(bl,q_+(size_t)i*hq,st_);
            if(i+1<n)hsd_save_prefix(bl,i);
        }
        phases.mark(11);
        lin(B.wo_a,att_,ao_,n);
        phases.mark(12);
        return;
    }
#endif
    if (n == 1) {
        pool->append_decode_token_f32(bl, k_, v_, (int32_t) pos, st_);
    } else if (n <= 4) {
        pool->sync_host_state(st_);
        if ((int32_t) pos < pool->seq_len(bl)) pool->truncate_layer(bl, (int32_t) pos, st_);
        const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
        for (int t = 0; t < n; ++t)
            pool->append_decode_token_f32(bl, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                          (int32_t) (pos + t), st_);
    } else {
        pool->append_prefill_chunk_f32(bl, k_, v_, (int32_t) pos, n, st_, false);
    }
    phases.mark(30);

    uint16_t* hk = pool->hot_k(bl);
    uint16_t* hv = pool->hot_v(bl);
    const int res = pool->resident_tokens();
    const float scale = 1.0f / sqrtf((float) head_dim_);

    if (n == 1) {
        const int64_t epos = pool->effective_pos(pos);
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, 1, epos, 1, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
        pool->submit_lookahead_f32(bl, q_, st_);
    } else if (pos + n <= res) {
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, n, pos, n, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
    } else {
        attn_basinkv_exact(bl, pos, n, q_, att_);
        const int prime_cap = std::min(64, pool->config().sparse_blocks);
        if (prime_cap > 0) {
            const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_attn_ * (size_t) head_dim_;
            pool->submit_lookahead_f32(bl, q_last, st_, prime_cap);
        }
    }
    phases.mark(11);
    lin(B.wo_a, att_, ao_, n);
    phases.mark(12);
}

void Nemochonk::attn_layer(Block& B, int il, int n, int64_t pos) {
    std::optional<hyperstrata_internal::hat::PhaseRange> prompt_range;
    if(in_read_ && !in_co_read_)prompt_range.emplace("HyperStrata/prefill/attention");
    if (basinkv_on()) {
        attn_basinkv(B, il, n, pos);
        return;
    }
    (void) il;
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const int kv_dim = n_kv_attn_ * head_dim_;
    const DecodeMat attn_proj[5] = {
        {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
    };
    const bool attn_batched = n == 1 && decode_q8_many(n_embd_, attn_proj, 5, xq_, st_);
    if (!attn_batched) {
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
        store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
        store_f16(v_, B.v_cache, kv_dim, pos, n, st_);

        // Indexer keys (LayerNorm with bias) and queries.
        lin(B.idx_k, xn_, h_, n, xq_);
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
        store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, n);
        lin(B.idx_proj, xn_, idx_w_, n, xq_);
    } else {
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, 1, idx_norm_eps_, st_);
        nemochonk::store_f16_3_decode(k_, v_, idx_k_, B.k_cache, B.v_cache, B.idx_keys, kv_dim, idx_dim_, pos, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, 1, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, 1);
    }
    mark(9);

    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    if (dense < n) {
        for (int t0 = dense; t0 < n;) {
            const int c = std::min(score_rows_, n - t0);
            static const bool idx4_on = [] {
                const char* v = std::getenv("STRATA_NEMO_IDX4");
                return !(v && v[0] == '0');
            }();
            if (idx_heads_ == 4 && idx_dim_ == 128 && idx4_on) {
                nemochonk::idx_score4(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                      idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                      opt_.max_context, c, pos + t0, 1.0f / sqrtf((float) (idx_dim_ * idx_heads_)),
                                      st_);
            } else {
                nemochonk::idx_score_f16(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                         idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                         opt_.max_context, idx_dim_, idx_heads_, pos + t0, c,
                                         1.0f / sqrtf((float) (idx_dim_ * idx_heads_)), st_);
            }
            bool sorted=false;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
            static const bool sort_on=nemo_cuda_opt_in("HYPER_NEMO_IDX_BITONIC");
            if(sort_on && !draft_ && !recording_ && !in_co_read_ && !split_ && !next_ && !pass_ &&
               !block_pass_ && !hsd_batch_active_ && !ro_verify_ && !step_ro_verify_ && !tree_verify_ &&
               !burst_ro_verify_ && !snap_bits_ && !opt_.dump && opt_.batch==0 && bound()==0) {
                sorted=idx_select_bitonic(score_,opt_.max_context,sel_+size_t(t0)*idx_top_k_,idx_top_k_,
                    idx_top_k_,1,pos+t0,c,st_);
                if(sorted)stats_.nemo_idx_bitonic_rows+=c;
            }
#endif
            if(!sorted)idx_select(score_, opt_.max_context, sel_ + (size_t) t0 * (size_t) idx_top_k_, idx_top_k_,
                                idx_top_k_, 1, pos + t0, c, st_);
            t0 += c;
        }
    }
    mark(10);
    nemochonk::attend(q_, B.k_cache, B.v_cache, sel_, idx_top_k_, idx_top_k_, dense, pos, n, n_head_attn_, head_dim_,
                      1.0f / sqrtf((float) head_dim_), att_, att_part_, st_);
    mark(11);
    lin(B.wo_a, att_, ao_, n);
    mark(12);
}

void Nemochonk::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = p + B.probs_b[(size_t) e];
    }
    // Stable top-k: rescan only the winner's block. Earlier indices still win ties.
    constexpr int width = 32;
    int winners[32];
    const int blocks = (n_expert_ + width - 1) / width;
    auto winner = [&](int lo, int hi) {
        int j = lo;
        float high = pick[lo];
        for (int e = lo + 1; e < hi; ++e) {
            if (pick[e] > high) { high = pick[e]; j = e; }
        }
        return j;
    };
    bool blocked = blocks <= 32 && n_used_ >= 4;
    for (int b = 0; blocked && b < blocks; ++b) {
        const int lo = b * width;
        if (std::isnan(pick[lo])) { blocked = false; break; }
        winners[b] = winner(lo, std::min(lo + width, n_expert_));
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best;
        if (blocked) {
            best = winners[0];
            for (int b = 1; b < blocks; ++b)
                if (pick[winners[b]] > pick[best]) best = winners[b];
        } else best = winner(0, n_expert_);
        // The selected expert must be a real candidate, not an unordered
        // score or our own -inf removal sentinel. A leading NaN can win the
        // scalar fallback; do not propagate such a route to expert work.
        // Check only top-k outputs in the hot path (static bias at load).
        if(!std::isfinite(pick[best]) || !std::isfinite(logits[best]))
            throw std::runtime_error("HyperStrata Nemo: nonfinite selected router score");
        pick[best] = -INFINITY;
        if (blocked && k + 1 < n_used_) {
            const int b = best / width;
            winners[b] = winner(b * width, std::min((b + 1) * width, n_expert_));
        }
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.0f) w[k] *= w_scale_;
        if(!std::isfinite(w[k]))throw std::runtime_error("HyperStrata Nemo: nonfinite selected router weight");
    }
}

bool Nemochonk::gqa_layer_ok(const Layer& L) const {
    if (L.gu2() <= 0 || L.d_bytes == 0 || L.u_type != L.gu_type) return false;
    return kernels::gemm_iq_i8_takes((int) L.gu_type, latent_) &&
           kernels::gemm_iq_i8_takes((int) L.d_type, n_ff_expert_);
}

bool Nemochonk::prompt_pinned_eligible(int il, int n) const {
    // All buffers below are reborrowable only by the ordinary, single-device target
    // read, not drafts/proposals, speculative snapshots, other sequences or a recorder.
    // The router fence has retired the previous layer's H2D and descriptor readers.
    return nemo_prompt_pipeline_v3_on() && hgc_sm120_ && nprof().mode==0 &&
        il >= 0 && il < n_layer_ && n>=2 && (size_t)n<=gqa_max_prompt_rows_ &&
        prompt_lat_ev_ && h_prompt_in_ && h_prompt_out_ &&
        in_read_ && !in_co_read_ && !block_pass_ && images_.empty() &&
        !recording_ && !hsd_batch_active_ && !ro_verify_ && !step_ro_verify_ &&
        !tree_verify_ && !burst_ro_verify_ && !snap_bits_ && !opt_.dump &&
        opt_.batch==0 && bound()==0 && !split_ && !next_ && !pass_;
}

void Nemochonk::issue_prompt_router(const Layer& L, int n, float* host) {
    // Both schedules call the same projection, stream, pitch, and D2H copy.
    lin(L.gate_inp, shortcut_, rl_, n);
    ck(cudaMemcpyAsync(host, rl_, (size_t) n * (size_t) n_expert_ * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)), "router");
}

int Nemochonk::plan_scalar_routes(const Layer& L,int il,int token,int32_t* cid,float* cw,bool account) {
        dec_ids_.resize((size_t)n_used_); dec_w_.resize((size_t)n_used_);
        dec_tmp_.resize(2*(size_t)n_expert_);
        route(il, h_dec_log_, token, dec_ids_.data(), dec_w_.data(), dec_tmp_.data());
        int nc = 0;
        dec_cpu_.clear();
        for (int k = 0; k < n_used_; ++k) {
            const int e = dec_ids_[(size_t) k];
            const float w = dec_w_[(size_t) k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (account && ui < use_.size()) ++use_[ui];
            if (account && n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
            if (L.slot[(size_t) e]) {
                cid[nc] = e;
                cw[nc] = w;
                ++nc;
                if(account) ++stats_.gpu_experts;
            } else {
                CpuExpert c{};
                const uint8_t* m = mirror(il,e);
                c.gate=c.up=m ? m : L.exp_gate + size_t(e)*L.gu_stride;
                c.down=m ? m + L.gu2() : L.exp_down + size_t(e)*L.d_bytes;
                c.weight = w;
                c.row = 0;
                dec_cpu_.push_back(c);
                if(account) ++stats_.cpu_experts;
            }
        }
        return nc;
}
void Nemochonk::cold_scalar_products(const Layer& L,bool fast_cpu,bool telemetry,bool& pipeline,bool& paired,double& elapsed) {
    hyperstrata_internal::hat::PhaseRange cpu_range(in_read_ && !in_co_read_?
        "HyperStrata/prefill/cpu_expert_work":"HyperStrata/decode/cpu_expert_work");
#if !defined(STRATA_NEMO_NATIVE_INT8)
    (void)fast_cpu; (void)pipeline; (void)paired;
#endif
            const double start=telemetry ? nemo_now_ms() : 0.;
#if defined(STRATA_NEMO_NATIVE_INT8)
                if (fast_cpu) {
                    static const int announced = std::fprintf(stderr, "HyperStrata: NemoChonk MXFP4 AVX-VNNI-INT8 active\n");
                    (void) announced;
                    nemo_cpu::decode(*workers_, dec_cpu_.data(), (int) dec_cpu_.size(), h_dec_lat_, h_dec_cpu_);
                    pipeline=nemo_cpu::pipeline_selected();
                    paired=nemo_cpu::pair_rows_selected();
                } else
#endif
                strata::poly::cpu_experts(*workers_, dec_cpu_.data(), (int) dec_cpu_.size(), 1, (int) L.gu_type,
                                          (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, h_dec_lat_, 16.0f, false,
                                          h_dec_cpu_, nullptr, nullptr, nullptr, 0.f, 0.f, true);
            if(telemetry)elapsed=nemo_now_ms()-start;
}
void Nemochonk::run_early_decode(EarlyDecodeJob& job) {
    try {
        // Cross-thread event synchronization is supported by CUDA even when
        // the event belongs to a device other than the thread's current one.
        {
            hyperstrata_internal::hat::PhaseRange route_range("HyperStrata/decode/route_wait_helper");
            ck(cudaEventSynchronize((cudaEvent_t)moe_ev_),"early scalar route D2H");
        }
        const auto& L=layers_[(size_t)job.layer];
        job.nc=plan_scalar_routes(L,job.layer,job.token,job.cid,job.cw,false);
        job.ready.store(1,std::memory_order_release);
        job.ready.notify_one();
        if(!dec_cpu_.empty()) {
            const bool fast=nemo_signed_vnni_on() && latent_==768 && n_ff_expert_==4096 &&
                n_used_<=10 && L.gu_type==(int)quant::Type::MXFP4 && L.d_type==(int)quant::Type::MXFP4;
            cold_scalar_products(L,fast,nemo_scalar_cpu_timing(),job.pipelined,job.paired,job.cpu_ms);
        }
    } catch(...) {
        // If publication already succeeded, leave metadata ready; the compute
        // exception is propagated by finish() before CPU output is consumed.
        int expected=0;
        if(job.ready.compare_exchange_strong(expected,-1,std::memory_order_release,std::memory_order_relaxed))
            job.ready.notify_one();
        throw;
    }
}

void Nemochonk::moe_ffn(const Block& B,int il,int n,bool early_router,bool early_pair,EarlyDecodeJob* early) {
    std::optional<hyperstrata_internal::hat::PhaseRange> prompt_range;
    if(in_read_ && !in_co_read_)prompt_range.emplace("HyperStrata/prefill/moe");
    kernels::Mxfp4ActivityScope mx_activity(!recording_, stats_.mxfp4_word_load_calls, stats_.mxfp4_warp_up_calls, stats_.mxfp4_raw_stage_calls, stats_.mxfp4_compact_grid_calls, stats_.mxfp4_compact_skipped_ctas, stats_.mxfp4_tile96_calls, stats_.mxfp4_half_stage_calls, stats_.mxfp4_half_stage_ctas);
    Layer& L = layers_[(size_t) il];
    // The pinned mirror packs an ungated expert's up and down matrices together.
    // Resolve slots afresh after swaps. Fall back to the mapped GGUF on a miss.
    auto host_expert = [&](int e) {
        CpuExpert c{};
        const uint8_t* m = mirror(il, e);
        c.gate = c.up = m ? m : L.exp_gate + (size_t) e * L.gu_stride;
        c.down = m ? m + L.gu2() : L.exp_down + (size_t) e * L.d_bytes;
        return c;
    };
    const int pmode = nprof().mode;
    const bool ps = pmode == 1;
    const double moe_h0 = pmode ? nemo_now_ms() : 0.0;
    // Wall span of actual CPU expert work only. Never fence a GPU stream for this counter.
    const bool cpu_telemetry=nemo_scalar_cpu_timing();
    const bool fast_cpu_scalar=nemo_signed_vnni_on() && latent_==768 && n_ff_expert_==4096 &&
        n_used_<=10 && L.gu_type==(int)quant::Type::MXFP4 && L.d_type==(int)quant::Type::MXFP4;
    const bool cpu_prefill_scope=in_read_ && !in_co_read_;
    const auto cpu_time = [&](const auto& job) {
        hyperstrata_internal::hat::PhaseRange cpu_range(cpu_prefill_scope?
            "HyperStrata/prefill/cpu_expert_work":"HyperStrata/decode/cpu_expert_work");
        const double t0=cpu_telemetry?nemo_now_ms():0.0;
        job();
        if(cpu_telemetry) { stats_.nemo_cpu_work_ms+=nemo_now_ms()-t0; ++stats_.nemo_cpu_work_calls; }
    };
#if defined(STRATA_NEMO_NATIVE_INT8)
    const bool fast_cpu=fast_cpu_scalar;
    static const bool grouped_on = [] {
        const char* p=std::getenv("HYPERSTRATA_CPU_GROUPED_VNNI");
        return p && std::strcmp(p,"1")==0 && nemo_cpu::available();
    }();
    const auto grouped_run = [&](const auto& ce,const float* x,float* dst,bool signed_base) {
        if(!grouped_on || latent_!=768 || n_ff_expert_!=4096 || n_used_>10 ||
           L.gu_type!=(int)quant::Type::MXFP4 || L.u_type!=L.gu_type || L.d_type!=L.gu_type ||
           n<2 || n>8192 || ce.size()>(size_t)n*10) return false;
        const auto batch=nemo_cpu::run_grouped_bounded(*workers_,ce.data(),(int)ce.size(),n,x,dst,signed_base);
        if(!batch.passes) return false;
        stats_.nemo_grouped_uses+=batch.uses; stats_.nemo_grouped_weight_passes+=batch.passes;
        stats_.nemo_group_local_groups+=batch.local_groups;stats_.nemo_group_local_uses+=batch.local_uses;
        return true;
    };
#endif
    if (n == 1) {
        // Decode: the router logits and latent input were queued before the mixer; start the shared expert on the
        // card, wait only for those small copies, then batch cached experts through MmvqSlots and compute uncached
        // experts on the CPU while the card finishes the mixer and shared expert.
        const double r0 = pmode ? nemo_now_ms() : 0.0;
        lin(L.sh_up, xn_, h_, 1, xq_);
        if (float_matrix(L.sh_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, 1);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, 1, xq_hid_);
        }
        int32_t local_ids[64]; float local_w[64];
        const int32_t* cid=early ? early->cid : local_ids;
        const float* cw=early ? early->cw : local_w;
        int nc=0;
        if(early) {
            // Wait only for route descriptors, not for the cold dot products.
            // A prepare exception also signals this latch; finish rethrows it.
            int ready=0;
            const double wall_wait=cpu_telemetry?nemo_now_ms():0.;
            {
                hyperstrata_internal::hat::PhaseRange route_range("HyperStrata/decode/route_wait");
                ready=early->ready.load(std::memory_order_acquire);
                while(!ready) {
                    early->ready.wait(0,std::memory_order_acquire);
                    ready=early->ready.load(std::memory_order_acquire);
                }
            }
            // Count only the submitter's critical-path wait. The helper's
            // CUDA wait overlaps work above and must not be added again.
            if(cpu_telemetry)stats_.route_wait_ms+=nemo_now_ms()-wall_wait;
            if(ready<0) { dec_cpu_job_->finish(); throw std::runtime_error("Nemo early route failed"); }
            nc=early->nc;
            for(int k=0;k<n_used_;++k) {
                const int e=dec_ids_[(size_t)k]; const float w=dec_w_[(size_t)k];
                if(e<0 || e>=n_expert_ || w==0.f) continue;
                const size_t ui=(size_t)il*n_expert_+e;
                if(ui<use_.size()) ++use_[ui];
                if(n_swap_>0 && ui<recent_.size()) recent_[ui]+=1.f;
            }
            stats_.gpu_experts+=nc; stats_.cpu_experts+=(int64_t)dec_cpu_.size();
        } else {
            const double w0 = pmode ? nemo_now_ms() : 0.0;
            const double wall_wait=cpu_telemetry?nemo_now_ms():0.;
            {
                hyperstrata_internal::hat::PhaseRange route_range(cpu_prefill_scope?
                    "HyperStrata/prefill/route_wait":"HyperStrata/decode/route_wait");
                ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "moe ready");
            }
            if(cpu_telemetry)stats_.route_wait_ms+=nemo_now_ms()-wall_wait;
            if (pmode) nemo_prof_add(20, nemo_now_ms() - w0);
            nc=plan_scalar_routes(L,il,tok_ ? tok_[0] : -1, local_ids,local_w,true);
            if (pmode) nemo_prof_add(13, nemo_now_ms() - r0);
        }
        static const bool dec_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_DECODE_STATS");
            return v != nullptr && v[0] != '0';
        }();
        if (dec_stats)
            std::fprintf(stderr, "nemo decode il=%d gpu=%d cpu=%d\n", il, nc, (int) dec_cpu_.size());
        const bool cpu_any = !dec_cpu_.empty();
        double actual_cpu_ms=0.;
        bool cpu_pipelined=false,cpu_paired=false;
        const auto compute_cpu=[&] {
            cold_scalar_products(L,fast_cpu_scalar,cpu_telemetry,cpu_pipelined,cpu_paired,actual_cpu_ms);
        };
        // Scalar, single-device target only. The optional helper performs strictly host-side
        // products; all CUDA calls, stream submissions and hot expert pointers stay on this thread.
        // Never hand the callback an object that can be destroyed on a GPU exception before join.
        static const bool dec_overlap=nemo_cuda_opt_in("HYPERSTRATA_NEMO_DECODE_OVERLAP");
        const bool overlap=!early && dec_overlap && cpu_any && nc>0 && !pmode && !recording_ &&
            !in_read_ && !in_co_read_ && !prompt_scratch_ && !draft_ && !split_ && !next_ &&
            !pass_ && !block_pass_ && !ro_verify_ && !step_ro_verify_ && !tree_verify_ &&
            !burst_ro_verify_ && opt_.batch==0 && bound()==0;
        std::function<void()> pending_cpu;
        struct Pending {
            Aside* job=nullptr;
            bool park=false;
            void join() {
                if(auto* active=std::exchange(job,nullptr)) {
                    if(park)active->finish_parked();else active->finish();
                }
            }
            ~Pending() { if(job)try { join(); } catch(...) { /* an earlier error is already unwinding */ } }
        } pending;
        if(overlap) {
            if(!dec_cpu_job_) dec_cpu_job_=std::make_unique<Aside>();
            pending_cpu=compute_cpu;
            dec_cpu_job_->start(pending_cpu);
            pending.job=dec_cpu_job_.get();
            // Park only on an explicit trial or when we would oversubscribe
            // the logical CPU capacity. A wake can cost more than a short spin,
            // so do not silently force this scheduling policy on idle cores.
            static const auto capacity=std::thread::hardware_concurrency();
            static const bool park=nemo_cuda_opt_in("HYPERSTRATA_NEMO_OVERLAP_PARK");
            pending.park=park || (capacity && (unsigned)workers_->threads()>=capacity);
        }
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        if (nc > 0) {
            kernels::MmvqSlots up{}, down{};
            for (int j = 0; j < nc; ++j) {
                up.w[j] = L.slot[(size_t) cid[j]];
                up.x[j] = xq_lat_;
                up.y[j] = dec_hid_ + (size_t) j * (size_t) n_ff_expert_;
            }
            static const bool mx_decode_fuse=nemo_cuda_opt_in("HYPER_MXFP4_DECODE_FUSED_UP");
            // Single committed target GEN only; preserve existing MTP/verify/graph/reference routes.
            const bool fused_up=mx_decode_fuse && hgc_sm120_ && !in_read_ && !in_co_read_ && !prompt_scratch_ &&
                !recording_ && !draft_ && !split_ && !next_ && !pass_ && !block_pass_ && !ro_verify_ &&
                !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ && !hsd_batch_active_ && !snap_bits_ &&
                !opt_.dump && opt_.batch==0 && bound()==0 && L.gu_type==39 && L.u_type==39 && L.d_type==39 &&
                latent_==768 && n_ff_expert_==4096 && nc<=kernels::kMmvqSlotsMax &&
                nemochonk::mxfp4_decode_fused_up(up.w,nc,xq_lat_,dec_hid_q8_,st_);
            if(fused_up) {
                ++stats_.mxfp4_decode_fused_up_calls;
                stats_.mxfp4_decode_fused_up_routes+=nc;
            } else {
                const bool one_up = nc > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, nc, latent_, n_ff_expert_, st_);
                if (!one_up)
                    for (int j = 0; j < nc; ++j)
                        kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, st_);
                nemochonk::sqrelu_q8_1(dec_hid_, dec_hid_q8_, nc * n_ff_expert_, 16.0f, st_);
            }
            const size_t q8h = kernels::native_q8_1_bytes(n_ff_expert_);
            for (int j = 0; j < nc; ++j) {
                down.w[j] = (const uint8_t*) L.slot[(size_t) cid[j]] + L.gu2();
                down.x[j] = (const uint8_t*) dec_hid_q8_ + (size_t) j * q8h;
                down.y[j] = dec_out_ + (size_t) j * (size_t) latent_;
            }
            const bool one_down =
                nc > 1 && kernels::native_mmvq_slots((int) L.d_type, down, nc, n_ff_expert_, latent_, st_);
            if (!one_down)
                for (int j = 0; j < nc; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         st_);
        }
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(21, nemo_now_ms() - g0);
        }
        const double c0 = pmode ? nemo_now_ms() : 0.0;
        if (cpu_any) {
            if(early) {
                dec_cpu_job_->finish();
                actual_cpu_ms=early->cpu_ms; cpu_pipelined=early->pipelined; cpu_paired=early->paired;
                ++stats_.nemo_early_route_layers;
                stats_.nemo_early_route_cold_routes+=(int64_t)dec_cpu_.size();
            } else if(overlap) {
                pending.join(); ++stats_.nemo_decode_overlap_layers;
            } else compute_cpu();
            if(cpu_pipelined) {
                ++stats_.nemo_decode_pipeline_layers;
                stats_.nemo_decode_pipeline_routes+=(int64_t)dec_cpu_.size();
            }
            if(cpu_paired) {
                stats_.nemo_cpu_pair_routes+=(int64_t)dec_cpu_.size();
                stats_.nemo_cpu_pair_row_products+=(int64_t)dec_cpu_.size()*(768+4096);
            }
            if(cpu_telemetry){stats_.nemo_cpu_work_ms+=actual_cpu_ms;++stats_.nemo_cpu_work_calls;}
            ck(cudaMemcpyAsync(lat_cpu_dev_, h_dec_cpu_, (size_t) latent_ * sizeof(float), cudaMemcpyHostToDevice,
                               cs(st_)), "latent out");
        }
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(19, nemo_now_ms() - c0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        bool fused_epilogue = false;
        if ((nc > 0 || cpu_any) && float_matrix(B.latent_up.type)) {
            nemochonk::decode_moe_combine_norm(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                               fp(B.routed_norm), latent_out_, latent_, rms_eps_, st_);
            lin(B.latent_up, latent_out_, h_, 1);
            if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
        } else {
            if ((nc > 0 || cpu_any) && B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 && B.latent_up.scale == 1.0f)
                fused_epilogue = nemochonk::decode_moe_combine_latent_hc3(
                    dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm), B.latent_up.p, r_, fo_,
                    fp(B.hc_ffn_mix), fp(B.hc_ffn_write), xq_lat_, n_embd_, latent_, rms_eps_, st_);
            if (!fused_epilogue && (nc > 0 || cpu_any)) {
                nemochonk::decode_moe_combine_norm_q8(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                                      fp(B.routed_norm), xq_lat_, latent_, rms_eps_, st_);
                lin(B.latent_up, latent_out_, h_, 1, xq_lat_);
                if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
            }
        }
        decode_wrote_hc3_ = fused_epilogue;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    // The pageable router fallback must outlive the unwind fence as well.
    std::vector<float> fallback_log;
    // The grouped path predicts physical residency before the async copies are issued.
    // Unwind *both* streams and invalidate logical as well as physical tags on any
    // exception, including descriptor/matrix errors and CPU worker errors. Must live
    // longer than the optional copy thread below.
    struct PromptUnwind {
        void* main_stream; void* copy_stream;
        int& layer; std::vector<StageTag>& tags; int exceptions;
        ~PromptUnwind() {
            if (std::uncaught_exceptions() <= exceptions) return;
            if (copy_stream) (void)cudaStreamSynchronize(cs(copy_stream));
            if (main_stream) (void)cudaStreamSynchronize(cs(main_stream));
            tags.clear(); layer=-1;
        }
    } unwind{st_,gqa_copy_st_,stage_layer_,stage_phys_,std::uncaught_exceptions()};
    const bool pinned = prompt_pinned_eligible(il,n);
    // Shared expert: ungated squared-ReLU, reads the post-mixer normed input (xn_).
    const double sh0 = pmode ? nemo_now_ms() : 0.0;
    lin(L.sh_up, xn_, h_, n, xq_);
    nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
    lin(L.sh_down, h_, fo_, n);
    if (pmode) {
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(14, nemo_now_ms() - sh0);
    }

    // Router logits on the pre-mixer normed shortcut.
    const double rt0 = pmode ? nemo_now_ms() : 0.0;
    const size_t ne = (size_t) n_expert_;
    // Reuse pinned input staging before the latent rows are produced.
    float* hlog = early_pair ? h_rl_ : h_prompt_in_;
    if (!early_pair && (!hlog || ne > (size_t) latent_ || (size_t) n > gqa_max_prompt_rows_)) {
        fallback_log.resize((size_t) n * ne);
        hlog = fallback_log.data();
    }
    // The host can route and build descriptors while the already queued mixer/shared run.
    // Re-recording the event later for the latent-input D2H is safe after this host wait.
    NemoRouterHandoff{early_router}.ready(
        [&] { issue_prompt_router(L, n, hlog); },
        [&] { ck(cudaStreamSynchronize(cs(st_)), "router"); },
        [&] { ck(cudaEventSynchronize((cudaEvent_t) prompt_lat_ev_), "wait for early prompt router"); });
    if (!early_pair) lin(B.latent_down, shortcut_, latent_in_, n);
    const double rh0 = pmode ? nemo_now_ms() : 0.0;
    const bool retain_routes=hgc_wave_on() && hgc_sm120_ && in_read_ && !in_co_read_ && !split_ && !next_ &&
        !recording_ && !block_pass_ && !ro_verify_ && !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ &&
        !snap_bits_ && !opt_.dump && opt_.batch==0 && n>=64 && n<=4096 && il>=0 && il<n_layer_ &&
        latent_==768 && n_ff_expert_==4096 && L.gu_type==39 && L.d_type==39 && nemo_chunk_rows()>0;
    std::vector<int32_t> local_ids; std::vector<float> local_ws;
    auto& ids=(retain_routes || pinned) ? fresh_route_ids_ : local_ids;
    auto& ws=(retain_routes || pinned) ? fresh_route_weights_ : local_ws;
    const size_t route_count=(size_t)n*(size_t)n_used_;
    ids.resize(route_count); ws.resize(route_count); // route() assigns every element before returning
    const auto route_one = [&](int t) {
        static thread_local std::vector<float> tmp;
        if (tmp.size() < 2 * ne) tmp.resize(2 * ne);
        route(il, hlog + (size_t) t * ne, tok_ ? tok_[(size_t) t] : -1, ids.data() + (size_t) t * n_used_,
              ws.data() + (size_t) t * n_used_, tmp.data());
    };
    if (workers_ && n >= 64)
        workers_->run(n, route_one);
    else
        for (int t = 0; t < n; ++t) route_one(t);
    if (pmode) {
        nemo_prof_add(13, nemo_now_ms() - rt0);
        nemo_prof_add(27, nemo_now_ms() - rh0);
    }

    const bool grouped_verify = hgc_verify_rows_on() && hgc_sm120_ && hsd_batch_active_ && !recording_ &&
        !in_read_ && n>=2 && n<=(opt_.hsd_wide8 && hsd_prefix_dense_block_>=0 ? 8 : 4) && il>=0 && il<n_layer_ && opt_.batch==0 && !next_ && !split_ &&
        gqa_on_ && gqa_layer_ok(L) && gqa_desc_ && gqa_cpu_dev_ && h_prompt_in_ && h_prompt_out_ &&
        static_cast<size_t>(n)<=gqa_max_prompt_rows_ && latent_==768 && n_ff_expert_==4096 &&
        n_used_>0 && n_used_<=10 && L.gu_type==39 && L.d_type==39;
    const bool target_prompt = in_read_ && !block_pass_ && il>=0 && il<n_layer_;
    const bool short_mtp = draft_ && n<64 && hgc_short_mtp_prefill_on() && NemoShortPrompt{
        true, hgc_sm120_, draft_, nemo_chunk_rows()>0,
        target_prompt && !in_co_read_ && images_.empty(), opt_.batch==0 && !split_ && !next_,
        !recording_ && !hsd_batch_active_ && !ro_verify_ && !step_ro_verify_ && !tree_verify_ &&
            !burst_ro_verify_ && !snap_bits_ && !opt_.dump,
        latent_==768 && n_ff_expert_==4096 && n_used_>0 && n_used_<=10 &&
            L.gu_type==39 && L.u_type==L.gu_type && L.d_type==L.gu_type,
        gqa_on_ && gqa_layer_ok(L) && gqa_desc_ && gqa_cpu_dev_ && h_prompt_in_ &&
            h_prompt_out_ && static_cast<size_t>(n)<=gqa_max_prompt_rows_, n}.grouped();
    const bool stage_trials = (hgc_stage_dma_on() || hgc_keep_stage_on() || hgc_transfer_budget_on() || hgc_short_target_stream_on()) &&
        target_prompt && hgc_sm120_ && !draft_ && !in_co_read_ && !recording_ && !pass_ && !hsd_batch_active_ &&
        !ro_verify_ && !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ && !snap_bits_ && !opt_.dump &&
        images_.empty() && opt_.batch==0 && bound()==0 && !next_ && !split_ &&
        n>=2 && n<=8192 && (size_t)n<=gqa_max_prompt_rows_ && latent_==768 && n_ff_expert_==4096 && n_used_>0 &&
        n_used_<=10 && L.gu_type==39 && L.u_type==39 && L.d_type==39 && gqa_copy_st_ &&
        !scratch_layouts() && nemo_chunk_rows()>0 && stream_on_ && gqa_stage_ && gqa_stage_slots_>0;
    const bool grouped_host_ok = h_prompt_in_ && h_prompt_out_ &&
        (size_t)n<=gqa_max_prompt_rows_;
    const bool grouped_prompt = grouped_host_ok && (n >= 64 || grouped_verify || short_mtp ||
        (nemo_chunk_rows() && !draft_ && n >= 2));
    if (target_prompt) {
        if (grouped_prompt) ++stats_.nemo_prefill_grouped_layers;
        else {
            ++stats_.nemo_prefill_scalar_layers;
            if(!grouped_host_ok)++stats_.nemo_prefill_scalar_host_layers;
            else ++stats_.nemo_prefill_scalar_short_layers;
        }
        if (short_mtp) ++stats_.nemo_short_mtp_grouped_layers;
        if (pinned && (early_router || grouped_prompt)) ++stats_.nemo_prefill_pinned_layers;
        if (early_pair) ++stats_.nemo_prefill_pair_layers;
    }
    if (grouped_prompt) {
        const bool stage_loan=gqa_loan_physical_slots_>0;
        // Prompt batch: uncached experts run grouped on the CPU; VRAM-resident experts and a streamed subset of
        // the hot uncached experts run on the card through the int8/WMMA grouped GEMM (gemm_iq_i8_grouped),
        // in route chunks.  The streamed experts are copied from host RAM on a copy thread into a device staging
        // ring while the CPU computes the remaining low-use experts, overlapping PCIe with the CPU work.
        const size_t nl = (size_t) n * (size_t) latent_;
        const double ex0 = pmode ? nemo_now_ms() : 0.0;
        float* lin_h = h_prompt_in_;
        float* lat_h = h_prompt_out_;
        // The router fence has already retired the prior layer's descriptors and stage-slot readers.
        // Without the paired schedule h_prompt_in_ previously held logits;
        // every route_one worker is finished before it is reused. With the pair,
        // both D2H transfers completed at the pre-mixer handoff event.
        const bool pipeline = nemo_chunk_rows() > 0;
        const NemoPromptHandoff handoff{
            pinned || nemo_prompt_late_handoff(prompt_lat_ev_ && nemo_prompt_handoff_on(), pipeline, draft_, n)};
        int sparse_rows=0;
        auto copy_latent = [&] {
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
            if(sparse_rows>0) {
                // Both router products have retired. Their rl_/h_rl_ buffers
                // are dead until the next layer router fence, so borrow only
                // n int32 entries, leaving gqa descriptors untouched.
                const size_t map_bytes=size_t(n)*sizeof(int32_t);
                std::memcpy(h_rl_,gqa_sparse_latent_map_.data(),map_bytes);
                auto* dev_map=reinterpret_cast<int32_t*>(rl_);
                ck(cudaMemcpyAsync(dev_map,h_rl_,map_bytes,cudaMemcpyHostToDevice,cs(st_)),"sparse prompt map");
                strata::poly::nemo_sparse_latent(latent_in_,dev_map,gqa_cpu_dev_,n,latent_,false,st_);
                ck(cudaMemcpyAsync(lin_h,gqa_cpu_dev_,size_t(sparse_rows)*latent_*sizeof(float),
                                   cudaMemcpyDeviceToHost,cs(st_)),"sparse prompt latent input");
                return;
            }
#endif
            ck(cudaMemcpyAsync(lin_h, latent_in_, nl * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
        };
        handoff.start(copy_latent, [&] { ck(cudaStreamSynchronize(cs(st_)), "latent input"); });
        const double cp0 = pmode ? nemo_now_ms() : 0.0;
        const bool use_gpu = gqa_on_ && gqa_layer_ok(L) && gqa_desc_ != nullptr &&
                             (size_t) n <= gqa_max_prompt_rows_ && (L.gu2() % 16) == 0 &&
                             (L.d_bytes % 16) == 0;
        if(target_prompt && !use_gpu)++stats_.nemo_prefill_grouped_cpu_only_layers;
        const bool wave=retain_routes && use_gpu && pipeline;
        prompt_ce_.clear();
        prompt_ce_.reserve((size_t) n * (size_t) n_used_);
        g_chunks_.clear();
        s_slot_.assign((size_t) n_expert_, -1);
        if (use_gpu) {
            g_counts_.assign((size_t) n_expert_, 0);
            g_all_exp_.clear();
            g_all_tok_.clear();
            g_all_wf_.clear();
        }
        s_cpu_counts_.assign((size_t) n_expert_, 0);
        // First pass: collect VRAM-resident routes and count the cold routes of each expert.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (use_gpu && L.slot[(size_t) e]) {
                    ++stats_.gpu_experts;
                    g_all_exp_.push_back(e);
                    g_all_tok_.push_back(t);
                    g_all_wf_.push_back(w);
                    ++g_counts_[(size_t) e];
                } else {
                    ++s_cpu_counts_[(size_t) e];
                }
            }
        }
        const int total_resident = use_gpu ? (int) g_all_tok_.size() : 0;
        // Streamed-expert cache shared across the layer-major prompt calls of one read: a staged expert stays in its
        // slot for the next call of the same layer, so only misses are copied from host RAM.  Among the cold experts
        // with routes now, cache hits cost no copy and misses pay an estimated stream_min_uses_ worth of routes;
        // the top slots by net benefit are selected.
        struct StreamCand {
            int benefit;
            int uses;
            int e;
            int slot;   // -1 for a miss
        };
        std::vector<std::pair<int, int>> copy_list;   // (slot, expert) misses to copy
        std::vector<StreamCand> sc;
        int stream_hits = 0;
        // The small-increment trial may use only an EXISTING persistent ring and
        // existing pinned donor tickets. No new VMM mapping or cold mmap I/O here.
        // Retain the single-call selection contract; only the pure DMA batching
        // feature is allowed throughout a layer-major multi-pack read.
        const bool single_stage_trial=stage_trials && calls_.size()==1 && !stage_loan;
        const bool target_short = single_stage_trial && hgc_short_target_stream_on() && n<64;
        const bool short_stage = target_short || (short_mtp && hgc_short_mtp_stage_on() && !scratch_layouts() && gqa_copy_st_);
        const bool keep_stage = single_stage_trial && hgc_keep_stage_on() && n>=64 &&
                                gqa_stage_slots_/2 >= (size_t)n_layer_;
        const bool budget_stage = single_stage_trial && hgc_transfer_budget_on() && n>=256;
        const size_t payload_bytes=L.gu2()+L.d_bytes;
        size_t traffic_saved=0; int extra_cpu_uses=0;
        if ((n >= 64 || short_stage) && use_gpu && stream_on_ && gqa_stage_ != nullptr && gqa_stage_slots_ > 0) {
            if (stage_layer_ != il) {
                stage_layer_ = il;
                std::fill(stage_slot_exp_.begin(), stage_slot_exp_.end(), -1);
                std::fill(stage_slot_epoch_.begin(), stage_slot_epoch_.end(), -1);
                stage_epoch_ = 0;
            }
            ++stage_epoch_;
            std::vector<int> cache_slot((size_t) n_expert_, -1);
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (stage_slot_exp_[sl] >= 0) cache_slot[(size_t) stage_slot_exp_[sl]] = (int) sl;
            sc.reserve(128);
            for (int e = 0; e < n_expert_; ++e) {
                const int u = s_cpu_counts_[(size_t) e];
                if (u <= 0) continue;
                const int sl = cache_slot[(size_t) e];
                if (sl >= 0) {
                    sc.push_back({u, u, e, sl});
                } else if (u > stream_min_uses_ && (!short_stage || mirror(il,e))) {
                    sc.push_back({u - stream_min_uses_, u, e, -1});
                }
            }
            std::sort(sc.begin(), sc.end(), [](const StreamCand& a, const StreamCand& b) {
                if (a.benefit != b.benefit) return a.benefit > b.benefit;
                return a.e < b.e;
            });
            if (short_stage) {
                // A short increment must not fill a 1.6-GiB long-prompt ring
                // merely because it exists. Bound new copies per layer, not hits.
                std::size_t limit=(std::size_t(target_short && n>=32 ? 128 : 64)<<20)/payload_bytes;
                auto out=sc.begin();
                for (auto it=sc.begin();it!=sc.end();++it) {
                    if(it->slot<0 && !limit) continue;
                    if(it->slot<0) --limit;
                    *out++=*it;
                }
                sc.erase(out,sc.end());
            }
            if (sc.size() > gqa_stage_slots_) sc.resize(gqa_stage_slots_);
            // For a full, ordinary single-call prefill, keep a small disjoint bank per layer
            // in the existing dedicated ring. A physical hit NEVER promotes an unselected
            // expert. Validate immutable identity even when the host mirror was recycled.
            const size_t persistent_end=gqa_stage_slots_/2;
            const size_t bank0=keep_stage ? persistent_end*(size_t)il/(size_t)n_layer_ : 0;
            const size_t bank1=keep_stage ? persistent_end*((size_t)il+1)/(size_t)n_layer_ : 0;
            int retained_hits=0;
            if(keep_stage) {
                stage_phys_.resize(gqa_stage_slots_);
                for(size_t sl=bank0;sl<bank1;++sl) {
                    const auto& tag=stage_phys_[sl];
                    if(tag.layer!=il || tag.expert<0 || tag.expert>=n_expert_ ||
                       tag.bytes!=payload_bytes || !tag.src || mirror(il,tag.expert)!=tag.src ||
                       stage_slot_exp_[sl]>=0) continue;
                    auto hit=std::find_if(sc.begin(),sc.end(),[&](const auto& c){
                        return c.e==tag.expert && c.slot<0;
                    });
                    if(hit!=sc.end()) { hit->slot=(int)sl; ++retained_hits; }
                }
            }
            // In the measured 2048 prompt, there were ~5.6k expert uploads for 28
            // layers and <1% CPU routes. Spend a bounded extra CPU route budget
            // on the least-used new uploads, never discard routes or cached hits.
            if(budget_stage) {
                int misses=0;
                for(const auto& c : sc) if(c.slot<0) ++misses;
                int drop=misses/4; // at most 25% of distinct new uploads
                const int cpu_budget=(n*n_used_)/100; // at most 1% of all routes
                for(auto it=sc.rbegin();it!=sc.rend() && drop>0;++it) {
                    if(it->slot>=0 || it->uses>cpu_budget-extra_cpu_uses) continue;
                    extra_cpu_uses+=it->uses;
                    it->slot=-2; --drop;
                    traffic_saved+=payload_bytes;
                }
                std::erase_if(sc,[](const auto& c){return c.slot==-2;});
            }
            std::vector<uint8_t> used(stage_slot_exp_.size(), 0);
            if(retained_hits) {
                stats_.nemo_stage_bank_hits+=retained_hits;
                stats_.nemo_stage_bank_avoided_bytes+=int64_t(retained_hits)*int64_t(payload_bytes);
            }
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) {
                    s_slot_[(size_t) c.e] = c.slot;
                    used[(size_t) c.slot] = 1;
                    stage_slot_exp_[(size_t)c.slot]=c.e;
                    stage_slot_epoch_[(size_t) c.slot] = stage_epoch_;
                    ++stream_hits;
                }
            }
            // Free slots for misses, least recently used first (empty slots have epoch -1).
            std::vector<int> free_slots;
            free_slots.reserve(stage_slot_exp_.size());
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (!used[sl]) free_slots.push_back((int) sl);
            std::sort(free_slots.begin(), free_slots.end(), [&](int a, int b) {
                if(keep_stage) {
                    const auto tier=[&](size_t k){return k>=bank0 && k<bank1 ? 0 : k>=persistent_end ? 1 : 2;};
                    const int ta=tier((size_t)a),tb=tier((size_t)b);
                    if(ta!=tb) return ta<tb;
                }
                return stage_slot_epoch_[(size_t) a] < stage_slot_epoch_[(size_t) b];
            });
            size_t fi = 0;
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) continue;
                if (fi >= free_slots.size()) break;
                const int sl = free_slots[fi++];
                s_slot_[(size_t) c.e] = sl;
                stage_slot_exp_[(size_t) sl] = c.e;
                stage_slot_epoch_[(size_t) sl] = stage_epoch_;
                copy_list.emplace_back(sl, c.e);
            }
        }
        // A lease changes physical capacity, NOT the original logical LRU or
        // which experts run on GPU. Below, descriptors use remapped physical
        // slots per chunk; discard only the old logical copy commands.
        if(stage_loan) {
            stats_.nemo_stage_loan_logical_misses+=(int64_t)copy_list.size();
            if(sc.size()>gqa_loan_physical_slots_)++stats_.nemo_stage_loan_pressure_calls;
            copy_list.clear();
        }
        // A selected cold expert's physical slot is already fixed. Prime only active pinned mirror
        // misses, before CPU route/descriptor assembly; no speculative transfer or placement change.
        int prime_count=0, physical_hits=0; size_t prime_bytes=0;
        // The logical router/cache policy has finished. Do not select any other expert. An earlier
        // layer invocation may have left these exact immutable bytes in the exact assigned slot.
        const bool physical=!stage_loan && (wave || keep_stage) && gqa_stage_ && !scratch_layouts();
        if(!copy_list.empty()) {
            if(physical) {
                stage_phys_.resize(gqa_stage_slots_);
                const size_t bytes=L.gu2()+L.d_bytes;
                copy_list.erase(std::remove_if(copy_list.begin(),copy_list.end(),[&](const auto& cp){
                    auto& tag=stage_phys_[size_t(cp.first)];
                    const auto* src=mirror(il,cp.second);
                    if(src && tag.layer==il && tag.expert==cp.second && tag.src==src && tag.bytes==bytes) {
                        ++physical_hits; return true;
                    }
                    tag={}; return false;
                }),copy_list.end());
            } else stage_phys_.clear(); // fixed/legacy, lent, verification: no assumption about overwritten bytes
        }
        if(pipeline && !copy_list.empty()){
            s_stage_pending_.assign(gqa_stage_slots_,-1);
            for(const auto& item:copy_list) s_stage_pending_[(size_t)item.first]=item.second;
            if(wave) {
                constexpr size_t budget=size_t(16)<<20;
                const size_t payload=L.gu2()+L.d_bytes;
                for(const auto& item:copy_list) {
                    if(prime_count==4 || !payload || payload>budget-prime_bytes) break;
                    const auto* src=mirror(il,item.second);
                    if(!src)continue;
                    auto* dst=(uint8_t*)gqa_stage_+(size_t)item.first*gqa_slot_stride_;
                    ck(cudaMemcpyAsync(dst,src,payload,cudaMemcpyHostToDevice,cs(gqa_copy_st_)),"prime prompt expert");
                    if(physical)stage_phys_[size_t(item.first)]={il,item.second,src,payload};
                    s_stage_pending_[(size_t)item.first]=-2;
                    ++prime_count; prime_bytes+=payload;
                    stats_.htod_bytes+=(int64_t)payload; ++stats_.htod_count;
                }
            }
        }
        int n_selected_stream = 0;
        for (int e = 0; e < n_expert_; ++e)
            if (s_slot_[(size_t) e] >= 0) ++n_selected_stream;
        const bool any_stream = n_selected_stream > 0;
        if (any_stream) {
            s_counts_.assign((size_t) n_expert_, 0);
            s_all_exp_.clear();
            s_all_tok_.clear();
            s_all_wf_.clear();
            s_all_exp_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_tok_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_wf_.reserve((size_t) n * (size_t) n_used_ / 2);
        }
        // Second pass: cold routes become streamed GPU routes or CPU experts.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                if (use_gpu && L.slot[(size_t) e]) continue;
                if (any_stream && s_slot_[(size_t) e] >= 0) {
                    ++stats_.gpu_experts;
                    s_all_exp_.push_back(e);
                    s_all_tok_.push_back(t);
                    s_all_wf_.push_back(w);
                    ++s_counts_[(size_t) e];
                } else {
                    ++stats_.cpu_experts;
                    CpuExpert c = host_expert(e);
                    c.weight = w;
                    c.row = t;
                    prompt_ce_.push_back(c);
                }
            }
        }
        const bool cpu_any = !prompt_ce_.empty();
        const int total_stream = any_stream ? (int) s_all_tok_.size() : 0;
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
        static const bool sparse_latent_on=nemo_cuda_opt_in("HYPERSTRATA_NEMO_PREFILL_SPARSE_LATENT");
        if(sparse_latent_on && target_prompt && pinned && handoff.late && !early_pair && !draft_ &&
           cpu_any && use_gpu && total_resident+total_stream>0 && n>=256 && n<=rows_ && n<=buf_rows_ &&
           latent_==768 && h_rl_ && rl_ && gqa_cpu_dev_ && nl<=gqa_cpu_dev_bytes_/sizeof(float)) {
            // Validate selection before submitting any copy. Preserve the
            // original token indices, CPU worker window sizes and route order.
            try {
                gqa_sparse_latent_map_.assign(size_t(n),-1);
                int active=0,prev=-1;
                for(const auto& route:prompt_ce_) {
                    if(route.row<prev || route.row>=n || route.row<0)
                        throw std::logic_error("sparse prompt: invalid token order");
                    if(route.row!=prev) {
                        gqa_sparse_latent_map_[size_t(route.row)]=active++;
                        prev=route.row;
                    }
                    if(active>n/8)break; // too many rows: ordinary full transfer
                }
                if(active>0 && active<=n/8)sparse_rows=active;
            } catch(const std::bad_alloc&) {
                sparse_rows=0;
            }
        }
#endif
        // Queue before descriptor preparation: the main stream first produces latent_in_, then
        // copies it to pinned host RAM. Streamed-weight events cannot overwrite prompt_lat_ev_.
        handoff.partitioned(cpu_any && !early_pair, copy_latent, [&] {
            ck(cudaEventRecord((cudaEvent_t) prompt_lat_ev_, cs(st_)), "prompt latent input ready");
        });
        if(target_prompt) {
            stats_.nemo_prefill_resident_routes+=total_resident;
            stats_.nemo_prefill_streamed_routes+=total_stream;
            stats_.nemo_prefill_cpu_routes+=(int64_t)prompt_ce_.size();
            if(short_stage) stats_.nemo_short_staged_routes+=total_stream;
            if(target_short) stats_.nemo_short_target_streamed_routes+=total_stream;
            stats_.nemo_budget_avoided_bytes+=(int64_t)traffic_saved;
            stats_.nemo_budget_cpu_routes+=extra_cpu_uses;
        }
        // A paired pre-mixer handoff already retired both input copies, and
        // all routing workers have completed. Start only this immutable CPU
        // partition now, while the submitter assembles and launches GPU chunks.
        // No CUDA API is called on the Aside; the result stays in h_prompt_out_
        // until the ordinary stream-ordered CPU/GPU merge below.
        const auto compute_prompt_cpu = [&] {
            cpu_time([&] {
#if defined(STRATA_NEMO_NATIVE_INT8)
                // An MTP-loaded short prompt previously used the scalar-GPU pass's
                // CPU arithmetic. Keep its original unsigned/signed activation
                // convention; grouping resident work must not switch CPU codecs.
                const bool signed_short = fast_cpu && n < 64 && !short_mtp;
                if (grouped_run(prompt_ce_, lin_h, lat_h, signed_short)) return;
                // Short increments already have their CPU routes in token order.
                if (signed_short) {
                    size_t at = 0;
                    for (int t = 0; t < n; ++t) {
                        const size_t begin = at;
                        while (at < prompt_ce_.size() && prompt_ce_[at].row == t) ++at;
                        float* dst = lat_h + (size_t) t * latent_;
                        if (at == begin) std::fill_n(dst, latent_, 0.f);
                        else {
                            nemo_cpu::decode(*workers_, prompt_ce_.data()+begin,(int)(at-begin),
                                             lin_h+(size_t)t*latent_,dst);
                            if(nemo_cpu::pair_rows_selected()) {
                                stats_.nemo_cpu_pair_routes+=(int64_t)(at-begin);
                                stats_.nemo_cpu_pair_row_products+=(int64_t)(at-begin)*(768+4096);
                            }
                        }
                    }
                } else
#endif
                strata::poly::cpu_experts(*workers_, prompt_ce_.data(), (int) prompt_ce_.size(), n, (int) L.gu_type,
                                          (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h, 16.0f, false,
                                          lat_h, nullptr, nullptr, nullptr, 0.f, 0.f, true);
            });
        };
        std::function<void()> pending_prompt_cpu;
        struct PromptCpuPending {
            Aside* active=nullptr;
            void join() {
                if(auto* a=std::exchange(active,nullptr))a->finish_parked();
            }
            ~PromptCpuPending(){if(active)try{join();}catch(...){/* submission already unwinding */}}
        } prompt_pending;
        static const bool early_cpu_overlap=nemo_cuda_opt_in("HYPERSTRATA_NEMO_PREFILL_CPU_OVERLAP");
        // Workers::threads() includes its caller (the Aside in this path).
        // Leave at least one permitted CPU for the submitter and avoid creating
        // a second persistent helper merely for prefill.
        auto host_slots_for_overlap=[] {
            static const unsigned capacity=[] {
                const unsigned logical=std::thread::hardware_concurrency();
                const auto allowed=cpu_slots().size();
                if(!allowed)return logical;
                const auto count=static_cast<unsigned>((std::min)(allowed,(size_t)UINT32_MAX));
                return logical?(std::min)(logical,count):count;
            }();
            return capacity;
        };
        const unsigned host_slots=early_cpu_overlap && early_pair && pinned && cpu_any && workers_
            ? host_slots_for_overlap() : 0;
        if(host_slots && (unsigned)workers_->threads()<host_slots) {
            try {
                pending_prompt_cpu=compute_prompt_cpu;
                if(!dec_cpu_job_)dec_cpu_job_=std::make_unique<Aside>();
            } catch(const std::bad_alloc&) {
                pending_prompt_cpu={};
            } catch(const std::system_error&) {
                pending_prompt_cpu={};
            }
            if(pending_prompt_cpu) {
                dec_cpu_job_->start(pending_prompt_cpu);
                prompt_pending.active=dec_cpu_job_.get();
            }
        }
        auto group_routes = [&](std::vector<int>& counts, const std::vector<int32_t>& all_exp,
                                const std::vector<int32_t>& all_tok, const std::vector<float>& all_wf,
                                std::vector<int32_t>& grouped_tok, std::vector<float>& grouped_w,
                                std::vector<int>& off, std::vector<int>& cursor, std::vector<PromptGroup>& groups) {
            const int total = (int) all_tok.size();
            off.resize((size_t) n_expert_ + 1);
            int acc = 0;
            for (int e = 0; e < n_expert_; ++e) {
                off[(size_t) e] = acc;
                acc += counts[(size_t) e];
            }
            off[(size_t) n_expert_] = acc;
            cursor.resize((size_t) n_expert_);
            for (int e = 0; e < n_expert_; ++e) cursor[(size_t) e] = off[(size_t) e];
            grouped_tok.resize((size_t) total);
            grouped_w.resize((size_t) total);
            for (int i = 0; i < total; ++i) {
                const int e = all_exp[(size_t) i];
                const int p = cursor[(size_t) e]++;
                grouped_tok[(size_t) p] = all_tok[(size_t) i];
                grouped_w[(size_t) p] = all_wf[(size_t) i];
            }
            groups.clear();
            for (int e = 0; e < n_expert_; ++e)
                if (counts[(size_t) e] > 0) groups.push_back({e, off[(size_t) e], counts[(size_t) e]});
            // Group similar row counts: the largest expert determines the CUDA grid height.
            if (pipeline)
                std::sort(groups.begin(), groups.end(), [](const PromptGroup& a, const PromptGroup& b) {
                    return a.count != b.count ? a.count > b.count : a.e < b.e;
                });
        };
        g_tok_count_.resize((size_t) n);
        g_tok_cursor_.resize((size_t) n);
        size_t desc_used=0; int split_chunks=0, saved_y128=0;
        const hyperstrata::hgc::PromptWire fixed_wire{gqa_off_bounds_,gqa_off_at_up_,gqa_off_at_down_,gqa_off_tok_,
            gqa_off_tok_off_,gqa_off_pos_idx_,gqa_off_pos_w_,gqa_desc_chunk_bytes_};
        auto build_chunks = [&](const std::vector<PromptGroup>& groups, const std::vector<int32_t>& gtok,
                                const std::vector<float>& gw, uintptr_t base, auto&& offset_of, bool streamed) {
            size_t gi = 0;
            int g_at = 0;
            const size_t logical_cap = (size_t) std::max(kGpuRouteChunk, nemo_chunk_rows());
            size_t logical_used=0;
            const size_t mat_cap=stage_loan && streamed ? gqa_loan_physical_slots_ : (size_t)n_expert_;
            while (gi < groups.size()) {
                const size_t chunk_cap=logical_cap-logical_used;
                const size_t ci = g_chunks_.size();
                if (ci >= gqa_max_chunks_) throw std::logic_error("nemochonk: short descriptor buffer");
                auto wire=fixed_wire;
                if(wave) {
                    int planned=0, nm=0;
                    for(size_t j=gi;j<groups.size() && size_t(planned)<chunk_cap && (size_t)nm<mat_cap;++j){
                        planned+=(std::min)(groups[j].count-(j==gi?g_at:0),int(chunk_cap)-planned); ++nm;
                    }
                    wire=hyperstrata::hgc::packed_wire(nm,planned,n);
                    g_ch_weights_.resize((size_t)planned);
                }
                const size_t wire_at=desc_used;
                if(wire_at>gqa_desc_bytes_ || wire.bytes>gqa_desc_bytes_-wire_at)
                    throw std::logic_error("nemochonk: short packed descriptor workspace");
                desc_used+=wire.bytes;
                uint8_t* ch = gqa_desc_h_ + wire_at;
                int32_t* bounds = (int32_t*) (ch + wire.bounds);
                int32_t* rtok = (int32_t*) (ch + wire.rows);
                float* rw = wave ? g_ch_weights_.data() : (float*) (ch + gqa_off_w_);
                int rows = 0, mats = 0, max_rows = 0;
                bounds[0] = 0;
                g_ch_exp_.clear();
                g_ch_cnt_.clear();
                while (gi < groups.size() && (size_t) rows < chunk_cap && (size_t)mats<mat_cap) {
                    const PromptGroup& gr = groups[gi];
                    const int avail = gr.count - g_at;
                    const int take = (int) std::min<size_t>((size_t) avail, chunk_cap - (size_t) rows);
                    if (take <= 0) break;
                    std::memcpy(rtok + rows, gtok.data() + gr.start + g_at, (size_t) take * sizeof(int32_t));
                    std::memcpy(rw + rows, gw.data() + gr.start + g_at, (size_t) take * sizeof(float));
                    g_ch_exp_.push_back(gr.e);
                    g_ch_cnt_.push_back(take);
                    rows += take;
                    bounds[mats + 1] = rows;
                    ++mats;
                    if (take > max_rows) max_rows = take;
                    g_at += take;
                    if (g_at >= gr.count) {
                        ++gi;
                        g_at = 0;
                    }
                }
                if (rows == 0) break;
                // A physical split is NOT a new mathematical reduction. Preserve
                // the row limit and route order of each original logical chunk.
                const bool continues=(logical_used!=0);
                logical_used+=(size_t)rows;
                const bool finishes=(gi>=groups.size() || logical_used==logical_cap);
                if(finishes)logical_used=0;
                else ++stats_.nemo_stage_loan_split_chunks;
                int64_t* at_up = (int64_t*) (ch + wire.up);
                int64_t* at_down = (int64_t*) (ch + wire.down);
                for (int k = 0; k < mats; ++k) {
                    at_up[k] = offset_of(g_ch_exp_[(size_t) k]);
                    at_down[k] = at_up[k] + (int64_t) L.gu2();
                }
                int32_t* tok_off = (int32_t*) (ch + wire.token_off);
                int32_t* pos_idx = (int32_t*) (ch + wire.index);
                float* pos_w = (float*) (ch + wire.weights);
                std::fill(g_tok_count_.begin(), g_tok_count_.begin() + n, 0);
                for (int i = 0; i < rows; ++i) ++g_tok_count_[(size_t) rtok[i]];
                tok_off[0] = 0;
                for (int t = 0; t < n; ++t) tok_off[t + 1] = tok_off[t] + g_tok_count_[(size_t) t];
                for (int t = 0; t < n; ++t) g_tok_cursor_[(size_t) t] = tok_off[t];
                for (int i = 0; i < rows; ++i) {
                    const int t = rtok[i];
                    const int p = g_tok_cursor_[(size_t) t]++;
                    pos_idx[p] = i;
                    pos_w[p] = rw[i];
                }
                auto tiles=hyperstrata::hgc::TileBand{};
                if(wave) {
                    if(hgc_class_bands_on() && latent_==768 && n_ff_expert_==4096 &&
                        L.gu_type==39 && L.u_type==39 && L.d_type==39)
                        tiles=hyperstrata::hgc::class_bands(g_ch_cnt_.data(),mats,max_rows);
                    if(!tiles.cut) tiles=hyperstrata::hgc::tile_bands(g_ch_cnt_.data(),mats,max_rows,
                        (std::min)(latent_,n_ff_expert_));
                }
                if(tiles.cut){ ++split_chunks; saved_y128+=tiles.removed_y_at_128; }
                g_chunks_.push_back({base, rows, mats, max_rows, streamed, wire_at, wire, tiles, continues, finishes});
            }
        };
        if (total_resident > 0) {
            group_routes(g_counts_, g_all_exp_, g_all_tok_, g_all_wf_, g_grouped_tok_, g_grouped_w_, g_off_,
                         g_cursor_, g_groups_);
            uintptr_t base = ~(uintptr_t) 0;
            for (const PromptGroup& gr : g_groups_) {
                const uintptr_t sp = (uintptr_t) L.slot[(size_t) gr.e];
                if (sp < base) base = sp;
            }
            build_chunks(g_groups_, g_grouped_tok_, g_grouped_w_, base,
                         [&](int e) { return (int64_t) ((uintptr_t) L.slot[(size_t) e] - base); }, false);
        } else {
            g_groups_.clear();
        }
        const int n_res_chunks = (int) g_chunks_.size();
        if (total_stream > 0) {
            group_routes(s_counts_, s_all_exp_, s_all_tok_, s_all_wf_, s_grouped_tok_, s_grouped_w_, s_off_,
                         s_cursor_, s_groups_);
            build_chunks(s_groups_, s_grouped_tok_, s_grouped_w_, (uintptr_t) gqa_stage_,
                         [&](int e) {
                             return (int64_t) s_slot_[(size_t) e] * (int64_t) gqa_slot_stride_;
                         },
                         true);
        } else {
            s_groups_.clear();
        }
        const int n_total_chunks = (int) g_chunks_.size();
        const int n_stream_chunks = n_total_chunks - n_res_chunks;
        struct LoanCopy { size_t slot; int expert; const uint8_t* src; };
        struct LoanWave { std::vector<LoanCopy> copies; bool fence=false; };
        std::vector<LoanWave> loan_waves;
        if(stage_loan && n_stream_chunks) {
            // The logical descriptors refer to full-size LRU slots. Plan a
            // separate physical LRU whose extent excludes the leased tail.
            // All host descriptor rewrites precede their one H2D submission.
            if(gqa_loan_tags_.size()!=gqa_loan_physical_slots_ ||
               gqa_loan_age_.size()!=gqa_loan_physical_slots_)
                throw std::logic_error("residual loan physical map changed");
            loan_waves.resize((size_t)n_total_chunks);
            std::vector<uint8_t> touched(gqa_loan_physical_slots_,0);
            // Common case: every selected expert of this pack still fits the
            // shortened physical ring. Reserve all its validated existing
            // hits before planning the first chunk, so an early miss cannot
            // evict a later useful hit. Preserve the whole selected set for
            // the rest of the pack, with no artificial reuse fences.
            const bool whole_set=s_groups_.size()<=gqa_loan_physical_slots_;
            std::vector<uint8_t> reserved(gqa_loan_physical_slots_,0);
            // Index the exact (layer, expert, immutable-source, payload) tag once per pack.
            // Keep lower physical slot on ties as in the original ascending scan.
            // Pageable hits are installed only after their own copy in this pack.
            std::vector<int> by_expert((size_t)n_expert_,-1);
            std::vector<const uint8_t*> pack_sources((size_t)n_expert_,nullptr);
            for(const auto& group:s_groups_)pack_sources[(size_t)group.e]=mirror(il,group.e);
            for(size_t sl=0;sl<gqa_loan_physical_slots_;++sl) {
                const auto& tag=gqa_loan_tags_[sl];
                if(tag.layer!=il || tag.expert<0 || tag.expert>=n_expert_ || tag.bytes!=payload_bytes || !tag.src)continue;
                const size_t e=(size_t)tag.expert;
                if(by_expert[e]<0 && tag.src==pack_sources[e]){
                    by_expert[e]=(int)sl;if(whole_set)reserved[sl]=1;
                }
            }
            for(int ci=n_res_chunks;ci<n_total_chunks;++ci) {
                const auto& pc=g_chunks_[(size_t)ci];
                if((size_t)pc.mats>gqa_loan_physical_slots_)
                    throw std::logic_error("residual loan chunk exceeds physical slots");
                auto* up=reinterpret_cast<int64_t*>(gqa_desc_h_+pc.wire_at+pc.wire.up);
                auto* down=reinterpret_cast<int64_t*>(gqa_desc_h_+pc.wire_at+pc.wire.down);
                auto& plan=loan_waves[(size_t)ci];
                std::vector<int> experts((size_t)pc.mats),assign((size_t)pc.mats,-1);
                std::vector<const uint8_t*> sources((size_t)pc.mats,nullptr);
                std::vector<uint8_t> used(gqa_loan_physical_slots_,0);
                // Find exact immutable physical hits before evicting any slot.
                for(int k=0;k<pc.mats;++k) {
                    if(up[k]<0 || (uint64_t)up[k]%gqa_slot_stride_ ||
                       (uint64_t)up[k]/gqa_slot_stride_>=gqa_stage_slots_)
                        throw std::logic_error("residual loan invalid logical offset");
                    const size_t logical=(size_t)((uint64_t)up[k]/gqa_slot_stride_);
                    const int e=stage_slot_exp_[logical];
                    if(e<0 || e>=n_expert_ || s_slot_[(size_t)e]!=(int)logical)
                        throw std::logic_error("residual loan logical expert mismatch");
                    experts[(size_t)k]=e;
                    const uint8_t* source=pack_sources[(size_t)e];sources[(size_t)k]=source;
                    const int hit=by_expert[(size_t)e];
                    if(hit>=0 && !used[(size_t)hit]){
                        assign[(size_t)k]=hit;used[(size_t)hit]=1;
                    }
                }
                std::vector<size_t> free;
                free.reserve(gqa_loan_physical_slots_);
                for(size_t sl=0;sl<gqa_loan_physical_slots_;++sl)
                    if(!used[sl] && (!whole_set || !reserved[sl]))free.push_back(sl);
                std::sort(free.begin(),free.end(),[&](size_t a,size_t b){
                    const auto dead=[&](size_t sl){const auto& t=gqa_loan_tags_[sl];return t.layer!=il || !t.src;};
                    if(dead(a)!=dead(b))return dead(a);
                    if(gqa_loan_age_[a]!=gqa_loan_age_[b])return gqa_loan_age_[a]<gqa_loan_age_[b];
                    return a<b;
                });
                size_t fi=0;
                ++gqa_loan_epoch_;
                for(int k=0;k<pc.mats;++k) {
                    size_t sl;
                    if(assign[(size_t)k]>=0)sl=(size_t)assign[(size_t)k];
                    else {
                        if(fi>=free.size())throw std::logic_error("residual loan short physical wave");
                        sl=free[fi++];
                        const int e=experts[(size_t)k];const auto* source=sources[(size_t)k];
                        plan.copies.push_back({sl,e,source});
                        if(touched[sl])plan.fence=true;
                        const auto& old=gqa_loan_tags_[sl];
                        if(old.layer==il && old.expert>=0 && old.expert<n_expert_ && by_expert[(size_t)old.expert]==(int)sl)
                            by_expert[(size_t)old.expert]=-1;
                        gqa_loan_tags_[sl]={il,e,source,payload_bytes};
                        by_expert[(size_t)e]=(int)sl;
                    }
                    touched[sl]=1;gqa_loan_age_[sl]=gqa_loan_epoch_;
                    if(whole_set)reserved[sl]=1;
                    up[k]=(int64_t)(sl*gqa_slot_stride_);down[k]=up[k]+(int64_t)L.gu2();
                }
            }
        }
        hyperstrata::hgc::Q8Plan q8_plan{};
        const bool carry_sum=stage_loan && std::any_of(g_chunks_.begin(),g_chunks_.end(),
            [](const PromptChunk& c){return !c.sum_finishes;});
        // One transient GPU workspace, mutually exclusive owners: the split
        // reduction carries its FP32 sum between physical pieces; otherwise
        // Q8 row reuse may occupy the same interval before the CPU merge.
        if (hgc_prompt_q8_on() && !carry_sum) {
            const bool single_read = in_read_ && !in_co_read_ && !draft_ && !recording_ && !ro_verify_ &&
                                     !step_ro_verify_ && !tree_verify_ && !burst_ro_verify_ && !opt_.dump &&
                                     !split_ && !next_ && opt_.batch == 0;
            const bool scratch_ok = gqa_cpu_dev_ && ((uintptr_t)gqa_cpu_dev_ % 16 == 0);
            q8_plan = hyperstrata::hgc::plan_q8({true, single_read, use_gpu && pipeline, hgc_sm120_, scratch_ok,
                (int)L.gu_type, (int)L.d_type, n, latent_, n_used_, total_resident, total_stream,
                n_total_chunks, gqa_max_prompt_rows_, gqa_cpu_dev_bytes_});
        }
        if (hgc_trace_on())
            std::fprintf(stderr, "hyperstrata hgc pass=ReuseQuantizedPromptRows reason=%s il=%d n=%d k=%d"
                         " gpu_routes=%d chunks=%d saved_quant_bytes=%llu extra_vram=0\n",
                         hyperstrata::hgc::name(q8_plan.reason), il, n, latent_, total_resident + total_stream,
                         n_total_chunks, (unsigned long long)q8_plan.saved_quant_bytes);
        // A/B profiling only: exclude preceding GPU work by synchronizing both sides; no events or waits normally.
        // Includes the up GEMM because its indexed X loads may cost more than the saved quantization.
        const bool prof_q8 = hgc_profile_on() && in_read_ && !recording_ && pipeline && n_total_chunks > 0;
        double quant_up_ms = 0.0;
        auto measured_up = [&](auto&& submit) {
            if (!prof_q8) { submit(); return; }
            ck(cudaStreamSynchronize(cs(st_)), "profile HGC before Q8/up");
            const double t0 = nemo_now_ms();
            submit();
            ck(cudaStreamSynchronize(cs(st_)), "profile HGC after Q8/up");
            quant_up_ms += nemo_now_ms() - t0;
        };
        auto launch_chunk = [&](int ci) {
            const PromptChunk& pc = g_chunks_[(size_t) ci];
            uint8_t* ch = gqa_desc_ + pc.wire_at;
            const int32_t* bounds = (const int32_t*) (ch + pc.wire.bounds);
            const int64_t* at_up = (const int64_t*) (ch + pc.wire.up);
            const int64_t* at_down = (const int64_t*) (ch + pc.wire.down);
            const int32_t* rtok = (const int32_t*) (ch + pc.wire.rows);
            const int32_t* tok_off = (const int32_t*) (ch + pc.wire.token_off);
            const int32_t* pos_idx = (const int32_t*) (ch + pc.wire.index);
            const float* pos_w = (const float*) (ch + pc.wire.weights);
            const void* wbase = (const void*) pc.base;
            static const bool compact_on=nemo_cuda_opt_in("HYPER_MXFP4_COMPACT_GRID") || nemo_cuda_opt_in("HYPER_MXFP4_TILE96") || nemo_cuda_opt_in("HYPER_MXFP4_HALF_STAGE");
            const auto* host_bounds=compact_on && hgc_sm120_ && target_prompt && !recording_ && !draft_ &&
                !pass_ && !in_co_read_ && !hsd_batch_active_ && !ro_verify_ && !step_ro_verify_ &&
                !tree_verify_ && !burst_ro_verify_ && opt_.batch==0 && !split_ && !next_ && !snap_bits_ && !opt_.dump
                ? reinterpret_cast<const int32_t*>(gqa_desc_h_+pc.wire_at+pc.wire.bounds) : nullptr;
            auto hb=[&](int first){ return host_bounds ? host_bounds+first : nullptr; };
            auto run_bands=[&](auto&& gemm){
                if(!pc.tiles.cut) return gemm(0,pc.mats,pc.max_rows);
                return gemm(0,pc.tiles.cut,pc.tiles.head) && gemm(pc.tiles.cut,pc.mats-pc.tiles.cut,pc.tiles.tail);
            };
            bool fused_mx_up=false;
            measured_up([&] {
                if (!q8_plan.reuse())
                    nemochonk::i8_quantize_q8(latent_in_, rtok, latent_, pc.rows, latent_, gqa_xq_in_, st_);
                const auto view = hyperstrata::hgc::up_view(q8_plan, gqa_cpu_dev_, n, gqa_xq_in_, pc.rows, rtok);
                static const bool allow_fused=nemo_cuda_opt_in("HYPER_MXFP4_FUSED_UP");
                if(allow_fused && hgc_sm120_ && !recording_ && !draft_ && in_read_ && !in_co_read_ &&
                   L.gu_type==39 && L.u_type==39 && L.d_type==39 && latent_==768 && n_ff_expert_==4096){
                    fused_mx_up=run_bands([&](int first,int count,int peak){
                        return kernels::gemm_mxfp4_up_packed(wbase,L.gu_stride,view.packed,view.plane_rows,
                            bounds+first,count,peak,view.from,at_up+first,gqa_xq_hid_,pc.rows,st_,hb(first));
                    });
                }
                if (!fused_mx_up && !run_bands([&](int first,int count,int peak){
                    return kernels::gemm_iq_i8_grouped((int)L.gu_type,wbase,L.gu_stride,n_ff_expert_,latent_,
                        view.packed,view.plane_rows,bounds+first,count,peak,nullptr,gqa_hid_,n_ff_expert_,st_,
                        view.from,at_up+first,hb(first));
                }))
                    throw std::runtime_error("nemochonk: grouped prompt up failed");
            });
            if(fused_mx_up)++stats_.mxfp4_fused_up_calls;
            else nemochonk::sqrelu_i8_quantize_q8(gqa_hid_, pc.rows, n_ff_expert_, gqa_xq_hid_, 16.0f, st_);
            if (!run_bands([&](int first,int count,int peak){
                return kernels::gemm_iq_i8_grouped((int)L.d_type,wbase,L.d_bytes,latent_,n_ff_expert_,gqa_xq_hid_,
                    pc.rows,bounds+first,count,peak,nullptr,gqa_delta_,latent_,st_,nullptr,at_down+first,hb(first));
            }))
                throw std::runtime_error("nemochonk: grouped prompt down failed");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if(pc.sum_continues || !pc.sum_finishes)
                nemochonk::gqa_reduce_piece(gqa_delta_,tok_off,pos_idx,pos_w,n,latent_,latent_out_,gqa_cpu_dev_,
                    gqa_loan_seen_,pc.sum_continues,pc.sum_finishes,st_);
            else
#endif
                nemochonk::gqa_reduce(gqa_delta_,tok_off,pos_idx,pos_w,n,latent_,latent_out_,st_);
            // The counter is raised only after both actual grouped products
            // (up and down) of this alternate NJ band have been submitted.
            if(pc.tiles.removed_active_rows>0)++stats_.nemo_prefill_class_bands;
        };
        if (n_total_chunks > 0) {
            ck(cudaMemcpyAsync(gqa_desc_, gqa_desc_h_, desc_used,
                               cudaMemcpyHostToDevice, cs(st_)),
               "prompt gpu descriptors");
            ck(cudaMemsetAsync(latent_out_, 0, nl * sizeof(float), cs(st_)), "latent out zero");
            // st_ is the only consumer of these rows. The last up GEMM precedes the later CPU-merge H2D
            // on the same stream (including streamed chunks); never cache this view between layers or packs.
            if (q8_plan.reuse())
                measured_up([&] { nemochonk::i8_quantize_q8(latent_in_, nullptr, latent_, n, latent_, gqa_cpu_dev_, st_); });
            for (int ci = 0; ci < n_res_chunks; ++ci) launch_chunk(ci);
        }
        static const bool route_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_ROUTES");
            return v != nullptr && v[0] != '0';
        }();
        cudaError_t copy_err = cudaSuccess;
        std::atomic<double> copy_elapsed{0.0};
        int64_t thread_h2d_bytes=0, thread_h2d_calls=0;
        const double copy_t0 = route_stats ? nemo_now_ms() : 0.0;
        std::jthread copy_thr; // joins before the captured locals die, including exception paths
        if(stage_loan && n_stream_chunks) {
            // Maps were planned on host with unique slots within each wave.
            // A disjoint new copy may overlap current GPU work. An eviction
            // of a slot touched by an earlier chunk must wait for that chunk's
            // main-stream consumer. Event re-records are ordered per wave.
            const cudaStream_t cst=cs(gqa_copy_st_);
            for(int ci=n_res_chunks;ci<n_total_chunks;++ci) {
                const auto& plan=loan_waves[(size_t)ci];
                if(plan.fence) {
                    ck(cudaEventRecord((cudaEvent_t)gqa_loan_done_ev_,cs(st_)),"residual loan wave consumed");
                    ck(cudaStreamWaitEvent(cst,(cudaEvent_t)gqa_loan_done_ev_,0),"residual loan slot reuse");
                    ++stats_.nemo_stage_loan_fenced_waves;
                }
                for(size_t j=0;j<plan.copies.size();) {
                    const auto& item=plan.copies[j];
                    if(item.slot>=gqa_loan_physical_slots_ || payload_bytes>gqa_slot_stride_)
                        throw std::logic_error("residual loan DMA would enter leased tail");
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND) && CUDART_VERSION >= 12090
                    if(stage_trials && hgc_stage_dma_on() && item.src && j+1<plan.copies.size()) {
                        constexpr size_t cap=32;
                        void* dsts[cap];void* srcs[cap];size_t sizes[cap],count=0;
                        for(size_t q=j;q<plan.copies.size() && count<cap;++q) {
                            const auto& x=plan.copies[q];
                            if(!x.src || x.slot>=gqa_loan_physical_slots_)break;
                            dsts[count]=(uint8_t*)gqa_stage_+x.slot*gqa_slot_stride_;
                            srcs[count]=const_cast<uint8_t*>(x.src);sizes[count]=payload_bytes;++count;
                        }
                        if(count>=2) {
                            cudaMemcpyAttributes attr{};attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
                            size_t first=0;
#if CUDART_VERSION >= 13000
                            const auto rc=cudaMemcpyBatchAsync(dsts,srcs,sizes,count,&attr,&first,1,cst);
#else
                            size_t fail=SIZE_MAX;
                            const auto rc=cudaMemcpyBatchAsync(dsts,srcs,sizes,count,&attr,&first,1,&fail,cst);
#endif
                            ck(rc,"residual loan batched expert H2D");
                            stats_.htod_count+=(int64_t)count;stats_.htod_bytes+=(int64_t)payload_bytes*(int64_t)count;
                            ++stats_.nemo_dma_batches;stats_.nemo_dma_batched_payloads+=(int64_t)count;
                            stats_.nemo_stage_loan_uploads+=(int64_t)count;j+=count;continue;
                        }
                    }
#endif
                    auto* dst=(uint8_t*)gqa_stage_+item.slot*gqa_slot_stride_;
                    if(item.src) {
                        ck(cudaMemcpyAsync(dst,item.src,payload_bytes,cudaMemcpyHostToDevice,cst),"residual loan expert H2D");
                        stats_.htod_bytes+=(int64_t)payload_bytes;++stats_.htod_count;
                    } else {
                        const auto src=host_expert(item.expert);
                        ck(cudaMemcpyAsync(dst,src.gate,L.gu_bytes,cudaMemcpyHostToDevice,cst),"residual loan up H2D");
                        stats_.htod_bytes+=(int64_t)L.gu_bytes;++stats_.htod_count;
                        ck(cudaMemcpyAsync(dst+L.gu2(),src.down,L.d_bytes,cudaMemcpyHostToDevice,cst),"residual loan down H2D");
                        stats_.htod_bytes+=(int64_t)L.d_bytes;++stats_.htod_count;
                    }
                    ++stats_.nemo_stage_loan_uploads;++j;
                }
                if(!plan.copies.empty()) {
                    ck(cudaEventRecord((cudaEvent_t)moe_ev_,cst),"residual loan wave ready");
                    ck(cudaStreamWaitEvent(cs(st_),(cudaEvent_t)moe_ev_,0),"residual loan wait");
                }
                launch_chunk(ci);
            }
        } else if (pipeline && n_stream_chunks) {
            // The main stream finished the preceding layer at the router fence above.
            // Transfer each missed slot once, even for experts spanning multiple chunks.
            // The main stream waits only for the current chunk, so later DMA overlaps GEMM.
            bool prime_joined=prime_count==0;
            const cudaStream_t cst = cs(gqa_copy_st_);
            for (int ci = n_res_chunks; ci < n_total_chunks; ++ci) {
                const auto& pc=g_chunks_[(size_t)ci];
                const auto* at=(const int64_t*)(gqa_desc_h_+pc.wire_at+pc.wire.up);
                bool sent=false, needs_prime=false;
                for (int k = 0; k < g_chunks_[(size_t) ci].mats; ++k) {
                    const size_t slot = (size_t) at[k] / gqa_slot_stride_;
                    const int e = copy_list.empty() ? -1 : s_stage_pending_[slot];
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND) && CUDART_VERSION >= 12090
                    // One host submission for 2..32 independent uploads. Never cross
                    // a descriptor chunk's event edge. Pageable sources, primed slots
                    // and cache hits keep their ordinary paths.
                    if(e>=0 && stage_trials && n>=64 && hgc_stage_dma_on() && k+1<pc.mats) {
                        constexpr int cap=32;
                        void* dsts[cap]; void* srcs[cap]; size_t sizes[cap], slots[cap];
                        int es[cap], count=0;
                        for(int j=k;j<pc.mats && count<cap;++j) {
                            const size_t sl=(size_t)at[j]/gqa_slot_stride_;
                            const int ex=s_stage_pending_[sl];
                            if(ex<0 || std::find(slots,slots+count,sl)!=slots+count) break;
                            const auto* src=mirror(il,ex);
                            if(!src) break;
                            dsts[count]=(uint8_t*)gqa_stage_+(size_t)at[j];
                            srcs[count]=const_cast<uint8_t*>(src);
                            sizes[count]=payload_bytes; slots[count]=sl; es[count]=ex;
                            ++count;
                        }
                        if(count>=2) {
                            cudaMemcpyAttributes attr{}; attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
                            size_t first=0;
#if CUDART_VERSION >= 13000
                            const auto rc=cudaMemcpyBatchAsync(dsts,srcs,sizes,(size_t)count,&attr,&first,1,cst);
#else
                            size_t fail=SIZE_MAX;
                            const auto rc=cudaMemcpyBatchAsync(dsts,srcs,sizes,(size_t)count,&attr,&first,1,&fail,cst);
#endif
                            // Unknown errors may be asynchronous. No blind replay after issue.
                            ck(rc,"batched pinned expert H2D");
                            for(int j=0;j<count;++j) {
                                s_stage_pending_[slots[j]]=-1;
                                if(physical) stage_phys_[slots[j]]={il,es[j],(const uint8_t*)srcs[j],payload_bytes};
                            }
                            // htod_count counts logical transfers, not Runtime API calls.
                            stats_.htod_count+=count; stats_.htod_bytes+=int64_t(payload_bytes)*count;
                            ++stats_.nemo_dma_batches; stats_.nemo_dma_batched_payloads+=count;
                            sent=true; k+=count-1; continue;
                        }
                    }
#endif
                    if(e==-2) needs_prime=true;
                    if (e < 0) continue;
                    s_stage_pending_[slot] = -1;
                    uint8_t* dst = (uint8_t*) gqa_stage_ + (size_t) at[k];
                    if (const uint8_t* m = mirror(il, e)) {
                        ck(cudaMemcpyAsync(dst, m, L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cst), "stream expert");
                        if(physical)stage_phys_[slot]={il,e,m,L.gu2()+L.d_bytes};
                        stats_.htod_bytes+=(int64_t)(L.gu2()+L.d_bytes); ++stats_.htod_count;
                    } else {
                        const auto src = host_expert(e);
                        ck(cudaMemcpyAsync(dst, src.gate, L.gu_bytes, cudaMemcpyHostToDevice, cst), "stream up");
                        stats_.htod_bytes+=(int64_t)L.gu_bytes; ++stats_.htod_count;
                        ck(cudaMemcpyAsync(dst + L.gu2(), src.down, L.d_bytes, cudaMemcpyHostToDevice, cst), "stream down");
                        stats_.htod_bytes+=(int64_t)L.d_bytes; ++stats_.htod_count;
                    }
                    sent = true;
                }
                if (sent || (needs_prime && !prime_joined)) {
                    prime_joined=true;
                    ck(cudaEventRecord((cudaEvent_t) moe_ev_, cst), "stream chunk ready");
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) moe_ev_, 0), "wait for stream chunk");
                }
                launch_chunk(ci);
            }
        } else if (!copy_list.empty()) {
            copy_thr = std::jthread([&]() {
                if((copy_err=cudaSetDevice(device_))!=cudaSuccess)return;
                const cudaStream_t cst = cs(gqa_copy_st_);
                for (const auto& cp : copy_list) {
                    const int e = cp.second;
                    uint8_t* dst = (uint8_t*) gqa_stage_ + (size_t) cp.first * gqa_slot_stride_;
                    cudaError_t err;
                    if (const uint8_t* m = mirror(il, e)) {
                        err = cudaMemcpyAsync(dst, m, L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cst);
                        if(err==cudaSuccess){thread_h2d_bytes+=(int64_t)(L.gu2()+L.d_bytes); ++thread_h2d_calls;}
                    } else {
                        const auto src = host_expert(e);
                        err = cudaMemcpyAsync(dst, src.gate, L.gu_bytes, cudaMemcpyHostToDevice, cst);
                        if (err == cudaSuccess) {
                            thread_h2d_bytes+=(int64_t)L.gu_bytes; ++thread_h2d_calls;
                            err = cudaMemcpyAsync(dst + L.gu2(), src.down, L.d_bytes, cudaMemcpyHostToDevice, cst);
                            if(err==cudaSuccess){thread_h2d_bytes+=(int64_t)L.d_bytes; ++thread_h2d_calls;}
                        }
                    }
                    if (err != cudaSuccess) {
                        copy_err = err;
                        return;
                    }
                }
                copy_err = cudaStreamSynchronize(cst);
                if (route_stats) copy_elapsed.store(nemo_now_ms() - copy_t0, std::memory_order_relaxed);
            });
        }
        if (route_stats) {
            int cpu_uniq = 0;
            for (int e = 0; e < n_expert_; ++e)
                if (s_cpu_counts_[(size_t) e] && !(any_stream && s_slot_[(size_t) e] >= 0)) ++cpu_uniq;
            std::fprintf(stderr,
                         "nemo routes il=%d n=%d gpu_routes=%d stream_routes=%d cpu_routes=%d gpu_experts=%d "
                         "stream_experts=%d hits=%d copies=%d cpu_experts=%d chunks=%d+%d\n",
                         il, n, total_resident, total_stream, (int) prompt_ce_.size(), (int) g_groups_.size(),
                         n_selected_stream, stream_hits, (int) copy_list.size(), cpu_uniq, n_res_chunks,
                         n_stream_chunks);
            if (nemo_prompt_router_ahead_on())
                std::fprintf(stderr, "nemo prompt router il=%d n=%d ahead=%d\n", il, n, (int) early_router);
            if (handoff.late)
                std::fprintf(stderr, "nemo prompt d2h il=%d n=%d bytes=%zu event=%d\n",
                             il, n, cpu_any ? (sparse_rows>0 ? size_t(sparse_rows)*latent_ : nl)*sizeof(float) : (size_t) 0,
                             (int) cpu_any);
        }
        const double cc0 = pmode ? nemo_now_ms() : 0.0;
        handoff.before_cpu(cpu_any && !early_pair, [&] {
            ck(cudaEventSynchronize((cudaEvent_t) prompt_lat_ev_), "wait for prompt latent input");
        });
        if (cpu_any) {
            if(sparse_rows>0) {
                // Packed source row index is never greater than its original
                // row. Expand backwards without a second buffer. Inactive
                // rows have no CPU routes; initialize them to finite zero for
                // the unchanged full-shape CPU quantization fallback.
                for(int row=n-1;row>=0;--row) {
                    const int at=gqa_sparse_latent_map_[size_t(row)];
                    float* dst=lin_h+size_t(row)*latent_;
                    if(at<0)std::fill_n(dst,latent_,0.f);
                    else if(at!=row)std::memmove(dst,lin_h+size_t(at)*latent_,size_t(latent_)*sizeof(float));
                }
            }
            if (prompt_pending.active) {
                prompt_pending.join();
                ++stats_.nemo_prefill_overlap_layers;
            } else compute_prompt_cpu();
        }
        if (pmode) nemo_prof_add(19, nemo_now_ms() - cc0);
        const double join_t0 = route_stats ? nemo_now_ms() : 0.0;
        if (copy_thr.joinable()) {
            copy_thr.join();
            stats_.htod_bytes+=thread_h2d_bytes; stats_.htod_count+=thread_h2d_calls;
        }
        if(wave && hgc_trace_on())
            std::fprintf(stderr,"hyperstrata hgc prefill_wave il=%d rows=%d chunks=%d desc_h2d=%zu fixed_desc_bytes=%zu "
                         "prime_experts=%d prime_h2d=%zu physical_reuses=%d split_chunks=%d removed_grid_y128=%d\n",
                         il,n,n_total_chunks,desc_used,(size_t)n_total_chunks*gqa_desc_chunk_bytes_,
                         prime_count,prime_bytes,physical_hits,split_chunks,saved_y128);
        if (route_stats && !pipeline)
            std::fprintf(stderr, "nemo stream il=%d selected=%d hits=%d misses=%d bytes=%.1fMiB copy=%.2f join=%.2f ms\n",
                         il, n_selected_stream, stream_hits, (int) copy_list.size(),
                         (double) copy_list.size() * (double) gqa_slot_stride_ / 1048576.0,
                         copy_elapsed.load(std::memory_order_relaxed), nemo_now_ms() - join_t0);
        if (copy_err != cudaSuccess) ck(copy_err, "streamed expert copy");
        if (!pipeline)
            for (int ci = n_res_chunks; ci < n_total_chunks; ++ci) launch_chunk(ci);
        if (prof_q8)
            std::fprintf(stderr, "hyperstrata hgc[sync-profile] reason=%s il=%d n=%d gpu_routes=%d chunks=%d"
                         " quant_plus_up_ms=%.4f\n", hyperstrata::hgc::name(q8_plan.reason), il, n,
                         total_resident + total_stream, n_total_chunks, quant_up_ms);
        if (n_total_chunks > 0) {
            if(wave)++stats_.nemo_prefill_wave_layers;
            if(grouped_verify)++stats_.nemo_verify_grouped_layers;
            if (cpu_any) {
#if defined(HYPERSTRATA_NEMO_CUDA_ISLAND)
                if(sparse_rows>0) {
                    // Compact only after the existing CPU implementation has
                    // completed its original arithmetic. Forward moves cannot
                    // overwrite the next active source row. Same ordered GPU
                    // merge, with inactive rows adding the baseline +0.
                    for(int row=0;row<n;++row) {
                        const int at=gqa_sparse_latent_map_[size_t(row)];
                        if(at>=0 && at!=row)std::memmove(lat_h+size_t(at)*latent_,lat_h+size_t(row)*latent_,
                                                         size_t(latent_)*sizeof(float));
                    }
                    const size_t packed=size_t(sparse_rows)*latent_*sizeof(float);
                    ck(cudaMemcpyAsync(gqa_cpu_dev_,lat_h,packed,cudaMemcpyHostToDevice,cs(st_)),"sparse latent cpu");
                    strata::poly::nemo_sparse_latent(gqa_cpu_dev_,reinterpret_cast<const int32_t*>(rl_),
                                                     latent_out_,n,latent_,true,st_);
                    ++stats_.nemo_prefill_sparse_latent_calls;
                    stats_.nemo_prefill_sparse_latent_rows+=sparse_rows;
                    stats_.nemo_prefill_sparse_latent_total_rows+=n;
                    stats_.nemo_prefill_sparse_latent_dtoh_saved_bytes+=int64_t(nl*sizeof(float)-packed);
                    stats_.nemo_prefill_sparse_latent_htod_saved_bytes+=int64_t(nl*sizeof(float)-packed-size_t(n)*sizeof(int32_t));
                } else
#endif
                {
                    ck(cudaMemcpyAsync(gqa_cpu_dev_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                       "latent cpu");
                    axpy(gqa_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
                }
            }
        } else if (cpu_any) {
            ck(cudaMemcpyAsync(latent_out_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
            // In the pinned target path the next layer's router fence retires this
            // copy before the CPU writes lat_h again. It need not stall this layer.
            if (!pinned) ck(cudaStreamSynchronize(cs(st_)), "latent out");
        } else {
            // All-zero/invalid routes must not reuse a previous layer's latent.
            ck(cudaMemsetAsync(latent_out_,0,nl*sizeof(float),cs(st_)),"empty prompt latent");
        }
        if (pmode) {
            nemo_prof_add(15, nemo_now_ms() - ex0);
            nemo_prof_add(24, nemo_now_ms() - cp0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }

    ck(cudaMemsetAsync(latent_out_, 0, (size_t) n * (size_t) latent_ * sizeof(float), cs(st_)), "latent out");

    const int64_t scalar_gpu_base=stats_.gpu_experts;
    const size_t nl = (size_t)n*(size_t)latent_;
    const bool fast_merge = pinned && gqa_cpu_dev_ && nl<=gqa_cpu_dev_bytes_/sizeof(float) &&
                            nl<=(size_t)INT32_MAX;
    bool cpu_expected = false;
    if (fast_merge) {
        for (size_t i=0;i<route_count;++i) {
            const int e=ids[i];
            if (e>=0 && e<n_expert_ && ws[i]!=0.f && !L.slot[(size_t)e]) {
                cpu_expected=true; break;
            }
        }
        if (cpu_expected && !early_pair) {
            ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, nl*sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "scalar prompt latent");
            ck(cudaEventRecord((cudaEvent_t)prompt_lat_ev_,cs(st_)), "scalar prompt latent ready");
        }
    }
    std::vector<CpuExpert> local_jobs;
    auto& cpu_jobs=fast_merge ? prompt_ce_ : local_jobs;
    cpu_jobs.clear();
    cpu_jobs.reserve((size_t) n * (size_t) n_used_);
    for (int t = 0; t < n; ++t) {
        bool have_q8=false;
        for (int k = 0; k < n_used_; ++k) {
            const int e = ids[(size_t) t * n_used_ + k];
            const float w = ws[(size_t) t * n_used_ + k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (L.slot[(size_t) e]) {
                ++stats_.gpu_experts;
                const uint8_t* up = L.slot[(size_t) e];
                const uint8_t* down = up + L.gu2();
                // All experts for a token consume the exact same immutable latent.
                // No intervening kernel writes xq_lat_; quantize once per token.
                if (!have_q8) {
                    kernels::native_quantize_q8_1(latent_in_ + (size_t) t * latent_, xq_lat_, latent_, 1, st_);
                    have_q8=true;
                }
                kernels::native_mmvq((int) L.gu_type, up, xq_lat_, hid_, latent_, n_ff_expert_, 1, st_);
                nemochonk::sqrelu_clamp(hid_, hid_, n_ff_expert_, 16.0f, st_);
                kernels::native_quantize_q8_1(hid_, xq_hid_, n_ff_expert_, 1, st_);
                kernels::native_mmvq((int) L.d_type, down, xq_hid_, expert_out_, n_ff_expert_, latent_, 1, st_);
                axpy(expert_out_, w, latent_out_ + (size_t) t * latent_, latent_, true, st_);
            } else {
                ++stats_.cpu_experts;
                CpuExpert c = host_expert(e);
                c.weight = w;
                c.row = t;
                cpu_jobs.push_back(c);
            }
        }
    }
    if (target_prompt) {
        stats_.nemo_prefill_resident_routes+=stats_.gpu_experts-scalar_gpu_base;
        stats_.nemo_prefill_cpu_routes+=(int64_t)cpu_jobs.size();
    }
    if (!cpu_jobs.empty()) {
        std::vector<float> local_in,local_out;
        struct LocalTransferUnwind {
            void* stream; int exceptions;
            ~LocalTransferUnwind() {
                if (std::uncaught_exceptions()>exceptions && stream)
                    (void)cudaStreamSynchronize(cs(stream));
            }
        } retire_input{fast_merge ? nullptr : st_,std::uncaught_exceptions()};
        float* lin_h=h_prompt_in_; float* lat_cpu=h_prompt_out_;
        if (fast_merge) {
            // The input transfer precedes all resident experts; wait only for it
            // and let the CPU contribution run concurrently with the GPU queue.
            if (!cpu_expected) throw std::logic_error("nemochonk: scalar prompt CPU partition changed");
            if (!early_pair)
                ck(cudaEventSynchronize((cudaEvent_t)prompt_lat_ev_), "scalar prompt latent input");
        } else {
            local_in.resize(nl); local_out.resize(nl);
            lin_h=local_in.data(); lat_cpu=local_out.data();
            ck(cudaMemcpyAsync(lin_h, latent_in_, nl*sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
            ck(cudaStreamSynchronize(cs(st_)), "latent input");
        }
        cpu_time([&] {
#if defined(STRATA_NEMO_NATIVE_INT8)
            if (grouped_run(cpu_jobs,lin_h,lat_cpu,false)) return;
#endif
            strata::poly::cpu_experts(*workers_, cpu_jobs.data(), (int) cpu_jobs.size(), n, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h, 16.0f, false,
                                      lat_cpu, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        });
        if (fast_merge) {
            ++stats_.nemo_prefill_scalar_device_merge;
            if (!early_router) ++stats_.nemo_prefill_pinned_layers;
            // Same GPU sum plus CPU sum once, but no GPU-result D2H or host sum.
            // h_prompt_out_ is persistent and the next router fence retires its H2D.
            ck(cudaMemcpyAsync(gqa_cpu_dev_,lat_cpu,nl*sizeof(float),cudaMemcpyHostToDevice,cs(st_)),"scalar prompt CPU latent");
            axpy(gqa_cpu_dev_,1.0f,latent_out_,(int)nl,true,st_);
        } else {
            std::vector<float> lat_dev(nl);
            LocalTransferUnwind retire_result{st_,std::uncaught_exceptions()};
            ck(cudaMemcpyAsync(lat_dev.data(), latent_out_, nl*sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent out");
            ck(cudaStreamSynchronize(cs(st_)), "latent out");
            for (size_t i=0;i<nl;++i) lat_dev[i]+=lat_cpu[i];
            ck(cudaMemcpyAsync(latent_out_, lat_dev.data(), nl*sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
            // Explicitly retire even pageable host sources before releasing their lifetime.
            ck(cudaStreamSynchronize(cs(st_)), "scalar prompt host output lifetime");
        }
    }
    rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
    lin(B.latent_up, latent_out_, h_, n);
    axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
}

void Nemochonk::attn_store_only(Block& B, int n, int64_t pos) {
    if (n <= 0) return;
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if(opt_.hsd_wide8 && hsd_batch_active_) {
            // keep() publishes the accepted head history after proposal KV
            // has been restored to the anchor. Never take the >=5 row prefill
            // append branch here: it owns a different state/seal contract.
            pool->sync_host_state(st_);
            if(pos!=pos_ || n>hsd_batch_rows_ || hsd_prefix_dense_block_<0 ||
               pos+n>pool->resident_tokens() || pos/16!=(pos+n-1)/16 ||
               pool->seq_len(B.basin_layer)!=pos)
                throw std::logic_error("HSD8: canonical draft-head append does not match accepted dense prefix");
            const size_t kv_s=(size_t)n_kv_attn_*(size_t)head_dim_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if(hsd_dense_run_active())pool->append_dense_run_f32(B.basin_layer,k_,v_,nullptr,(int32_t)pos,n,st_);
            else
#endif
            for(int t=0;t<n;++t)
                pool->append_decode_token_f32(B.basin_layer,k_+(size_t)t*kv_s,v_+(size_t)t*kv_s,(int32_t)(pos+t),st_);
        } else if (n == 1) {
            pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else if (n <= 4) {
            pool->sync_host_state(st_);
            if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
            const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                              (int32_t) (pos + t), st_);
        } else {
            pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
        }
        return;
    }
    const int kv_dim = n_kv_attn_ * head_dim_;
    store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
    store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
}

void Nemochonk::block_rows(int64_t pos, int n) {
    if (!draft_ || n <= 0) return;
    attn_store_only(blocks_[(size_t) n_layer_], n, pos);
}

void Nemochonk::on_zero_draft_gap(int64_t from, int64_t to) {
    (void) from;
    if (!draft_ || !basinkv_on()) return;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.basin_layer >= 0) pool->pad_zeros_to(B.basin_layer, (int32_t) to, st_);
}

bool Nemochonk::hsd_ordered_capable() const noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const auto* pool=basinkv_cur();
    if (!draft_ || block_guess_ || !freeze_experts_asked_ || !basinkv_on() || !pool || pool->is_paged() || opt_.graphs ||
        opt_.batch!=0 || next_ || split_ || bound()!=0 || n_layer_<0 || (size_t)n_layer_>=blocks_.size()) return false;
    const auto& c=pool->config();const int layer=blocks_[(size_t)n_layer_].basin_layer;
    return layer>=0 && layer<c.n_layers && c.summary_first_layer==0 && !c.external_scores && !c.hot_is_q8() &&
           c.n_head_kv==1 && c.head_dim==256 && c.block_size==16;
#endif
}

void Nemochonk::hsd_release_ordered() noexcept {
    hsd_batch_active_=false;
    hsd_prefix_dev_.reset(); hsd_prefix_capacity_=0; hsd_prefix_.clear();
    hsd_proposal_pool_.reset();
}

bool Nemochonk::hsd_batched_capable() const noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return false;
#else
    return hsd_ordered_capable() && !pass_ && block_layer_ && rec_n_>0 && snap_ && snap_places_>0 &&
           snap_dtype_==SnapDtype::kF32 && opt_.window>=2 && h_prompt_in_ && h_prompt_out_ &&
           gqa_max_prompt_rows_>=2 && basinkv_cur()->decode_prefix_bytes()!=0;
#endif
}

size_t Nemochonk::hsd_input_layout(int prefix_rows,size_t* layer_stride) const noexcept {
    // All raw inputs are F32. q+k+v == gdp_channels_ and conv4 leaves
    // three raw state values per channel for each accepted prefix.
    constexpr size_t limit=(size_t{512}<<20)/sizeof(float);
    if(prefix_rows<1 || prefix_rows>7 || gdp_channels_<=0 || gdp_heads_<=0 ||
       gdp_dim_<=0 || gdp_v_dim_<=0 || gdp_r_!=3)return 0;
    const size_t channels=(size_t)gdp_channels_,h=(size_t)gdp_heads_;
    if(channels>limit/4 || h>limit/4 || 4*channels>limit-4*h)return 0;
    const size_t one=4*channels+4*h;
    if(one>limit/(size_t)prefix_rows)return 0;
    const size_t stride=one*(size_t)prefix_rows;
    size_t layers=0;
    for(int il=0;il<n_layer_;++il)if(runs(il) && mixer_of_[(size_t)il]==Mixer::kGdp)++layers;
    if(!layers || stride>limit/layers)return 0;
    if(layer_stride)*layer_stride=stride;
    return stride*layers*sizeof(float);
}

Nemochonk::HsdInputTapeView Nemochonk::hsd_input_tape_view(int layer) const {
    if(layer<0 || (size_t)layer>=hsd_tape_layer_slot_.size() || !hsd_input_tape_ || hsd_dense_cap_<2)
        throw std::logic_error("HSD tape: invalid layer");
    const int slot=hsd_tape_layer_slot_[(size_t)layer];
    if(slot<0 || !hsd_tape_layer_stride_ ||
       (size_t)slot>=hsd_input_tape_bytes_/sizeof(float)/hsd_tape_layer_stride_)
        throw std::logic_error("HSD tape: layer exceeds allocated storage");
    const size_t n=(size_t)hsd_dense_cap_-1,h=(size_t)gdp_heads_,d=(size_t)gdp_dim_,v=(size_t)gdp_v_dim_,r=(size_t)gdp_r_;
    const size_t conv_stride=3*(size_t)gdp_channels_;
    float* base=hsd_input_tape_+(size_t)slot*hsd_tape_layer_stride_;
    HsdInputTapeView view{base,base+n*conv_stride,nullptr,nullptr,nullptr,nullptr,conv_stride};
    view.k=view.q+n*h*d;view.v=view.k+n*r*h*d;
    view.alpha=view.v+n*r*h*v;view.beta=view.alpha+n*h;
    if((size_t)(view.beta-base)+n*r*h!=hsd_tape_layer_stride_)
        throw std::logic_error("HSD tape: inconsistent model input geometry");
    return view;
}

void Nemochonk::hsd_save_recurrent_base() {
    if(!hsd_recurrent_tape_active() || !snap_ || snap_places_!=1 || snap_alloc_bytes_!=rec_n_*sizeof(float))
        throw std::logic_error("HSD tape: no allocated full recurrent anchor");
    ck(cudaMemcpyAsync(snap_,state_,rec_n_*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"HSD GDP anchor state");
}

void Nemochonk::hsd_restore_recurrent_tape(int accepted) {
    if(!hsd_recurrent_tape_active() || accepted<1 || accepted>=hsd_batch_rows_ ||
       !snap_ || snap_places_!=1 || snap_alloc_bytes_!=rec_n_*sizeof(float))
        throw std::logic_error("HSD tape: invalid accepted recurrent prefix");
    // All participating recurrence layers must have written this transaction
    // before touching the committed state. No stale per-layer tape reuse.
    for(int il=0;il<n_layer_;++il)if(runs(il) && mixer_of_[(size_t)il]==Mixer::kGdp) {
        if(!hsd_tape_written_.at((size_t)il))throw std::logic_error("HSD tape: missing current recurrence inputs");
        (void)hsd_input_tape_view(il);
    }
    ck(cudaMemcpyAsync(state_,snap_,rec_n_*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"HSD GDP restore anchor");
    for(int il=0;il<n_layer_;++il)if(runs(il) && mixer_of_[(size_t)il]==Mixer::kGdp) {
        auto& B=blocks_[(size_t)il];
        const auto view=hsd_input_tape_view(il);
        ck(cudaMemcpyAsync(B.conv_state,view.conv+(size_t)(accepted-1)*view.conv_stride,
                          view.conv_stride*sizeof(float),cudaMemcpyDeviceToDevice,cs(st_)),"HSD conv accepted prefix");
        nemochonk::gdp_recurrence(view.q,view.k,view.v,view.alpha,view.beta,fp(B.ssm_dt),fp(B.ssm_a),B.gdp_state,
                                 gdp_o_,accepted,gdp_heads_,gdp_dim_,gdp_v_dim_,gdp_r_,1e-6f,st_,nullptr,0,0,true);
        hsd_tape_replay_rows_+=accepted;
    }
}

Nemochonk::HsdDenseRunView Nemochonk::hsd_dense_run_view(int layer) const {
    if(!hsd_dense_run_input_ || hsd_dense_cap_<2 || !hsd_dense_run_stride_ || layer<0 ||
       (size_t)layer>=hsd_dense_run_written_.size() || (size_t)layer>=hsd_dense_run_bytes_/sizeof(float)/hsd_dense_run_stride_)
        throw std::logic_error("HSD dense run: invalid layer storage");
    const size_t n=(size_t)hsd_dense_cap_-1;
    const size_t kv=(size_t)n_kv_attn_*head_dim_,q=(size_t)n_head_attn_*head_dim_;
    if((2*kv+q)*n!=hsd_dense_run_stride_)throw std::logic_error("HSD dense run: inconsistent input geometry");
    float* base=hsd_dense_run_input_+(size_t)layer*hsd_dense_run_stride_;
    return {base,base+n*kv,base+n*kv*2};
}

bool Nemochonk::hsd_fast_pick(const float* logits,int cols,int rows,Likeliest* out,bool draft) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if(!hsd_dense_run_active() || !hsd_fast_pick_scratch_ || rows<1 || rows>hsd_dense_cap_ || cols<=0 || cols>(1<<24))return false;
    hsd_argmax_rows_checked(logits,cols,rows,out,hsd_fast_pick_scratch_,hsd_fast_pick_scratch_bytes_,st_);
    if(draft)hsd_fast_draft_picks_+=rows;else hsd_fast_verify_picks_+=rows;
    return true;
#else
    (void)logits;(void)cols;(void)rows;(void)out;(void)draft;return false;
#endif
}

bool Nemochonk::reserve_hsd_dense_state() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return false;
#else
    auto* pool=basinkv_cur();
    const bool compact=nemo_cuda_opt_in("HYPERSTRATA_HSD_DENSE_CHECKPOINT");
    auto refuse=[](const char* reason) {
        std::fprintf(stderr,"HyperStrata HSD admission: %s; selected=1 (scalar)\n",reason);return false;
    };
    if(!opt_.hsd_wide8 || !compact || !hgc_verify_rows_on() || !pool || pool->is_paged() ||
       !hsd_ordered_capable() || pool_claimed_ || scratch_layouts() || hsd_reserved_prefix_ ||
       !block_layer_ || !rec_n_ || snap_dtype_!=SnapDtype::kF32 || !snap_stride_)
        return refuse("static pool, compact checkpoint, embedded head or recurrent geometry unavailable");
    if(!h_prompt_in_ || !h_prompt_out_ || !gqa_on_ || !gqa_desc_ || !gqa_cpu_dev_ ||
       !hgc_sm120_ || latent_!=768 || n_ff_expert_!=4096 || n_used_<1 || n_used_>10)
        return refuse("verified-row scratch or Nemo MXFP4 latent geometry unavailable");
    int grouped=0;
    for(int il=0;il<n_layer_;++il) {
        if(blocks_[(size_t)il].ffn!=Ffn::kMoe)continue;
        const auto& L=layers_[(size_t)il];
        if(gqa_layer_ok(L) && L.gu_type==39 && L.u_type==39 && L.d_type==39)++grouped;
    }
    // Mixed layers use their existing scalar expert path; only layers with
    // validated group descriptors dispatch the grouped kernels. One mixed
    // tensor no longer rejects the entire otherwise supported model.
    if(!grouped)return refuse("no usable grouped MXFP4 trunk layers");
    const auto& c=pool->config();
    const size_t per=pool->decode_prefix_bytes(0);
    constexpr size_t kv_cap=size_t{64}<<20, rec_cap=size_t{512}<<20;
    if(c.n_layers<=0 || !per || per>kv_cap/(size_t)c.n_layers)
        return refuse("invalid or oversized compact KV layout");
    const size_t one_kv=per*(size_t)c.n_layers;
    const size_t run_per=pool->decode_prefix_bytes(0,true);
    const uint64_t configured_cap=opt_.max_vram_mib>0?(uint64_t(opt_.max_vram_mib)<<20):0;
    const uint64_t used=engine_ledger_vram_bytes();
    const size_t reserve=(size_t)(std::max)({64,reserve_mib_,opt_.vram_reserve_mib})<<20;
    size_t free_dev=0,total_dev=0;
    if(cudaMemGetInfo(&free_dev,&total_dev)!=cudaSuccess || free_dev<reserve)
        return refuse("no pre-placement VRAM above configured reserve");
    const size_t room=free_dev-reserve;
    const bool dense_run_requested=opt_.hsd_tape && nemo_cuda_opt_in("HYPERSTRATA_HSD_DENSE_RUN");
    const uint64_t cap_room=configured_cap ? (used<configured_cap?configured_cap-used:0) : uint64_t(room);
    // One atomic optional allocation per attempt: no orphaned anchor or KV
    // reservation when a larger class cannot fit. Pool claims happen later.
    for(int width:{8,4,2}) {
        const int prefixes=width-1;
        if(rows_<width || d_picks_rows_<width || wlogits_rows_<width || gqa_max_prompt_rows_<(size_t)width ||
           c.resident_tokens()<=width)
            continue;
        // Each legal width tries one complete dense-run reservation first,
        // then existing GDP tape/full snapshots. A declined candidate never
        // changes precision, reserve, expert placement policy or context.
        for(int variant=dense_run_requested?-1:(opt_.hsd_tape?0:1);variant<=1;++variant) {
            const bool tape=variant<=0;
            const bool dense_run=variant<0;
            if(dense_run && (!run_per || run_per>kv_cap/(size_t)c.n_layers))continue;
            if(!dense_run && one_kv>kv_cap/(size_t)prefixes)continue;
            const size_t kv=dense_run?run_per*(size_t)c.n_layers:one_kv*(size_t)prefixes;
            const int recurrent_slots=tape?1:prefixes;
            if(snap_stride_>rec_cap/(sizeof(float)*(size_t)recurrent_slots))continue;
            const size_t rec=snap_stride_*sizeof(float)*(size_t)recurrent_slots;
            size_t tape_stride=0;
            const size_t tape_bytes=tape?hsd_input_layout(prefixes,&tape_stride):0;
            if(tape && (!tape_bytes || tape_bytes>rec_cap-rec))continue;
            size_t run_stride=0,run_bytes=0,att_floats=0,extra_at=rec+tape_bytes+kv;
            if(dense_run) {
                // Bounded geometry, one KV anchor per layer + raw F32 inputs
                // for the first width-1 rows + per-row split-K partial scratch.
                if(n_kv_attn_!=1 || head_dim_!=256 || c.n_head_q!=n_head_attn_ || n_head_attn_<=0 || n_head_attn_>4096 || c.n_layers>4096)continue;
                run_stride=(size_t)prefixes*(size_t)(2+n_head_attn_)*256;
                if(run_stride>kv_cap/sizeof(float)/(size_t)c.n_layers)continue;
                run_bytes=run_stride*(size_t)c.n_layers*sizeof(float);
                att_floats=(size_t)width*(size_t)n_head_attn_*32*258;
                if(att_floats>(kv_cap-run_bytes)/sizeof(float))continue;
                // float4 partial writes require 16-byte alignment.
                extra_at=(extra_at+15)&~size_t{15};
            }
            const size_t pick_bytes=dense_run?(size_t)width*32*8:0;
            const size_t bytes=extra_at+run_bytes+att_floats*sizeof(float)+pick_bytes;
            if(bytes>room || bytes>cap_room)continue;
            size_t current_free=0,current_total=0;
            if(cudaMemGetInfo(&current_free,&current_total)!=cudaSuccess ||
               current_free<reserve || bytes>current_free-reserve)continue;
            std::vector<int> layer_slots;
            std::vector<uint8_t> written,run_written;
            if(dense_run)run_written.assign((size_t)c.n_layers,0);
            if(tape) {
                layer_slots.assign((size_t)n_layer_,-1);written.assign((size_t)n_layer_,0);
                int slot=0;
                for(int il=0;il<n_layer_;++il)
                    if(runs(il) && mixer_of_[(size_t)il]==Mixer::kGdp)layer_slots[(size_t)il]=slot++;
            }
            auto* p=static_cast<uint8_t*>(dmalloc_optional(bytes,"HSD recurrent and KV atomic reservation"));
            if(!p)continue;
            snap_=reinterpret_cast<float*>(p);snap_places_=recurrent_slots;snap_alloc_bytes_=rec;
            hsd_input_tape_=tape?reinterpret_cast<float*>(p+rec):nullptr;
            hsd_input_tape_bytes_=tape_bytes;hsd_tape_layer_stride_=tape_stride;
            hsd_tape_layer_slot_=std::move(layer_slots);hsd_tape_written_=std::move(written);
            hsd_reserved_prefix_=p+rec+tape_bytes;hsd_reserved_prefix_bytes_=kv;
            hsd_dense_run_input_=dense_run?reinterpret_cast<float*>(p+extra_at):nullptr;
            hsd_dense_run_stride_=run_stride;hsd_dense_run_bytes_=run_bytes;
            hsd_dense_attn_partial_=dense_run?reinterpret_cast<float*>(p+extra_at+run_bytes):nullptr;
            hsd_dense_attn_partial_floats_=att_floats;hsd_dense_run_written_=std::move(run_written);
            hsd_fast_pick_scratch_=dense_run?p+extra_at+run_bytes+att_floats*sizeof(float):nullptr;
            hsd_fast_pick_scratch_bytes_=pick_bytes;
            hsd_dense_cap_=width;opt_.hsd_tape=tape;
            std::fprintf(stderr,"HyperStrata HSD admission: selected=%d tape=%d recurrent_bytes=%llu input_tape_bytes=%llu kv_bytes=%llu grouped_layers=%d pool=%d dense_run=%d dense_run_bytes=%llu dense_attn_scratch_bytes=%llu\n",
                         width,(int)tape,(unsigned long long)rec,(unsigned long long)tape_bytes,
                         (unsigned long long)kv,grouped,(int)opt_.vram_pool,(int)dense_run,
                         (unsigned long long)run_bytes,(unsigned long long)(att_floats*sizeof(float)));
            return true;
        }
    }
    return refuse("no complete 8/4/2 row state+KV reservation fits configured reserve/cap");
#endif
}

bool Nemochonk::hsd_wide8_capable() const noexcept {
    return hsd_dense_cap_==8 && hsd_batched_capable() && hsd_reserved_prefix_ && hsd_full_prefix_mask(8);
}

int Nemochonk::hsd_wide8_resident() const noexcept {
    const auto* pool=basinkv_cur();
    return opt_.hsd_wide8 && pool ? pool->resident_tokens() : 0;
}

int Nemochonk::hsd_begin_batch(int wanted) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)wanted;return 0;
#else
    if(!hsd_batched_capable() || !freeze_experts_ || hsd_batch_active_ || halves_ ||
       pos_<=0 || pos_!=draft_pos_ || ahead_pos_!=-1 || wanted<2) return 0;
    const bool wide=opt_.hsd_wide8;
    // The HSD storage is not part of any VMM loan. Retire preceding prompt
    // loans before opening a frozen transaction; never enter it mid-loan.
    if(wide && (carry_lent_ || carry_cut_ || stage_lent_ || stage_cut_ || lend_cut_ || !lent_maps_.empty())) {
        end_read();
        if(carry_lent_ || carry_cut_ || stage_lent_ || stage_cut_ || lend_cut_ || !lent_maps_.empty() ||
           !hsd_batched_capable() || pos_!=draft_pos_ || ahead_pos_!=-1)return 0;
    }
    auto& pool=*basinkv_cur();
    const auto& c=pool.config();
    const int open=(int)(pos_%c.block_size);
    const int max_rows=wide?hsd_dense_cap_:4;
    // No append in this interval may seal an accepted or speculative block.
    if(!open || c.max_seq_len-pos_<2) return 0;
    if(wide && (!hsd_reserved_prefix_ || !hsd_full_prefix_mask(wanted) ||
                (!hsd_dense_run_input_ && wanted!=2 && wanted!=4 && wanted!=8) ||
                pos_>=c.resident_tokens() || wanted>c.resident_tokens()-pos_))return 0;
    int rows=std::min({wanted,max_rows,opt_.window,(hsd_input_tape_?hsd_dense_cap_:snap_places_+1),c.block_size-open,
                      (int)std::min<int64_t>(c.max_seq_len-pos_,max_rows),(int)gqa_max_prompt_rows_});
    if(wide && (rows!=wanted || !hsd_full_prefix_mask(rows)))return 0;
    if(rows<2) return 0;
    pool.sync_host_state(st_);
    for(int layer=0;layer<c.n_layers;++layer) if(pool.seq_len(layer)!=pos_) return 0;
    // Window already cannot hit a block boundary or seal. In the *dense*
    // interval its lookahead never selects/gathers sparse blocks. Opt-in stores
    // only the contiguous mutable block, retaining every other prefix field.
    static const bool compact=nemo_cuda_opt_in("HYPERSTRATA_HSD_DENSE_CHECKPOINT");
    int32_t dense_block=compact && rows<=c.resident_tokens()-pos_ ?
        (int32_t)(pos_/c.block_size) : -1;
    const bool run=wide && hsd_dense_run_input_;
    size_t per=pool.decode_prefix_bytes(dense_block,run);
    if(!run && !per && dense_block>=0){dense_block=-1;per=pool.decode_prefix_bytes();}
    if(!per || c.n_layers<=0) return 0;
    constexpr size_t max_bytes=size_t{64}<<20;
    if(per>max_bytes/(size_t)c.n_layers) return 0;
    const size_t one=per*(size_t)c.n_layers;
    if(!run)rows=std::min(rows,1+(int)(max_bytes/one));
    if(wide) {
        // The entire compact image was reserved during loading. No lazy
        // checkpoint allocation, fewer actual rows or sparse state here.
        const int slots=hsd_dense_run_input_?1:rows-1;
        if(rows!=wanted || dense_block<0 || one>(hsd_reserved_prefix_bytes_/(size_t)slots))return 0;
        int current=-1;
        if(cudaGetDevice(&current)!=cudaSuccess || current!=c.device_id)return 0;
        hsd_batch_slots_=slots;hsd_batch_rows_=rows;hsd_prefix_bytes_=per;
        hsd_prefix_dense_block_=dense_block;
        hsd_prefix_.assign((size_t)c.n_layers*(size_t)hsd_batch_slots_,{});
        std::fill(hsd_tape_written_.begin(),hsd_tape_written_.end(),uint8_t{0});
        std::fill(hsd_dense_run_written_.begin(),hsd_dense_run_written_.end(),uint8_t{0});
        hsd_batch_active_=true;
        return rows;
    }
    size_t free_dev=0,total_dev=0;int current=-1;
    if(cudaGetDevice(&current)!=cudaSuccess || current!=c.device_id ||
       cudaMemGetInfo(&free_dev,&total_dev)!=cudaSuccess)return 0;
    const size_t reserve=(size_t)std::max({64,reserve_mib_,opt_.vram_reserve_mib})<<20;
    if(free_dev<reserve) {hsd_release_ordered();return 0;}
    // Reuse a single bounded D2D checkpoint allocation between rounds; growth
    // is allowed only before the draft/target touches canonical sequence state.
    while(rows>=2) {
        const size_t bytes=one*(size_t)(rows-1);
        if(bytes<=hsd_prefix_capacity_)break;
        if(bytes>free_dev-reserve) {
            // Previous round's scratch is not part of canonical state and its
            // contents are never needed now. Grow without retaining a second,
            // useless buffer when that alone would fence the wider verifier.
            if(hsd_prefix_capacity_ && bytes-(free_dev-reserve)<=hsd_prefix_capacity_) {
                hsd_prefix_dev_.reset();hsd_prefix_capacity_=0;
                if(cudaMemGetInfo(&free_dev,&total_dev)!=cudaSuccess || free_dev<reserve)return 0;
            }
            if(bytes>free_dev-reserve) {--rows;continue;}
        }
        void* ptr=nullptr;
        const auto err=cudaMalloc(&ptr,bytes);
        if(err==cudaErrorMemoryAllocation){(void)cudaGetLastError();--rows;continue;}
        ck(err,"HSD decode checkpoints");
        hsd_prefix_dev_=std::shared_ptr<void>(ptr,[device=c.device_id](void* p){
            // cudaFree synchronizes prior accesses to this ordinary allocation.
            int prev=device; (void)cudaGetDevice(&prev);(void)cudaSetDevice(device);
            (void)cudaFree(p);(void)cudaSetDevice(prev);
        });
        hsd_prefix_capacity_=bytes;
        break;
    }
    if(rows<2)return 0;
    hsd_batch_slots_=rows-1;hsd_batch_rows_=rows;hsd_prefix_bytes_=per;
    hsd_prefix_dense_block_=dense_block;
    hsd_prefix_.assign((size_t)c.n_layers*(size_t)hsd_batch_slots_,{});
    hsd_batch_active_=true;
    return rows;
#endif
}

void Nemochonk::hsd_save_prefix(int layer,int prefix) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if(layer<0 || prefix<0 || prefix>=hsd_batch_slots_)throw std::logic_error("HSD: invalid checkpoint slot");
    const auto at=hsd_prefix_slot(layer,prefix);
    const size_t capacity=hsd_reserved_prefix_?hsd_reserved_prefix_bytes_:hsd_prefix_capacity_;
    if(!hsd_checkpoint_base() || !hsd_prefix_bytes_ || at>=capacity/hsd_prefix_bytes_)
        throw std::logic_error("HSD: checkpoint exceeds actual storage");
    static const bool fused_copy=nemo_cuda_opt_in("HYPERSTRATA_HSD_FUSED_CHECKPOINT");
    const bool fused=fused_copy || hsd_dense_run_active();
    hsd_prefix_.at(at)=basinkv_cur()->save_decode_prefix(layer,
        hsd_checkpoint_base()+at*hsd_prefix_bytes_,hsd_prefix_bytes_,st_,fused,hsd_prefix_dense_block_,hsd_dense_run_active());
    if(fused)++stats_.hsd_fused_checkpoints;
    if(hsd_prefix_dense_block_>=0)++stats_.hsd_dense_checkpoints;
#else
    (void)layer;(void)prefix;
#endif
}
void Nemochonk::hsd_restore_prefix(int layer,int prefix) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if(layer<0 || prefix<0 || prefix>=hsd_batch_slots_)throw std::logic_error("HSD: invalid checkpoint slot");
    const auto at=hsd_prefix_slot(layer,prefix);
    const size_t capacity=hsd_reserved_prefix_?hsd_reserved_prefix_bytes_:hsd_prefix_capacity_;
    if(!hsd_checkpoint_base() || !hsd_prefix_bytes_ || at>=capacity/hsd_prefix_bytes_)
        throw std::logic_error("HSD: checkpoint exceeds actual storage");
    const auto saved=hsd_prefix_.at(at);
    if(saved.layer!=layer || saved.dense_block!=hsd_prefix_dense_block_ || saved.open_only!=hsd_dense_run_active())
        throw std::logic_error("HSD: missing or mismatched accepted prefix checkpoint");
    static const bool fused_copy=nemo_cuda_opt_in("HYPERSTRATA_HSD_FUSED_CHECKPOINT");
    const bool fused=fused_copy || hsd_dense_run_active();
    basinkv_cur()->restore_decode_prefix(saved,hsd_checkpoint_base()+at*hsd_prefix_bytes_,
                                        hsd_prefix_bytes_,st_,fused);
    if(fused)++stats_.hsd_fused_checkpoints;
    if(saved.dense_block>=0)++stats_.hsd_dense_checkpoints;
#else
    (void)layer;(void)prefix;
#endif
}

void Nemochonk::on_keep_truncate(int64_t new_pos,int kept,int win) {
    if(!hsd_batch_active_)return;
    // Engine's F32 GDP snapshots cover every possible accepted prefix, so
    // keep() never invokes a partial trunk replay. MTP rows remain canonical
    // and are filled by draft_rows() only after this accepted state is visible.
    if(win!=hsd_batch_rows_ || kept<1 || kept>=win || new_pos!=pos_+kept)
        throw std::logic_error("HSD: invalid grouped keep prefix");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if(hsd_dense_run_active()) {
        // Validate every layer's current transaction before restore. The
        // anchor preserves even bytes of discarded future rows, while replay
        // writes only accepted exact target K/V/Q inputs.
        for(int il=0;il<n_layer_;++il) {
            const int layer=blocks_[(size_t)il].basin_layer;
            if(layer>=0) {
                if(!hsd_dense_run_written_.at((size_t)layer) ||
                   hsd_prefix_.at(hsd_prefix_slot(layer,0)).seq_len!=pos_)
                    throw std::logic_error("HSD dense run: missing transaction input tape");
                (void)hsd_dense_run_view(layer);
            }
        }
        for(int il=0;il<n_layer_;++il) {
            const int layer=blocks_[(size_t)il].basin_layer;
            if(layer>=0) {
                const auto view=hsd_dense_run_view(layer);
                hsd_restore_prefix(layer,0);
                basinkv_cur()->append_dense_run_f32(layer,view.k,view.v,view.q,(int32_t)pos_,kept,st_);
                hsd_dense_run_replayed_rows_+=kept;
            }
        }
        return;
    }
#endif
    for(int il=0;il<n_layer_;++il) {
        const int layer=blocks_[(size_t)il].basin_layer;
        if(layer>=0) {
            if(hsd_prefix_.at(hsd_prefix_slot(layer,kept-1)).seq_len!=new_pos)
                throw std::logic_error("HSD: accepted checkpoint has wrong sequence position");
            hsd_restore_prefix(layer,kept-1);
        }
    }
}

int Nemochonk::hsd_ordered_propose(int32_t anchor,int count,int32_t* ids) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)anchor;(void)count;(void)ids;return 0;
#else
    const int proposal_cap=hsd_batch_active_ && opt_.hsd_wide8 && hsd_prefix_dense_block_>=0 ? 7 : 3;
    if(!hsd_ordered_capable() || !freeze_experts_ || !ids || count<1 || count>proposal_cap || pos_<0 ||
       pos_>opt_.max_context-count || draft_pos_!=pos_ || hsd_in_proposal_) return 0;
    auto& canonical=*basinkv_cur();
    const int layer=blocks_[(size_t)n_layer_].basin_layer;
    auto c=canonical.config();c.n_layers=1;
    canonical.sync_host_state(st_);
    if(canonical.seq_len(layer)!=pos_) return 0; // a restored conversation with a gap is never guessed over
    if(hsd_batch_active_) {
        // Fast proposal: the same open-block restriction permits restoring only
        // mutable draft-layer hot state. Avoid copying O(context) cold history.
        if(count!=hsd_batch_rows_-1)throw std::logic_error("HSD: proposal window mismatch");
        hsd_save_prefix(layer,0);
        struct AheadOff {int64_t& ahead;~AheadOff(){ahead=-1;}} clear_ahead{ahead_pos_};
        static const bool ids_only=nemo_cuda_opt_in("HYPERSTRATA_HSD_DRAFT_ID");
        int32_t from=anchor;
        for(int i=0;i<count;++i) {
            float prob=0;from=draft(from,i,(ids_only || hsd_dense_run_active())?nullptr:&prob);
            if(from<0 || from>=n_vocab_)throw std::logic_error("HSD: bad draft token");
            ids[i]=from;
        }
        hsd_restore_prefix(layer,0);
        return count;
    }
    if(!hsd_proposal_pool_) {
        // Conservative bounds apply before allocation. The user's reserve is not free proposal memory.
        constexpr uint64_t MiB=uint64_t{1}<<20;
        const auto fp=basinkv_estimate_footprint(c);
        const auto host=strata::core::available_host_bytes();
        size_t free_dev=0,total_dev=0;
        int current_device=-1;
        if(!host || cudaGetDevice(&current_device)!=cudaSuccess || current_device!=c.device_id ||
           cudaMemGetInfo(&free_dev,&total_dev)!=cudaSuccess) return 0;
        const uint64_t reserve=MiB*(uint64_t)std::max(64,reserve_mib_);
        const uint64_t host_floor=std::max<uint64_t>(host_min_free_bytes_,512*MiB);
        if(fp.host_pinned_bytes>256*MiB || fp.gpu_total_bytes>64*MiB || *host<host_floor ||
           fp.host_pinned_bytes>*host-host_floor || free_dev<reserve || fp.gpu_total_bytes>free_dev-reserve) return 0;
        auto shadow=std::make_unique<BasinKvPool>();shadow->init(c);hsd_proposal_pool_=std::move(shadow);
    }
    hsd_proposal_pool_->copy_selected_layer_from(canonical,layer,st_);
    // draft() advances ahead_pos_ at i=0. That row lives exclusively in shadow; forbid draft_rows()
    // from reusing it for the published sequence. The real target will compute its own head KV.
    struct DraftScope {bool& flag;int64_t& ahead;~DraftScope(){flag=false;ahead=-1;}} scope{hsd_in_proposal_,ahead_pos_};
    hsd_in_proposal_=true;
    int32_t from=anchor;
    for(int i=0;i<count;++i) {
        float prob=0.0f;from=draft(from,i,&prob);
        if(from<0 || from>=n_vocab_) throw std::logic_error("isolated Nemo MTP returned out-of-vocabulary ID");
        ids[i]=from;
    }
    return count;
#endif
}

void Nemochonk::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    rms_norm(x, fp(B.ffn_pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
    bool routed_latent = false;
    if (L.gate_inp.type == 0 && L.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
        B.latent_down.scale == 1.0f)
        routed_latent = nemochonk::decode_router_latent(L.gate_inp.p, B.latent_down.p, shortcut_, nullptr, dec_rl_lat_,
                                                        n_embd_, n_expert_, latent_, st_);
    if (!routed_latent) {
        lin(L.gate_inp, shortcut_, dec_rl_lat_, 1);
        lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1);
    }
    ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "draft router and latent");
    ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "draft moe ready");
    kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);

    attn_layer(B, n_layer_, 1, pos_ + i);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    tok_ = nullptr;
    moe_ffn(B, n_layer_, 1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

}  // namespace strata::poly
