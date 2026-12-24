// src/poly/nemochonk.hpp - Mistral 5 Nano (NemoChonk 95B-A7B; llama.cpp architecture "nemochonk").
//
// Text and pictures, single-card implementation for NemoChonk GGUFs (MXFP4_MOE experts and other GGUF quantizations).
//   * 40 blocks: 32 Gated DeltaProduct mixers, 8 full-MQA attention layers, 28 MoE FFNs and 4 dense FFNs;
//   * three-stream wide residual with per-layer read/write/mix weights;
//   * latent (768-wide) ungated quantized MoE experts with shortcut routing and one shared expert;
//   * DSA-style top-2048 token-position indexer for the attention layers.
#pragma once

#include "cpu_experts.hpp"
#include "basinkv.hpp"
#include "../hyper/hgc/nemo_prefill_wave.hpp"
#include "engine.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace hyperstrata::hgc { class GdpCudaCache; }

namespace strata::poly {

class Nemochonk final : public Engine {
public:
    ~Nemochonk() override;
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    bool prepare_save_rows(int64_t end) override;
    bool hsd_ordered_capable() const noexcept override;
    int hsd_ordered_propose(int32_t anchor,int count,int32_t* ids) override;
    void hsd_release_ordered() noexcept override;
    bool hsd_batched_capable() const noexcept override;
    bool hsd_wide8_capable() const noexcept override;
    int hsd_wide8_resident() const noexcept override;
    size_t hsd_wide8_checkpoint_bytes() const noexcept override { return hsd_reserved_prefix_bytes_; }
    size_t hsd_wide8_recurrent_bytes() const noexcept override { return opt_.hsd_wide8 ? snap_alloc_bytes_ : 0; }
    // Called exactly once after BasinKV allocation, before expert cache sizing.
    bool reserve_hsd_dense_state();
    int hsd_dense_cap() const noexcept override { return hsd_dense_cap_; }
    size_t hsd_tape_bytes() const noexcept override { return hsd_input_tape_bytes_; }
    int64_t hsd_tape_rows() const noexcept override { return hsd_tape_written_rows_; }
    int64_t hsd_tape_replayed_rows() const noexcept override { return hsd_tape_replay_rows_; }
    bool hsd_fast_pick(const float* logits,int cols,int rows,Likeliest* out,bool draft);
    int64_t hsd_fast_verify_picks() const noexcept override {return hsd_fast_verify_picks_;}
    int64_t hsd_fast_draft_picks() const noexcept override {return hsd_fast_draft_picks_;}
    size_t hsd_dense_attn_scratch_bytes() const noexcept override { return hsd_dense_attn_partial_floats_*sizeof(float); }
    size_t hsd_dense_run_bytes() const noexcept override { return hsd_dense_run_bytes_; }
    int64_t hsd_dense_run_rows() const noexcept override { return hsd_dense_run_rows_; }
    int64_t hsd_dense_run_replayed_rows() const noexcept override { return hsd_dense_run_replayed_rows_; }
    int64_t hsd_dense_attn_rows() const noexcept override { return hsd_dense_attn_rows_; }
    bool hsd_recurrent_tape_active() const noexcept { return hsd_batch_active_ && hsd_input_tape_; }
    bool hsd_full_prefix_mask(int rows) const noexcept {
        return rows>=2 && rows<=hsd_dense_cap_ && (hsd_input_tape_ ||
            (snap_places_>=rows-1 && snap_tokens(rows)==((1u<<(rows-1))-1u)));
    }
    void hsd_save_recurrent_base();
    void hsd_restore_recurrent_tape(int accepted);
    int hsd_begin_batch(int rows) override;
    bool hsd_batch_is_open() const noexcept { return hsd_batch_active_; }
    void hsd_end_batch() noexcept override { hsd_batch_active_=false; }

    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void on_loaded() override;
    void on_drop_recordings() override { gdp_graph_cache_.reset(); stage_phys_.clear(); stage_layer_=-1; }
    void on_reset() override;
    void on_eval_abort() override { gdp_graph_cache_.reset(); stage_phys_.clear(); stage_layer_=-1; }
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    void on_keep_truncate(int64_t new_pos,int kept,int win) override;
    void alloc_caches() override;
    void assign_scratch() override;
    bool scratch_layouts() const override;
    size_t residual_stage_capacity_floats(bool tiered) const noexcept override;
    float* borrow_prompt_residual_stage(size_t floats, bool tiered) override;
    void release_prompt_residual_stage() noexcept override;
    int widest() const override;
    int streams() const override { return 3; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override { (void) il, (void) n, (void) ids, (void) w; return false; }
    void moe_shared(const Layer& L, int il, int n) override { (void) L, (void) il, (void) n; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override { (void) src, (void) pos; }
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;
    void on_zero_draft_gap(int64_t from, int64_t to) override;
    bool custom_moe_in_head() const override { return true; }

private:
    enum class Mixer { kNone = 0, kGdp, kAttn };
    enum class Ffn { kNone = 0, kDense, kMoe };

    struct Block {
        Mixer mixer = Mixer::kNone;
        Ffn ffn = Ffn::kNone;
        // Three-stream wide-residual weights (host copies stay on the device as F32).
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read, ffn_pre_exp_norm;

        // GDP mixer
        Dev wq, wk, wv, wg, wo, conv1d, alpha, beta, ssm_a, ssm_dt, ssm_norm;
        float* conv_state = nullptr;   ///< 3 * gdp_channels in state_
        float* gdp_state = nullptr;    ///< heads * v_dim * dim in state_
        size_t state_off = 0;          ///< floats from state_
        size_t state_len = 0;          ///< conv_state + gdp_state floats

        // Full attention + indexer
        Dev wq_a, wk_a, wv_a, wo_a;
        Dev idx_k, idx_q_norm, idx_q_norm_b, idx_q_b, idx_k_norm, idx_k_norm_b, idx_proj;
        int basin_layer = -1;
        uint16_t* k_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* v_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* idx_keys = nullptr;  ///< [max_context, 128] fp16

        // Dense FFN
        Dev ffn_up, ffn_down;

        // MoE layer extras (router/shared/expert pointers live in Layer)
        Dev latent_down, latent_up, routed_norm;
        std::vector<float> probs_b;    ///< ffn_gate_inp bias in score/logit space
    };

    void gdp_layer(Block& B, int il, int n);
    void attn_layer(Block& B, int il, int n, int64_t pos);
    void attn_store_only(Block& B, int n, int64_t pos);
    void attn_basinkv(Block& B, int il, int n, int64_t pos);
    void attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out);
    bool basinkv_on() const { return opt_.basinkv; }
    BasinKvPool* basinkv_of(int seq) const noexcept {
        return (seq >= 0 && (size_t) seq < basinkvs_.size()) ? basinkvs_[(size_t) seq].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() const noexcept { return basinkv_of(bound()); }
    void dense_ffn(const Block& B, int il, int n);
    void issue_prompt_router(const Layer& L, int n, float* host);
    struct EarlyDecodeJob {
        int layer=0, token=-1, nc=0;
        int32_t cid[64]; float cw[64];
        std::atomic<int> ready{0}; // 0 pending, 1 descriptors published, -1 preparation failed
        bool pipelined=false, paired=false;
        double cpu_ms=0.;
        std::function<void()> fn;
    };
    void moe_ffn(const Block& B, int il, int n, bool early_router = false, bool early_pair = false,
                 EarlyDecodeJob* early = nullptr);
    int plan_scalar_routes(const Layer& L,int il,int token,int32_t* cid,float* cw,bool account);
    void cold_scalar_products(const Layer& L,bool fast_cpu,bool telemetry,bool& pipeline,bool& paired,double& elapsed);
    void run_early_decode(EarlyDecodeJob& job);
    std::unique_ptr<EarlyDecodeJob> early_dec_;
    int latent_dim() const { return latent_; }
    bool gqa_layer_ok(const Layer& L) const;
    bool prompt_pinned_eligible(int il, int rows) const;

    Dev hc_head_read_;
    std::vector<Block> blocks_;
    std::vector<Mixer> mixer_of_;
    std::vector<Ffn> ffn_of_;
    std::vector<int> kv_of_;
    std::vector<int> ff_of_;
    std::vector<int> exp_ff_of_;

    int n_head_attn_ = 0, n_kv_attn_ = 0, head_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    float idx_norm_eps_ = 1e-6f;
    int gdp_heads_ = 0, gdp_dim_ = 0, gdp_v_dim_ = 0, gdp_r_ = 3, gdp_channels_ = 0;
    int latent_ = 768, n_ff_dense_ = 12288, n_ff_expert_ = 4096;
    float w_scale_ = 3.16f;
    bool w_norm_ = true, router_bias_on_logits_ = false;
    bool has_attn_ = false;
    size_t rec_n_calc_ = 0;
    int n_gdp_ = 0, n_attn_ = 0;
    int score_rows_ = 1;

    // device scratch
    float* hc_cur_ = nullptr;
    float* shortcut_ = nullptr;
    float* tmp_embd_ = nullptr;
    float *gdp_q_ = nullptr, *gdp_k_ = nullptr, *gdp_v_ = nullptr, *gdp_gate_ = nullptr, *gdp_alpha_ = nullptr,
          *gdp_beta_ = nullptr, *gdp_o_ = nullptr, *gdp_out_ = nullptr, *gdp_conv_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *idx_k_ = nullptr, *idx_q_ = nullptr,
          *idx_w_ = nullptr, *score_ = nullptr;
    float* att_part_ = nullptr;   ///< split-K decode attention partials: heads * 32 * (head_dim + 2) floats
    int32_t* sel_ = nullptr;
    float *latent_in_ = nullptr, *latent_out_ = nullptr, *hid_ = nullptr, *expert_out_ = nullptr;
    float* dec_rl_lat_ = nullptr;   ///< decode: router logits | latent input, contiguous for one D2H copy
    void *xq_lat_ = nullptr, *xq_hid_ = nullptr, *xq_short_ = nullptr;
    bool decode_wrote_hc3_ = false;
    // Decode's batched cached experts and CPU output staging (n == 1).
    float *dec_hid_ = nullptr, *dec_out_ = nullptr, *lat_cpu_dev_ = nullptr;
    void* dec_hid_q8_ = nullptr;
    void* moe_ev_ = nullptr;
    void* prompt_lat_ev_ = nullptr;  // optional CUDA prefill only; independent of streamed expert events
    float *h_dec_log_ = nullptr, *h_dec_lat_ = nullptr, *h_dec_cpu_ = nullptr;   // pinned (hmalloc)
    std::vector<int32_t> dec_ids_;
    std::vector<float> dec_w_, dec_tmp_;
    std::vector<CpuExpert> dec_cpu_;

    // Prompt MoE: VRAM-resident experts run through gemm_iq_i8_grouped in chunks while the CPU runs the rest.
    static constexpr int kGpuRouteChunk = 512;
    struct PromptGroup {
        int e;
        int start;
        int count;
    };
    struct PromptChunk {
        uintptr_t base;
        int rows, mats, max_rows;
        bool streamed;
        size_t wire_at;
        hyperstrata::hgc::PromptWire wire;
        hyperstrata::hgc::TileBand tiles;
        bool sum_continues=false, sum_finishes=true;
    };
    struct StageTag { int layer=-1, expert=-1; const uint8_t* src=nullptr; size_t bytes=0; };
    std::vector<StageTag> stage_phys_; // actual persistent buffer bytes; separate from placement/LRU decisions
    std::vector<int32_t> fresh_route_ids_;
    std::vector<float> fresh_route_weights_;
    std::vector<float> g_ch_weights_; // host-only per-chunk temporary; never copied to the card
    std::vector<int> s_stage_pending_; // reuses capacity across layers; -2 means primed, not yet joined
    // Opt-in source of *CPU* products only. CUDA never leaves the calling thread.
    std::unique_ptr<Aside> dec_cpu_job_;
    bool gqa_inited_ = false, gqa_on_ = false;
    size_t gqa_max_prompt_rows_ = 0;
    void *gqa_xq_in_ = nullptr, *gqa_xq_hid_ = nullptr;
    float *gqa_hid_ = nullptr, *gqa_delta_ = nullptr, *gqa_cpu_dev_ = nullptr;
    int32_t* gqa_loan_seen_=nullptr; // tail of CPU-merge scratch, one word per token
    size_t gqa_cpu_dev_bytes_ = 0;   // capacity of the transient CPU-merge workspace, reborrowable on st_
    std::shared_ptr<hyperstrata::hgc::GdpCudaCache> gdp_graph_cache_; // optional, one cache per engine/device
    bool hgc_sm120_ = false;         // HGC opt-in is gated to the target family (CC 12.0); not a throughput claim
    uint8_t *gqa_desc_ = nullptr, *gqa_desc_h_ = nullptr;   // device descriptor block and its pinned copy
    size_t gqa_off_bounds_ = 0, gqa_off_at_up_ = 0, gqa_off_at_down_ = 0, gqa_off_tok_ = 0, gqa_off_w_ = 0,
           gqa_off_tok_off_ = 0, gqa_off_pos_idx_ = 0, gqa_off_pos_w_ = 0;
    size_t gqa_desc_chunk_bytes_ = 0, gqa_desc_bytes_ = 0, gqa_max_chunks_ = 0;
    float *h_prompt_in_ = nullptr, *h_prompt_out_ = nullptr;   // pinned prompt input/output staging
    std::vector<CpuExpert> prompt_ce_;
    std::vector<int32_t> gqa_sparse_latent_map_; // original row -> compact CPU row, persistent host bookkeeping
    std::vector<int> g_counts_, g_off_, g_cursor_, g_tok_count_, g_tok_cursor_, g_ch_exp_, g_ch_cnt_;
    std::vector<int32_t> g_all_exp_, g_all_tok_, g_grouped_tok_, g_all_w_;   // g_all_w_ bits of float
    std::vector<float> g_all_wf_, g_grouped_w_;
    std::vector<PromptGroup> g_groups_;
    std::vector<PromptChunk> g_chunks_;
    // Streamed cold experts: a device ring of expert slots filled asynchronously from host RAM while the CPU
    // computes the low-use experts; the card runs the streamed experts through the same grouped int8 GEMM.
    void* gqa_stage_ = nullptr;
    void* gqa_copy_st_ = nullptr;
    size_t gqa_stage_slots_ = 0, gqa_slot_stride_ = 0;
    // The logical LRU remains full-size. Only physical descriptors for the
    // streamed products are remapped while the tail contains residual rows.
    size_t gqa_loan_physical_slots_ = 0;
    void* gqa_loan_done_ev_ = nullptr;
    uint64_t gqa_loan_epoch_ = 0;
    std::vector<StageTag> gqa_loan_tags_;
    std::vector<uint64_t> gqa_loan_age_;
    int stage_layer_ = -1, stage_epoch_ = 0;
    std::vector<int> stage_slot_exp_, stage_slot_epoch_;
    bool stream_on_ = true;
    int stream_min_uses_ = 12;
    std::vector<int> s_counts_, s_off_, s_cursor_, s_slot_, s_cpu_counts_;
    std::vector<int32_t> s_all_exp_, s_all_tok_, s_grouped_tok_;
    std::vector<float> s_all_wf_, s_grouped_w_;
    std::vector<PromptGroup> s_groups_;
    bool caches_ready_ = false;

    // BasinKV (opt_.basinkv): replaces flat FP16 K/V/idx caches with hot VRAM slab + compressed host pool.
    std::unique_ptr<BasinKvPool> hsd_proposal_pool_;
    bool hsd_in_proposal_ = false;
    bool hsd_batch_active_ = false;
    int hsd_batch_rows_ = 0, hsd_batch_slots_ = 0;
    size_t hsd_prefix_bytes_ = 0, hsd_prefix_capacity_ = 0;
    int32_t hsd_prefix_dense_block_ = -1; ///< per-admitted window; -1 retains complete sparse checkpoint
    std::shared_ptr<void> hsd_prefix_dev_; // released at request exit after stream-ordered use
    // Engine::dmalloc owns this load-lifetime allocation; every trial borrows
    // it without a fresh cudaMalloc or a reduction in the configured reserve.
    uint8_t* hsd_reserved_prefix_=nullptr;
    size_t hsd_reserved_prefix_bytes_=0;
    uint8_t* hsd_checkpoint_base() const noexcept {
        return hsd_reserved_prefix_ ? hsd_reserved_prefix_ : static_cast<uint8_t*>(hsd_prefix_dev_.get());
    }
    int hsd_dense_cap_=0;
    float* hsd_input_tape_=nullptr; // borrowed from the same atomic load allocation as snap_/KV
    size_t hsd_input_tape_bytes_=0, hsd_tape_layer_stride_=0;
    int64_t hsd_tape_written_rows_=0,hsd_tape_replay_rows_=0;
    std::vector<int> hsd_tape_layer_slot_;
    std::vector<uint8_t> hsd_tape_written_;
    // Per layer, prefix rows of conv snapshots then q,k,v,alpha,beta inputs.
    struct HsdInputTapeView { float *conv,*q,*k,*v,*alpha,*beta; size_t conv_stride; };
    HsdInputTapeView hsd_input_tape_view(int layer) const;
    size_t hsd_input_layout(int rows,size_t* layer_stride=nullptr) const noexcept;
    // Single pre-window KV image plus exact raw inputs; no per-prefix hot
    // checkpoint copies in dense-run. These are load-lifetime reservations.
    float* hsd_dense_run_input_=nullptr;
    float* hsd_dense_attn_partial_=nullptr;
    void* hsd_fast_pick_scratch_=nullptr;
    size_t hsd_fast_pick_scratch_bytes_=0;
    int64_t hsd_fast_verify_picks_=0,hsd_fast_draft_picks_=0;
    size_t hsd_dense_run_bytes_=0,hsd_dense_run_stride_=0,hsd_dense_attn_partial_floats_=0;
    int64_t hsd_dense_run_rows_=0,hsd_dense_run_replayed_rows_=0,hsd_dense_attn_rows_=0;
    std::vector<uint8_t> hsd_dense_run_written_;
    struct HsdDenseRunView {float *k,*v,*q;};
    HsdDenseRunView hsd_dense_run_view(int layer) const;
    bool hsd_dense_run_active() const noexcept {return hsd_batch_active_ && hsd_dense_run_input_ && hsd_prefix_dense_block_>=0;}
    std::vector<BasinKvPool::DecodePrefix> hsd_prefix_;
    size_t hsd_prefix_slot(int layer,int prefix) const {
        return (size_t)layer*(size_t)hsd_batch_slots_+(size_t)prefix;
    }
    void hsd_save_prefix(int layer,int prefix);
    void hsd_restore_prefix(int layer,int prefix);
    std::shared_ptr<BasinKvBlockStore> basin_store_;
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    float *part_out_ = nullptr, *part_ml_ = nullptr, *awork_ = nullptr, *basin_score_ = nullptr;
    size_t basin_score_floats_ = 0;
    int basin_stage_rows_ = 2048, basin_chunk_ = 256;
};

}  // namespace strata::poly
