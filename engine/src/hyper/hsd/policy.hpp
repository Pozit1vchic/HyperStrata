#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

// Parenthesize calls to std::min/std::max; WinSDK min/max macros can outlive external include order.
namespace hyperstrata::hsd {
enum class Arm : unsigned { scalar, mtp, block_draft, lookup, tree, count };
inline const char* label(Arm a) {
    constexpr const char* names[] = {"scalar","token_draft","block_draft","lookup","tree"};
    return unsigned(a)<unsigned(Arm::count)?names[unsigned(a)]:"invalid";
}
enum class Fence { none, scalar, unqualified, boundary, calibration, no_room, disabled };
inline const char* label(Fence f) {
    constexpr const char* names[]={"candidate","scalar-only","unqualified","sparse-boundary","scalar-control","no-room","no-benefit"};
    return names[unsigned(f)];
}
struct Stat {
    uint64_t rounds=0, usable=0, steps=0, offered=0, accepted=0, rejected_rounds=0, excluded=0;
    double ms=0, usable_ms=0, usable_steps=0;
    // Warm up at width 2. Compare aggregate throughput, not the mean of round-wise ratios.
    int width=2, bad_blocks=0;
    uint64_t accepted_block=0,offered_block=0,steps_block=0; double ms_block=0;
    bool parked=false;
};
struct Decision { int cap; Fence reason; };
class Policy {
    std::array<Stat,unsigned(Arm::count)> a{};
    uint64_t ticks=0;
    // The first scalar sample can include one-time page faults; a single outlier
    // must not bless a draft strategy for thousands of subsequent tokens.
    std::array<double,9> control{};
    unsigned controls=0, next_control=0;
    bool local_control_;
    // Cost-only parking can be repriced once in long, explicitly enabled batched MTP requests.
    // Backend admission / OOM / sparse-budget parks never enter this state machine.
    bool reprobe_enabled_, hard_park_=false, retry_used_=false, retry_active_=false;
    uint64_t scalar_at_park_=0, retry_until_=0;
    double parked_price_=0., parked_control_=0.;
    // Separate bounded width experiment. A width-2 cost failure does not prove
    // that a wider verification fails to amortize target weight traffic.
    bool width_probe_enabled_, width_probe_pending_=false, width_probe_active_=false;
    bool width_probe_used_=false, width_four_seen_=false, width_probe_promoted_=false;
    uint64_t width_probe_until_=0, width_probe_attempts_=0, width_probe_comparable_=0;
    uint64_t width_probe_accepted_=0, width_probe_steps_=0;
    double width_probe_ms_=0.;
    // Separate load-admitted HSD8 policy. Only exact width classes 2/4/8
    // have independent measured prices; blocked or reduced rows are never
    // added to the price of a larger request. Bounded one-time exploration.
    struct Width {
        uint64_t attempts=0, comparable=0, steps=0;
        double ms=0., price=0.;
        int state=0, bad=0; // 0 unmeasured, 1 qualified here, -1 parked
        // Dense-run only: retain *cost-based* parked evidence; hard admission
        // failures are never retried. Two bounded reprices per request.
        uint64_t parked_control_rows=0,retry_until=0;
        double parked_control_ms=0.;
        bool cost_parked=false,retried=false;
    };
    static constexpr std::array<int,7> wide_sizes_{2,3,4,5,6,7,8};
    std::array<Width,7> wide_{};
    bool wide8_enabled_=false,dense_run_enabled_=false;
    int wide_retries_left_=2;
    uint64_t wide_until_=0;
    int wide_selected_=1;
    int wide_index(int n) const noexcept {
        return n>=2 && n<=8 ? n-2 : -1;
    }
    void wide_refresh_park() noexcept {
        a[unsigned(Arm::mtp)].parked=std::all_of(wide_.begin(),wide_.end(),[](const Width& w){return w.state<0;});
    }
    Decision decide_wide(int maxcap,int64_t pos,int sparse_resident,bool ordered,bool neural,bool block,bool lookup,bool tree) {
        wide_selected_=1;
        if(!ordered || !neural || block || lookup || tree || sparse_resident<1)
            return {1,Fence::unqualified};
        // Explicitly no speculative progress at a seal or outside the dense
        // open block. Correctness does not depend on host-cache placement.
        if(pos%16==0 || pos>=sparse_resident-1)return {1,Fence::boundary};
        maxcap=(std::min)({maxcap,int(16-pos%16),int((std::min)(int64_t(8),int64_t(sparse_resident)-pos))});
        if(maxcap<2)return {1,Fence::boundary};
        if(stat(Arm::scalar).usable<6 || ticks%32==0)return {1,Fence::calibration};
        if(!wide_until_)wide_until_=ticks+64;
        for(auto& w:wide_)if(w.state==0 && (ticks>=(w.retry_until?w.retry_until:wide_until_) || w.attempts>=8)) {
            w.state=-1;w.cost_parked=false;
        }
        // A materially slower local scalar regime may make a measured MTP
        // class profitable again. No unmeasured or admission-failed class is
        // reopened. Re-price at most two classes, once each, after 32 fresh
        // comparable scalar steps; retain old full four-round evidence gate.
        if(dense_run_enabled_ && !hard_park_ && wide_retries_left_>0) {
            const double control_now=scalar_control_ms();
            for(int i=(int)wide_.size()-1;i>=0;--i) {
                auto& w=wide_[(size_t)i];
                if(wide_sizes_[(size_t)i]>maxcap || w.state!=-1 || !w.cost_parked || w.retried ||
                   stat(Arm::scalar).usable-w.parked_control_rows<32 || !(w.price>0.) ||
                   control_now<=1.15*w.parked_control_ms || control_now<=1.05*w.price)continue;
                w.state=0;w.retried=true;w.cost_parked=false;w.attempts=w.comparable=w.steps=0;
                w.ms=0.;w.bad=0;w.retry_until=ticks+32;--wide_retries_left_;break;
            }
        }
        wide_refresh_park();
        if(stat(Arm::mtp).parked)return {1,Fence::disabled};
        int selected=-1;
        // Discover the widest actually legal row class first, not an
        // indefinite retry at width two that prevents wider amortization.
        // Preserve the established power-of-two priority; smaller exact
        // classes fill legal block ends rather than wasting scalar steps.
        for(int i=(int)wide_.size()-1;i>=0;--i)if(wide_[i].state==0 && wide_sizes_[i]<=maxcap &&
                                                (wide_sizes_[i]==2 || wide_sizes_[i]==4 || wide_sizes_[i]==8)) {
            selected=i;break;
        }
        if(selected<0 && dense_run_enabled_ && maxcap!=2 && maxcap!=4 && maxcap!=8) {
            // Measure the exact boundary-fitting width, not an amortized
            // estimate from a larger, partially admitted batch.
            const int i=wide_index(maxcap);
            if(i>=0 && wide_[i].state==0)selected=i;
        }
        if(selected<0) {
            for(int i=0;i<(int)wide_.size();++i)if(wide_[i].state==1 && wide_sizes_[i]<=maxcap &&
                (selected<0 || wide_[i].price<wide_[selected].price))selected=i;
        }
        if(selected<0)return {1,Fence::boundary};
        wide_selected_=wide_sizes_[selected];
        a[unsigned(Arm::mtp)].width=wide_selected_;
        return {wide_selected_,Fence::none};
    }
    void observe_wide(Arm arm,int offered,int committed,double elapsed_ms,bool comparable,int requested) {
        const int i=wide_index(requested);
        if(i<0 || requested!=wide_selected_)return;
        auto& w=wide_[i];
        ++w.attempts;
        if(arm!=Arm::mtp || offered+1!=requested) {
            // A legal full-width admission failure is not cost evidence. A
            // rejected class stops, other independently measured widths may run.
            w.state=-1;w.cost_parked=false;wide_refresh_park();return;
        }
        if(comparable) {
            ++w.comparable; w.steps+=committed; w.ms+=elapsed_ms;
            if(w.comparable==4) {
                w.price=w.ms/double(w.steps);
                const double ratio=scalar_control_ms()/w.price;
                if(w.state==0)w.state=(ratio>1.05 && w.steps>w.comparable)?1:-1;
                else {
                    w.bad=ratio<=1.02?w.bad+1:0;
                    if(w.bad>=2)w.state=-1;
                }
                if(w.state<0) {
                    w.cost_parked=true;w.parked_control_rows=stat(Arm::scalar).usable;
                    w.parked_control_ms=scalar_control_ms();
                }
                w.comparable=w.steps=0;w.ms=0.;
            }
        }
        if(w.state==0 && w.attempts>=8){w.state=-1;w.cost_parked=false;}
        wide_refresh_park();
    }
public:
    explicit Policy(bool local_control=true,bool cost_reprobe=false,bool width_probe=false,bool wide8=false,bool dense_run=false)
        : local_control_(local_control),reprobe_enabled_(cost_reprobe && local_control && !wide8),
          width_probe_enabled_(width_probe && local_control && !cost_reprobe && !wide8),
          wide8_enabled_(wide8 && local_control),dense_run_enabled_(wide8_enabled_ && dense_run) {
        if(!dense_run_enabled_)for(size_t i=0;i<wide_.size();++i)
            if(wide_sizes_[i]!=2 && wide_sizes_[i]!=4 && wide_sizes_[i]!=8)wide_[i].state=-1;
    }
    int wide_reprices() const noexcept {return 2-wide_retries_left_;}
    double scalar_control_ms() const {
        const auto& b=stat(Arm::scalar);
        if (!local_control_) return b.usable_steps ? b.usable_ms/b.usable_steps : 0.;
        const std::size_t count=(std::min)(std::size_t(controls),control.size());
        if (!count) return 0.;
        auto samples=control;
        // Bound the iterator range statically; unopened entries sort after valid positive samples.
        for(std::size_t i=count;i<samples.size();++i) samples[i]=std::numeric_limits<double>::infinity();
        std::sort(samples.begin(),samples.end());
        return (samples[(count-1)/2]+samples[count/2])*0.5;
    }
    const Stat& stat(Arm t) const {return a[unsigned(t)];}
    void park_token_draft() {
        hard_park_=true; retry_active_=false; width_probe_pending_=width_probe_active_=false;
        for(auto& w:wide_)w.state=-1;
        a[unsigned(Arm::mtp)].parked=true;
    }
    bool mtp_reprobe_active() const { return retry_active_; }
    bool mtp_width_probe_active() const { return width_probe_active_; }
    bool mtp_width_probe_promoted() const { return width_probe_promoted_; }
    int limit(Arm t,int ceiling) const {
        const auto& s=stat(t);
        return (s.parked || ceiling<2) ? 1 : (std::min)(s.width,ceiling);
    }
    // This controller does NOT activate a model/lookup/verification path disabled by the engine.
    // Qualification is per request; scores from a different model/context profile do not leak.
    Decision decide(int native_cap, int64_t pos, int64_t ctx, int64_t tokens_left,
                    int sparse_resident, bool eligible, bool neural, bool block, bool lookup, bool tree, bool ordered=false) {
        ++ticks;
        if(retry_active_ && ticks>=retry_until_) {
            retry_active_=false; a[unsigned(Arm::mtp)].parked=true;
        }
        if(width_probe_pending_ && ticks>=width_probe_until_) width_probe_pending_=false;
        if(width_probe_active_ && (ticks>=width_probe_until_ || width_probe_attempts_>=8)) {
            width_probe_active_=false; a[unsigned(Arm::mtp)].parked=true;
        }
        if(!eligible) return {1,Fence::unqualified};
        if(native_cap<2) return {1,Fence::scalar};
        if(pos<0 || ctx<=pos || tokens_left<1) return {1,Fence::no_room};
        // Do not straddle the hot/dense boundary. Subtractions are guarded and remaining nonnegative.
        int maxcap=static_cast<int>(std::min<int64_t>({native_cap,ctx-pos,tokens_left}));
        if(wide8_enabled_)return decide_wide((std::min)(maxcap,8),pos,sparse_resident,ordered,neural,block,lookup,tree);
        // A separately guarded ordered path can cross the dense/sparse boundary:
        // either every target is scalar, or the backend has admitted an eager same-open-block
        // sequence and checkpoints its actual sparse policy after each target prefix.
        // This policy alone does not qualify grouped target arithmetic.
        if(ordered) {
            if(!neural || block || lookup || tree || sparse_resident<1) return {1,Fence::unqualified};
            maxcap=(std::min)(maxcap,4);
        }
        if(sparse_resident>0 && !ordered) {
            if(pos>=sparse_resident-1) return {1,Fence::boundary};
            maxcap=static_cast<int>(std::min<int64_t>(maxcap,int64_t(sparse_resident)-pos));
        }
        if(maxcap<2) return {1,Fence::no_room};
        // Enabled only for the explicit batched candidate (its native admission pins
        // block_size==16). At these positions a >=2 row batch is mathematically
        // impossible; do not charge a harmless boundary to the eight resource fences.
        if((reprobe_enabled_ || width_probe_enabled_) && ordered && (pos%16==0 || pos%16==15))
            return {1,Fence::boundary};
        if(width_probe_enabled_ && ordered) maxcap=(std::min)(maxcap,16-int(pos%16));
        if(stat(Arm::scalar).usable<6 || ticks%32==0) return {1,Fence::calibration};
        if(width_probe_enabled_ && ordered && !hard_park_ && width_probe_pending_ &&
           !width_probe_used_ && maxcap==4 && ctx-pos>=64 && tokens_left>=64) {
            // Do not blend widths: make one width-4 attempt sequence only where
            // all four rows fit the backend's same-open-block geometry.
            auto& mtp=a[unsigned(Arm::mtp)];
            mtp.parked=false; mtp.width=4;
            width_probe_pending_=false; width_probe_used_=width_probe_active_=true;
            width_probe_until_=ticks+16;
        }
        if(width_probe_active_ && maxcap<4) return {1,Fence::boundary};
        if(reprobe_enabled_ && ordered && neural && !block && !lookup && !tree &&
           !hard_park_ && !retry_used_ && ticks%11==1 && stat(Arm::mtp).parked && parked_price_>0. &&
           stat(Arm::scalar).usable-scalar_at_park_>=256 && ctx-pos>=64 && tokens_left>=64) {
            // At least 256 fresh scalar controls; a durable upward shift must cover BOTH
            // the old batched price and a 15% change in the scalar control itself.
            const double now=scalar_control_ms();
            if(now>1.10*parked_price_ && now>1.15*parked_control_) {
                auto& mtp=a[unsigned(Arm::mtp)];
                mtp.parked=false; mtp.width=2; mtp.bad_blocks=1;
                retry_used_=true; retry_active_=true; retry_until_=ticks+16;
            }
        }
        int cap=1;
        if(neural) cap=(std::max)(cap,limit(block?Arm::block_draft:Arm::mtp,maxcap));
        if(lookup) cap=(std::max)(cap,limit(Arm::lookup,maxcap));
        // A non-linear tree requires at least 3 nodes; it cannot start from a 2-row hard cap.
        if(tree&&neural&&limit(block?Arm::block_draft:Arm::mtp,maxcap)>1&&!stat(Arm::tree).parked) cap=(std::max)(cap,(std::min)(maxcap,(std::max)(3,stat(Arm::tree).width)));
        return {cap,cap==1?Fence::disabled:Fence::none};
    }
    // A conservative tie-break ONLY when both sources actually have a candidate here.
    // Every 16th decision leaves the incumbent planner alone (no permanent cross-arm lock-in).
    bool prefer(Arm x,Arm y) const {
        const auto& a=stat(x);const auto& b=stat(y);
        if(ticks%16==0 || x==y || a.parked || b.parked || a.usable<8 || b.usable<8) return false;
        return (a.usable_steps/a.usable_ms) > 1.08*(b.usable_steps/b.usable_ms);
    }
    bool can_tree(int rows) const {return !stat(Arm::tree).parked && rows>=3 && rows<=(std::max)(3,stat(Arm::tree).width);}
    // committed includes the already emitted anchor that got fed to the target, not a fabricated bonus.
    // False for EOS truncation, replay/warm-up, invalid timings. Cold expert transfers are real costs.
    void observe(Arm arm,int offered,int accepted,int committed,double elapsed_ms,
                 bool comparable,bool genuine_rejection,int ceiling,int requested=0) {
        if(unsigned(arm)>=unsigned(Arm::count)||offered<0||accepted<0||accepted>offered||
           committed<1||committed>accepted+1||!std::isfinite(elapsed_ms)||elapsed_ms<=0.) return;
        auto& s=a[unsigned(arm)];++s.rounds;s.steps+=committed;s.offered+=offered;s.accepted+=accepted;
        s.rejected_rounds+=genuine_rejection?1u:0u;s.ms+=elapsed_ms;
        if(wide8_enabled_ && requested>1)observe_wide(arm,offered,committed,elapsed_ms,comparable,requested);
        if(arm==Arm::mtp && width_probe_enabled_) {
            if(offered==3)width_four_seen_=true;
            if(width_probe_active_) {
                ++width_probe_attempts_;
                if(offered!=3) {
                    // The backend admitted a smaller width despite our price
                    // experiment. Its cost cannot qualify a width-4 candidate.
                    width_probe_active_=false; s.parked=true;
                }
            }
        }
        if(!comparable) {++s.excluded;return;}
        ++s.usable;s.usable_ms+=elapsed_ms;s.usable_steps+=committed;
        if(arm==Arm::scalar) {
            if(local_control_) {
                control[next_control]=elapsed_ms/committed;
                next_control=(next_control+1)%unsigned(control.size());
                controls=(std::min)(controls+1,unsigned(control.size()));
            }
            return;
        }
        if(wide8_enabled_)return;
        if(arm==Arm::mtp && width_probe_active_) {
            ++width_probe_comparable_; width_probe_accepted_+=accepted;
            width_probe_steps_+=committed; width_probe_ms_+=elapsed_ms;
            if(width_probe_comparable_==4) {
                width_probe_active_=false;
                const double ratio=double(width_probe_steps_)*scalar_control_ms()/width_probe_ms_;
                // Four comparable width-4 rounds only; a borderline win or weak
                // acceptance returns to scalar, never bypasses the normal guard.
                width_probe_promoted_=ratio>1.05 && width_probe_accepted_>=8;
                s.parked=!width_probe_promoted_;s.width=4;s.bad_blocks=0;
            }
            return;
        }
        // No subsequent MTP cost block should be seeded by a truncated width
        // from the experiment: the request has already returned to scalar.
        if(arm==Arm::mtp && width_probe_used_ && !width_probe_promoted_ && s.parked)return;
        s.accepted_block+=accepted;s.offered_block+=offered;s.steps_block+=committed;s.ms_block+=elapsed_ms;
        if(s.usable%4 || !stat(Arm::scalar).usable) return;
        const auto& b=stat(Arm::scalar);
        // Keep legacy arithmetic exact for old HSD1 replays (including ULPs at a threshold).
        const double ratio=local_control_ ? double(s.steps_block)*scalar_control_ms()/s.ms_block :
            (double(s.steps_block)*b.usable_ms)/(s.ms_block*b.usable_steps);
        const double acceptance=s.offered_block?double(s.accepted_block)/double(s.offered_block):0.;
        // Two independent four-round blocks at <= baseline + 2% noise margin: stop this arm for this request.
        s.bad_blocks=ratio<=1.02?s.bad_blocks+1:0;
        if(s.bad_blocks>=2) s.parked=true;
        if(arm==Arm::mtp && width_probe_enabled_ && !hard_park_ && s.parked &&
           !width_probe_used_ && !width_four_seen_ && ceiling>=4 && s.width==2 &&
           s.offered_block==4 && acceptance>=.75) {
            // Optimistic conditional stand estimate allows for target reuse,
            // but charges no imaginary benefit. If even such a wider round
            // cannot plausibly pay, don't spend the exploratory work.
            const double p=acceptance;
            const double optimistic_rows=1.+p+p*p+p*p*p;
            if(s.ms_block/4. < optimistic_rows*scalar_control_ms()) {
                width_probe_pending_=true;width_probe_until_=ticks+32;
            }
        }
        if(arm==Arm::mtp && reprobe_enabled_) {
            if(retry_active_) {
                // A borderline/noisy reprice is NOT permission to keep spending. Four
                // comparable rounds must earn a margin; the ordinary cost guard stays live.
                retry_active_=false;
                if(ratio<=1.05 || acceptance<.60) s.parked=true;
            } else if(s.parked && !retry_used_ && !hard_park_ && acceptance>=.50) {
                scalar_at_park_=b.usable;
                parked_price_=s.ms_block/double(s.steps_block);
                parked_control_=scalar_control_ms();
            }
        }
        const int hi=(std::max)(2,ceiling);
        if(ratio>1.05 && acceptance>=.70) s.width=(std::min)(hi,s.width+1);
        else if(ratio<=1.02 || acceptance<.45) s.width=(std::max)(2,s.width-1);
        s.accepted_block=s.offered_block=s.steps_block=0;s.ms_block=0;
    }
};
}
