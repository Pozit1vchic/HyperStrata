#pragma once
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <cstring>

namespace strata::kernels {
// Host-only telemetry. Native entry and CUDA launchers link into one executable.
// A scope borrows counters from one Engine on its own submission thread.
// An unscoped qualifier, an unrelated model and a graph record are not real GEN.
struct Mxfp4Activity { int64_t* words; int64_t* warp; int64_t* raw; int64_t* compact; int64_t* skipped_ctas; int64_t* tile96; int64_t* half_stage; int64_t* half_stage_ctas; };
inline thread_local Mxfp4Activity* mxfp4_activity = nullptr;
inline bool mxfp4_activity_enabled() {
    static const bool enabled=[] {
        for(const char* key : {"HYPERSTRATA_MXFP4_WORD_LOADS","HYPERSTRATA_MXFP4_WARP_UP","HYPER_MXFP4_RAW_STAGE","HYPER_MXFP4_COMPACT_GRID","HYPER_MXFP4_TILE96","HYPER_MXFP4_HALF_STAGE"}) {
            const char* v=std::getenv(key); if(v && std::strcmp(v,"1")==0) return true;
        }
        return false;
    }();
    return enabled;
}
class Mxfp4ActivityScope {
public:
    Mxfp4ActivityScope(bool eager, int64_t& words, int64_t& warp, int64_t& raw,int64_t& compact,int64_t& skipped_ctas,int64_t& tile96,int64_t& half_stage,int64_t& half_stage_ctas)
        : mine_{&words,&warp,&raw,&compact,&skipped_ctas,&tile96,&half_stage,&half_stage_ctas}, prev_(nullptr), active_(mxfp4_activity_enabled()) {
        if(active_){prev_=mxfp4_activity; mxfp4_activity=eager?&mine_:nullptr;}
    }
    ~Mxfp4ActivityScope(){if(active_)mxfp4_activity=prev_;}
    Mxfp4ActivityScope(const Mxfp4ActivityScope&)=delete;
    Mxfp4ActivityScope& operator=(const Mxfp4ActivityScope&)=delete;
private:
    Mxfp4Activity mine_; Mxfp4Activity* prev_; bool active_;
};
}
