// SPDX-License-Identifier: MIT
// Per-engine native CUDA graph lease for the position-independent GDP conv/QK island.
// Capture is on a private stream; only a successfully launched exec is allowed to modify live state.
#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace hyperstrata::hgc {
struct GdpKey {
    using P = const void*;
    // Q, K, V inputs; conv state, weights; Q,K,V result pointers; actual launch stream.
    std::array<P,9> addresses{};
    // pack rows, heads, D, V, R, horizontal norm policy, configured snapshot stride (snapshots themselves are forbidden).
    std::array<size_t,7> shape{};
    bool operator==(const GdpKey& b) const noexcept { return addresses==b.addresses && shape==b.shape; }
};
class GdpCudaCache final {
    struct Slot { GdpKey key{}; cudaGraphExec_t exec=nullptr; bool observed=false, refused=false; };
    static constexpr int max_layers=64; // hard upper bound: two small executable instances per real GDP layer
    std::array<Slot, 2*max_layers> slots_{};
    cudaStream_t capture_=nullptr;
    uint64_t builds_=0, hits_=0, warms_=0, declined_=0;
    int device_;
    bool trace_;
    static void check(cudaError_t s,const char* where){
        if(s!=cudaSuccess) throw std::runtime_error(std::string("HyperStrata GDP graph ")+where+": "+cudaGetErrorString(s));
    }
    static bool recoverable(cudaError_t e) noexcept {
        return e==cudaErrorMemoryAllocation || e==cudaErrorNotSupported || e==cudaErrorStreamCaptureUnsupported ||
               e==cudaErrorStreamCaptureInvalidated;
    }
    static void clear_if_same(cudaError_t e) noexcept {
        if(cudaPeekAtLastError()==e) (void)cudaGetLastError();
    }
    bool decline(Slot& z,const char* why,cudaError_t e=cudaSuccess) noexcept {
        z.refused=true; ++declined_;
        if(e!=cudaSuccess)clear_if_same(e);
        if(trace_) std::fprintf(stderr,"hyperstrata hgc gdp_graph decline=%s error=%d\n",why,(int)e);
        return false;
    }
    static void destroy_graph(cudaGraph_t g) noexcept {if(g)(void)cudaGraphDestroy(g);}
public:
    explicit GdpCudaCache(int device,bool trace):device_(device),trace_(trace){}
    GdpCudaCache(const GdpCudaCache&)=delete;
    GdpCudaCache& operator=(const GdpCudaCache&)=delete;
    ~GdpCudaCache(){
        // This cache is single-card only. The parent can be destroyed on another host thread/device.
        int prev=-1;
        if(cudaGetDevice(&prev)!=cudaSuccess)return;
        if(prev!=device_ && cudaSetDevice(device_)!=cudaSuccess)return;
        for(auto& z:slots_)if(z.exec)(void)cudaGraphExecDestroy(z.exec);
        if(capture_)(void)cudaStreamDestroy(capture_);
        if(trace_)std::fprintf(stderr,"hyperstrata hgc gdp_graph summary builds=%llu replays=%llu warmup=%llu declined=%llu\n",
            (unsigned long long)builds_,(unsigned long long)hits_,(unsigned long long)warms_,(unsigned long long)declined_);
        if(prev!=device_)(void)cudaSetDevice(prev);
    }
    // Return true only if this invocation's kernels have been enqueued on live. A late launch error is
    // propagated rather than replayed eagerly: the convolution updates persistent state in place.
    template<class Emit> bool run(int il,int n,const GdpKey& key,cudaStream_t live,size_t reserve,Emit&& emit){
        if(il<0 || il>=max_layers || !live || !(n==1 || (n>=64 && n<=4096 && (n&(n-1))==0)))return false;
        // Never evict or update leases while an outer graph is being built.
        // The native caller normally excludes this, but the stream state is the
        // authority. The outer capture must receive this island's ordinary ops.
        cudaStreamCaptureStatus status;
        check(cudaStreamIsCapturing(live,&status),"query outer capture");
        if(status==cudaStreamCaptureStatusInvalidated)
            check(cudaErrorStreamCaptureInvalidated,"outer capture invalidated");
        if(status!=cudaStreamCaptureStatusNone)return false;
        Slot& z=slots_[size_t(il)*2+(n!=1)];
        if(!z.observed || !(z.key==key)){
            if(z.exec){check(cudaGraphExecDestroy(z.exec),"evict");z.exec=nullptr;}
            z.key=key; z.observed=true; z.refused=false; ++warms_; return false; // first observation always eager
        }
        if(z.refused)return false;
        if(z.exec){
            check(cudaGraphLaunch(z.exec,live),"replay");++hits_;return true;
        }
        // Do not reclaim any expert, resize KV, or alter the active WDDM budget. Capture is optional.
        size_t free_b=0,total_b=0;
        check(cudaMemGetInfo(&free_b,&total_b),"read free VRAM");
        constexpr size_t margin=size_t(64)<<20;
        if(free_b<=reserve || free_b-reserve<margin)return decline(z,"headroom");
        if(!capture_){
            const auto v=cudaStreamCreateWithFlags(&capture_,cudaStreamNonBlocking);
            if(recoverable(v))return decline(z,"capture_stream",v);
            check(v,"create capture stream");
        }
        const auto begin=cudaStreamBeginCapture(capture_,cudaStreamCaptureModeThreadLocal);
        if(recoverable(begin))return decline(z,"capture_begin",begin);
        check(begin,"begin");
        cudaGraph_t graph=nullptr;
        try {emit(capture_);} catch(...) {
            (void)cudaStreamEndCapture(capture_,&graph);
            destroy_graph(graph);
            // EndCapture can fail when *any* emitter exception invalidated
            // capture, not just when capture itself ran out of resources.
            // The producer's original failure is authoritative: do not run it
            // eagerly or turn an independent model fault into a cache miss.
            throw;
        }
        const auto end=cudaStreamEndCapture(capture_,&graph);
        if(end!=cudaSuccess){destroy_graph(graph);if(recoverable(end))return decline(z,"capture_end",end);check(end,"end");}
        if(!graph)throw std::runtime_error("HyperStrata GDP graph capture returned no graph");
        cudaGraphExec_t exec=nullptr;
        const auto made=cudaGraphInstantiateWithFlags(&exec,graph,0);
        destroy_graph(graph);
        if(made!=cudaSuccess){
            if(exec)(void)cudaGraphExecDestroy(exec);
            if(recoverable(made))return decline(z,"instantiate",made);
            check(made,"instantiate");
        }
        if(!exec)throw std::runtime_error("HyperStrata GDP graph instantiate returned no exec");
        // Graph metadata/instantiation is charged to the driver, not to the engine arena. Query
        // after instantiation as well; do not retain this instance if the requested reserve fell away.
        const auto refreshed=cudaMemGetInfo(&free_b,&total_b);
        if(refreshed!=cudaSuccess || free_b<reserve){
            (void)cudaGraphExecDestroy(exec);
            if(refreshed!=cudaSuccess)check(refreshed,"recheck free VRAM");
            return decline(z,"post_instantiate_headroom");
        }
        z.exec=exec; ++builds_;
        if(trace_)std::fprintf(stderr,"hyperstrata hgc gdp_graph capture il=%d n=%d fused_qk=%zu\n",il,n,key.shape[5]);
        check(cudaGraphLaunch(z.exec,live),"first launch");return true;
    }
};
} // namespace hyperstrata::hgc
