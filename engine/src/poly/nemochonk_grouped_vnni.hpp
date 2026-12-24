// Nemo cold-route MXFP4 tile sharing. No global ISA flags and no representation change.
#pragma once
#include "nemochonk_vnni.hpp"
#ifdef STRATA_NEMO_NATIVE_INT8
#include "strata/quant/dot.hpp"
#include <algorithm>
#include <functional>
#include <new>
#include <numeric>
#include <vector>

namespace strata::poly::nemo_cpu {
namespace grouped {
constexpr int W=768, H=4096, max_uses=4096;
struct Group { int idx[4]{}, k=0; bool plain_up=false,plain_down=false; };
struct Work {
    std::vector<Group> groups;
    std::vector<int> by, offsets, active, slots;
    std::vector<Input<W>> xq;
    std::vector<Input<H>> hq;
    std::vector<float> partial;
    std::vector<uint8_t> x_has_min, h_has_min_tiles;
};
// Reserve only the bounded logical extent, avoiding vector's resize growth on a large next chunk.
template<class T> inline void size_to(std::vector<T>& v,size_t n) {
    if(v.capacity()<n) v.reserve(n);
    v.resize(n);
}

template<bool Signed,int M,int K> STRATA_NEMO_TERM void add_block(
    const uint8_t* w, const Input<K>* const* inputs, int b, __m256 (&acc)[M]) {
    const __m256i lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i packed=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(w+1)));
    const __m256i nib=_mm256_srlv_epi32(packed,_mm256_setr_epi32(0,0,0,0,4,4,4,4));
    const __m256i code=_mm256_shuffle_epi8(lut,_mm256_and_si256(nib,_mm256_set1_epi8(15)));
    // A group shares one unpacked weight/scale across M independent activations.
    const __m256i c=Signed?code:_mm256_abs_epi8(code);
    const float d=scales.x[*w];
    for(int u=0;u<M;++u) {
        __m256i q=_mm256_load_si256((const __m256i*)(inputs[u]->q+32*b));
        if constexpr(!Signed) q=_mm256_sign_epi8(q,code); // stock PSIGNB has wrapping -128, not mathematical negation
        const __m256i p=_mm256_dpbssd_epi32(_mm256_setzero_si256(),c,q);
        acc[u]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(p),_mm256_set1_ps(d*inputs[u]->d[b]),acc[u]);
    }
}
template<bool Signed,int M,int K> STRATA_NEMO_DOT void row(const uint8_t* w,const Input<K>* const* a,float* y) {
    __m256 even[M],odd[M];
    for(int u=0;u<M;++u) {even[u]=_mm256_setzero_ps();odd[u]=_mm256_setzero_ps();}
    for(int b=0;b<K/32;b+=2) {
        add_block<Signed,M>(w+17*b,a,b,even);
        add_block<Signed,M>(w+17*b+17,a,b+1,odd);
    }
    for(int u=0;u<M;++u) {
        const __m256 s=_mm256_add_ps(even[u],odd[u]);
        __m128 v=_mm_add_ps(_mm256_extractf128_ps(s,1),_mm256_castps256_ps128(s));
        v=_mm_add_ps(v,_mm_movehl_ps(v,v));
        y[u]=_mm_cvtss_f32(_mm_add_ss(v,_mm_movehdup_ps(v)));
    }
}
template<bool Signed,int M,int Tile> inline void up(const Group& g, const CpuExpert* routes, Work& s, int first, quant::ActQuantFn fn) {
    const Input<W>* a[M];
    alignas(64) float z[M][Tile];
    for(int u=0;u<M;++u) a[u]=&s.xq[s.slots[routes[g.idx[u]].row]];
    const uint8_t* w=routes[g.idx[0]].up+(size_t)first*(W/32*17);
    for(int r=0;r<Tile;++r) {
        float y[M];
        row<Signed,M>(w+r*(W/32*17),a,y);
        for(int u=0;u<M;++u) {
            const float s0=y[u];
            const float v=s0>0.f?16.f*std::tanh(s0/16.f):0.f;
            z[u][r]=v*v;
        }
    }
    // Complete Q8_0 blocks belong to exactly this task; no hidden float matrix/barrier.
    for(int u=0;u<M;++u) s.hq[g.idx[u]].template pack<Tile>(z[u],first,fn);
}
template<bool Signed,int M,int Tile> inline void down(const Group& g, const CpuExpert* routes, Work& s, int first) {
    const Input<H>* a[M];
    for(int u=0;u<M;++u) a[u]=&s.hq[g.idx[u]];
    const uint8_t* w=routes[g.idx[0]].down+(size_t)first*(H/32*17);
    for(int r=0;r<Tile;++r) {
        float y[M];
        row<Signed,M>(w+r*(H/32*17),a,y);
        for(int u=0;u<M;++u) s.partial[(size_t)g.idx[u]*W+first+r]=y[u];
    }
}
// Signed DP and stock PSIGNB differ ONLY when q == -128 and the corresponding weight is negative.
// Check packed activations once, rather than doing abs/sign for every weight block in the typical case.
// Scan actual quantizer output (not a promise that finite floats always round to [-127,127]).
template<bool NativeSigned,int M,int T> inline void up_control(const Group& g,const CpuExpert* routes,Work& s,
                                                               int first,quant::ActQuantFn fn) {
    if constexpr(NativeSigned) up<true,M,T>(g,routes,s,first,fn);
    else {
        if(g.plain_up) up<true,M,T>(g,routes,s,first,fn);
        else up<false,M,T>(g,routes,s,first,fn);
        for(int i=0;i<M;++i) {
            const int j=g.idx[i];
            s.h_has_min_tiles[(size_t)j*(H/64)+first/64]=
                std::memchr(s.hq[j].q+first,0x80,T)!=nullptr;
        }
    }
}
template<bool NativeSigned,int M,int T> inline void down_control(const Group& g,const CpuExpert* routes,Work& s,int first) {
    if constexpr(NativeSigned) down<true,M,T>(g,routes,s,first);
    else if(g.plain_down) down<true,M,T>(g,routes,s,first);
    else down<false,M,T>(g,routes,s,first);
}
template<bool Signed,int UT,int DT> inline void dispatch(Workers& pool,Work& s,const CpuExpert* routes,quant::ActQuantFn fn) {
    const int ng=(int)s.groups.size();
    pool.run_hybrid_independent(ng*(H/UT),[&](int i){
        const Group& g=s.groups[i/(H/UT)]; const int first=(i%(H/UT))*UT;
        switch(g.k) {case 1:up_control<Signed,1,UT>(g,routes,s,first,fn);break;
                     case 2:up_control<Signed,2,UT>(g,routes,s,first,fn);break;
                     case 3:up_control<Signed,3,UT>(g,routes,s,first,fn);break;
                     default:up_control<Signed,4,UT>(g,routes,s,first,fn);break;}
    });
    if constexpr(!Signed) {
        for(auto& g:s.groups) {
            bool found=false;
            for(int i=0;i<g.k && !found;++i) {
                const uint8_t* f=s.h_has_min_tiles.data()+(size_t)g.idx[i]*(H/64);
                for(int t=0;t<H/64;t+=UT/64) if(f[t]) { found=true;break; }
            }
            g.plain_down=!found;
        }
    }
    pool.run_hybrid_independent(ng*(W/DT),[&](int i){
        const Group& g=s.groups[i/(W/DT)]; const int first=(i%(W/DT))*DT;
        switch(g.k) {case 1:down_control<Signed,1,DT>(g,routes,s,first);break;
                     case 2:down_control<Signed,2,DT>(g,routes,s,first);break;
                     case 3:down_control<Signed,3,DT>(g,routes,s,first);break;
                     default:down_control<Signed,4,DT>(g,routes,s,first);break;}
    });
}
// A complete microgroup can remain on one CPU when there are enough
// independent groups. Previously up and down tiles were dispatched in two
// global rounds: intermediate Q8_0 activations could migrate through L2/L3
// and the whole pool waited for the slowest P/E up task. Group-local execution
// puts complete groups (largest first) on dynamic workers; no task waits for
// another task and all groups still reduce in original route order below.
inline bool local_groups_requested() noexcept {
    static const bool enabled=[] {
        const char* p=std::getenv("HYPERSTRATA_CPU_GROUP_LOCAL");
        return p && std::strcmp(p,"1")==0;
    }();
    return enabled;
}
template<bool Signed,int M,int UT,int DT> inline void group_local(Group& g,const CpuExpert* routes,Work& s,
                                                                  quant::ActQuantFn fn) {
    for(int first=0;first<H;first+=UT) {
        if constexpr(Signed)up<true,M,UT>(g,routes,s,first,fn);
        else if(g.plain_up)up<true,M,UT>(g,routes,s,first,fn);
        else up<false,M,UT>(g,routes,s,first,fn);
    }
    if constexpr(!Signed) {
        bool found=false;
        // Scan actual completed quantized bytes once. This is equivalent to
        // OR-ing the previous per-tile flags; -128 remains the exact stock
        // PSIGNB wrapping fallback. No change in Q8_0 block rounding.
        for(int i=0;i<M && !found;++i)found=std::memchr(s.hq[g.idx[i]].q,0x80,H)!=nullptr;
        g.plain_down=!found;
    }
    for(int first=0;first<W;first+=DT)down_control<Signed,M,DT>(g,routes,s,first);
}
template<bool Signed,int UT,int DT> inline void dispatch_group_local(Workers& pool,Work& s,const CpuExpert* routes,
                                                                   quant::ActQuantFn fn) {
    pool.run((int)s.groups.size(),[&](int i){
        auto& g=s.groups[(size_t)i];
        switch(g.k) {case 1:group_local<Signed,1,UT,DT>(g,routes,s,fn);break;
                     case 2:group_local<Signed,2,UT,DT>(g,routes,s,fn);break;
                     case 3:group_local<Signed,3,UT,DT>(g,routes,s,fn);break;
                     default:group_local<Signed,4,UT,DT>(g,routes,s,fn);break;}
    });
}
inline bool native_stock_contract() {
    // AVX-512 has distinct optional x2/seed prepared contributions; do not silently replace those.
    if(quant::caps().avx512 || quant::default_arith()!=quant::Arith::Avx2) return false;
    const auto* k=quant::dot_kernel(quant::Type::MXFP4,quant::Arith::Avx2);
    return k && k->act==quant::Type::Q8_0 && (k->isa==quant::Isa::Avx2 || k->isa==quant::Isa::AvxVnni);
}
} // namespace grouped

// Return number of actual paired matrix passes, or 0 before output modification if not admitted.
// Caller confirms exact Nemo shape, both matrix types and opt-in. Safe to share pool; never borrow TLS on pool threads.
inline int try_grouped(Workers& pool,const CpuExpert* routes,int count,int rows,const float* x,float* out,bool signed_base,int* local_groups=nullptr) {
    using namespace grouped;
    if(local_groups)*local_groups=0;
    if(!routes||!x||!out||rows<2||rows>8192||count<2||count>max_uses||!available()||
       (!signed_base&&!native_stock_contract())) return 0;
    static thread_local Work tls;
    Work& s=tls;
    try {
        size_to(s.slots,rows);size_to(s.offsets,(size_t)rows+1);s.active.clear();
        int at=0;
        for(int r=0;r<rows;++r) {
            s.offsets[r]=at;
            while(at<count && routes[at].row==r) {
                const auto& e=routes[at++];
                if(!e.up||!e.down||e.gate!=e.up||e.up_scale!=1.f||e.tmac_gate||e.tmac_up||e.tmac_down) return 0;
            }
            if(at-s.offsets[r]>10) return 0;
            if(at!=s.offsets[r]) {s.slots[r]=(int)s.active.size(); s.active.push_back(r);}
        }
        s.offsets[rows]=at;
        if(at!=count||s.active.size()<2) return 0;
        size_to(s.by,count);std::iota(s.by.begin(),s.by.end(),0);
        const auto less=[](auto a,auto b){return std::less<const uint8_t*>{}(a,b);};
        std::sort(s.by.begin(),s.by.end(),[&](int a,int b){
            if(routes[a].up!=routes[b].up) return less(routes[a].up,routes[b].up);
            if(routes[a].down!=routes[b].down) return less(routes[a].down,routes[b].down);
            return a<b;
        });
        s.groups.clear();
        for(int idx:s.by) {
            if(s.groups.empty()||s.groups.back().k==4||
               routes[s.groups.back().idx[0]].up!=routes[idx].up||routes[s.groups.back().idx[0]].down!=routes[idx].down)
                s.groups.emplace_back();
            auto& g=s.groups.back();g.idx[g.k++]=idx;
        }
        const int ng=(int)s.groups.size();
        // Tiny verifier windows can still collapse per-token scheduling when expert sets are disjoint.
        // On larger batches demand >=12.5% fewer logical weight visits vs independent routes.
        if(rows>4 && count-ng<(count+7)/8) return 0;
        // Largest microgroups first to reduce long final tails on a heterogeneous P/E pool.
        std::sort(s.groups.begin(),s.groups.end(),[](const Group& a,const Group& b){return a.k>b.k;});
        // Long, many-group CPU prompts only. Keep the existing intra-group
        // tiled path for tiny verify/decode or too few groups to saturate the
        // actual worker pool. No new allocations in a worker callback.
        const bool local=local_groups_requested() && pool.threads()>1 && ng/pool.threads()>=2;
        size_to(s.xq,s.active.size());size_to(s.hq,count);size_to(s.partial,(size_t)count*W);
        const auto fn=quant::act_kernel(quant::Type::Q8_0,quant::Arith::Avx2)->fn;
        if(!signed_base) {
            size_to(s.x_has_min,s.active.size());
            if(!local)size_to(s.h_has_min_tiles,(size_t)count*(H/64));
        }
        const auto pack=[&](int i){
            s.xq[i].template pack<W>(x+(size_t)s.active[i]*W,0,fn);
            if(!signed_base) s.x_has_min[i]=std::memchr(s.xq[i].q,0x80,W)!=nullptr;
        };
        if(s.active.size()<=8) for(int i=0;i<(int)s.active.size();++i) pack(i); else pool.run((int)s.active.size(),pack);
        if(!signed_base) for(auto& g:s.groups) {
            bool found=false;
            for(int i=0;i<g.k;++i) found|=s.x_has_min[s.slots[routes[g.idx[i]].row]]!=0;
            g.plain_up=!found;
        }
        if(local) {
            // Same tile geometry as the ordinary many-group path; only owner
            // and up/down dispatch order change. Each output index disjoint.
            if(signed_base)dispatch_group_local<true,128,32>(pool,s,routes,fn);
            else dispatch_group_local<false,128,32>(pool,s,routes,fn);
        } else if(ng<pool.threads()) {
            if(signed_base) dispatch<true,64,16>(pool,s,routes,fn);else dispatch<false,64,16>(pool,s,routes,fn);
        } else {
            if(signed_base) dispatch<true,128,32>(pool,s,routes,fn);else dispatch<false,128,32>(pool,s,routes,fn);
        }
        const auto reduce=[&](int i) {
            const int r=i/(W/128),f=i%(W/128)*128;
            float acc[128]{};
            for(int j=s.offsets[r];j<s.offsets[r+1];++j) {
                const float* p=s.partial.data()+(size_t)j*W+f;
                for(int q=0;q<128;++q) acc[q]+=routes[j].weight*p[q];
            }
            std::memcpy(out+(size_t)r*W+f,acc,sizeof(acc));
        };
        if(rows<=4) for(int i=0;i<rows*(W/128);++i) reduce(i);
        else pool.run(rows*(W/128),reduce);
        if(local_groups && local)*local_groups=ng;
        return ng;
    } catch(const std::bad_alloc&) {
        // All dynamic allocations (including converting jobs to std::function) are on the caller before
        // their dispatch. Above jobs never allocate. No partial result is published to the GPU.
        return 0;
    }
}
// Process long routed prompts with bounded packed workspace rather than allocating H*entire prompt or
// refusing a normal 4k fresh prefill. Only descriptors are rebased, never weight tensors.
// A non-admitted first tile returns the whole call to its original path; after a first success,
// non-admitted tails use the original generic kernel locally. Scalar/legacy-signed decode is not partitioned.
struct GroupedResult { int uses=0, passes=0, local_groups=0, local_uses=0; };
inline GroupedResult run_grouped_bounded(Workers& pool,const CpuExpert* routes,int count,int rows,
                                          const float* x,float* out,bool signed_base) {
    using namespace grouped;
    if(count<=max_uses) {
        int local=0;
        const int passes=try_grouped(pool,routes,count,rows,x,out,signed_base,&local);
        return {passes?count:0,passes,local,local?count:0};
    }
    if(!routes||!x||!out||rows<2||rows>8192||count>10*rows||signed_base||!available()||!native_stock_contract())
        return {};
    constexpr int win=384; // <= 3840 descriptors per window (10 routed experts/row)
    int last=-1, per_row=0;
    for(int i=0;i<count;++i) {
        const int r=routes[i].row;
        if(r<last||r<0||r>=rows) return {};
        if(r!=last) {last=r;per_row=0;}
        if(++per_row>10) return {};
    }
    static thread_local std::vector<CpuExpert> local;
    try { if(local.capacity()<10*win) local.reserve(10*win); } catch(const std::bad_alloc&) { return {}; }
    GroupedResult total;
    int at=0;
    for(int r0=0;r0<rows;r0+=win) {
        const int nr=std::min(win,rows-r0), begin=at;
        while(at<count && routes[at].row<r0+nr) ++at;
        const int nroutes=at-begin;
        const float* src=x+(size_t)r0*W;float* dst=out+(size_t)r0*W;
        if(!nroutes) {
            if(total.passes) std::fill_n(dst,(size_t)nr*W,0.f);
            continue;
        }
        local.assign(routes+begin,routes+at);
        for(auto& e:local) e.row-=r0;
        int local_groups=0;
        const int passes=try_grouped(pool,local.data(),nroutes,nr,src,dst,false,&local_groups);
        if(passes) {
            if(!total.passes && r0) std::fill_n(out,(size_t)r0*W,0.f); // only empty windows could precede it
            total.uses+=nroutes; total.passes+=passes;
            if(local_groups){total.local_groups+=local_groups;total.local_uses+=nroutes;}
            continue;
        }
        if(!total.passes) return {};
        constexpr int mx=(int)quant::Type::MXFP4;
        cpu_experts(pool,local.data(),nroutes,nr,mx,mx,mx,W,H,src,16.f,false,dst,
                    nullptr,nullptr,nullptr,0.f,0.f,true);
    }
    return total;
}
} // namespace strata::poly::nemo_cpu
#endif
