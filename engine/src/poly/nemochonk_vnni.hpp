// Optional single-token MXFP4 path for Windows x64 CPUs with AVX-VNNI-INT8.
// Keep the original Q8_0 rounding, even/odd FMA chains, and expert sum order.
#pragma once
#include "cpu_experts.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && defined(_M_X64) && _MSC_VER >= 1938 && !defined(__clang__)
#include <intrin.h>
#define STRATA_NEMO_NATIVE_INT8 1
#define STRATA_NEMO_MSVC_INT8 1
#elif !defined(STRATA_NEMO_DOT_TEST) && defined(__x86_64__) && !defined(_MSC_VER) && \
    ((defined(__clang__) && __clang_major__>=18) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__>=14))
#include <cpuid.h>
#define STRATA_NEMO_NATIVE_INT8 1
#define STRATA_NEMO_TARGET_INT8 __attribute__((target("avx2,fma,f16c,avxvnniint8")))
#define STRATA_NEMO_GNU_INT8 1
#endif

#if defined(STRATA_NEMO_NATIVE_INT8) || defined(STRATA_NEMO_DOT_TEST)
#include <immintrin.h>
namespace strata::poly::nemo_cpu {
#if defined(STRATA_NEMO_NATIVE_INT8)
inline bool available() {
    static const bool ok = [] {
        if (!quant::caps().avx_vnni || !quant::caps().avx2 ||
            !quant::act_kernel(quant::Type::Q8_0,quant::Arith::Avx2)) return false;
#if defined(STRATA_NEMO_GNU_INT8)
        unsigned a,b,c,d;__cpuid_count(7,0,a,b,c,d);
        if(a<1)return false;
        __cpuid_count(7,1,a,b,c,d);return (d & (1u<<4))!=0;
#else
        int info[4];
        __cpuidex(info, 7, 0);if(info[0]<1)return false;
        __cpuidex(info, 7, 1);
        return (info[3] & (1 << 4)) != 0;
#endif
    }();
    return ok;
}
#endif
struct Scales {
    float x[256];
    Scales() {
        for (unsigned i = 0; i < 256; ++i) {
            uint32_t bits = i < 2 ? (0x00200000u << i) : (i - 1) << 23;
            std::memcpy(&x[i], &bits, sizeof(bits));
        }
    }
};
inline const Scales scales;

template<int K> struct alignas(64) Input {
    alignas(64) int8_t q[K];
    float d[K / 32];
    template<int Count> void pack(const float* src, int at, quant::ActQuantFn fn) {
        uint8_t tmp[Count / 32 * 34];
        fn(src, tmp, Count);
        for (int j = 0; j < Count / 32; ++j) {
            uint16_t scale;
            std::memcpy(&scale, tmp + 34*j, 2);
            d[at/32+j] = quant::fp16_to_fp32(scale);
            std::memcpy(q+at+32*j, tmp+34*j+2, 32);
        }
    }
};
#if defined(STRATA_NEMO_GNU_INT8)
#define STRATA_NEMO_TERM STRATA_NEMO_TARGET_INT8 __attribute__((always_inline)) inline
#define STRATA_NEMO_DOT STRATA_NEMO_TARGET_INT8 inline
#else
#define STRATA_NEMO_TERM __forceinline
#define STRATA_NEMO_DOT __forceinline
#endif
STRATA_NEMO_TERM __m256 term(const uint8_t* w, const int8_t* q, float d, __m256 acc) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i packed = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(w + 1)));
    const __m256i nibbles = _mm256_srlv_epi32(packed, _mm256_setr_epi32(0,0,0,0,4,4,4,4));
    const __m256i codes = _mm256_shuffle_epi8(lut, _mm256_and_si256(nibbles, _mm256_set1_epi8(15)));
    const __m256i sum = _mm256_dpbssd_epi32(_mm256_setzero_si256(), codes, _mm256_load_si256((const __m256i*)q));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(scales.x[*w] * d), acc);
}
template<int K> STRATA_NEMO_DOT float dot(const uint8_t* w, const Input<K>& a) {
    __m256 even = _mm256_setzero_ps(), odd = _mm256_setzero_ps();
    for (int i = 0; i < K / 32; i += 2) {
        even = term(w+17*i, a.q+32*i, a.d[i], even);
        odd = term(w+17*i+17, a.q+32*i+32, a.d[i+1], odd);
    }
    const __m256 s = _mm256_add_ps(even, odd);
    __m128 z = _mm_add_ps(_mm256_extractf128_ps(s, 1), _mm256_castps256_ps128(s));
    z = _mm_add_ps(z, _mm_movehl_ps(z,z));
    return _mm_cvtss_f32(_mm_add_ss(z,_mm_movehdup_ps(z)));
}
// Two adjacent weight rows share the *same* packed activation load and
// float block scale. Each output still has its own even/odd FMA chains and
// identical final reduction (including -128 signed-byte semantics). A row
// pair changes neither quantization nor the route accumulation order.
STRATA_NEMO_TERM __m256 pair_term(const uint8_t* w,__m256i q,float d,__m256 acc) {
    const __m256i lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i packed=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(w+1)));
    const __m256i nib=_mm256_srlv_epi32(packed,_mm256_setr_epi32(0,0,0,0,4,4,4,4));
    const __m256i code=_mm256_shuffle_epi8(lut,_mm256_and_si256(nib,_mm256_set1_epi8(15)));
    const __m256i sum=_mm256_dpbssd_epi32(_mm256_setzero_si256(),code,q);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum),_mm256_set1_ps(scales.x[*w]*d),acc);
}
STRATA_NEMO_TERM float pair_reduce(__m256 even,__m256 odd) {
    const __m256 s=_mm256_add_ps(even,odd);
    __m128 z=_mm_add_ps(_mm256_extractf128_ps(s,1),_mm256_castps256_ps128(s));
    z=_mm_add_ps(z,_mm_movehl_ps(z,z));
    return _mm_cvtss_f32(_mm_add_ss(z,_mm_movehdup_ps(z)));
}
template<int K> STRATA_NEMO_DOT void dot_pair(const uint8_t* w,const Input<K>& a,float& y0,float& y1) {
    constexpr int stride=K/32*17;
    __m256 e0=_mm256_setzero_ps(),o0=_mm256_setzero_ps(),e1=e0,o1=e0;
    for(int i=0;i<K/32;i+=2) {
        const __m256i q0=_mm256_load_si256((const __m256i*)(a.q+32*i));
        const float d0=a.d[i];
        e0=pair_term(w+17*i,q0,d0,e0);
        e1=pair_term(w+stride+17*i,q0,d0,e1);
        const __m256i q1=_mm256_load_si256((const __m256i*)(a.q+32*i+32));
        const float d1=a.d[i+1];
        o0=pair_term(w+17*i+17,q1,d1,o0);
        o1=pair_term(w+stride+17*i+17,q1,d1,o1);
    }
    y0=pair_reduce(e0,o0);y1=pair_reduce(e1,o1);
}
inline bool pair_rows_selected() noexcept {
    static const bool enabled=[] {
        const char* p=std::getenv("HYPERSTRATA_CPU_PAIR_ROWS");
        return p && std::strcmp(p,"1")==0;
    }();
    return enabled;
}
// Tune task size, not arithmetic: a work item always owns complete Q8_0 blocks
// on the up pass and all experts, in their original order, for each down row.
template<int tile, int down,bool Pair=false>
inline void decode_tiled(Workers& pool, const CpuExpert* experts, int count, const float* x, float* out) {
    constexpr int width = 768, hidden = 4096;
    static_assert(tile % 32 == 0 && hidden % tile == 0 && width % down == 0 && (!Pair || down%2==0));
    static const auto quantize = quant::act_kernel(quant::Type::Q8_0, quant::Arith::Avx2)->fn;
    Input<width> input;
    input.pack<width>(x,0,quantize);
    // Each tile owns whole quantization blocks. No per-expert barriers.
    alignas(64) Input<hidden> h[10];
    pool.run_independent(count * (hidden/tile), [&](int task) {
        const int e = task / (hidden/tile), first = (task % (hidden/tile))*tile;
        float z[tile];
        const uint8_t* w = experts[e].up + first * (width/32*17);
        if constexpr(Pair) {
            for(int r=0;r<tile;r+=2) {
                float a0,a1;dot_pair(w+r*(width/32*17),input,a0,a1);
                const float v0=a0>0.f?16.f*std::tanh(a0/16.f):0.f;
                const float v1=a1>0.f?16.f*std::tanh(a1/16.f):0.f;
                z[r]=v0*v0;z[r+1]=v1*v1;
            }
        } else for (int r = 0; r < tile; ++r) {
            const float s = dot(w + r * (width/32*17), input);
            const float v = s > 0.f ? 16.f * std::tanh(s/16.f) : 0.f;
            z[r] = v*v;
        }
        h[e].template pack<tile>(z,first,quantize);
    });
    pool.run_independent(width/down, [&](int task) {
        const int first = task*down;
        float sums[down]{};
        for (int e = 0; e < count; ++e) {
            const uint8_t* w = experts[e].down + first * (hidden/32*17);
            if constexpr(Pair) {
                for(int r=0;r<down;r+=2) {
                    float a0,a1;dot_pair(w+r*(hidden/32*17),h[e],a0,a1);
                    sums[r]+=experts[e].weight*a0;sums[r+1]+=experts[e].weight*a1;
                }
            } else for (int r = 0; r < down; ++r)
                sums[r] += experts[e].weight * dot(w + r*(hidden/32*17), h[e]);
        }
        std::memcpy(out+first, sums, sizeof(sums));
    });
}
// Experimental one-WORKERS-batch exact producer/consumer schedule. Each
// expert's down tiles become eligible only after its whole 4096-value
// activation is quantized. No task waits on an unclaimed up tile. Products are
// reduced in the very same route order after all workers are joined.
template<int tile,int down,bool Pair=false>
inline void decode_pipelined(Workers& pool,const CpuExpert* experts,int count,const float* x,float* out) {
    constexpr int width=768, hidden=4096, up_tiles=hidden/tile, down_tiles=width/down;
    static_assert(tile%32==0 && hidden%tile==0 && width%down==0 && (!Pair || down%2==0));
    if(count<0 || count>10) throw std::invalid_argument("Nemo pipeline route count");
    if(count==0) { std::fill_n(out,width,0.f); return; }
    static const auto quantize=quant::act_kernel(quant::Type::Q8_0,quant::Arith::Avx2)->fn;
    Input<width> input; input.pack<width>(x,0,quantize);
    alignas(64) Input<hidden> h[10];
    alignas(64) float partial[10][width];
    struct alignas(64) State {
        std::atomic<int> up_left{0}, down_next{0};
    };
    State expert_state[10];
    for(int e=0;e<count;++e) expert_state[e].up_left.store(up_tiles,std::memory_order_relaxed);
    alignas(64) std::atomic<int> up_next{0}, down_left{count*down_tiles};
    alignas(64) std::atomic<uint32_t> ready{0};
    std::atomic<bool> abort{false};
    const auto lane=[&](int) {
        try {
            while(!abort.load(std::memory_order_relaxed)) {
                if(down_left.load(std::memory_order_relaxed)==0) return;
                uint32_t mask=ready.load(std::memory_order_acquire);
                bool did=false;
                // Prefer available down work to keep a just-produced activation hot.
                for(int e=0;mask && e<count;++e) {
                    const uint32_t bit=uint32_t(1)<<e;
                    if(!(mask&bit)) continue;
                    mask&=~bit;
                    auto& next=expert_state[e].down_next;
                    int d=next.load(std::memory_order_relaxed);
                    while(d<down_tiles && !next.compare_exchange_weak(d,d+1,std::memory_order_relaxed)) {}
                    if(d>=down_tiles) continue;
                    if(d+1==down_tiles) ready.fetch_and(~bit,std::memory_order_relaxed);
                    down_left.fetch_sub(1,std::memory_order_relaxed);
                    const int first=d*down;
                    const uint8_t* w=experts[e].down+first*(hidden/32*17);
                    if constexpr(Pair) {
                        for(int r=0;r<down;r+=2)dot_pair(w+r*(hidden/32*17),h[e],partial[e][first+r],partial[e][first+r+1]);
                    } else for(int r=0;r<down;++r)
                        partial[e][first+r]=dot(w+r*(hidden/32*17),h[e]);
                    did=true; break;
                }
                if(did) continue;
                int u=up_next.load(std::memory_order_relaxed);
                while(u<count*up_tiles && !up_next.compare_exchange_weak(u,u+1,std::memory_order_relaxed)) {}
                if(u<count*up_tiles) {
                    const int e=u/up_tiles, first=(u%up_tiles)*tile;
                    float z[tile];
                    const uint8_t* w=experts[e].up+first*(width/32*17);
                    if constexpr(Pair) {
                        for(int r=0;r<tile;r+=2) {
                            float a0,a1;dot_pair(w+r*(width/32*17),input,a0,a1);
                            const float v0=a0>0.f?16.f*std::tanh(a0/16.f):0.f;
                            const float v1=a1>0.f?16.f*std::tanh(a1/16.f):0.f;
                            z[r]=v0*v0;z[r+1]=v1*v1;
                        }
                    } else for(int r=0;r<tile;++r) {
                        const float q=dot(w+r*(width/32*17),input);
                        const float v=q>0.f?16.f*std::tanh(q/16.f):0.f;
                        z[r]=v*v;
                    }
                    h[e].template pack<tile>(z,first,quantize);
                    // An RMW chain carries visibility of all disjoint h[e] writes
                    // to the last up task, then publishes them to consumers.
                    if(expert_state[e].up_left.fetch_sub(1,std::memory_order_acq_rel)==1)
                        ready.fetch_or(uint32_t(1)<<e,std::memory_order_release);
                    continue;
                }
                // Every up tile is already owned by a runnable lane. No lane
                // holds an up task while it waits here. Down always progresses
                // on the completing up lane (even on a nested serial pool).
                std::this_thread::yield();
            }
        } catch(...) {
            abort.store(true,std::memory_order_relaxed);
            throw;
        }
    };
    pool.run(std::min(pool.threads(),count*(up_tiles+down_tiles)),lane);
    for(int r=0;r<width;++r) {
        float sum=0.f;
        for(int e=0;e<count;++e) sum+=experts[e].weight*partial[e][r];
        out[r]=sum;
    }
}
enum class TileMode { Original, Medium, Wide, Pipeline };
inline TileMode tile_mode(const char* v) {
    if(v && std::strcmp(v,"pipeline64x8")==0) return TileMode::Pipeline;
    if (v && std::strcmp(v, "128x16") == 0) return TileMode::Medium;
    if (v && std::strcmp(v, "128x32") == 0) return TileMode::Wide;
    return TileMode::Original;
}
inline TileMode configured_tile_mode() {
    static const TileMode mode=tile_mode(std::getenv("STRATA_NEMO_CPU_TILES"));
    return mode;
}
inline bool pipeline_selected() { return configured_tile_mode()==TileMode::Pipeline; }
inline void decode(Workers& pool, const CpuExpert* experts, int count, const float* x, float* out) {
    const TileMode mode = configured_tile_mode();
    if(count<0 || count>10)throw std::invalid_argument("Nemo signed VNNI route count");
    if(pair_rows_selected()) {
        if(mode==TileMode::Pipeline)decode_pipelined<64,8,true>(pool,experts,count,x,out);
        else if(mode==TileMode::Medium)decode_tiled<128,16,true>(pool,experts,count,x,out);
        else if(mode==TileMode::Wide)decode_tiled<128,32,true>(pool,experts,count,x,out);
        else decode_tiled<64,8,true>(pool,experts,count,x,out);
    } else if(mode==TileMode::Pipeline) decode_pipelined<64,8>(pool,experts,count,x,out);
    else if (mode == TileMode::Medium) decode_tiled<128,16>(pool, experts, count, x, out);
    else if (mode == TileMode::Wide) decode_tiled<128,32>(pool, experts, count, x, out);
    else decode_tiled<64,8>(pool, experts, count, x, out);
}
} // namespace strata::poly::nemo_cpu
#endif
