// Copyright (c) HyperStrata contributors. SPDX-License-Identifier: MIT
// CPU-only planner/ABI regression; see the companion CUDA test for actual quant/GEMM parity.
#include "../../src/hyper/hgc/nemo_prompt_q8.hpp"
#include <climits>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
using namespace hyperstrata::hgc;
#define REQUIRE(c) do { if (!(c)) throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": "+#c); } while(0)

static Q8Facts eligible() {
    return {true,true,true,true,true,39,39,2048,768,10,10240,10240,11,2048,2048u*768*4};
}
static void guards() {
    auto base=eligible();
    REQUIRE(plan_q8(base).reuse()); REQUIRE(plan_q8(base).saved_quant_bytes == 72548352ull);
#define CHECK_ONE(field, v, r) { auto f=base; f.field=(v); REQUIRE(plan_q8(f).reason == Q8Reason::r); }
    CHECK_ONE(enabled,false,off); CHECK_ONE(single_prompt_read,false,phase); CHECK_ONE(grouped_pipeline,false,backend);
    CHECK_ONE(sm120,false,backend); CHECK_ONE(up_type,7,layout); CHECK_ONE(down_type,12,layout); CHECK_ONE(width,767,layout);
    CHECK_ONE(width,INT_MAX,layout); CHECK_ONE(tokens,INT_MAX,shape); CHECK_ONE(tokens,255,shape); CHECK_ONE(tokens,-1,shape);
    CHECK_ONE(resident_routes,-1,shape); CHECK_ONE(stream_routes,INT_MAX,shape); CHECK_ONE(max_used,0,shape);
    CHECK_ONE(max_used,257,shape); CHECK_ONE(chunks,0,shape); CHECK_ONE(chunks,1,cost); CHECK_ONE(chunks,INT_MAX,shape);
    CHECK_ONE(aligned_workspace,false,workspace); CHECK_ONE(max_prompt_rows,2047u,workspace);
    CHECK_ONE(scratch_bytes,2048u*768*5/4-1,workspace); CHECK_ONE(scratch_bytes,2048u*768*5/4,reuse);
#undef CHECK_ONE
    unsigned count=0;
    for (int n: {1,63,64,255,256,266,267,511,512,1023,2048,4096}) for (int fan: {0,1,2,3,7,10})
    for (int c:{0,1,2,40}) for (int cold:{0,1,2}) {
        auto f=base; f.tokens=n; f.max_prompt_rows=4096; f.scratch_bytes=4096u*768*4;
        f.resident_routes=n*fan*cold/2; f.stream_routes=n*fan-f.resident_routes; f.chunks=c;
        const bool ok=n>=256&&c>=2&&fan>=3&&uint64_t(fan-1)*n*(768*5+96)>=2u*1024*1024;
        REQUIRE(plan_q8(f).reuse()==ok); ++count;
    }
    std::printf("shape/cost grid %u cells, boundary guards passed\n",count);
}
static void layout() {
    // Opaque Q8 symbols/scales make misaddressed rows visible without treating host math as a GPU oracle.
    std::mt19937 rng(0x48515238); unsigned checks=0, caught=0;
    for (int n:{2,63,255,256,511,513,2048}) {
        constexpr int k=768,s=k/32*4;
        std::vector<uint8_t> all((size_t)n*(k+s));
        for(auto& x:all) x=(uint8_t)rng();
        for (int m:{1,n-1,n,n+1,2*n+3}) {
            std::vector<int32_t> ids(m); for (auto& i:ids) i=(int)(rng()%(unsigned)n); ids.back()=n-1;
            std::vector<uint8_t> old((size_t)m*(k+s));
            for(int j=0;j<m;++j) {
                std::memcpy(old.data()+(size_t)j*k, all.data()+(size_t)ids[j]*k,k);
                std::memcpy(old.data()+(size_t)m*k+(size_t)j*s, all.data()+(size_t)n*k+(size_t)ids[j]*s,s);
            }
            const auto v0=up_view({Q8Reason::cost},all.data(),n,old.data(),m,ids.data());
            const auto v1=up_view({Q8Reason::reuse},all.data(),n,old.data(),m,ids.data());
            REQUIRE(v0.from==nullptr && v1.from==ids.data());
            auto ptr=[](Q8View v,int j,bool scale){int i=v.from?v.from[j]:j;return (const uint8_t*)v.packed+
                (scale?size_t(v.plane_rows)*k+(size_t)i*s:(size_t)i*k);};
            for(int j=0;j<m;j++) { REQUIRE(!std::memcmp(ptr(v0,j,false),ptr(v1,j,false),k));
                REQUIRE(!std::memcmp(ptr(v0,j,true),ptr(v1,j,true),s)); ++checks; }
            // Deliberately use chunk length as scale-plane offset; constrain the read to allocated bytes.
            if(m<n) { auto bad=v1; bad.plane_rows=m; caught+=std::memcmp(ptr(bad,m-1,true),ptr(v0,m-1,true),s)!=0; }
        }
    }
    REQUIRE(caught==14); std::printf("%u mapped rows bitwise identical; %u/14 negative controls caught\n",checks,caught);
}
int main() { try { guards(); layout(); return 0; } catch(const std::exception& e){ std::fprintf(stderr,"%s\n",e.what());return 1; } }
