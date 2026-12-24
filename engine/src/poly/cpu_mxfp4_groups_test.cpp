// CPU-only MXFP4 grouped path / full MoE test. Link cpu_experts.cpp + strata_quant and Threads.
// Linux: STRATA_FORCE_ISA=avx2 STRATA_POLY_MXFP4_GROUPS=1 ./mx_groups_test --bench
// Compare with STRATA_POLY_MXFP4_GROUPS=0 in a separate process (flags are read once).
// On an AVX512 build use the forced ISA only for this qualification, never to set production CPU defaults.
// Synthetic source data. Median time is one CPU MoE call; not a model or GPU benchmark.
#include "cpu_experts.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata;
using namespace strata::poly;
static std::mt19937 rng(4885221);
static void same(float a,float b) {
    if(std::bit_cast<uint32_t>(a)!=std::bit_cast<uint32_t>(b)) {
        std::fprintf(stderr,"mismatch: %a != %a\n",a,b);
        std::exit(1);
    }
}
int main(int argc,char** argv) {
    const bool bench=argc>1 && std::strcmp(argv[1],"--bench")==0;
    const int th=argc>2?std::atoi(argv[2]):4, nrows=argc>3?std::atoi(argv[3]):64;
    const int ne=argc>4?std::atoi(argv[4]):16;
    if((argc>1 && !bench) || th<1 || th>64 || nrows<1 || nrows>1024 || ne<3 || ne>256 || argc>5) {
        std::fputs("usage: mx_groups_test [--bench [threads [rows [distinct_experts]]]]\n",stderr);return 2;
    }
    if(!quant::isa_ok(quant::Isa::Avx2)) return 77;
    const auto type=quant::Type::MXFP4;
    const auto* single=quant::dot_kernel(type,quant::Arith::Avx2);
    const auto groups=cpu_dot_rows(type,quant::Arith::Avx2);
    const auto scaled=cpu_dot_rows_scales(type,quant::Arith::Avx2);
    if(!single) return 1;
    const char* req=std::getenv("STRATA_POLY_MXFP4_GROUPS");
    if(req && std::strcmp(req,"1")==0 && (!groups || !scaled)) return 1;
    std::printf("one=%s, groups=%s, scaled=%s\n",single->name,groups?"on":"off",scaled?"on":"off");
    constexpr int maxm=17;
    {
        // Raw Q8_0 can contain -128 (the project's float quantizer emits at most ±127).
        // PSIGNB leaves -(-128) at -128. Preserve the upstream AVX2 result for these bytes.
        uint8_t wb[34]{}, qa[68]{}; wb[0]=wb[17]=128; wb[1]=15; qa[2]=128;
        const uint16_t one=0x3c00; std::memcpy(qa,&one,2);std::memcpy(qa+34,&one,2);
        const void* av[]={qa,qa};const float d[]={1.f,1.f};const float* dv[]={d,d};
        float target=0.f, pair[2]; single->fn(64,&target,wb,qa);
        if(std::strcmp(single->name,"avx2_mxfp4_q8_0")==0) same(target,-1536.f);
        if(groups) {groups(64,2,pair,wb,av);same(target,pair[0]);same(target,pair[1]);}
        if(scaled) {scaled(64,2,pair,wb,av,dv);same(target,pair[0]);same(target,pair[1]);}
    }
    int checked=0;
    for(int n:{32,64,96,128,224,768,4096}) {
        int nb=n/32;
        std::vector<uint8_t> weights(nb*17+2); auto* w=weights.data()+1;
        std::vector<uint8_t> act(maxm*(nb*34+1));std::vector<float> dys(maxm*nb);
        std::array<const void*,maxm> a{};std::array<const float*,maxm> dy{};
        for(int m=0;m<maxm;++m) {
            uint8_t* v=act.data()+m*(nb*34+1)+1; a[m]=v; dy[m]=&dys[m*nb];
            for(int j=0;j<nb;++j) {
                uint16_t h=quant::fp32_to_fp16(float(1+rng()%512)/8192.f);
                std::memcpy(v+34*j,&h,2);dys[m*nb+j]=quant::fp16_to_fp32(h);
                for(int k=0;k<32;++k) v[34*j+2+k]=uint8_t(rng());
            }
        }
        // Compare raw data across all exponent bytes, including boundary values.
        for(int rep=0;rep<256;++rep) {
            for(int j=0;j<nb*17;++j) w[j]=uint8_t(rng());
            for(int j=0;j<nb;++j) w[j*17]=uint8_t(rep+j);
            float want[maxm],out[maxm];
            for(int r=0;r<maxm;++r) single->fn(n,want+r,w,a[r]);
            const int m=rep%(maxm+1);
            if(groups) {groups(n,m,out,w,a.data());for(int r=0;r<m;++r) same(want[r],out[r]);}
            if(scaled) {scaled(n,m,out,w,a.data(),dy.data());for(int r=0;r<m;++r) same(want[r],out[r]);}
            checked+=m;
        }
    }
    constexpr int w=768,k=4096,uses=3;
    const size_t eb=size_t(w)*k/32*17;
    std::vector<uint8_t> weights(2*ne*eb);
    for(auto& val:weights) val=uint8_t(rng());
    for(size_t j=0;j<weights.size();j+=17) weights[j]=112+rng()%12;
    std::vector<CpuExpert> jobs;std::vector<float> x(nrows*w),y(nrows*w),ref(w);
    for(auto& f:x) f=float(int(rng()%2049)-1024)/256.f;
    std::vector<int> begin(nrows+1);
    for(int t=0;t<nrows;++t) {
        begin[t]=int(jobs.size());
        for(int i=0;(nrows==1 || t%11!=0) && i<uses;++i) {
            int e=(t*7+i*5)%ne;
            CpuExpert ex{}; ex.gate=ex.up=weights.data()+size_t(2*e)*eb;
            ex.down=ex.up+eb; ex.weight=float(1+i)/6; ex.row=t; jobs.push_back(ex);
        }
    }
    begin[nrows]=int(jobs.size()); Workers p(th);constexpr int mx=int(quant::Type::MXFP4);
    auto run=[&]{cpu_experts(p,jobs.data(),int(jobs.size()),nrows,mx,mx,mx,w,k,x.data(),16.f,false,y.data(),nullptr,nullptr,nullptr,0.f,0.f,true);};
    run();uint64_t digest=14695981039346656037ull;
    for(int t=0;t<nrows;++t) {
        auto jobs1=std::vector<CpuExpert>(jobs.begin()+begin[t],jobs.begin()+begin[t+1]);
        for(auto& j:jobs1) j.row=0;
        if(!jobs1.empty()) cpu_experts(p,jobs1.data(),int(jobs1.size()),1,mx,mx,mx,w,k,x.data()+w*t,16.f,false,ref.data(),nullptr,nullptr,nullptr,0.f,0.f,true);
        else std::fill(ref.begin(),ref.end(),0.f);
        for(int i=0;i<w;++i) {same(y[w*t+i],ref[i]);digest^=std::bit_cast<uint32_t>(y[w*t+i]);digest*=1099511628211ull;}
    }
    std::printf("PASS: %d raw row values per enabled group function and %zu full-MoE outputs versus independent token calls; digest %016llx\n",checked,y.size(),(unsigned long long)digest);
    if(bench) {
        std::vector<double> ms;
        for(int r=-2;r<11;++r) {
            auto t=std::chrono::steady_clock::now();run();
            auto dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            if(r>=0) ms.push_back(dt);
        }
        std::sort(ms.begin(),ms.end());
        std::printf("synthetic: %d rows, %zu routes, %d resident host experts, %d threads; CPU median of 11 %.3f ms (min %.3f, max %.3f)\n",nrows,jobs.size(),ne,th,ms[5],ms[0],ms.back());
    }
}
