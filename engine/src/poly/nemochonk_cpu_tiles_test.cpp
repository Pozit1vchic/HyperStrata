// CPU-only microbenchmark + bit parity (no GGUF needed). From repository root on x86-64 Linux/GCC:
// g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -ffunction-sections -fdata-sections -Iengine/include engine/src/poly/nemochonk_cpu_tiles_test.cpp engine/src/poly/cpu_experts.cpp engine/src/quant/x86/act_avx2.cpp -Wl,--gc-sections -pthread -o /tmp/nemo_tiles
// STRATA_NEMO_CPU_TILES=128x16 /tmp/nemo_tiles --bench 8 5 4
// To use real VPDPBSSD on a supported Intel CPU, add -mavxvnniint8 -DSTRATA_NEMO_TEST_NATIVE.
// Developer Command Prompt (VS 2022 >=17.8, x64, AVX-VNNI-INT8 hardware):
// cl /nologo /std:c++20 /O2 /EHsc /arch:AVX2 /Gy /Gw /DSTRATA_NEMO_TEST_NATIVE /Iengine\include engine\src\poly\nemochonk_cpu_tiles_test.cpp engine\src\poly\cpu_experts.cpp engine\src\quant\x86\act_avx2.cpp /Fe:nemo_tiles.exe /link /OPT:REF
// nemo_tiles.exe --bench 15 5 4
// Activations use the real project Q8_0 kernel; worker scheduling is the actual production pool.
// On cloud AMD only, the missing signed-dot instruction is modelled exactly with AVX2.
// Timing measures ONLY this one CPU routine; synthetic weights, NO token/s predictions.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#if !defined(_MSC_VER) && !defined(__forceinline)
#define __forceinline inline __attribute__((always_inline))
#endif
#if !defined(STRATA_NEMO_TEST_NATIVE)
static inline __m256i signed_dot_ref(__m256i c, __m256i codes, __m256i q) {
    // abs(-128) is 128 as an unsigned byte; sign(codes,q) is in [-12,12].
    // The pair of products cannot saturate int16: 2*128*12 == 3072.
    const auto p = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(codes, q));
    return _mm256_add_epi32(c, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}
#define _mm256_dpbssd_epi32 signed_dot_ref
#endif
#define STRATA_NEMO_DOT_TEST 1
#include "nemochonk_vnni.hpp"

#if !defined(STRATA_NEMO_TEST_REAL_DISPATCH)
namespace strata::quant {
namespace avx2 { void quantize_q8_0(const float*, void*, int64_t); }
// Bind this standalone test to the project's actual AVX2 Q8_0 kernel (not a reimplementation).
const ActKernel* act_kernel(Type t, Arith a) noexcept {
    static const ActKernel k{avx2::quantize_q8_0,Type::Q8_0,Arith::Avx2,Isa::Avx2,"avx2_q8_0"};
    if(t!=k.act || a!=k.arith) std::abort();
    return &k;
}
}
#endif
using namespace strata::poly;
using namespace strata::poly::nemo_cpu;
static std::mt19937 rng(872246);
static void equal(float a,float b) {
    if(std::bit_cast<uint32_t>(a)!=std::bit_cast<uint32_t>(b)) {
        std::fprintf(stderr,"mismatch: %a != %a\n",a,b);
        std::exit(1);
    }
}
template<int K> static float oracle(const uint8_t* w,const Input<K>& a) {
    const int lut[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    float acc[2][8]{};
    for(int i=0;i<K/32;++i,w+=17) {
        float s=scales.x[w[0]]*a.d[i];
        for(int lane=0;lane<8;++lane) {
            int sum=0;
            for(int j=4*lane;j<4*lane+4;++j)
                sum+=lut[(w[1+(j%16)]>>(j<16?0:4))&15]*int(a.q[32*i+j]);
            acc[i%2][lane]=std::fma(float(sum),s,acc[i%2][lane]);
        }
    }
    float z[4]{};
    for(int k=0;k<4;++k) z[k]=(acc[0][k+4]+acc[1][k+4])+(acc[0][k]+acc[1][k]);
    return (z[0]+z[2])+(z[1]+z[3]);
}
template<int K> static void dot_cases() {
    std::vector<uint8_t> v(2*(K/32*17)+64);
    Input<K> a{};
    for(int rep=0;rep<256;++rep) {
        for(auto& q:a.q) q=static_cast<int8_t>(rng());
        for(auto& d:a.d) d=(rep<128?1e-18f:1e-24f)*(1+rng()%127);
        for(auto& x:v) x=static_cast<uint8_t>(rng());
        uint8_t* w=v.data()+rep%64;
        for(int off=0;off<2*K/32;++off) w[off*17]=static_cast<uint8_t>(rep+off);
        for(int r=0;r<2;++r) {
            const uint8_t* row=w+r*(K/32)*17;
            equal(dot(row,a),oracle(row,a));
        }
    }
}
int main(int argc,char** argv) {
#if defined(STRATA_NEMO_TEST_NATIVE)
#if defined(_MSC_VER)
    int r[4]; __cpuidex(r,7,1);
    if(!(r[3]&(1<<4))) {std::puts("SKIP: no AVX-VNNI-INT8");return 77;}
#elif defined(__GNUC__)
    if(!__builtin_cpu_supports("avxvnniint8")) {std::puts("SKIP: no AVX-VNNI-INT8");return 77;}
#endif
    std::puts("instruction: native VPDPBSSD");
#else
    std::puts("instruction: exact AVX2 signed-dot emulation; timings are not Intel predictions");
#endif
    const bool bench=argc>1 && std::strcmp(argv[1],"--bench")==0;
    const int th=argc>2?std::atoi(argv[2]):8, cold=argc>3?std::atoi(argv[3]):5, banks=argc>4?std::atoi(argv[4]):4;
    if(th<1 || th>64 || cold<1 || cold>10 || banks<1 || banks>16 || (argc>1 && !bench) || argc>5) {
        std::fputs("usage: nemo_tiles [--bench [threads=8 [cold=5 [banks=4]]]]\n",stderr);return 2;
    }
    if(tile_mode(nullptr)!=TileMode::Original || tile_mode("garbage")!=TileMode::Original ||
       tile_mode("128x16")!=TileMode::Medium || tile_mode("128x32")!=TileMode::Wide ||
       tile_mode("pipeline64x8")!=TileMode::Pipeline) return 1;
    dot_cases<768>(); dot_cases<4096>();
    constexpr int n=10,w=768,k=4096, b=w*k/32*17;
    const int nmat=std::max(n,bench?cold*banks:n);
    std::vector<uint8_t> bytes(size_t(2)*nmat*b+1);
    std::vector<CpuExpert> experts(nmat);
    for(size_t i=0;i<bytes.size();++i) bytes[i]=static_cast<uint8_t>(rng());
    for(size_t i=1;i<bytes.size();i+=17) bytes[i]=116+(rng()%11);
    for(int i=0;i<nmat;++i) {
        experts[i].up=bytes.data()+1+size_t(i)*2*b;
        experts[i].down=experts[i].up+b;
        experts[i].weight=float(i%10+1)/55;
    }
    std::array<float,w> input{},ref{},v{};
    for(auto& f:input) f=(int(rng()%1025)-512)*0.004f;
    using Fn=void(*)(Workers&,const CpuExpert*,int,const float*,float*);
    std::array<Fn,5> fns{decode_tiled<64,8>,decode_tiled<128,16>,decode_tiled<128,32>,decode_pipelined<64,8>,decode};
    for(int nt:{1,4}) {
        Workers workers(nt);
        for(int count=0;count<=n;++count) {
            fns[0](workers,experts.data(),count,input.data(),ref.data());
            for(int j=1;j<5;++j) {
                fns[j](workers,experts.data(),count,input.data(),v.data());
                for(int i=0;i<w;++i) equal(ref[i],v[i]);
            }
        }
    }
    std::puts("PASS: scalar oracle (2 widths x 256 offsets/scales x 2 rows); full decoder output bit parity (0..10 cold experts x 1/4 threads x 768 outputs, all variants and public dispatch).");
    if (bench) {
        Workers workers(th); std::vector<double> times[4]; float sink=0;std::array<int,4> order{0,1,2,3};
        for(int r=-3;r<17;++r) {
            std::shuffle(order.begin(),order.end(),rng);
            for(int j:order) {
                auto t=std::chrono::steady_clock::now();
                for(int i=0;i<banks;++i) {
                    fns[j](workers,&experts[i*cold],cold,input.data(),v.data());
                    sink+=v[(i*97)%w];
                }
                const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/banks;
                if(r>=0) times[j].push_back(ms);
            }
        }
        const char* names[]={"64x8 (stock)","128x16","128x32","pipeline64x8"};
        std::printf("synthetic: %d threads, %d cold experts per call, %d rotating banks (%zu weight bytes), randomized order; median of 17 samples, checksum %a\n",th,cold,banks,size_t(2)*b*cold*banks,sink);
        for(int j=0;j<4;++j) {std::sort(times[j].begin(),times[j].end());std::printf("%-13s %.4f ms (%+.1f%% time)\n",names[j],times[j][8],100*(times[j][8]/times[0][8]-1));}
    }
}
