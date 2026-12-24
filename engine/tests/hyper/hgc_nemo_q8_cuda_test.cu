// Copyright (c) HyperStrata contributors. SPDX-License-Identifier: MIT
// Real SM120 parity gate. This is a reduced model fixture, NOT a TPS benchmark.
#include "../../src/hyper/hgc/nemo_prompt_q8.hpp"
#include "../../src/poly/nemochonk_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace hgc=hyperstrata::hgc;
namespace nk=strata::poly::nemochonk;
namespace sk=strata::kernels;
static void ck(cudaError_t v,const char* s) {
    if(v!=cudaSuccess) throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(v));
}
struct Buffers {
    std::vector<void*> owned;
    template<class T> T* make(size_t count) {
        T* p=nullptr; ck(cudaMalloc((void**)&p,count*sizeof(T)),"cudaMalloc"); owned.push_back(p); return p;
    }
    template<class T>T* put(const std::vector<T>& v) {
        auto p=make<T>(v.size());ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");return p;
    }
    ~Buffers(){for(auto p:owned) cudaFree(p);}
};
struct Chunk { int m; int32_t *rtok,*bounds,*off,*idx; float* w; int64_t *at; int max_rows; };
constexpr int N=267,K=768,F=128,E=2;
static Chunk make_chunk(Buffers& b,int m,int phase,std::mt19937& rng) {
    // At least one duplicated token across groups/chunks. Shape A maps to sparse high token IDs,
    // shape B is dense; both include the final pack-local ID N-1; no output scatter is permitted.
    std::vector<int32_t> ids(m),off(N+1),idx(m),cur;
    std::vector<float> w(m);
    for(int i=0;i<m;i++) {ids[i]=phase==0?(N-1-((i*31)%20)):(int)(rng()%N);}
    ids[0]=0; ids[1]=1; ids[m-1]=N-1;
    for(int id:ids) ++off[id+1];
    for(int i=1;i<=N;i++) off[i]+=off[i-1];
    cur=off;
    for(int i=0;i<m;i++){int j=cur[ids[i]]++;idx[j]=i;w[j]=0.005f*(1.f+(i%17));}
    int c=m/3;
    return {m,b.put(ids),b.put(std::vector<int32_t>{0,c,m}),b.put(off),b.put(idx),b.put(w),nullptr,std::max(c,m-c)};
}
static std::vector<unsigned char> weights(int matrices,int out,int width,std::mt19937& rng) {
    std::vector<unsigned char> w((size_t)matrices*out*(width/32)*17);
    for(size_t p=0;p<w.size();p+=17) {
        w[p]=static_cast<unsigned char>(117+rng()%5); // ordinary nonzero E8M0 scale
        for(size_t j=1;j<=16;j++) w[p+j]=(unsigned char)rng();
    }
    return w;
}
static void compare(const std::vector<float>& a,const std::vector<float>& b,const char* label) {
    if(a.size()!=b.size()||std::memcmp(a.data(),b.data(),a.size()*sizeof(float))) throw std::runtime_error(label);
    if(!std::all_of(a.begin(),a.end(),[](float v){return std::isfinite(v);}) ||
       !std::any_of(a.begin(),a.end(),[](float v){return v!=0.f;})) throw std::runtime_error("degenerate reference");
}
static int run() {
    int devices=0; auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess&&!devices)) {
        std::puts("SKIP: SM120 CUDA device/driver not available"); return 77;
    }
    ck(status,"cudaGetDeviceCount"); int card=-1;
    for(int i=0;i<devices;++i) {cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,i),"device");if(p.major==12&&p.minor==0){card=i;break;}}
    if(card<0){std::puts("SKIP: SM120 not present"); return 77;} ck(cudaSetDevice(card),"set device");
    sk::gemm_iq_i8_allow(39,true);
    if(!sk::gemm_iq_i8_takes(39,K) || !sk::gemm_iq_i8_takes(39,F))
        throw std::runtime_error("required grouped MXFP4 path disabled on SM120");
    constexpr int n_routes=389+384+73,max_rows=389;
    const auto candidate=hgc::plan_q8({true,true,true,true,true,39,39,N,K,10,389,457,3,N,(size_t)N*K*4});
    if(!candidate.reuse()) throw std::runtime_error("test shape ineligible");
    Buffers b; std::mt19937 rng(3099); std::vector<float> x((size_t)N*K);
    for(size_t i=0;i<x.size();i++) x[i]=(int(rng()%2049)-1024)*0.0009765625f;
    std::fill_n(x.begin(),K,0.f); // exercises zero blocks; signed and half-way examples elsewhere.
    x[K]=127.f; x[K+1]=0.5f; x[K+2]=-0.5f; x[K+3]=126.5f; x[K+4]=-126.5f;
    auto dx=b.put(x); auto upw=b.put(weights(E,F,K,rng)); auto dnw=b.put(weights(E,K,F,rng));
    const auto ubytes=sk::iq_row_bytes(39,K)*F, dbytes=sk::iq_row_bytes(39,F)*K;
    if(ubytes!=(size_t)F*(K/32)*17 || dbytes!=(size_t)K*(F/32)*17 || ubytes!=dbytes)
        throw std::runtime_error("MXFP4 matrix layout mismatch");
    std::vector<Chunk> chunks{make_chunk(b,389,0,rng),make_chunk(b,384,1,rng),make_chunk(b,73,2,rng)};
    for(size_t i=0;i<chunks.size();i++)
        chunks[i].at=b.put(std::vector<int64_t>{(int64_t)(ubytes*(1-i%2)),(int64_t)(ubytes*(i%2))});
    auto qr=b.make<uint8_t>((size_t)max_rows*K*5/4), qa=b.make<uint8_t>((size_t)max_rows*F*5/4);
    auto scratch=b.make<float>((size_t)N*K), hid=b.make<float>((size_t)max_rows*F);
    auto delta=b.make<float>((size_t)max_rows*K), out=b.make<float>((size_t)N*K);
    auto up_history=b.make<float>((size_t)n_routes*F);
    cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    struct Cleanup {cudaStream_t s;~Cleanup(){cudaStreamDestroy(s);}} cleanup{stream};
    // Check native bytes before testing floating-point outputs. Do not compare the unused third plane.
    {
        constexpr int stride_scale=4*(K/32);
        const auto c=chunks[0];
        std::vector<int32_t> ids(c.m);
        std::vector<uint8_t> all((size_t)N*(K+stride_scale)), routed((size_t)c.m*(K+stride_scale));
        nk::i8_quantize_q8(dx,nullptr,K,N,K,scratch,stream);
        nk::i8_quantize_q8(dx,c.rtok,K,c.m,K,qr,stream);
        ck(cudaStreamSynchronize(stream),"quant bytes");
        ck(cudaMemcpy(ids.data(),c.rtok,ids.size()*sizeof(int32_t),cudaMemcpyDeviceToHost),"download map");
        ck(cudaMemcpy(all.data(),scratch,all.size(),cudaMemcpyDeviceToHost),"download direct Q8");
        ck(cudaMemcpy(routed.data(),qr,routed.size(),cudaMemcpyDeviceToHost),"download routed Q8");
        for(int i=0;i<c.m;++i) {
            if(std::memcmp(&all[(size_t)ids[i]*K],&routed[(size_t)i*K],K) ||
               std::memcmp(&all[(size_t)N*K+(size_t)ids[i]*stride_scale],
                           &routed[(size_t)c.m*K+(size_t)i*stride_scale],stride_scale))
                throw std::runtime_error("native Q8 codes/scales differ");
        }
    }
    std::vector<float> ref_up,ref_out,actual_up((size_t)n_routes*F),actual_out((size_t)N*K);
    for(int mode=0;mode<2;mode++) {
        const auto plan=mode?candidate:hgc::Q8Plan{};
        ck(cudaMemsetAsync(out,0,actual_out.size()*sizeof(float),stream),"out");
        if(plan.reuse()) nk::i8_quantize_q8(dx,nullptr,K,N,K,scratch,stream);
        size_t at=0;
        for(auto c:chunks) {
            if(!plan.reuse()) nk::i8_quantize_q8(dx,c.rtok,K,c.m,K,qr,stream);
            const auto v=hgc::up_view(plan,scratch,N,qr,c.m,c.rtok);
            if(!sk::gemm_iq_i8_grouped(39,upw,ubytes,F,K,v.packed,v.plane_rows,c.bounds,E,c.max_rows,nullptr,
                                        hid,F,stream,v.from,c.at)) throw std::runtime_error("up dispatch");
            ck(cudaMemcpyAsync(up_history+at*F,hid,(size_t)c.m*F*sizeof(float),cudaMemcpyDeviceToDevice,stream),"record");
            nk::sqrelu_i8_quantize_q8(hid,c.m,F,qa,16.f,stream);
            if(!sk::gemm_iq_i8_grouped(39,dnw,dbytes,K,F,qa,c.m,c.bounds,E,c.max_rows,nullptr,
                                        delta,K,stream,nullptr,c.at)) throw std::runtime_error("down dispatch");
            nk::gqa_reduce(delta,c.off,c.idx,c.w,N,K,out,stream); at+=c.m;
        }
        // Model the next same-stream owner overwriting every byte, with zero intermediate synchronizations.
        ck(cudaMemsetAsync(scratch,0xa5,(size_t)N*K*sizeof(float),stream),"reuse workspace");
        ck(cudaStreamSynchronize(stream),"execute");
        ck(cudaMemcpy(actual_up.data(),up_history,actual_up.size()*sizeof(float),cudaMemcpyDeviceToHost),"download up");
        ck(cudaMemcpy(actual_out.data(),out,actual_out.size()*sizeof(float),cudaMemcpyDeviceToHost),"download output");
        if(!mode){ref_up=actual_up;ref_out=actual_out;}
        else{compare(ref_up,actual_up,"up outputs differ");compare(ref_out,actual_out,"final routed outputs differ");}
    }
    std::puts("PASS: MXFP4 Nemo quant + mapped grouped up + SqReLU/Q8 + down + ordered reduce (three chunks, bitwise)");
    return 0;
}
int main(){try{return run();}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
