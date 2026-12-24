// User-run only. Synthetic exact-operator regression gate, not model TPS.
// Production native_mmvq and native_mmvq_slots, separate processes for flags.
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace k=strata::kernels;
namespace {
void ck(cudaError_t v,const char* what) {
    if(v!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(v));
}
struct Buffers {
    std::vector<void*> owned;
    template<class T>T* alloc(size_t n) {
        T* p=nullptr;ck(cudaMalloc((void**)&p,n*sizeof(T)),"buffer alloc");owned.push_back(p);return p;
    }
    ~Buffers(){for(auto p:owned)cudaFree(p);}
};
struct Stream {
    cudaStream_t s=nullptr;
    Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");}
    ~Stream(){if(s)cudaStreamDestroy(s);}
};
struct Event {
    cudaEvent_t e=nullptr;
    Event(){ck(cudaEventCreate(&e),"timer");}
    ~Event(){if(e)cudaEventDestroy(e);}
};
bool flag(const char* key) {
    const char* p=std::getenv(key);return p&&std::strcmp(p,"1")==0;
}
constexpr uint32_t sentinel=0x7fc0a73du;
constexpr size_t guard=32;
struct Projection {
    int width,out,count,alignment;
    Buffers bufs;
    Stream stream;
    k::MmvqSlots slots{};
    std::vector<uint32_t*> outs;
    std::vector<uint32_t> init;
    Projection(int K,int N,int nc,int at,unsigned seed):width(K),out(N),count(nc),alignment(at),
        init(2*guard+size_t(N),sentinel) {
        std::mt19937 rng(seed);
        const size_t weight_bytes=size_t(K/32)*17u*N;
        std::vector<uint8_t> weights(weight_bytes);
        std::vector<float> x(K);
        for(int j=0;j<count;++j) {
            for(size_t p=0;p<weight_bytes;p+=17){
                weights[p]=uint8_t(115+rng()%17); // finite E8M0 powers
                for(unsigned q=1;q<=16;++q)weights[p+q]=uint8_t(rng());
            }
            auto* w=bufs.alloc<uint8_t>(weight_bytes+size_t(at))+at;
            ck(cudaMemcpy(w,weights.data(),weight_bytes,cudaMemcpyHostToDevice),"weight upload");
            auto* xf=bufs.alloc<float>(width);
            for(size_t i=0;i<x.size();++i)x[i]=float(int(rng()%2049)-1024)/512.f;
            // Keep both a real zero-block and signed nonzero data.
            std::fill_n(x.begin(),32,0.f);
            x[32]=127.f; x[33]=0.5f; x[34]=-0.5f;
            ck(cudaMemcpy(xf,x.data(),sizeof(float)*x.size(),cudaMemcpyHostToDevice),"activation upload");
            auto* xq=bufs.alloc<uint8_t>(k::native_q8_1_bytes(width));
            k::native_quantize_q8_1(xf,xq,width,1,stream.s);
            auto* y=bufs.alloc<uint32_t>(init.size());outs.push_back(y);
            slots.w[j]=w;slots.x[j]=xq;slots.y[j]=reinterpret_cast<float*>(y+guard);
        }
        ck(cudaStreamSynchronize(stream.s),"setup sync");
    }
    void run(bool grouped) {
        if(grouped){
            if(!k::native_mmvq_slots(39,slots,count,width,out,stream.s))
                throw std::runtime_error("MXFP4 slot dispatch declined");
        }else for(int j=0;j<count;++j)
            k::native_mmvq(39,slots.w[j],slots.x[j],slots.y[j],width,out,1,stream.s);
    }
    std::vector<uint32_t> image(bool grouped){
        for(auto* dst:outs)ck(cudaMemcpy(dst,init.data(),init.size()*sizeof(uint32_t),cudaMemcpyHostToDevice),"output sentinel");
        run(grouped);ck(cudaStreamSynchronize(stream.s),"projection sync");
        std::vector<uint32_t> image, row(init.size());
        for(auto* dst:outs){
            ck(cudaMemcpy(row.data(),dst,row.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost),"download");
            for(size_t i=0;i<guard;++i)if(row[i]!=sentinel||row[guard+size_t(out)+i]!=sentinel)
                throw std::runtime_error("output guard corruption");
            for(size_t i=guard;i<guard+size_t(out);++i){
                float f=0;std::memcpy(&f,&row[i],sizeof(f));
                if(!std::isfinite(f)||row[i]==sentinel)throw std::runtime_error("nonfinite or missing projection");
                image.push_back(row[i]);
            }
        }
        if(!std::any_of(image.begin(),image.end(),[](uint32_t v){return (v&0x7fffffffu)!=0;}))
            throw std::runtime_error("degenerate projection output");
        return image;
    }
    void measure(bool grouped) {
        // Real queued intervals include stream starvation, not pure device compute.
        // No model, no requests, no qualification of end-to-end throughput.
        for(int j=0;j<12;++j)run(grouped);
        ck(cudaStreamSynchronize(stream.s),"warmup");
        Event start,stop;
        constexpr int rounds=16,reps=8;
        std::vector<double> wall,device;
        for(int j=0;j<rounds;++j){
            auto a=std::chrono::steady_clock::now();
            ck(cudaEventRecord(start.e,stream.s),"event begin");
            for(int i=0;i<reps;++i)run(grouped);
            ck(cudaEventRecord(stop.e,stream.s),"event end");
            ck(cudaEventSynchronize(stop.e),"event sync");
            auto b=std::chrono::steady_clock::now();
            float ms=0;ck(cudaEventElapsedTime(&ms,start.e,stop.e),"event elapsed");
            if(!(ms>0&&std::isfinite(ms)))throw std::runtime_error("timer resolution insufficient");
            wall.push_back(std::chrono::duration<double,std::micro>(b-a).count()/reps);
            device.push_back(double(ms)*1000.0/reps);
        }
        std::sort(wall.begin(),wall.end());std::sort(device.begin(),device.end());
        std::printf("synthetic_mxfp4 K=%d N=%d mats=%d offset=%d calls=%s median_wall_us=%.4f median_stream_us=%.4f\n",
            width,out,count,alignment,grouped?"slots":"scalar-sequence",(wall[7]+wall[8])/2,(device[7]+device[8])/2);
    }
};
}
int main(int argc,char** argv){
    try{
        if(argc!=4&&argc!=5)throw std::invalid_argument("usage: hyper-mxfp4-probe write|compare reference.bin GPU_INDEX [--timing]");
        const bool write=std::strcmp(argv[1],"write")==0,compare=std::strcmp(argv[1],"compare")==0;
        if(!write&&!compare)throw std::invalid_argument("write or compare");
        const bool timing=argc==5&&std::strcmp(argv[4],"--timing")==0;
        if(argc==5&&!timing)throw std::invalid_argument("optional --timing");
        const bool words=flag("HYPERSTRATA_MXFP4_WORD_LOADS"),warp=flag("HYPERSTRATA_MXFP4_WARP_UP");
        if(write&&(words||warp))throw std::invalid_argument("disable both candidates for baseline");
        if(compare&&!words&&!warp)throw std::invalid_argument("enable a candidate for compare");
        size_t used=0;const std::string index=argv[3];const int gpu=std::stoi(index,&used);
        if(used!=index.size()||gpu<0)throw std::invalid_argument("gpu index");
        ck(cudaSetDevice(gpu),"device");cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,gpu),"properties");
        if(p.major!=12||p.minor!=0)throw std::runtime_error("requires SM120 GPU");
        std::printf("SM120 probe: %s words=%d warp_up=%d synthetic only\n",p.name,(int)words,(int)warp);
        std::vector<uint32_t> image;
        for(int K:{768,4096})for(int count:{1,2,10})for(int offset:{0,1}) {
            Projection proj(K,K==768?4096:768,count,offset,unsigned(3077+K+count*17+offset));
            for(bool grouped:{false,true}){
                const auto data=proj.image(grouped);
                image.insert(image.end(),data.begin(),data.end());
                if(timing)proj.measure(grouped);
            }
        }
        auto file=std::filesystem::path(argv[2]);
        const uint64_t magic=0x48534d5846503031ull; // HSMXFP01
        const uint64_t n=image.size();
        if(write){
            if(std::filesystem::exists(file))throw std::runtime_error("refuse to overwrite reference");
            std::ofstream f(file,std::ios::binary);
            if(!f.write(reinterpret_cast<const char*>(&magic),sizeof(magic))||
               !f.write(reinterpret_cast<const char*>(&n),sizeof(n))||
               !f.write(reinterpret_cast<const char*>(image.data()),image.size()*sizeof(uint32_t))||!f.flush())
                throw std::runtime_error("reference write failed");
            std::printf("BASELINE saved %llu exact float words (not a speed certificate)\n",(unsigned long long)n);
        }else{
            uint64_t got=0,nref=0;
            std::ifstream f(file,std::ios::binary);
            if(!f.read(reinterpret_cast<char*>(&got),sizeof(got))||got!=magic||
               !f.read(reinterpret_cast<char*>(&nref),sizeof(nref))||nref!=n)
                throw std::runtime_error("reference header mismatch");
            std::vector<uint32_t> ref(image.size());
            if(!f.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(uint32_t))||f.peek()!=EOF)
                throw std::runtime_error("reference size mismatch");
            auto mismatch=std::mismatch(ref.begin(),ref.end(),image.begin());
            if(mismatch.first!=ref.end())throw std::runtime_error("bit mismatch at output "+std::to_string(mismatch.first-ref.begin()));
            std::printf("PASS: %llu float words match exactly; output bounds intact. This is kernel parity, not model parity or a speed certificate.\n",
                (unsigned long long)n);
        }
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
