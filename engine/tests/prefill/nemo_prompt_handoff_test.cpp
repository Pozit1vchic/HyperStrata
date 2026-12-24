// CPU simulation of the production handoff, including back-to-back reuse of the pinned buffer.
// g++ -std=c++17 -O2 engine/tests/prefill/nemo_prompt_handoff_test.cpp -o handoff-test
// Optional real CUDA order/bytes smoke (requires CUDA headers, cudart and a GPU):
// define NEMO_HANDOFF_CUDA_TEST=1 and link cudart; exit 77 means no CUDA device.
#include "../../src/poly/nemochonk_prompt_handoff.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

using strata::poly::NemoPromptHandoff;
using strata::poly::nemo_prompt_late_handoff;
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct Stream {
    std::vector<std::function<void()>> work;
    size_t done=0;
    void drain(size_t mark) {
        check(mark<=work.size(),"unrecorded event");
        while(done<mark) work[done++]();
    }
};
static std::uint32_t pattern(size_t i,int layer) {
    // All possible float payloads, including infinities and NaNs, are just bytes in this handoff.
    return (std::uint32_t)i*0x9e3779b9u+(std::uint32_t)layer*0x7f4a7c15u;
}
struct Result { std::vector<std::uint32_t> row; size_t d2h=0, sync=0, events=0; };
static Result run(bool opt, bool pipeline, bool draft, int n, int latent, unsigned mask) {
    const size_t words=(size_t)n*latent;
    const bool late=nemo_prompt_late_handoff(opt,pipeline,draft,n);
    constexpr int layers=6;
    Result result; result.row.resize(n);
    std::vector<std::uint32_t> device(words), pinned(words);
    Stream main;
    size_t input_fence=0;
    for(int il=0;il<layers;++il) {
        // This is the existing router stream fence. It retires previous GPU reads independently of V2.
        main.drain(main.work.size());
        std::fill(pinned.begin(),pinned.end(),0xcdcdcdcdu); // router reused h_prompt_in_
        main.work.emplace_back([&,il] {for(size_t i=0;i<words;++i)device[i]=pattern(i,il);});
        const bool has_cpu=(mask&(1u<<il))!=0;
        NemoPromptHandoff handoff{late};
        auto copy=[&] {
            result.d2h+=words*sizeof(std::uint32_t);
            main.work.emplace_back([&] {std::memcpy(pinned.data(),device.data(),words*sizeof(std::uint32_t));});
        };
        handoff.start(copy,[&] {++result.sync;main.drain(main.work.size());});
        handoff.partitioned(has_cpu,copy,[&] {input_fence=main.work.size();++result.events;});
        int gpu_done=0;
        // The extra work represents the expert kernels queued after the input fence.
        // All captured locals remain alive until the stream drains at this layer's end.
        main.work.emplace_back([&] {
            for(int t=0;t<n;++t) result.row[t]+=device[(size_t)t*latent+latent-1];
            ++gpu_done;
        });
        handoff.before_cpu(has_cpu,[&] {check(input_fence!=0,"CPU waited on unrecorded event"); main.drain(input_fence);});
        if(has_cpu) {
            check(std::memcmp(pinned.data(),device.data(),words*4)==0,"late CPU input not ready");
            check(gpu_done==0,"host wait accidentally drained grouped GPU work");
            for(int t=0;t<n;++t) result.row[t]+=pinned[(size_t)t*latent];
        }
        main.drain(main.work.size());
        check(gpu_done==1,"lost GPU work");
    }
    return result;
}

using strata::poly::NemoRouterHandoff;
using strata::poly::nemo_prompt_router_ahead_eligible;
static void check_router() {
    // Fail closed on flags, matrix type and every buffer-capacity boundary.
    for(unsigned mask=0;mask<64;++mask) {
        bool pipe=mask&1, draft=mask&2, recording=mask&4, batch=mask&8, pinned=mask&16, plain=mask&32;
        for(int rows:{0,1,63,64,2048,2049}) for(int experts:{0,512,768,769}) {
            bool yes=pipe&&!draft&&!recording&&!batch&&pinned&&plain&&rows>=64&&rows<=2048&&experts>0&&experts<=768;
            check(nemo_prompt_router_ahead_eligible(pipe,draft,recording,batch,rows,experts,768,2048,pinned,plain)==yes,
                  "early router eligibility");
        }
    }
    for(bool early:{false,true}) for(bool late:{false,true}) for(bool has_cpu:{false,true}) {
        Stream main;
        size_t evt=0;
        int previous=0,mixer=0,shared=0,shortcut=-1,logit=-99,pinned=-100,issued=0;
        main.work.emplace_back([&]{++previous;shortcut=17;});
        auto issue=[&] {
            ++issued;main.work.emplace_back([&]{logit=shortcut*3;});
            main.work.emplace_back([&]{pinned=logit;});
        };
        auto record=[&]{evt=main.work.size();};
        auto wait_event=[&]{main.drain(evt);};
        auto wait_stream=[&]{main.drain(main.work.size());};
        NemoRouterHandoff router{early};
        router.before_mixer(issue,record);
        main.work.emplace_back([&]{++mixer;});
        main.work.emplace_back([&]{++shared;});
        router.ready(issue,wait_stream,wait_event);
        check(previous==1 && pinned==51 && issued==1,"wrong router bytes / previous layer not retired");
        check(mixer==!early && shared==!early,"early path waited for mixer/shared");
        // Host has read the logits, so the very same pinned region and event can become the
        // latent handoff. This explicitly tests both features together as well as apart.
        int latent=0;
        main.work.emplace_back([&]{latent=shortcut*2;});
        auto copy_latent=[&]{main.work.emplace_back([&]{pinned=latent;});};
        NemoPromptHandoff input{late};
        input.start(copy_latent,wait_stream);
        input.partitioned(has_cpu,copy_latent,record);
        input.before_cpu(has_cpu,wait_event);
        if(has_cpu || !late)check(pinned==34 && mixer==1 && shared==1,"retired wrong event generation");
        else check(pinned==51,"stale latent transfer overwrote router bytes");
        wait_stream();
    }
}

#ifdef NEMO_HANDOFF_CUDA_TEST
#include <cuda_runtime.h>
static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static int gpu_smoke(){
    int ndev=0;auto rc=cudaGetDeviceCount(&ndev);
    if(rc==cudaErrorNoDevice || rc==cudaErrorInsufficientDriver || (rc==cudaSuccess && ndev==0))return 77;
    ck(rc);
    cudaStream_t main{},weights{};cudaEvent_t in{},staged{};
    ck(cudaStreamCreateWithFlags(&main,cudaStreamNonBlocking));ck(cudaStreamCreateWithFlags(&weights,cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&in,cudaEventDisableTiming));ck(cudaEventCreateWithFlags(&staged,cudaEventDisableTiming));
    constexpr size_t words=2048*768, bytes=words*sizeof(std::uint32_t);
    std::uint32_t *dev=nullptr,*src=nullptr,*dst=nullptr;
    ck(cudaMalloc((void**)&dev,bytes));ck(cudaMallocHost((void**)&src,bytes));ck(cudaMallocHost((void**)&dst,bytes));
    std::uint32_t* mixer_scratch=nullptr;
    ck(cudaMalloc((void**)&mixer_scratch,bytes));
    for(bool early:{false,true}) for(bool late:{false,true}) for(int il=0;il<8;++il) {
        ck(cudaStreamSynchronize(main));  // deterministic fixture setup
        for(size_t i=0;i<words;++i)src[i]=pattern(i,il);
        std::memset(dst,0xcd,bytes);
        ck(cudaMemcpyAsync(dev,src,bytes,cudaMemcpyHostToDevice,main));
        auto copy=[&]{ck(cudaMemcpyAsync(dst,dev,bytes,cudaMemcpyDeviceToHost,main));};
        auto wait_stream=[&]{ck(cudaStreamSynchronize(main));};
        auto record=[&]{ck(cudaEventRecord(in,main));};
        auto wait_event=[&]{ck(cudaEventSynchronize(in));};
        NemoRouterHandoff router{early};
        router.before_mixer(copy,record);
        ck(cudaMemsetAsync(mixer_scratch,0x55,bytes,main));  // independent mixer
        router.ready(copy,wait_stream,wait_event);
        check(std::memcmp(src,dst,bytes)==0,"router device data parity");
        std::memset(dst,0xcd,bytes);  // permits checking the GPU-only skip independently
        for(size_t i=0;i<words;++i)src[i]=pattern(i,il+20);
        ck(cudaMemcpyAsync(dev,src,bytes,cudaMemcpyHostToDevice,main));
        bool cpu=(il%2)==0;
        NemoPromptHandoff handoff{late};
        handoff.start(copy,[&]{ck(cudaStreamSynchronize(main));});
        handoff.partitioned(cpu,copy,[&]{ck(cudaEventRecord(in,main));});
        for(int i=0;i<3;++i){ck(cudaEventRecord(staged,weights));ck(cudaStreamWaitEvent(main,staged,0));}
        ck(cudaMemsetAsync(dev,0x33,bytes,main)); // later consumer may overwrite the source
        handoff.before_cpu(cpu,[&]{ck(cudaEventSynchronize(in));});
        if(cpu || !late)check(std::memcmp(src,dst,bytes)==0,"device data parity");
        else check(std::all_of(dst,dst+words,[](auto x){return x==0xcdcdcdcdu;}),"GPU-only touched host");
    }
    ck(cudaStreamSynchronize(main));ck(cudaStreamSynchronize(weights));
    ck(cudaFree(mixer_scratch));ck(cudaFree(dev));ck(cudaFreeHost(src));ck(cudaFreeHost(dst));ck(cudaEventDestroy(in));ck(cudaEventDestroy(staged));
    ck(cudaStreamDestroy(main));ck(cudaStreamDestroy(weights));
    std::puts("PASS: CUDA transfer/event smoke, 32 layers, 2048x768");
    return 0;
}
#endif
int main(){
    try {
        check_router();
        std::puts("PASS: 1536 early-router eligibility cases; 8 paired issue/wait schedules, including event reuse");
        size_t cases=0;
        for(int n:{1,8,63,64,65,257,2048}) for(bool pipe:{false,true}) for(bool draft:{false,true}) {
            for(unsigned mask:{0u,1u,0x15u,0x2au,0x3fu}) {
                int latent=n==2048?768:29;
                Result old=run(false,pipe,draft,n,latent,mask), v2=run(true,pipe,draft,n,latent,mask);
                int active=0;for(int l=0;l<6;++l)active+=(mask>>l)&1u;
                const bool late=pipe && !draft && n>=64;
                size_t batch_bytes=(size_t)n*latent*sizeof(std::uint32_t);
                check(old.d2h==6*batch_bytes && old.sync==6 && old.events==0,"baseline policy");
                check(v2.d2h==(late?active:6)*batch_bytes && v2.events==static_cast<size_t>(late?active:0) &&
                      v2.sync==(late?0:6),"candidate policy");
                check(v2.row==old.row,"candidate result differs");++cases;
            }
        }
        std::printf("PASS: %zu policy cases; six consecutive simulated layers each; byte/order/count checks\n",cases);
#ifdef NEMO_HANDOFF_CUDA_TEST
        return gpu_smoke();
#else
        return 0;
#endif
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
