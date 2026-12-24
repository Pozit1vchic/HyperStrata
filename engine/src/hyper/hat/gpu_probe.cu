// HyperStrata HAT: bounded local hardware measurement, independent of weights.
// This file measures actual copies/kernel launch loops, not theoretical specs.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t s, const char* what) {
    if(s!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(s));
}
static std::string json_string(const char* x) {
    std::string s="\""; constexpr char h[]="0123456789abcdef";
    for(unsigned char c:std::string(x)) {
        if(c=='"' || c=='\\') {s+='\\';s+=char(c);}
        else if(c<32) {s+="\\u00";s+=h[c>>4];s+=h[c&15];}
        else s+=char(c);
    }
    return s+"\"";
}
struct Resource {
    cudaStream_t stream=nullptr; cudaEvent_t a=nullptr,b=nullptr;
    unsigned char *x=nullptr,*y=nullptr,*host=nullptr;
    ~Resource() {
        if(stream) (void)cudaStreamSynchronize(stream);
        if(a) (void)cudaEventDestroy(a); if(b) (void)cudaEventDestroy(b);
        if(x) (void)cudaFree(x); if(y) (void)cudaFree(y);
        if(host) (void)cudaFreeHost(host);
        if(stream) (void)cudaStreamDestroy(stream);
    }
};
__global__ void tiny_kernel(unsigned int* p) {
    if(threadIdx.x==0) *p+=1u;
}
struct Sample {double median,min,max;};
static Sample summarize(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return {v[v.size()/2],v.front(),v.back()};
}
static void print_sample(const char* key,const Sample& s) {
    std::printf("\"%s\":{\"median\":%.6f,\"min\":%.6f,\"max\":%.6f}",key,s.median,s.min,s.max);
}
static Sample copy_speed(Resource& q,void* dst,const void* src,size_t bytes,cudaMemcpyKind kind) {
    const int iterations=16;
    std::vector<double> values;
    for(int warm=0;warm<3;++warm) check(cudaMemcpyAsync(dst,src,bytes,kind,q.stream),"warm copy");
    check(cudaStreamSynchronize(q.stream),"warm copy sync");
    for(int i=0;i<7;++i) {
        check(cudaEventRecord(q.a,q.stream),"copy start");
        for(int j=0;j<iterations;++j)
            check(cudaMemcpyAsync(dst,src,bytes,kind,q.stream),"measured copy");
        check(cudaEventRecord(q.b,q.stream),"copy end");
        check(cudaEventSynchronize(q.b),"copy synchronize");
        float ms=0; check(cudaEventElapsedTime(&ms,q.a,q.b),"copy elapsed");
        if(!(ms>0) || !std::isfinite(ms)) throw std::runtime_error("invalid CUDA event timing");
        values.push_back(double(bytes)*iterations/(double(ms)*1e6));
    }
    return summarize(values);
}
static Sample launch_speed(Resource& q) {
    const int repeats=1000;
    for(int i=0;i<10;++i) tiny_kernel<<<1,32,0,q.stream>>>(reinterpret_cast<unsigned int*>(q.x));
    check(cudaGetLastError(),"warm kernel");check(cudaStreamSynchronize(q.stream),"warm sync");
    std::vector<double> v;
    for(int i=0;i<7;++i) {
        check(cudaEventRecord(q.a,q.stream),"launch start");
        for(int j=0;j<repeats;++j) tiny_kernel<<<1,32,0,q.stream>>>(reinterpret_cast<unsigned int*>(q.x));
        check(cudaGetLastError(),"launch");
        check(cudaEventRecord(q.b,q.stream),"launch end");
        check(cudaEventSynchronize(q.b),"launch sync");
        float ms=0;check(cudaEventElapsedTime(&ms,q.a,q.b),"launch elapsed");
        if(!(ms>0) || !std::isfinite(ms)) throw std::runtime_error("invalid launch event timing");
        v.push_back(double(ms)*1000.0/repeats);
    }
    return summarize(v);
}
int main(int argc,char** argv) {
    int dev=0;
    if(argc==3 && !std::strcmp(argv[1],"--device")) {
        char* end=nullptr; long x=std::strtol(argv[2],&end,10);
        if(!end || *end || x<0 || x>1024) {std::fprintf(stderr,"invalid device index\n");return 2;}dev=int(x);
    } else if(argc!=1) {std::fprintf(stderr,"usage: hyperstrata-gpu-probe [--device N]\n");return 2;}
    int n=0;
    cudaError_t have=cudaGetDeviceCount(&n);
    if(have!=cudaSuccess || n<=dev) {
        std::printf("{\"schema\":1,\"available\":false,\"reason\":%s}\n",
          json_string(have==cudaSuccess?"requested CUDA device unavailable":cudaGetErrorString(have)).c_str());
        return 0; // explicit unavailable record, not a measured result
    }
    try {
        check(cudaSetDevice(dev),"set device");
        cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,dev),"properties");
        int driver=0,runtime=0;check(cudaDriverGetVersion(&driver),"driver version");check(cudaRuntimeGetVersion(&runtime),"runtime version");
        size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"VRAM budget");
        static constexpr size_t MiB=size_t(1)<<20;
        // Never eat large fractions of memory, even on a bigger device.
        size_t bytes=std::min<size_t>(64*MiB,free/32);
        bytes=bytes/MiB*MiB;
        if(bytes<4*MiB) throw std::runtime_error("insufficient free VRAM for bounded probe");
        Resource q;
        check(cudaStreamCreateWithFlags(&q.stream,cudaStreamNonBlocking),"create stream");
        check(cudaEventCreate(&q.a),"event a");check(cudaEventCreate(&q.b),"event b");
        check(cudaMalloc((void**)&q.x,bytes),"device buffer x");
        check(cudaMalloc((void**)&q.y,bytes),"device buffer y");
        check(cudaHostAlloc((void**)&q.host,bytes,cudaHostAllocDefault),"pinned host buffer");
        std::memset(q.host,0x55,bytes);check(cudaMemset(q.x,0xaa,bytes),"initialize device buffer");
        auto d2d=copy_speed(q,q.y,q.x,bytes,cudaMemcpyDeviceToDevice);
        auto h2d=copy_speed(q,q.x,q.host,bytes,cudaMemcpyHostToDevice);
        auto d2h=copy_speed(q,q.host,q.x,bytes,cudaMemcpyDeviceToHost);
        if(q.host[0]!=0x55 || q.host[bytes-1]!=0x55)throw std::runtime_error("copy verification failed");
        auto launch=launch_speed(q);
        std::printf("{\"schema\":1,\"available\":true,\"device\":%d,\"name\":%s,\"sm\":%d,\"driver_api_version\":%d,\"runtime_version\":%d,"
                    "\"free_bytes_before\":%llu,\"total_bytes\":%llu,\"copy_bytes_per_iteration\":%llu,\"copy_samples\":7,\"copy_iterations\":16,",
          dev,json_string(p.name).c_str(),10*p.major+p.minor,driver,runtime,
          (unsigned long long)free,(unsigned long long)total,(unsigned long long)bytes);
        print_sample("d2d_payload_GB_s",d2d);std::putchar(',');
        print_sample("pinned_h2d_GB_s",h2d);std::putchar(',');
        print_sample("pinned_d2h_GB_s",d2h);std::putchar(',');
        print_sample("tiny_kernel_device_us_per_launch",launch);
        std::puts(",\"note\":\"Measured copy payload bandwidth, not theoretical VRAM bus bandwidth; CUDA event time per tiny queued kernel, not pure CPU API latency. Not model TPS or kernel qualification.\"}");
        return 0;
    } catch(const std::exception& e) {
        std::printf("{\"schema\":1,\"available\":false,\"reason\":%s}\n",json_string(e.what()).c_str());
        return 0;
    }
}
