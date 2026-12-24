// Standalone CUDA-only A/B test. Build FROM PROJECT ROOT in a VS x64 tools prompt:
// nvcc -std=c++17 -O3 -arch=sm_120 -Iengine/include engine/tests/nemo_decode_v2_parity.cu -o nemo_decode_v2_parity.exe
// Run: nemo_decode_v2_parity.exe [--bench] . No model or running server needed.
// --bench reports isolated kernel times, NOT model tokens/s. Close other GPU jobs.
// Include this TU just for the test: compare public candidate dispatch with the
// unchanged kernels, including the split stage. Do NOT also link the engine TU.
#include "../src/poly/nemochonk_kernels.cu"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::poly::nemochonk;

static void ck(cudaError_t v) {
    if (v != cudaSuccess) throw std::runtime_error(cudaGetErrorString(v));
}
template<class T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count): n(count) { ck(cudaMalloc((void**)&p, n*sizeof(T))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    void put(const std::vector<T>& src) {
        if (src.size()!=n) throw std::runtime_error("test size mismatch");
        ck(cudaMemcpy(p,src.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    void fill(int b) { ck(cudaMemset(p,b,n*sizeof(T))); }
    std::vector<T> get() const {
        std::vector<T> v(n); ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return v;
    }
};
static uint32_t rnd=234981u;
static float val() {
    rnd=1664525u*rnd+1013904223u;
    return (int((rnd>>16)&65535u)-32768) * (1.0f/4096.0f);
}
template<class T> static void equal(const Buf<T>& x, const Buf<T>& y, const char* label) {
    const auto a=x.get(), b=y.get();
    if (std::memcmp(a.data(),b.data(),a.size()*sizeof(T))) throw std::runtime_error(label);
}

static bool bench_enabled=false;
template<class F> static double us_per_launch(F fn) {
    constexpr int reps=400;
    cudaEvent_t a{},b{};
    ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    for(int i=0;i<32;++i) fn();
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    ck(cudaEventRecord(a));
    for(int i=0;i<reps;++i) fn();
    ck(cudaGetLastError());ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));
    float ms=0;ck(cudaEventElapsedTime(&ms,a,b));ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));
    return ms*1000.0/reps;
}
template<class A,class B> static void pair_bench(const char* label,A a,B b) {
    std::vector<double> ua,ub;
    for(int i=0;i<6;++i) {
        if(i&1){ub.push_back(us_per_launch(b));ua.push_back(us_per_launch(a));}
        else {ua.push_back(us_per_launch(a));ub.push_back(us_per_launch(b));}
    }
    std::sort(ua.begin(),ua.end());std::sort(ub.begin(),ub.end());
    std::printf("%s: original %.3f us, candidate %.3f us (median, kernel only)\n",
                label,(ua[2]+ua[3])*0.5,(ub[2]+ub[3])*0.5);
}

static void gate_case(int width,int rows,bool zero) {
    const int heads=24, n=heads*rows*width;
    Buf<float> o(n), g(n), norm(heads*width), old(n), cand(n);
    Buf<uint8_t> oq(n/32*36),cq(n/32*36);
    std::vector<float> ov(n),gv(n),nv(norm.n);
    for (int i=0;i<n;++i) {
        ov[i]=zero?0.0f:val();
        gv[i]=(i%17==0)?80.0f:(i%23==0?-80.0f:val());
    }
    for (auto& f:nv) f=val();
    o.put(ov);g.put(gv);norm.put(nv);
    old.fill(0x55);cand.fill(0xaa);oq.fill(0x55);cq.fill(0xaa);
    dim3 grid(rows,heads);
    gdp_gate_norm_q8_kernel<<<grid,128,(size_t)width*sizeof(float)>>>(o.p,g.p,norm.p,old.p,oq.p,rows,heads,width,1e-6f);
    ck(cudaGetLastError());
    gdp_gate_norm_q8(o.p,g.p,norm.p,cand.p,cq.p,rows,heads,width,1e-6f,nullptr);
    equal(old,cand,"GDP float bit mismatch");equal(oq,cq,"GDP Q8_1 byte mismatch");
    if(bench_enabled && rows==1 && !zero && (width==128 || width==256)) {
        pair_bench(width==128?"GDP gate Q8, width 128":"GDP gate Q8, width 256",
            [&]{gdp_gate_norm_q8_kernel<<<grid,128,(size_t)width*sizeof(float)>>>(
                o.p,g.p,norm.p,old.p,oq.p,rows,heads,width,1e-6f);},
            [&]{gdp_gate_norm_q8_narrow_kernel<<<grid,128>>>(
                o.p,g.p,norm.p,cand.p,cq.p,heads,width,1e-6f);});
    }
}

static void att_case(int keys,int mode) {
    const int dim=256, heads=16, n=heads*dim, pos=keys-1;
    const bool dense=(mode==0);
    Buf<float> q(n), old(n), cand(n);
    Buf<uint16_t> k(keys*dim),v(keys*dim);
    Buf<int32_t> sel(keys);
    std::vector<float> qv(n);
    std::vector<uint16_t> kv(k.n),vv(v.n);
    std::vector<int32_t> sv(keys);
    for(auto& f:qv) f=val()*0.1f;
    for(size_t i=0;i<kv.size();++i) {
        kv[i]=__half_as_ushort(__float2half(val()));
        vv[i]=__half_as_ushort(__float2half(val()));
    }
    for(int i=0;i<keys;++i) sv[i]=(mode==2)?-1:(i%17==0?-1:(i%13==0?keys:keys-i-1));
    q.put(qv);k.put(kv);v.put(vv);sel.put(sv);
    const int splits=std::max(1,std::min(32,(keys+63)/64)),per=(keys+splits-1)/splits;
    Buf<float> a(heads*splits*(dim+2)),b(a.n);
    float* pm=a.p;
    float* pl=pm+heads*splits;
    float* pa=pl+heads*splits;
    old.fill(0x55); cand.fill(0xaa);
    attend_split_kernel<<<dim3(splits,heads),32>>>(q.p,k.p,v.p,sel.p,keys,dense?1:0,pos,heads,0.0625f,splits,per,pm,pl,pa);
    ck(cudaGetLastError());
    attend_split_combine_kernel<<<heads,256>>>(pm,pl,pa,heads,splits,dim,old.p);
    ck(cudaGetLastError());
    attend(q.p,k.p,v.p,dense?nullptr:sel.p,keys,keys,dense?1:0,pos,1,heads,dim,0.0625f,cand.p,b.p,nullptr);
    equal(old,cand,"attention bit mismatch");
    if(bench_enabled && dense && keys==2048) {
        pair_bench("attention combine, 16 heads / 32 splits",
            [&]{attend_split_combine_kernel<<<heads,256>>>(pm,pl,pa,heads,splits,dim,old.p);},
            [&]{attend_split_combine_warp_kernel<<<heads,256>>>(pm,pl,pa,splits,cand.p);});
    }
}
int main(int argc,char** argv) {
    try {
        if (argc>2 || (argc==2 && std::strcmp(argv[1],"--bench")))
            throw std::runtime_error("usage: nemo_decode_v2_parity [--bench]");
        bench_enabled=argc==2;
#ifdef _WIN32
        if(_putenv_s("STRATA_NEMO_ATTN_SPLIT","1")||_putenv_s("STRATA_NEMO_CUDA_DECODE_V2","1"))
            throw std::runtime_error("cannot set test flags");
#else
        if(setenv("STRATA_NEMO_ATTN_SPLIT","1",1)||setenv("STRATA_NEMO_CUDA_DECODE_V2","1",1))
            throw std::runtime_error("cannot set test flags");
#endif
        int device_count=0; ck(cudaGetDeviceCount(&device_count));
        if(device_count<1) throw std::runtime_error("CUDA device missing; tests NOT run");
        for(int w=32;w<=288;w+=32) for(int rows: {1,2}) for(bool zero: {false,true}) gate_case(w,rows,zero);
        for(int keys: {1,32,64,65,127,129,511,1024,2048}) for(int mode=0;mode<3;++mode) att_case(keys,mode);
        std::puts("PASS: 36 GDP cases (f32 and Q8_1 byte-for-byte), 27 split-attention cases (f32 bit-for-bit).");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n", e.what()); return 1; }
}
