// Standalone: nvcc -std=c++17 -O3 -arch=sm_120 -Iengine/include engine/tests/nemo_hc3_regs_test.cu -o nemo_hc3_regs_test.exe
// Run: nemo_hc3_regs_test.exe [--bench]. No server, model or network required.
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
using V=std::vector<float>;
static V gen(size_t n,float scale) {V v(n); for(auto& x:v)x=val()*scale; return v;}
static void ref_check(const V& got, const V& raw, const V& weights, const V& norm,
                      int rows,int width,bool apply_norm) {
    for(int t=0;t<rows;++t){
        const size_t base=size_t(t)*width;
        const float* p=raw.data()+3*base;
        std::vector<double> a(width);
        double ss=0;
        for(int i=0;i<width;++i) {
            a[i]=double(weights[0])*p[i]+double(weights[1])*p[width+i]+double(weights[2])*p[2*width+i];
            ss+=a[i]*a[i];
        }
        const double inv=1.0/std::sqrt(ss/width+1e-6);
        for(int i=0;i<width;++i) {
            const double expected=a[i]*inv*(apply_norm?norm[i]:1.);
            if(!std::isfinite(got[base+i])||std::fabs(got[base+i]-expected)>1.5e-4*(1.+std::fabs(expected)))
                throw std::runtime_error("independent FP64 RMS check failed");
        }
    }
}
static void hc_case(int rows,int width,int mode,bool zero,bool bench) {
    const bool dual=mode&1, nA=mode&2, nB=mode&4, qA=mode&8, qB=mode&16;
    const int n=rows*width, packed=(n/32)*36;
    V hp=gen(3*n,zero?0.f:.3f),hwa=gen(3,.2f),hwb=gen(3,.2f),hna=gen(width,.2f),hnb=gen(width,.2f);
    V hu=gen(n,.2f),hm=gen(9,.02f),hw=gen(3,.04f);
    Buf<float> p0(hp.size()),p1(hp.size()), wa(3),wb(3),na(width),nb(width),u(n),mix(9),w(3);
    Buf<float> a0(n),a1(n),b0(n),b1(n);
    Buf<uint8_t> aq0(packed),aq1(packed),bq0(packed),bq1(packed);
    p0.put(hp);p1.put(hp);wa.put(hwa);wb.put(hwb);na.put(hna);nb.put(hnb);
    u.put(hu);mix.put(hm);w.put(hw);
    a0.fill(0x55);a1.fill(0xaa);b0.fill(0x55);b1.fill(dual?0xaa:0x55);
    aq0.fill(0x55);aq1.fill(qA?0xaa:0x55);bq0.fill(0x55);bq1.fill(dual&&qB?0xaa:0x55);
    const int threads=sum_threads_n(width);
    const float* anorm=nA?na.p:nullptr;
    const float* bnorm=nB?nb.p:nullptr;
    auto old_pre=[&]{
        if(dual)
            hc3_pre_norm_kernel<true><<<rows,threads>>>(p0.p,wa.p,anorm,wb.p,bnorm,a0.p,b0.p,
                qA?aq0.p:nullptr,qB?bq0.p:nullptr,width,rows,1e-6f);
        else
            hc3_pre_norm_kernel<false><<<rows,threads>>>(p0.p,wa.p,anorm,nullptr,nullptr,a0.p,nullptr,
                qA?aq0.p:nullptr,nullptr,width,rows,1e-6f);
    };
    old_pre();ck(cudaGetLastError());
    hc3_pre_norm(p1.p,wa.p,anorm,dual?wb.p:nullptr,bnorm,a1.p,dual?b1.p:nullptr,qA?aq1.p:nullptr,
                 width,rows,1e-6f,nullptr,qB?bq1.p:nullptr);
    equal(a0,a1,"pre A floats");equal(b0,b1,"pre B floats");
    equal(aq0,aq1,"pre A Q8 bytes");equal(bq0,bq1,"pre B Q8 bytes");
    ref_check(a1.get(),hp,hwa,hna,rows,width,nA);
    if(dual) ref_check(b1.get(),hp,hwb,hnb,rows,width,nB);

    if(bench) {
        auto new_pre=[&]{hc3_pre_regs_kernel<true><<<rows,1024>>>(p1.p,wa.p,anorm,wb.p,bnorm,a1.p,b1.p,
                                                                  aq1.p,bq1.p,1e-6f);};
        pair_bench(rows==1?"HC3 dual pre, rows=1":"HC3 dual pre, rows=64",old_pre,new_pre);
    }
    a0.fill(0x55);a1.fill(0xaa);aq0.fill(0x55);aq1.fill(qA?0xaa:0x55);
    auto old_write=[&]{hc3_write_ffn_norm_kernel<<<rows,threads>>>(p0.p,mix.p,w.p,u.p,wa.p,anorm,a0.p,
                                                                  qA?aq0.p:nullptr,width,rows,1e-6f);};
    old_write();ck(cudaGetLastError());
    hc3_write_ffn_norm(p1.p,mix.p,w.p,u.p,wa.p,anorm,a1.p,qA?aq1.p:nullptr,width,rows,1e-6f,nullptr);
    equal(p0,p1,"write residual");equal(a0,a1,"write floats");equal(aq0,aq1,"write Q8 bytes");
    ref_check(a1.get(),p1.get(),hwa,hna,rows,width,nA);
    if(bench) {
        // The small mixing matrix is contractive; both repeated runs stay finite.
        auto new_write=[&]{hc3_write_ffn_regs_kernel<<<rows,1024>>>(p1.p,mix.p,w.p,u.p,wa.p,anorm,a1.p,aq1.p,1e-6f);};
        pair_bench(rows==1?"HC3 FFN, rows=1":"HC3 FFN, rows=64",old_write,new_write);
    }
}
int main(int argc,char** argv){
    try{
        if(argc>2 || (argc==2 && std::strcmp(argv[1],"--bench"))) throw std::runtime_error("expected --bench or no option");
        bench_enabled=argc==2;
#ifdef _WIN32
        if(_putenv_s("STRATA_NEMO_CUDA_HC3_REGS","1")) throw std::runtime_error("test flag");
#else
        if(setenv("STRATA_NEMO_CUDA_HC3_REGS","1",1)) throw std::runtime_error("test flag");
#endif
        int devices=0;ck(cudaGetDeviceCount(&devices));if(!devices) throw std::runtime_error("no GPU");
        int cases=0;
        for(int mode=0;mode<32;++mode) for(int rows: {1,7}){
            hc_case(rows,3072,mode,false,false);++cases;
        }
        hc_case(1,3072,31,true,false);++cases;
        hc_case(7,2048,31,false,false);++cases;hc_case(4,4096,31,false,false);++cases;
        hc_case(1,3072,31,false,bench_enabled);++cases;hc_case(64,3072,31,false,bench_enabled);++cases;
        std::printf("PASS: %d cases; pre/FFN outputs, Q8 bytes and residuals match; FP64 RMS reference.\n",cases);
        return 0;
    } catch (const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
