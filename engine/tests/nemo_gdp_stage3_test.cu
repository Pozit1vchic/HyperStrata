// Standalone, from project root, VS x64 tools prompt:
// nvcc -std=c++17 -O3 -arch=sm_120 -Iengine/include engine/tests/nemo_gdp_stage3_test.cu -o nemo_gdp_stage3_test.exe
// Run: nemo_gdp_stage3_test.exe [--bench | --host-check]. No model needed.
// The scalar oracle uses FP64 and no CUDA; --host-check tests the oracle, not the GPU.
#include "../src/poly/nemochonk_kernels.cu"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::poly::nemochonk;
using V = std::vector<float>;
static void check(cudaError_t v) { if(v!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(v)); }
struct Buf {
    float *p=nullptr; size_t n;
    explicit Buf(const V& host):n(host.size()) { check(cudaMalloc((void**)&p,n*sizeof(float))); put(host); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&)=delete; Buf& operator=(const Buf&)=delete;
    void put(const V& v) { check(cudaMemcpy(p,v.data(),n*sizeof(float),cudaMemcpyHostToDevice)); }
    V get() const { V v(n);check(cudaMemcpy(v.data(),p,n*sizeof(float),cudaMemcpyDeviceToHost));return v; }
};
static uint32_t seq=10479017;
static V gen(size_t n,float scale) {
    V a(n);
    for(auto& x:a) {seq=seq*1664525u+1013904223u;x=(int(seq>>16)-32768)*(scale/32768.f);}
    return a;
}
struct Case {
    int t,h,d,v,r;
    V q,k,val,alpha,beta,dt,a,s;
    Case(int rows,int heads,int dim,int vd,int rank=3): t(rows),h(heads),d(dim),v(vd),r(rank),
        q(gen(size_t(t)*h*d,0.07f)),k(gen(size_t(t)*r*h*d,0.08f)),
        val(gen(size_t(t)*r*h*v,0.5f)),alpha(gen(t*h,5.f)),beta(gen(t*r*h,6.f)),
        dt(gen(h,0.5f)),a(h),s(gen(size_t(h)*v*d,0.5f)) {
        for(int i=0;i<h;++i) a[i]=-0.05f*(i%4+1);
        // Exercise both softplus branches and almost-open/closed sigmoid.
        for(int i=0;i<t*h;i+=17) alpha[i]=24.f;
        for(int i=0;i<t*r*h;i+=23) beta[i]=(i%2)?80.f:-80.f;
    }
};
static int pop32(unsigned n){int c=0; for(;n;n&=n-1)++c; return c;}
struct Answer { std::vector<double> state,out,snap; };
static Answer oracle(const Case& x,unsigned mask,size_t stride) {
    Answer a;
    a.state.assign(x.s.begin(),x.s.end());a.out.resize(size_t(x.t)*x.h*x.v);
    a.snap.assign(std::max<size_t>(1,size_t(pop32(mask)))*stride,-77.0);
    for(int t=0;t<x.t;++t) {
        for(int h=0;h<x.h;++h) {
            double g=double(x.alpha[t*x.h+h])+double(x.dt[h]);
            g=std::exp((g>20.?g:std::log1p(std::exp(g)))*x.a[h]);
            for(int j=0;j<x.v;++j) {
                double* c=&a.state[(size_t(h)*x.v+j)*x.d];
                for(int u=0;u<x.r;++u) {
                    const double dec=u?1.:g;
                    const size_t ix=(size_t(t)*x.r+u)*x.h+h;
                    double dot=0.;
                    for(int i=0;i<x.d;++i) dot+=c[i]*dec*x.k[ix*x.d+i];
                    double delta=(x.val[ix*x.v+j]-dot)/(1.+std::exp(-double(x.beta[ix])));
                    for(int i=0;i<x.d;++i) c[i]=c[i]*dec+x.k[ix*x.d+i]*delta;
                }
                double out=0.;
                for(int i=0;i<x.d;++i) out+=c[i]*x.q[(size_t(t)*x.h+h)*x.d+i];
                a.out[(size_t(t)*x.h+h)*x.v+j]=out;
            }
        }
        if(t<32 && (mask&(1u<<t))) {
            const size_t start=size_t(pop32(mask&((1u<<t)-1u)))*stride;
            std::copy(a.state.begin(),a.state.end(),a.snap.begin()+start);
        }
    }
    return a;
}
static void check_oracle() {
    Case x(2,1,128,32); const size_t stride=x.s.size()+19;
    std::fill(x.q.begin(),x.q.end(),0);std::fill(x.k.begin(),x.k.end(),0);
    std::fill(x.beta.begin(),x.beta.end(),0);std::fill(x.a.begin(),x.a.end(),0);
    std::fill(x.s.begin(),x.s.end(),0);
    for(int j=0;j<x.v;++j)x.s[j*x.d]=0.5f;
    for(int t=0;t<x.t;++t) {
        x.q[t*x.d]=1;
        for(int u=0;u<3;++u) { x.k[(t*3+u)*x.d]=1;
            for(int j=0;j<x.v;++j)x.val[(t*3+u)*x.v+j]=float(j+t+u);
        }
    }
    auto got=oracle(x,3,stride);
    for(int j=0;j<x.v;++j) {
        double y=0.5;
        for(int t=0;t<2;++t) {
            // g=1, beta=1/2, q=k=e0: after three updates
            // y' = y/8 + v0/8 + v1/4 + v2/2, all exactly representable.
            y=y/8.+(j+t)/8.+(j+t+1)/4.+(j+t+2)/2.;
            if(got.out[t*x.v+j]!=y || got.snap[t*stride+j*x.d]!=y)
                throw std::runtime_error("analytic reference check failed");
        }
        if(got.state[j*x.d]!=y || got.state[j*x.d+1]!=0)
            throw std::runtime_error("analytic reference state failed");
    }
    for(int t=0;t<2;++t) for(size_t i=x.s.size();i<stride;++i)
        if(got.snap[t*stride+i]!=-77.) throw std::runtime_error("snapshot guard failed");
}
static void assess(const V& legacy,const V& cand,const std::vector<double>& ref,const char* label) {
    if(ref.size()!=cand.size() || legacy.size()!=cand.size()) throw std::runtime_error("test geometry");
    if(std::memcmp(cand.data(),legacy.data(),cand.size()*sizeof(float))) {
        for(size_t i=0;i<cand.size();++i) if(std::memcmp(&cand[i],&legacy[i],sizeof(float))) {
            std::fprintf(stderr,"%s[%zu]: old=%a new=%a\n",label,i,legacy[i],cand[i]); break;
        }
        throw std::runtime_error("GPU A/B bit mismatch");
    }
    for(size_t i=0;i<cand.size();++i) if(!std::isfinite(cand[i]) ||
            std::fabs(double(cand[i])-ref[i]) > 3e-4*(1.+std::fabs(ref[i])))
        throw std::runtime_error("GPU / independent FP64 oracle mismatch");
}
template<typename F> static double time_us(F launch,int reps) {
    cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for(int i=0;i<8;++i)launch();check(cudaGetLastError());check(cudaDeviceSynchronize());
    check(cudaEventRecord(a));for(int i=0;i<reps;++i)launch();check(cudaGetLastError());
    check(cudaEventRecord(b));check(cudaEventSynchronize(b));float ms=0;check(cudaEventElapsedTime(&ms,a,b));
    check(cudaEventDestroy(a));check(cudaEventDestroy(b));return 1000.*ms/reps;
}
template<int PER> static void gpu_case(int rows,int heads,int vd,unsigned mask,int rank,bool bench) {
    constexpr int dim=PER*32;
    Case x(rows,heads,dim,vd,rank);
    size_t stride=x.s.size()+37;
    const auto ref=oracle(x,mask,stride);
    Buf q(x.q),k(x.k),v(x.val),a(x.alpha),b(x.beta),dt(x.dt),ssm(x.a),s0(x.s),s1(x.s);
    Buf o0(V(ref.out.size(),-78)),o1(V(ref.out.size(),-79));
    Buf snap0(V(ref.snap.size(),-77)),snap1(V(ref.snap.size(),-77));
    const unsigned blocks=heads*((vd+15)/16);
    auto old_launch=[&]{
        gdp_recurrence_kernel<PER><<<blocks,256,2*dim*sizeof(float)>>>(
            q.p,k.p,v.p,a.p,b.p,dt.p,ssm.p,s0.p,o0.p,rows,heads,dim,vd,rank,
            mask?snap0.p:nullptr,stride,mask);
    };
    old_launch();check(cudaGetLastError());
    // Call the public dispatcher here, not a local reimplementation of the switch.
    gdp_recurrence(q.p,k.p,v.p,a.p,b.p,dt.p,ssm.p,s1.p,o1.p,rows,heads,dim,vd,rank,1e-6f,nullptr,
                   mask?snap1.p:nullptr,stride,mask);
    assess(o0.get(),o1.get(),ref.out,"out");assess(s0.get(),s1.get(),ref.state,"state");
    assess(snap0.get(),snap1.get(),ref.snap,"snapshot");
    if(bench) {
        auto new_launch=[&]{
            gdp_recurrence_stage3_128_kernel<<<dim3(vd/16,heads),256>>>(
                q.p,k.p,v.p,a.p,b.p,dt.p,ssm.p,s1.p,o1.p,rows,heads,vd,nullptr,0,0);
        };
        std::vector<double> t0,t1;const int reps=rows==1?160:20;
        for(int m=0;m<6;++m){
            s0.put(x.s);s1.put(x.s);
            if(m&1){t1.push_back(time_us(new_launch,reps));t0.push_back(time_us(old_launch,reps));}
            else {t0.push_back(time_us(old_launch,reps));t1.push_back(time_us(new_launch,reps));}
        }
        std::sort(t0.begin(),t0.end());std::sort(t1.begin(),t1.end());
        std::printf("GDP T=%d H=%d D=%d V=%d old %.3f us, staged %.3f us (isolated kernels)\n",
                    rows,heads,dim,vd,(t0[2]+t0[3])/2.,(t1[2]+t1[3])/2.);
    }
}
int main(int argc,char** argv){
    try {
        bool bench=argc==2&&!std::strcmp(argv[1],"--bench"),host=argc==2&&!std::strcmp(argv[1],"--host-check");
        if(argc>2 || (argc==2&&!bench&&!host)) throw std::runtime_error("expected --host-check, --bench or no option");
        check_oracle();
        if(host) {std::puts("PASS: independent FP64 oracle against a closed-form 2-row example and snapshot guards. GPU NOT tested.");return 0;}
#ifdef _WIN32
        if(_putenv_s("STRATA_NEMO_CUDA_GDP_STAGE3","1")) throw std::runtime_error("test flag");
#else
        if(setenv("STRATA_NEMO_CUDA_GDP_STAGE3","1",1)) throw std::runtime_error("test flag");
#endif
        int devices=0;check(cudaGetDeviceCount(&devices));if(!devices) throw std::runtime_error("no GPU");
        int count=0;
        for(int rows: {1,2,7,32,97}) for(int vd: {32,96,128,256}) {
            gpu_case<4>(rows,2,vd,0,3,false);++count;
            if(rows<=32) {
                const unsigned mask=1u|(1u<<(rows-1))|(1u<<(rows/2));
                gpu_case<4>(rows,2,vd,mask,3,false);++count;
            }
        }
        gpu_case<2>(7,2,64,5,3,false);++count;  // dim fallback
        gpu_case<4>(3,2,64,5,2,false);++count;  // rank fallback
        gpu_case<4>(1,24,128,0,3,bench);++count;
        gpu_case<4>(32,24,128,0,3,bench);++count;
        std::printf("PASS: %d GPU cases, state/output/snapshots bitwise, plus independent FP64 oracle.\n",count);
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
