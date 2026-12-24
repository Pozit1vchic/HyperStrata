// Locally measured profile only. Linked with the engine's exact strata_poly_kernels library.
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
#include "qualification.hpp"
#include "../../poly/nemochonk_kernels.hpp"
#include "strata/poly/kernels.hpp"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <numeric>
#include <stdexcept>
using namespace hyperstrata_internal::hks;
namespace nemo=strata::poly::nemochonk;
namespace fs=std::filesystem;
using V=std::vector<float>;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buf {
    T* p=nullptr; size_t n; explicit Buf(size_t n):n(n){ck(cudaMalloc((void**)&p,n*sizeof(T)));}
    Buf(const Buf&)=delete;~Buf(){if(p)cudaFree(p);}
    void put(const std::vector<T>& v){if(v.size()!=n)throw std::runtime_error("fixture size");ck(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    void clear(int x){ck(cudaMemset(p,x,n*sizeof(T)));}
    std::vector<T> get(){std::vector<T> v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
struct Image {V a,b,state;std::vector<uint8_t> aq,bq;};
template<class T> bool bits(const std::vector<T>& a,const std::vector<T>& b){
    return a.size()==b.size() && (a.empty()||std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0);
}
bool equal(const Image& a,const Image& b){
    for(auto* x:{&a.a,&a.b,&a.state}) for(float v:*x) if(!std::isfinite(v))return false;
    return bits(a.a,b.a)&&bits(a.b,b.b)&&bits(a.state,b.state)&&bits(a.aq,b.aq)&&bits(a.bq,b.bq);
}
template<class Derived> struct Timed {
    void checked(int reps,int mode){
        auto& self=*static_cast<Derived*>(this);
        qualification_mode(mode,self.key);for(int i=0;i<reps;++i)self.run();
        ck(cudaStreamSynchronize(self.stream));if(qualification_visits()!=static_cast<unsigned long long>(reps))throw std::runtime_error("actual dispatcher not selected");
    }
    double measure(int mode,bool isolated){
        auto& f=*static_cast<Derived*>(this);f.reset(0);qualification_mode(mode,f.key);
        const int reps=repeat_for(f.key);
        // Includes public dispatch, actual GPU execution and synchronization. Both variants use resident inputs.
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<reps;++i){f.run();if(isolated)ck(cudaStreamSynchronize(f.stream));}
        if(!isolated)ck(cudaStreamSynchronize(f.stream));
        auto end=std::chrono::steady_clock::now();
        if(qualification_visits()!=static_cast<unsigned long long>(reps))throw std::runtime_error("dispatch counter");
        double ns=std::chrono::duration<double,std::nano>(end-start).count();
        if(!(ns>0 && ns<1e12))throw std::runtime_error("invalid wall time");
        return ns;
    }
};
struct Fixture:Timed<Fixture>{
    Key key;std::mt19937 rng; size_t n,nstate;
    Buf<float> input,other,weights,wb,norma,normb,update,mix,x,k,v,alpha,beta,dt,ssm,state,out,bout;
    Buf<uint8_t> qa,qb;V initial;cudaStream_t stream=nullptr;
    V gen(size_t count,float scale){V a(count);for(auto& i:a)i=scale*float(int(rng()%2049)-1024)/1024.f;return a;}
    Fixture(Key key,unsigned seed,bool zero):key(key),rng(seed),
        n(size_t(key.rows)*key.width*std::max(1,key.heads)),
        nstate(key.op==Op::recur?size_t(key.heads)*key.width*128:(key.op==Op::ffn?3*n:1)),
        input(key.op==Op::pre?3*n:n),other(n),weights(3),wb(3),
        norma(key.op==Op::gate?n:size_t(key.width)),normb(key.width),update(n),mix(9),
        x(key.op==Op::recur?size_t(key.heads)*128:1),k(key.op==Op::recur?3*x.n:1),
        v(key.op==Op::recur?3*n:1),alpha(std::max(1,key.heads)),beta(std::max(1,3*key.heads)),
        dt(std::max(1,key.heads)),ssm(std::max(1,key.heads)),state(nstate),out(n),bout(n),
        qa(n*36/32),qb(n*36/32),initial(gen(nstate,zero?0.f:.3f)){
        input.put(gen(input.n,zero?0.f:.7f));auto gates=gen(other.n,5.f);
        for(size_t i=0;i<gates.size();i+=17)gates[i]=(i&1)?80.f:-80.f;
        other.put(gates);norma.put(gen(norma.n,.9f));normb.put(gen(normb.n,.9f));
        weights.put(gen(3,.2f));wb.put(gen(3,.2f));update.put(gen(n,zero?0.f:.003f));
        mix.put(V{1,0,0,0,1,0,0,0,1});x.put(gen(x.n,zero?0.f:.03f));k.put(gen(k.n,.03f));
        v.put(gen(v.n,.3f));alpha.put(gen(alpha.n,2.f));beta.put(gen(beta.n,4.f));dt.put(gen(dt.n,.2f));ssm.put(V(ssm.n,-.09f));
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Fixture(){if(stream)cudaStreamDestroy(stream);}
    void reset(int sentinel){state.put(initial);out.clear(sentinel);bout.clear(sentinel);qa.clear(sentinel);qb.clear(sentinel);ck(cudaDeviceSynchronize());}
    void run(){const Key& s=key;void* st=(void*)stream;constexpr float eps=1e-6f;
        switch(s.op){
        case Op::attn:case Op::conv:case Op::moe:case Op::pack:throw std::logic_error("wrong fixture for attention");
        case Op::gate:nemo::gdp_gate_norm_q8(input.p,other.p,norma.p,out.p,qa.p,s.rows,s.heads,s.width,eps,st);break;
        case Op::pre:{bool dual=(s.mode&1)!=0;nemo::hc3_pre_norm(input.p,weights.p,norma.p,dual?wb.p:nullptr,dual?normb.p:nullptr,
                       out.p,dual?bout.p:nullptr,qa.p,s.width,s.rows,eps,st,(s.mode&16)?qb.p:nullptr);break;}
        case Op::ffn:nemo::hc3_write_ffn_norm(state.p,mix.p,weights.p,update.p,wb.p,norma.p,out.p,qa.p,s.width,s.rows,eps,st);break;
        case Op::recur:nemo::gdp_recurrence(x.p,k.p,v.p,alpha.p,beta.p,dt.p,ssm.p,state.p,out.p,s.rows,s.heads,128,s.width,3,eps,st,nullptr,0,0);break;
        }
    }
    Image image(){Image y;y.a=out.get();if(key.op!=Op::recur)y.aq=qa.get();
        if(key.op==Op::pre && key.mode&1)y.b=bout.get();
        if(key.op==Op::pre && key.mode&16)y.bq=qb.get();
        if(key.op==Op::recur||key.op==Op::ffn)y.state=state.get();
        return y;}
};
// The full GDP recurrent state survives calls. All requested snapshots are compared separately,
// including guard padding, with distinct sentinels. No snapshot unqualified by mask/stride.
int occupied_slots(unsigned mask){int slots=0;for(;mask;mask&=mask-1)++slots;return slots;}
struct Recurrence:Timed<Recurrence>{
    Key key;std::mt19937 rng;size_t ns,stride;
    Buf<float> q,k,v,alpha,beta,dt,a,state,out,snap;V initial;cudaStream_t stream=nullptr;
    V gen(size_t n,float scale){V a(n);for(auto& x:a)x=scale*float(int(rng()%2049)-1024)/1024.f;return a;}
    Recurrence(Key key,unsigned seed,bool zero):key(key),rng(seed),ns(size_t(key.heads)*128*128),stride(key.mode?size_t(key.context):ns+64),
        q(size_t(key.rows)*key.heads*128),k(3*q.n),v(k.n),alpha(size_t(key.rows)*key.heads),beta(3*alpha.n),
        dt(key.heads),a(key.heads),state(ns),out(q.n),snap(key.mode?(size_t(occupied_slots(unsigned(key.mode))-1)*stride+ns+64):1),
        initial(gen(ns,zero?0.0f:.3f)){
        q.put(gen(q.n,zero?0.0f:.03f));k.put(gen(k.n,.03f));v.put(gen(v.n,.3f));
        alpha.put(gen(alpha.n,2.f));beta.put(gen(beta.n,4.f));dt.put(gen(dt.n,.2f));a.put(V(a.n,-.09f));
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Recurrence(){if(stream)cudaStreamDestroy(stream);}
    int sentinel=0;
    void reset(int x){sentinel=x;state.put(initial);out.clear(x);snap.clear(x);ck(cudaDeviceSynchronize());}
    void run(){
        nemo::gdp_recurrence(q.p,k.p,v.p,alpha.p,beta.p,dt.p,a.p,state.p,out.p,key.rows,key.heads,128,128,3,1e-6f,
            (void*)stream,key.mode?snap.p:nullptr,stride,unsigned(key.mode));
    }
    Image image(){Image im;im.a=out.get();im.state=state.get();
        if(key.mode){
            const int slots=occupied_slots(unsigned(key.mode));
            const uint32_t fill=uint32_t(sentinel&255)*0x01010101u;
            // Do not download the other layers' potentially hundreds of MiB of
            // unused padding. Inspect all state words and neighboring 64-float guards.
            std::vector<float> state_and_guard(ns+64);
            for(int t=0;t<slots;t++){
                ck(cudaMemcpy(state_and_guard.data(),snap.p+size_t(t)*stride,(ns+64)*sizeof(float),cudaMemcpyDeviceToHost));
                im.b.insert(im.b.end(),state_and_guard.begin(),state_and_guard.begin()+ns);
                for(size_t i=ns;i<ns+64;i++){uint32_t x;std::memcpy(&x,&state_and_guard[i],4);
                    if(x!=fill)throw std::runtime_error("GDP touched snapshot guard");}
            }
        }
        return im;
    }
};
struct Conv:Timed<Conv>{
    Key key;std::mt19937 rng;int qch,kch,vch;
    Buf<float> q,k,v,weights,state,qo,ko,vo;V initial;cudaStream_t stream=nullptr;
    V gen(size_t n,float scale){V a(n);for(auto& x:a)x=scale*float(int(rng()%2049)-1024)/1024.f;return a;}
    Conv(Key key,unsigned seed,bool zero):key(key),rng(seed),qch(key.heads*128),kch(3*qch),vch(kch),
        q(size_t(key.rows)*qch),k(size_t(key.rows)*kch),v(k.n),weights(size_t(qch+kch+vch)*4),
        state(size_t(qch+kch+vch)*3),qo(q.n),ko(k.n),vo(v.n),initial(gen(state.n,zero?0.f:.6f)){
        q.put(gen(q.n,zero?0.f:3.f));k.put(gen(k.n,zero?0.f:2.f));v.put(gen(v.n,zero?0.f:.6f));weights.put(gen(weights.n,.4f));
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Conv(){if(stream)cudaStreamDestroy(stream);}
    void reset(int x){state.put(initial);qo.clear(x);ko.clear(x);vo.clear(x);ck(cudaDeviceSynchronize());}
    void run(){
        const float sc=1.f/std::sqrt(128.f);void* st=(void*)stream;
        if(nemo::gdp_try_conv3_norm(q.p,k.p,v.p,state.p,weights.p,qo.p,ko.p,vo.p,key.rows,key.heads,128,128,3,1e-6f,sc,st))return;
        if(key.rows==1)nemo::gdp_conv3_silu_decode(q.p,k.p,v.p,state.p,state.p+3*qch,state.p+3*(qch+kch),
            weights.p,weights.p+4*qch,weights.p+4*(qch+kch),qo.p,ko.p,vo.p,qch,kch,vch,st);
        else{
            // Same baseline APIs as engine; use fused dual-QK norm on all rows, even
            // when the engine would launch two row-norm kernels. This is the more
            // conservative non-graph launch comparison.
            strata::poly::conv4_silu(q.p,state.p,weights.p,qo.p,qch,key.rows,st);
            strata::poly::conv4_silu(k.p,state.p+3*qch,weights.p+4*qch,ko.p,kch,key.rows,st);
            strata::poly::conv4_silu(v.p,state.p+3*(qch+kch),weights.p+4*(qch+kch),vo.p,vch,key.rows,st);
        }
        nemo::l2_norm_qk_decode(qo.p,ko.p,key.rows*key.heads,key.rows*3*key.heads,128,1e-6f,sc,1.f,st);
    }
    Image image(){Image im;im.a=qo.get();im.b=ko.get();auto vv=vo.get();im.b.insert(im.b.end(),vv.begin(),vv.end());im.state=state.get();return im;}
};
// Exact original resident/cold blend + latent projection in decode; weight bytes are
// finite Q8_0 blocks (34 bytes). Scratch is existing private Q8_1 workspace.
struct Moe:Timed<Moe>{
    Key key;std::mt19937 rng;Buf<float> gpu,cpu,norm,residual,fo,mix,wmix;Buf<uint8_t> weights,scratch;
    V initial,route;cudaStream_t stream=nullptr;
    V gen(size_t n,float scale){V a(n);for(auto& x:a)x=scale*float(int(rng()%2049)-1024)/1024.f;return a;}
    Moe(Key key,unsigned seed,bool zero):key(key),rng(seed),gpu(size_t(std::max(1,key.heads))*key.width),
        cpu(key.width),norm(key.width),residual(3*3072),fo(3072),mix(9),wmix(3),
        weights(size_t(3072)*(key.width/32)*34),scratch(size_t(key.width/32)*36),
        initial(gen(residual.n,zero?0.f:.3f)),route(std::max(1,key.heads)){
        gpu.put(gen(gpu.n,zero?0.f:.05f));cpu.put(gen(cpu.n,zero?0.f:.05f));norm.put(gen(norm.n,.8f));
        fo.put(gen(fo.n,zero?0.f:.01f));mix.put(V{.99f,.001f,.002f,.003f,.99f,.002f,.001f,.002f,.99f});
        wmix.put(gen(3,.03f));for(auto& w:route)w=float(rng()%1000)/10000.f;
        std::vector<uint8_t> matrix(weights.n);
        for(size_t i=0;i<matrix.size();i+=34){
            const uint16_t half=uint16_t((5u+rng()%5u)<<10); // finite positive scales
            matrix[i]=uint8_t(half);matrix[i+1]=uint8_t(half>>8);
            for(size_t j=2;j<34;j++)matrix[i+j]=uint8_t(int(rng()%255)-127);
        }weights.put(matrix);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Moe(){if(stream)cudaStreamDestroy(stream);}
    void reset(int x){residual.put(initial);scratch.clear(x);ck(cudaDeviceSynchronize());}
    void run(){
        if(!nemo::decode_moe_combine_latent_hc3(gpu.p,route.data(),key.heads,key.mode?cpu.p:nullptr,norm.p,
            weights.p,residual.p,fo.p,mix.p,wmix.p,scratch.p,3072,key.width,1e-6f,(void*)stream))
            throw std::runtime_error("actual MoE epilogue rejected fixture");
    }
    Image image(){Image im;im.state=residual.get();return im;}
};
// Finite half-bit fixtures exercise nonconstant K/V, near-ties, signed zero, nonzero maxima
// and invalid sparse indices. The production function consumes resident FP16 bits directly.
// Production grouped MoE intermediate, NOT model throughput. Full packed codes and all
// scales must match the old public entry with a different sentinel (no unwritten data).
struct Pack:Timed<Pack>{
    Key key;std::mt19937 rng;size_t n;Buf<float> in;Buf<uint8_t> out;int sentinel=0;
    cudaStream_t stream=nullptr;
    Pack(Key k,unsigned seed,bool zero):key(k),rng(seed),n(size_t(k.rows)*k.width),in(n),
        out(n+(n/32)*sizeof(float)+64){
        V a(n);
        for(size_t i=0;i<n;++i) {
            a[i]=zero?0.f:float(int(rng()%65537)-32768)/512.f;
            if(!zero && (i/32)%13==0) a[i]=0; // zero blocks
            if(!zero && i%129==37) a[i]=-1.e30f;
            if(!zero && i%139==19) a[i]=1.e30f;
        }
        in.put(a);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Pack(){if(stream)cudaStreamDestroy(stream);}
    void reset(int x){sentinel=x;out.clear(x);ck(cudaDeviceSynchronize());}
    void run(){nemo::sqrelu_i8_quantize_q8(in.p,key.rows,key.width,out.p,16.f,(void*)stream);}
    Image image(){Image im;auto bytes=out.get();
        if(std::any_of(bytes.end()-64,bytes.end(),[&](uint8_t v){return v!=uint8_t(sentinel);}))
            throw std::runtime_error("pack wrote beyond live output");
        im.aq.assign(bytes.begin(),bytes.begin()+n);
        im.a.resize(n/32);std::memcpy(im.a.data(),bytes.data()+n,im.a.size()*sizeof(float));
        return im;
    }
};
struct Attention:Timed<Attention>{
    Key key;Buf<float> q,out,scratch;Buf<uint16_t> kc,vc;Buf<int32_t> sel;cudaStream_t stream=nullptr;
    Attention(Key key,unsigned seed,bool zero):key(key),q(size_t(key.width)*key.heads*key.rows),
        out(q.n),scratch(size_t(key.heads)*32*(key.width+2)),kc(size_t(key.context)*key.width),vc(kc.n),
        sel(std::max(1,key.topk)){
        std::mt19937 rng(seed);V qv(q.n);for(auto& x:qv)x=zero?0.0f:float(int(rng()%2049)-1024)/512.0f;q.put(qv);
        std::vector<uint16_t> v(kc.n);
        for(auto* dest:{&kc,&vc}){
            for(auto& u:v){
                const unsigned r=rng();
                const unsigned magnitude=(r%29==0)?0:((8u+(r>>16)%9u)<<10)|(r&1023u);
                u=static_cast<uint16_t>((r&0x8000u)|magnitude);
            }dest->put(v);
        }
        // Seeded sparse rows include repeated, valid, excluded/future and negative keys.
        // On one parity fixture all selected keys are excluded, probing zero mass for the whole head.
        std::vector<int32_t> ids(sel.n);
        if(seed==975 && key.mode) {
            // Timed topology: exact count of distinct, unordered, valid keys. Exceptional keys only for parity.
            std::vector<int32_t> all(key.context);std::iota(all.begin(),all.end(),0);
            std::shuffle(all.begin(),all.end(),rng);std::copy_n(all.begin(),ids.size(),ids.begin());
        } else for(size_t i=0;i<ids.size();++i){
            ids[i]=zero?-1:(i%11==0?-1:(i%13==0?key.context:(i%19==0?0:int(rng()%key.context))));
        }sel.put(ids);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Attention(){if(stream)cudaStreamDestroy(stream);}
    void reset(int sentinel){out.clear(sentinel);scratch.clear(sentinel);ck(cudaDeviceSynchronize());}
    void run(){
        const auto& k=key;bool dense=k.mode==0;
        nemo::attend(q.p,kc.p,vc.p,dense?nullptr:sel.p,k.topk,k.topk,dense?k.rows:0,
            k.context-k.rows,k.rows,k.heads,k.width,0.0625f,out.p,scratch.p,(void*)stream);
    }
    Image image(){Image im;im.a=out.get();return im;} // scratch is private workspace, not a model output.
};
// Diagnostic timing separate from HKS selection and public request tokens/sec.
// Two CUDA events around a queued stream interval: includes any launch-starved
// gaps. This is not a GPU utilization counter or a substitute for an Nsight trace.
struct BenchEvent {
    cudaEvent_t p=nullptr;
    BenchEvent(){ck(cudaEventCreate(&p));}
    BenchEvent(const BenchEvent&)=delete;
    ~BenchEvent(){if(p)cudaEventDestroy(p);}
};
template<class D> void report_stream_interval(D& f) {
    BenchEvent start,end; std::array<double,pairs> values[2]{};
    const int reps=repeat_for(f.key);
    for(int i=0;i<pairs;++i) for(int j=0;j<2;++j){
        const int mode=(i+j)&1;
        f.reset(0);qualification_mode(mode,f.key);
        ck(cudaEventRecord(start.p,f.stream));
        for(int k=0;k<reps;++k)f.run();
        ck(cudaEventRecord(end.p,f.stream));ck(cudaEventSynchronize(end.p));
        if(qualification_visits()!=static_cast<unsigned long long>(reps))throw std::runtime_error("device interval dispatch count");
        float ms=0;ck(cudaEventElapsedTime(&ms,start.p,end.p));
        if(!std::isfinite(ms)||ms<0)throw std::runtime_error("invalid CUDA interval");
        values[mode][i]=double(ms)*1000.0/reps;
    }
    for(int mode=0;mode<2;++mode){
        auto t=values[mode];std::sort(t.begin(),t.end());
        std::cerr<<"[HKS microbench] op="<<dtype(f.key.op)<<" route_rows="<<f.key.rows
                 <<" width="<<f.key.width<<" variant="<<(mode?"tiled":"baseline")
                 <<" cuda_stream_interval_us_per_pack_p50="<<(t[7]+t[8])/2.0
                 <<" batches="<<pairs<<" calls_per_batch="<<reps<<" input=resident-synthetic\n";
    }
}
template<class D> Record qualify(Key k) {
    for(int fixture=0;fixture<4;++fixture){D data(k,73+fixture*99,fixture==0);
        const int calls=(k.op==Op::conv||k.op==Op::recur||k.op==Op::moe)?3:1;
        data.reset(0x55);data.checked(calls,0);auto a=data.image();
        data.reset(0xaa);data.checked(calls,1);if(!equal(a,data.image()))throw std::runtime_error(std::string("nonfinite or bitwise parity failed: ")+dtype(k.op));
    }
    D bench(k,975,false);Record r{k,{},false};
    bench.reset(0);bench.checked(8,0);bench.reset(0);bench.checked(8,1);
    // AB/BA counterbalances drift; raw paired totals are kept, not only the best round.
    for(int i=0;i<pairs;++i){
        auto pair=[&](Times& t,bool isolated,bool flip){
            if(flip){t.new_ns[i]=bench.measure(1,isolated);t.old_ns[i]=bench.measure(0,isolated);}
            else{t.old_ns[i]=bench.measure(0,isolated);t.new_ns[i]=bench.measure(1,isolated);}
        };
        // Alternate both the branch order and the order of the two timing regimes.
        if(i&1){pair(r.isolated,true,true);pair(r.times,false,true);}
        else{pair(r.times,false,false);pair(r.isolated,true,false);}
    }
    if(k.op==Op::pack)report_stream_interval(bench);
    qualification_mode(-1,k);r.fast=choose(r.times)&&choose(r.isolated);return r;
}
// H:ROWS:CTX:TOPK; CTX includes this call's final query. TOPK=0 requests dense.
Key attention_arg(std::string arg){
    if(arg.empty()||arg.size()>48||arg.front()==':'||arg.back()==':'||std::count(arg.begin(),arg.end(),':')!=3||arg.find("::")!=std::string::npos||arg.find_first_not_of("0123456789:")!=std::string::npos)
        throw std::invalid_argument("attention shape must be H:ROWS:CTX:TOPK");
    std::replace(arg.begin(),arg.end(),':',' ');std::istringstream in(arg);Key k{Op::attn,0,0,256,0,0,0};std::string more;
    if(!(in>>k.heads>>k.rows>>k.context>>k.topk)||in>>more)throw std::invalid_argument("invalid attention shape");
    k.mode=k.topk>0?1:0;if(!allowed(k))throw std::invalid_argument("unsupported attention shape");return k;
}
double median_ratio(const Times& t){std::array<double,pairs> r{};
    for(int i=0;i<pairs;i++)r[i]=t.new_ns[i]/t.old_ns[i];
    std::sort(r.begin(),r.end());return (r[7]+r[8])/2.0;
}
int main(int argc,char** argv){
    try{
        if(argc==3 && std::string(argv[1])=="--inspect"){
            Book b;if(!load(argv[2],b))throw std::runtime_error("invalid, expired or missing profile");
            std::cout<<"structurally valid profile; SM "<<b.id.sm<<", driver "<<b.id.driver_build<<", runtime "<<b.id.runtime<<", CPU "<<b.id.host<<"\n";
            for(const auto& r:b.rows)std::cout<<dtype(r.key.op)<<" rows="<<r.key.rows<<" heads="<<r.key.heads<<" width="<<r.key.width<<" mode="<<r.key.mode<<" context="<<r.key.context<<" topk="<<r.key.topk<<": "<<(r.fast?"candidate":"baseline")<<"  median time ratio (queued / isolated): "<<median_ratio(r.times)<<" / "<<median_ratio(r.isolated)<<"\n";
            Identity here;const bool matches=current_identity(here)&&here==b.id;
            std::cout<<(matches?"matches current GPU/build":"does NOT match current GPU/build (or GPU unavailable)")<<"\n";return 0;
        }
        if(argc<3 || std::string(argv[1])!="--output"){
            std::cerr<<"Usage: hyper-hks-qualify --output NEW-FILE [GPU-INDEX] [--attn H:ROWS:CTX:TOPK ...] [--only FAMILY ...] [--pack-rows N ...] [--snapshot-stride FLOATS] | --inspect FILE\n";return 2;
        }
        int idx=0,next=3;
        if(next<argc && std::string(argv[next]).rfind("--",0)!=0){std::string arg=argv[next++];size_t used=0;idx=std::stoi(arg,&used);if(idx<0||used!=arg.size())return 2;}
        std::vector<Key> attn_keys,pack_keys;std::vector<std::string> families;
        // Exact full recurrent slot of single-GPU stock Nemo 32 GDP layers.
        int snap_stride=32*(24*128*128+3*7*24*128);
        while(next<argc){
            std::string option=argv[next++];if(next==argc)return 2;
            std::string arg=argv[next++];
            if(option=="--attn"){
                auto k=attention_arg(arg);if(attn_keys.size()>=64||std::find(attn_keys.begin(),attn_keys.end(),k)!=attn_keys.end())
                    throw std::invalid_argument("duplicate or too many attention shapes");
                attn_keys.push_back(k);
            }else if(option=="--pack-rows"){
                if(arg.empty()||arg.size()>3||arg.find_first_not_of("0123456789")!=std::string::npos)
                    throw std::invalid_argument("pack rows: integer 1..384");
                Key key{Op::pack,std::stoi(arg),0,4096,0};
                if(!allowed(key)||pack_keys.size()>=64||std::find(pack_keys.begin(),pack_keys.end(),key)!=pack_keys.end())
                    throw std::invalid_argument("unsupported or duplicate pack shape");
                pack_keys.push_back(key);
            }else if(option=="--only"){
                if(arg!="gate"&&arg!="hc3"&&arg!="recur"&&arg!="conv"&&arg!="moe"&&arg!="pack"&&arg!="attention")
                    throw std::invalid_argument("unknown --only family: "+arg);
                families.push_back(arg);
            }else if(option=="--snapshot-stride"){
                size_t used=0;snap_stride=std::stoi(arg,&used);
                if(used!=arg.size()||snap_stride<24*128*128+64||snap_stride>20000000)
                    throw std::invalid_argument("snapshot stride outside qualified bounds");
            }else return 2;
        }
        if(attn_keys.empty())for(auto shape:{"16:1:64:0","16:1:257:0","16:1:1024:0",
            "16:1:4096:256","16:1:4096:1024","16:4:16:0","16:64:64:0","16:64:256:0"})attn_keys.push_back(attention_arg(shape));
        fs::path file=argv[2];if(fs::exists(file))throw std::runtime_error("destination already exists; choose a fresh name");
        ck(cudaSetDevice(idx));Identity z;if(!current_identity(z))throw std::runtime_error("SM120 with identifiable exact driver and tracked kernel build required");
        std::vector<Key> keys={{Op::gate,1,24,128,0},{Op::gate,1,24,256,0},{Op::recur,1,24,128,0},
            {Op::pre,1,0,3072,10},{Op::pre,1,0,3072,31},{Op::pre,64,0,3072,10},{Op::pre,64,0,3072,15},
            {Op::ffn,1,0,3072,3},{Op::ffn,64,0,3072,3}};
        for(int n:{2,3,4,5,6,7,8,16,32,64,128,256})keys.push_back({Op::recur,n,24,128,0});
        for(int n=2;n<=8;n++)keys.push_back({Op::recur,n,24,128,(1<<(n-1))-1,snap_stride,0});
        for(int n:{1,2,3,4,5,6,7,8,16,32,64,128,256})keys.push_back({Op::conv,n,24,128,0});
        for(int nc=0;nc<=10;nc++)keys.push_back({Op::moe,1,nc,768,1});
        keys.push_back({Op::moe,1,10,768,0});
        keys.insert(keys.end(),attn_keys.begin(),attn_keys.end());
        // Keep the old 61-shape default. A pack-only or explicit shape request
        // adds only the specified rows; a measurement never covers adjacent sizes.
        if(pack_keys.empty()&&std::find(families.begin(),families.end(),"pack")!=families.end())
            for(int r:{1,2,4,8,16,32,62,64,96,128,192,256,384})pack_keys.push_back({Op::pack,r,0,4096,0});
        keys.insert(keys.end(),pack_keys.begin(),pack_keys.end());
        auto family_name=[](Op op){switch(op){
            case Op::gate:return "gate";case Op::pre:case Op::ffn:return "hc3";case Op::recur:return "recur";
            case Op::pack:return "pack";case Op::conv:return "conv";case Op::moe:return "moe";case Op::attn:return "attention";
        }return "?";};
        if(!families.empty())keys.erase(std::remove_if(keys.begin(),keys.end(),[&](Key k){
            return std::find(families.begin(),families.end(),family_name(k.op))==families.end();
        }),keys.end());
        if(keys.empty()||keys.size()>64)throw std::runtime_error("choose up to 64 rows with --only and --attn");
        for(Key k:keys)if(!allowed(k))throw std::runtime_error("qualification geometry invalid");
        std::ostringstream data;data.imbue(std::locale::classic());data<<std::setprecision(17);
        data<<"HYPER_HKS_2 "<<z.build<<' '<<z.uuid<<' '<<z.sm<<' '<<z.driver<<' '<<z.runtime<<' '<<z.driver_build<<' '<<z.host<<' '<<std::time(nullptr)<<' '<<keys.size()<<'\n';
        int selected=0;
        for(auto key:keys){
            auto r=key.op==Op::attn?qualify<Attention>(key):
                key.op==Op::recur?qualify<Recurrence>(key):key.op==Op::conv?qualify<Conv>(key):
                key.op==Op::moe?qualify<Moe>(key):key.op==Op::pack?qualify<Pack>(key):qualify<Fixture>(key);selected+=r.fast;
            std::cerr<<dtype(key.op)<<" rows="<<key.rows<<" heads="<<key.heads<<" width="<<key.width<<" mode="<<key.mode<<" context="<<key.context<<" topk="<<key.topk
                     <<": exact parity; measured "<<(r.fast?"candidate":"baseline")<<"\n";
            data<<dtype(key.op)<<' '<<phase_for(key)<<' '<<key.rows<<' '<<key.heads<<' '<<key.width<<' '<<key.mode<<' '<<key.context<<' '<<key.topk<<" PASS "<<pairs<<' '<<repeat_for(key);
            for(int i=0;i<pairs;++i)data<<' '<<r.times.old_ns[i]<<' '<<r.times.new_ns[i]<<' '<<r.isolated.old_ns[i]<<' '<<r.isolated.new_ns[i];
            data<<'\n';
        }
        data<<"END\n";std::istringstream check(data.str());Book b;if(!read(check,b,std::time(nullptr))||!(b.id==z)||b.rows.size()!=keys.size())throw std::runtime_error("profile validation failed");
        // Publish only after every shape passed, without replacing an old profile or exposing an incomplete one.
        fs::path tmp=file;tmp+=".tmp-"+std::to_string(std::random_device{}());if(fs::exists(tmp))throw std::runtime_error("temporary file collision");
        struct Cleanup{fs::path p;~Cleanup(){std::error_code e;fs::remove(p,e);}}cleanup{tmp};
        {std::ofstream f(tmp,std::ios::binary);f.exceptions(std::ios::failbit|std::ios::badbit);f<<data.str();f.close();}
        fs::create_hard_link(tmp,file);
        std::cout<<"Wrote "<<file<<": "<<selected<<'/'<<keys.size()<<" candidates qualified; no model throughput measured.\n";return 0;
    } catch(const std::exception& e){std::cerr<<"HKS NOT QUALIFIED: "<<e.what()<<"\n";return 1;}
}
