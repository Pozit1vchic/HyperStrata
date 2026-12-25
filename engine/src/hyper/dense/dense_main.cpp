// HyperStrata native scalar GGUF compatibility backend. Does not launch or link a third-party engine.
// The CUDA MoE engine does NOT dispatch here. Text encoding belongs to terminal/hyper_dense_client.py.
#define HYPER_DENSE_UTF8_PATHS 1
#include "strata/artifact/dequant.hpp"
#include "strata/quant/dequant.hpp"
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>

namespace {
using namespace strata;
using V=std::vector<float>;
void require(bool ok,const std::string& msg){if(!ok) throw std::runtime_error(msg);}
int integer(const std::string& s,int lo,int hi){
    int n=0; auto p=std::from_chars(s.data(),s.data()+s.size(),n);
    require(p.ec==std::errc() && p.ptr==s.data()+s.size() && n>=lo && n<=hi,"invalid integer: "+s);return n;
}
struct Work {
    std::mutex m; std::condition_variable start,end; std::vector<std::thread> team;
    std::function<void(int,int)> fn; int rows=0, gen=0, done=0; bool stop=false;
    void close(){
        {std::lock_guard<std::mutex> l(m);stop=true;} start.notify_all();
        for(auto& t:team) if(t.joinable())t.join();
    }
    explicit Work(int n){
        try{for(int j=1;j<n;++j)team.emplace_back([this,j,n]{
            int g=0;std::unique_lock<std::mutex> l(m);
            while(true){start.wait(l,[&]{return stop||g!=gen;});if(stop)return;g=gen;
                int a=int(int64_t(rows)*j/n),b=int(int64_t(rows)*(j+1)/n);
                l.unlock();fn(a,b);l.lock();++done;end.notify_one();}
        });}catch(...){close();throw;}
    }
    ~Work(){close();}
    void run(int n,std::function<void(int,int)> f){
        if(team.empty()||n<64){f(0,n);return;}
        {std::lock_guard<std::mutex> l(m);fn=std::move(f);rows=n;done=0;++gen;}start.notify_all();
        fn(0,n/int(team.size()+1));std::unique_lock<std::mutex> l(m);
        end.wait(l,[&]{return done==int(team.size());});fn={};
    }
};
using Dec=void(*)(const uint8_t*,float*);
void q41(const uint8_t*p,float*o){float d=fp16_to_fp32(read_u16(p)),m=fp16_to_fp32(read_u16(p+2));for(int i=0;i<16;++i){o[i]=m+d*(p[4+i]&15);o[i+16]=m+d*(p[4+i]>>4);}}
Dec decoder(int t){
    switch(t){case 2:return dequantize_q4_0;case 3:return q41;case 6:return dequantize_q5_0;case 7:return dequantize_q5_1;
      case 8:return dequantize_q8_0;case 11:return dequantize_q3_K;case 12:return dequantize_q4_K;case 13:return dequantize_q5_K;
      case 14:return dequantize_q6_K;case 20:return dequantize_iq4_nl;case 23:return dequantize_iq4_xs;default:return nullptr;}
}
struct Mat {
    const uint8_t*p=nullptr; int t=0,k=0,r=0,be=1,bb=0; Dec dec=nullptr;
    void block(const uint8_t*b,float*out,int n)const{
        if(t==0)dequantize_f32(b,out,n);else if(t==1)dequantize_f16(b,out,n);else if(t==30)dequantize_bf16(b,out,n);else if(dec)dec(b,out);
        else (void)quant::dequant_row(static_cast<quant::Type>(t),b,out,n); // admitted at tensor bind, complete canonical block only
    }
    size_t stride()const{return size_t(k/be)*bb;}
    // A row view has exactly the original block layout and lifetime; no mapped
    // weights or quantized values are copied/requantized for a fused projection.
    Mat rows(int first,int count)const{
        require(p&&first>=0&&count>0&&first<=r-count,"invalid fused row group");
        Mat v=*this;v.p+=size_t(first)*stride();v.r=count;return v;
    }
    V row(int i)const{V v(k);auto q=p+stride()*i;for(int j=0;j<k;){int n=be==1?std::min(k-j,256):be;
        block(q,v.data()+j,n);j+=n;q+=bb*(n/be);}return v;}
    V apply(const V& x,Work&w,int expert=0)const{
        require(int(x.size())==k,"internal projection width mismatch");V y(r);
        w.run(r,[&](int a,int b){float v[256];
            for(int i=a;i<b;++i){auto q=p+(size_t(expert)*r+i)*stride();float sum=0;
                for(int j=0;j<k;){int n=be==1?std::min(k-j,256):be;block(q,v,n);for(int z=0;z<n;++z)sum+=v[z]*x[j+z];j+=n;q+=bb*(n/be);}
                y[i]=sum;}});return y;
    }
};
void add(V&v,const V&b){if(!b.empty())for(size_t i=0;i<v.size();++i)v[i]+=b[i];}
void rms(float*x,const V&w,float eps){float s=0;for(size_t i=0;i<w.size();++i)s+=x[i]*x[i];float f=1/std::sqrt(s/w.size()+eps);for(size_t i=0;i<w.size();++i)x[i]*=f*w[i];}
struct Layer{Mat q,k,v,o,g,u,d,router;V an,fn,qn,kn,qb,kb,vb,ob,gb,ub,db,keys,vals;};
struct Model {
    GgufModel m; Work workers; std::string arch; std::set<std::string> consumed; std::vector<Layer> layers;
    int width,nhead,nkv,hd,ff,nv,ctx,win,experts,top; float eps,base,kq,weight_scale; Mat emb,out;V finalw,bias,invfreq;
    const MetaValue* get(const std::string&k)const{return m.meta().get(arch+"."+k);}
    int param(const std::string&k,int lo,int hi,int fallback=-1)const{
        auto a=get(k);if(!a&&fallback>=0)return fallback;require(a&&meta_is_int_type(a->type)&&a->u>=unsigned(lo)&&a->u<=unsigned(hi),"missing or unsupported "+arch+"."+k);return int(a->u);
    }
    float real(const std::string&k,float fallback)const{auto a=get(k);if(!a)return fallback;require(a->is_num() && std::isfinite(a->num()),"bad "+k);return float(a->num());}
    Mat tensor(const std::string&n,const std::vector<uint64_t>&dims,bool optional=false){
        size_t s=0; auto t=m.find(n,&s);if(!t&&optional)return {};require(t && t->shape==dims,"missing or incompatible tensor: "+n);
        auto&g=m.shard(s);Mat v;v.k=int(dims.at(0));v.r=int(dims.size()>1?dims.at(1):1);v.t=int(t->type);v.dec=decoder(v.t);
        require((v.dec||v.t==0||v.t==1||v.t==30||quant::can_dequant(static_cast<quant::Type>(v.t)))&&block_geometry(t->type,v.be,v.bb)&&v.be>0&&v.be<=256&&v.k%v.be==0&&m.in_bounds(*t,s),"unsupported tensor type, row packing or file range: "+n);
        consumed.insert(n);v.p=g.tensor_data(*t);return v;
    }
    V vector(const std::string&n,int d,bool opt=false){auto t=tensor(n,{unsigned(d)},opt);return t.p?t.row(0):V{};}
    Model(const std::string&path,int c,int threads):m(GgufModel::open(path)),workers(threads),ctx(c){
        auto a=m.meta().get("general.architecture");require(a&&a->type==MetaType::STRING,"missing general.architecture");arch=a->s;
        require(arch=="llama"||arch=="qwen2"||arch=="qwen3"||arch=="qwen3moe"||arch=="gemma"||arch=="phi3","unsupported dense architecture: "+arch);
        width=param("embedding_length",1,65536);int n=param("block_count",1,512);nhead=param("attention.head_count",1,1024);nkv=param("attention.head_count_kv",1,nhead,nhead);
        require(width%nhead==0||get("attention.key_length"),"missing independent head width");hd=param("attention.key_length",2,1024,width/nhead);
        require(hd>=2 && hd%2==0 && nhead%nkv==0 && param("attention.value_length",1,1024,hd)==hd && param("rope.dimension_count",1,1024,hd)==hd,"unsupported rotary/GQA geometry");
        require(ctx<=param("context_length",1,1<<28),"request exceeds model context");win=param("attention.sliding_window",0,1<<28,0);
        require(!get("attention.sliding_window_pattern"),"mixed sliding-window layers not implemented");
        experts=param("expert_count",0,256,0);top=param("expert_used_count",0,256,0);
        require((!experts&&!top&&arch!="qwen3moe")||((arch=="llama"||arch=="qwen3moe")&&top>0&&top<=experts),"unsupported expert layout");
        ff=param("feed_forward_length",1,1<<20);if(experts){
            require(arch!="qwen3moe"||get("expert_feed_forward_length")||ff%top==0,"ambiguous expert width");
            ff=param("expert_feed_forward_length",1,1<<20,arch=="qwen3moe"?ff/top:ff);
        }
        require(!get("expert_gating_func")||param("expert_gating_func",1,1)==1,"unsupported MoE router");
        weight_scale=real("expert_weights_scale",1); if(weight_scale==0)weight_scale=1;
        if(auto v=get("expert_weights_norm")) require(v->u!=0,"unnormalized Mixtral routing not implemented");
        eps=real("attention.layer_norm_rms_epsilon",-1);base=real("rope.freq_base",10000);
        kq=real("attention.scale",0);if(kq==0)kq=1/std::sqrt(float(hd));
        require(eps>0&&base>0&&kq>0,"invalid norm/rotary/attention constants");
        if(auto type=get("rope.scaling.type"))require(type->s=="none"||type->s=="linear","unsupported scaled rotary encoding");
        float rs=real("rope.scaling.factor",1);require(rs>0,"bad rotary factor");if(rs!=1)require(get("rope.scaling.type")&&get("rope.scaling.type")->s=="linear","unknown rotary scaling");
        // Treat an unimplemented per-architecture modifier as an error before touching weights;
        // never recognise a future architecture by its family string and silently ignore new math.
        const std::set<std::string> keys={"vocab_size","context_length","embedding_length","block_count",
            "attention.head_count","attention.head_count_kv","attention.key_length","attention.value_length",
            "attention.sliding_window","attention.layer_norm_rms_epsilon","attention.scale","attention.causal",
            "expert_count","expert_used_count","expert_weights_scale","expert_weights_norm","expert_gating_func",
            "feed_forward_length","expert_feed_forward_length","rope.freq_base","rope.dimension_count",
            "rope.scaling.type","rope.scaling.factor","rope.scaling.finetuned","rope.scaling.original_context_length"};
        for(auto&kv:m.meta().metadata())if(kv.first.rfind(arch+".",0)==0){
            auto key=kv.first.substr(arch.size()+1);
            require(keys.count(key)!=0,"unsupported architecture metadata: "+kv.first);
            if(key=="attention.causal")require(kv.second.type==MetaType::BOOL && kv.second.u!=0,"not a causal model");
        }
        auto t=m.find("token_embd.weight");require(t&&t->shape.size()==2&&t->shape[1]>0&&t->shape[1]<=1u<<20,"invalid vocabulary");nv=int(t->shape[1]);
        auto toks=m.meta().get("tokenizer.ggml.tokens");require(toks&&toks->type==MetaType::ARRAY&&toks->count==unsigned(nv),"vocabulary does not match embedding rows");
        emb=tensor("token_embd.weight",{unsigned(width),unsigned(nv)});out=tensor("output.weight",{unsigned(width),unsigned(nv)},true);require(arch!="gemma"||!out.p,"Gemma v1 requires tied LM head");if(!out.p)out=emb;
        finalw=vector("output_norm.weight",width);bias=vector("output.bias",nv,true);
        auto factors=vector("rope_freqs.weight",hd/2,true);require(factors.empty()||arch=="llama","unsupported rotary factors");
        invfreq.resize(hd/2);for(int i=0;i<hd/2;++i){float f=factors.empty()?1:factors[i];require(f>0&&std::isfinite(f),"invalid rotary frequency tensor");invfreq[i]=std::pow(base,-2.f*i/hd)/(rs*f);}
        layers.resize(n);for(int l=0;l<n;++l){auto&p=layers[l];auto stem="blk."+std::to_string(l)+".";
            auto M=[&](std::string name,int i,int o){return tensor(stem+name+".weight",{unsigned(i),unsigned(o)});};
            auto B=[&](std::string name,int i){return vector(stem+name+".bias",i,true);};
            p.an=vector(stem+"attn_norm.weight",width);p.fn=vector(stem+"ffn_norm.weight",width);
            int qw=nhead*hd,kw=nkv*hd;
            if(arch=="phi3" && m.find(stem+"attn_qkv.weight")){
                auto fused=M("attn_qkv",width,qw+2*kw);
                p.q=fused.rows(0,qw);p.k=fused.rows(qw,kw);p.v=fused.rows(qw+kw,kw);
            }else{p.q=M("attn_q",width,qw);p.k=M("attn_k",width,kw);p.v=M("attn_v",width,kw);}
            p.o=M("attn_output",qw,width);
            p.qb=B("attn_q",qw);p.kb=B("attn_k",kw);p.vb=B("attn_v",kw);p.ob=B("attn_output",width);
            if(arch=="qwen3"||arch=="qwen3moe"){p.qn=vector(stem+"attn_q_norm.weight",hd);p.kn=vector(stem+"attn_k_norm.weight",hd);}
            if(experts){p.router=M("ffn_gate_inp",width,experts);
                auto E=[&](std::string name,int i,int o){return tensor(stem+name+"_exps.weight",{unsigned(i),unsigned(o),unsigned(experts)});};
                p.g=E("ffn_gate",width,ff);p.u=E("ffn_up",width,ff);p.d=E("ffn_down",ff,width);
            }else if(arch=="phi3"){
                auto packed=M("ffn_up",width,2*ff);
                p.g=packed.rows(0,ff);p.u=packed.rows(ff,ff);p.d=M("ffn_down",ff,width);
            }else{p.g=M("ffn_gate",width,ff);p.u=M("ffn_up",width,ff);p.d=M("ffn_down",ff,width);
                p.gb=B("ffn_gate",ff);p.ub=B("ffn_up",ff);p.db=B("ffn_down",width);}
        }
        for(size_t s=0;s<m.size();++s)for(auto&t0:m.shard(s).tensors())require(consumed.count(t0.name)!=0,"unsupported additional tensor: "+t0.name);
        int slots=win?std::min(ctx,win):ctx;
        uint64_t bytes=uint64_t(slots)*nkv*hd*2*sizeof(float)*layers.size();
        require(bytes<=uint64_t(16)*1024*1024*1024,"CPU reference KV exceeds 16 GiB; choose a shorter explicit context");
        for(auto&b:layers){b.keys.resize(size_t(slots)*nkv*hd);b.vals.resize(b.keys.size());}
    }
    void rotate(V& v,const V& norm,int pos)const{
        for(size_t s=0;s<v.size();s+=hd){if(!norm.empty())rms(v.data()+s,norm,eps);
            for(int j=0;j<hd/2;++j){int a=arch=="llama"?2*j:j,b=arch=="llama"?a+1:j+hd/2;float ang=float(pos)*invfreq[j],cs=std::cos(ang),sn=std::sin(ang);
                float x=v[s+a],y=v[s+b];v[s+a]=x*cs-y*sn;v[s+b]=x*sn+y*cs;}}
    }
    int step(int id,int pos,bool output){
        require(id>=0&&id<nv&&pos>=0&&pos<ctx,"token or position out of range");V x=emb.row(id);if(arch=="gemma"){float mul=std::sqrt(float(width));for(float&f:x)f*=mul;}
        int slots=win?std::min(win,ctx):ctx,start=std::max(0,pos-slots+1),kw=nkv*hd;
        for(auto&b:layers){auto z=x;rms(z.data(),b.an,eps);
            auto q=b.q.apply(z,workers),k=b.k.apply(z,workers),v=b.v.apply(z,workers);add(q,b.qb);add(k,b.kb);add(v,b.vb);
            rotate(q,b.qn,pos);rotate(k,b.kn,pos);size_t row=size_t(pos%slots)*kw;
            std::copy(k.begin(),k.end(),b.keys.begin()+row);std::copy(v.begin(),v.end(),b.vals.begin()+row);
            V att(q.size()),score(pos-start+1);
            for(int h=0;h<nhead;++h){int kh=(h/(nhead/nkv))*hd;float hi=-INFINITY,total=0;
                for(int j=start;j<=pos;++j){auto a=b.keys.data()+size_t(j%slots)*kw+kh;
                    float s=std::inner_product(q.begin()+h*hd,q.begin()+(h+1)*hd,a,0.f)*kq;score[j-start]=s;hi=std::max(hi,s);}
                for(float&s:score){s=std::exp(s-hi);total+=s;}
                for(int j=start;j<=pos;++j){auto a=b.vals.data()+size_t(j%slots)*kw+kh;float w=score[j-start]/total;for(int t=0;t<hd;++t)att[h*hd+t]+=w*a[t];}}
            auto proj=b.o.apply(att,workers);add(proj,b.ob);add(x,proj);z=x;rms(z.data(),b.fn,eps);
            auto ffn=[&](int e){auto g=b.g.apply(z,workers,e),u=b.u.apply(z,workers,e);add(g,b.gb);add(u,b.ub);
                if(arch=="gemma"){for(int j=0;j<ff;++j){float a=g[j];g[j]=u[j]*(0.5f*a*(1+std::tanh(0.7978845608028654f*a*(1+0.044715f*a*a))));}}
                else for(int j=0;j<ff;++j)g[j]=u[j]*(g[j]/(1+std::exp(-g[j])));
                auto d=b.d.apply(g,workers,e);add(d,b.db);return d;};
            if(!experts)add(x,ffn(0));else{auto logits=b.router.apply(z,workers);std::vector<int> ix(experts);std::iota(ix.begin(),ix.end(),0);
                for(float f:logits)require(std::isfinite(f),"non-finite expert route");
                std::partial_sort(ix.begin(),ix.begin()+top,ix.end(),[&](int a,int c){return logits[a]>logits[c]||(logits[a]==logits[c]&&a<c);});
                float hi=logits[ix[0]],total=0;for(int j=0;j<top;++j)total+=(logits[ix[j]]=std::exp(logits[ix[j]]-hi));
                V mix(width);for(int j=0;j<top;++j){auto d=ffn(ix[j]);float w=weight_scale*logits[ix[j]]/total;for(int i=0;i<width;++i)mix[i]+=w*d[i];}add(x,mix);}
        }
        if(!output)return -1;
        rms(x.data(),finalw,eps);auto y=out.apply(x,workers);add(y,bias);
        for(float f:y)require(std::isfinite(f),"non-finite logits");
        return int(std::max_element(y.begin(),y.end())-y.begin());
    }
};
int app(const std::vector<std::string>& args){
    require(args.size()>=2,"usage: hyperstrata-dense MODEL --context N --tokens N [--threads N] [--eos ID ...]; stdin: space-separated prompt IDs");
    int ctx=2048,limit=64,threads=1;std::set<int> eos;
    for(size_t i=2;i<args.size();){auto k=args[i++];require(i<args.size(),"missing "+k+" value");auto s=args[i++];
        if(k=="--context")ctx=integer(s,1,1<<20);else if(k=="--tokens")limit=integer(s,1,1<<20);else if(k=="--threads")threads=integer(s,1,128);
        else if(k=="--eos")eos.insert(integer(s,0,1<<20));else throw std::runtime_error("unknown flag "+k);}
    std::vector<int> prompt;std::string val;while(std::cin>>val){require(prompt.size()<unsigned(ctx),"prompt exceeds context");prompt.push_back(integer(val,0,1<<20));}
    require(!prompt.empty()&&prompt.size()+unsigned(limit)-1<=unsigned(ctx),"prompt + generation exceeds context (no silent truncation)");
    Model m(args[1],ctx,threads);for(auto id:prompt)require(id<m.nv,"prompt ID exceeds vocabulary");
    int pos=0,next=-1;for(auto id:prompt){next=m.step(id,pos,pos==int(prompt.size())-1);++pos;}
    for(int i=0;i<limit&&!eos.count(next);++i){std::cout<<next<<'\n'<<std::flush;if(i+1<limit)next=m.step(next,pos++,true);}return 0;
}
}
#ifdef _WIN32
int wmain(int argc,wchar_t**argv){try{std::vector<std::string>a;for(int i=0;i<argc;++i){const auto utf8=std::filesystem::path(argv[i]).u8string();a.emplace_back(reinterpret_cast<const char*>(utf8.data()),utf8.size());}return app(a);}catch(const std::exception&e){std::cerr<<"HyperStrata Dense: "<<e.what()<<"\n";return 2;}}
#else
int main(int argc,char**argv){try{return app({argv,argv+argc});}catch(const std::exception&e){std::cerr<<"HyperStrata Dense: "<<e.what()<<"\n";return 2;}}
#endif
