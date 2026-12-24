// One CPU backend, real scheduler and real quantized weights; no GGUF model.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
int main() {
    ggml_backend_t cpu=ggml_backend_cpu_init();
    if (!cpu) return 2;
    ggml_backend_cpu_set_n_threads(cpu,2);
    bool quality_ok=true, backend_ok=true;
    for (auto ty: {GGML_TYPE_F32,GGML_TYPE_MXFP4,GGML_TYPE_NVFP4}) {
        constexpr int N=256, M=4;
        auto *c=ggml_init({1u<<20u,nullptr,true});
        if (!c) return 3;
        auto *w=ggml_new_tensor_2d(c,ty,N,M);
        auto *x=ggml_new_tensor_2d(c,GGML_TYPE_F32,N,1);
        ggml_set_input(w);ggml_set_input(x);
        auto *scale=ggml_needs_scale(ty) ? ggml_new_tensor_1d(c,GGML_TYPE_F32,1) : nullptr;
        if(scale) ggml_set_input(scale);
        const float qscale=scale ? 2.f : 1.f;
        auto *y=ggml_mul_mat_ext(c,w,x,scale,nullptr);
        ggml_set_output(y);
        auto *g=ggml_new_graph(c);ggml_build_forward_expand(g,y);
        auto s=ggml_backend_sched_new(&cpu,nullptr,1,ggml_graph_size(g),false,false);
        if (!s||!ggml_backend_sched_alloc_graph(s,g)) return 4;
        std::vector<float> wf(N*M), xf(N,1.f);
        std::vector<uint8_t> wq(ggml_nbytes(w));
        for (int j=0;j<M;++j) std::fill(wf.begin()+j*N,wf.begin()+(j+1)*N,.5f*float(1<<j)/qscale);
        if (ty==GGML_TYPE_F32) std::memcpy(wq.data(),wf.data(),wq.size());
        else if(ggml_quantize_chunk(ty,wf.data(),wq.data(),0,M,N,nullptr)!=wq.size()) return 5;
        if(scale) ggml_backend_tensor_set(scale,&qscale,0,sizeof(qscale));
        ggml_backend_tensor_set(w,wq.data(),0,wq.size());
        ggml_backend_tensor_set(x,xf.data(),0,xf.size()*sizeof(float));
        if(ggml_backend_sched_graph_compute(s,g)!=GGML_STATUS_SUCCESS) return 6;
        std::array<float,M> h{};ggml_backend_tensor_get(y,h.data(),0,sizeof(h));
        double max_rel=0., max_stored_rel=0.;
        std::vector<float> unpacked(N*M);
        if(ty==GGML_TYPE_F32) std::memcpy(unpacked.data(),wq.data(),wq.size());
        else {const auto *traits=ggml_get_type_traits(ty);
              if(!traits->to_float) return 9;
              for(int j=0;j<M;++j) traits->to_float(wq.data()+j*ggml_row_size(ty,N),unpacked.data()+j*N,N);}
        
        for(int j=0;j<M;++j) {
            double correct=.5*(1<<j)*N;
            if(!std::isfinite(h[j])) return 7;
            max_rel=std::max(max_rel,std::abs(double(h[j])-correct)/correct);
            double stored=0.;
            for(int i=0;i<N;++i) stored+=double(unpacked[j*N+i])*qscale*xf[i];
            max_stored_rel=std::max(max_stored_rel,std::abs(h[j]-stored)/std::max(1.,std::abs(stored)));
        }
        // Diagnostic, not a generic model or kernel quality bound.
        std::printf("CPU MUL_MAT %-6s 256x4 * 256x1 : [%g,%g,%g,%g], vs_source=%.8f vs_stored=%.8f\n",ggml_type_name(ty),h[0],h[1],h[2],h[3],max_rel,max_stored_rel);
        quality_ok &= max_rel<.025; backend_ok &= max_stored_rel<.001; ggml_backend_sched_free(s);ggml_free(c);
    }
    ggml_backend_free(cpu);return !backend_ok ? 10 : (!quality_ok ? 8 : 0);
}
