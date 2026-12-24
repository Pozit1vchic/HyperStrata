#pragma once
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cuda_fp16.h>
#include "strata/kernels/q8_1_finite.hpp"
#undef __shared__
#define __shared__ static
#undef __launch_bounds__
#define __launch_bounds__(...)
using std::fmax; using std::sqrt;
static inline float rsqrtf(float x){return 1.f/std::sqrt(x);}
static inline unsigned __popc(unsigned m){return __builtin_popcount(m);}
struct index3 {int x=0,y=0,z=0;};
static index3 threadIdx,blockIdx,blockDim,gridDim;
constexpr int kWarp=32;
static float sh[4096],sh_g[4096];
struct Fiber{ucontext_t c;bool done=false;int wait=-1;};
static constexpr int max_threads=1024,stack_bytes=24576;
static std::array<Fiber,max_threads> f;
static std::vector<char> stacks(max_threads*stack_bytes);
static ucontext_t scheduler;
static std::function<void()> launch_body;
static int tid=0, sync_wait[33],finished=0;
static float slots[max_threads];
static int modex=0;
static void entry(){
 launch_body(); f[tid].done=true;++finished;
}
static void barrier(int group){
 const int n=(group==32)?blockDim.x:32;
 const int start=(group==32)?0:group*32;
 f[tid].wait=group;
 if(++sync_wait[group]==n){
  for(int j=start;j<start+n;++j){
   if(f[j].wait!=group)throw std::runtime_error("invalid barrier");
   f[j].wait=-1;
  }
  sync_wait[group]=0;
 }
 if(swapcontext(&f[tid].c,&scheduler)) throw std::runtime_error("yield failed");
}
static void __syncthreads(){barrier(32);}
static void __syncwarp(){barrier(tid>>5);}
static float __shfl_sync(unsigned mask,float x,int source){
 if(mask!=~0u)throw std::runtime_error("only full warp supported");
 slots[tid]=x;__syncwarp();float y=slots[(tid&~31)+source];__syncwarp();return y;
}
static float reduce(float x,bool maxop){
 int base=tid&~31; slots[tid]=x;__syncwarp();
 if((tid&31)==0){
  float temp[32];
  for(int off=16;off;off>>=1){
   for(int i=0;i<32;++i) temp[i]=maxop?fmaxf(slots[base+i],slots[base+(i^off)]):slots[base+i]+slots[base+(i^off)];
   for(int i=0;i<32;++i) slots[base+i]=temp[i];
  }
 }
 __syncwarp();float r=slots[tid];__syncwarp();return r;
}
static float warp_sum(float v){return reduce(v,false);}
static float warp_max(float v){return reduce(v,true);}
static inline float __expf_simt(float x){return expf(x);}
#define __expf __expf_simt
static int launched=0;
template<class F>static void run(int gx,int gy,int n,F fn){
 launch_body=fn;gridDim={gx,gy,1};blockDim={n,1,1};
 for(int y=0;y<gy;++y)for(int x=0;x<gx;++x){
  blockIdx={x,y,0};finished=0;std::memset(sync_wait,0,sizeof sync_wait);
  for(int i=0;i<n;++i){
   auto& c=f[i];c.done=false;c.wait=-1;getcontext(&c.c);
   c.c.uc_stack.ss_sp=stacks.data()+i*stack_bytes;c.c.uc_stack.ss_size=stack_bytes;c.c.uc_stack.ss_flags=0;
   c.c.uc_link=&scheduler;makecontext(&c.c,entry,0);
  }
  while(finished<n){
   bool progress=false;
   for(int j=0;j<n;++j){
    const int i=modex ? n-1-j:j;
    if(f[i].done||f[i].wait!=-1)continue;
    progress=true;tid=i;threadIdx={tid,0,0};swapcontext(&scheduler,&f[i].c);
   }
   if(!progress && finished<n)throw std::runtime_error("divergent barrier");
  }
  ++launched;
 }
}
