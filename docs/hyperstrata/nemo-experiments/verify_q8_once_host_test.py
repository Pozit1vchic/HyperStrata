"""Host-only dispatch equivalence: fake kernels; not GPU inference or performance."""
from pathlib import Path
import subprocess as sp, os, sys, tempfile
if len(sys.argv) != 3:
    raise SystemExit('usage: python verify_q8_once_host_test.py original/nemochonk.cpp patched/nemochonk.cpp')
paths = dict(zip(('a','b'), map(Path, sys.argv[1:])))
scratch = tempfile.TemporaryDirectory()
root = Path(scratch.name)
stub=r'''
#include <algorithm>
#include <array>
#include <bit>
#include <random>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>
#include <utility>
static std::mt19937 rng(44);
static float *cached_x, *basis;
static unsigned cache_launches, down_launches;
namespace kernels {
void native_quantize_q8_1(const float* in, float* out, int k,int,int) { if(out==cached_x)++cache_launches;else ++down_launches;
 for(int i=0;i<k;++i)out[i]=std::round(in[i]*8.f)*(1.f/8.f); }
void native_mmvq(int,const uint8_t* w, const float* x,float* y,int k,int n,int,int) {
 for(int j=0;j<n;++j){float v=0;for(int i=0;i<k;++i)v+=float(w[i+j*k])*x[i]/128.f; y[j]=v;} }
}
namespace nemochonk {void sqrelu_clamp(float* x,float* y,int k,float limit,int){for(int i=0;i<k;++i){float t=std::max(0.f,std::tanh(x[i]/limit)*limit); y[i]=t*t;}}}
void axpy(float* x,float w,float* o,int k,bool,int){for(int i=0;i<k;++i)o[i]+=w*x[i];}
struct CpuExpert {int row;float weight;int id;};
int main(){
 uint64_t hash=17, qhash=31; unsigned expect_ref=0, expect_opt=0;
 for(int test=0;test<320;++test){
 const int n=2+rng()%62,latent_=8,n_ff_expert_=12,n_used_=1+rng()%10,n_expert_=20;
 const bool draft_=test%5>0,windowed_=test%7!=2,block_pass_=test%13==4;const int n_layer_=40, il=(test%12==6?40:3),st_=0;
 std::vector<int> ids(n*n_used_); std::vector<float>ws(n*n_used_);
 std::vector<unsigned>use_(41*n_expert_); struct{int gpu_experts=0,cpu_experts=0;}stats_;
 std::vector<std::vector<uint8_t>>W(n_expert_,std::vector<uint8_t>(2*latent_*n_ff_expert_));
 struct Layer {std::vector<uint8_t*>slot;int gu_type=0,d_type=0;size_t gu2()const{return 8*12;}}L;
 for(auto& row:W){for(auto& x:row)x=(rng()%2)?rng()%200:0; L.slot.push_back((rng()%100)<(unsigned)test%101?row.data():nullptr);}
 for(size_t i=0;i<ids.size();++i){ids[i]=(rng()%(n_expert_+2))-1; ws[i]=rng()%8?float(rng()%13)*0.07f:0.f;}
 std::vector<float>in(n*latent_),out(n*latent_); for(float& x:in)x=float(int(rng()%25)-12)*.08f;
 float *latent_in_=in.data(),*latent_out_=out.data();float xq_lat_[8]{},hid_[12]{},xq_hid_[12]{},expert_out_[8]{};
 cached_x=xq_lat_;
 auto host_expert=[](int e){return CpuExpert{-1,0,e};};
 for(int t=0;t<n;++t){int hits=0;for(int k=0;k<n_used_;++k){int e=ids[t*n_used_+k];if(e>=0&&e<n_expert_&&ws[t*n_used_+k]!=0&&L.slot[e])++hits;}
 expect_ref+=hits;expect_opt+=(draft_&&windowed_&&!block_pass_&&il<40)?(hits>0):hits;}
'''
tail=r'''
 for(auto v:out)hash=hash*1000003+std::bit_cast<uint32_t>(v);
 for(auto c:cpu_jobs)hash=hash*1000003+c.row*23+c.id+std::bit_cast<uint32_t>(c.weight);
 hash=hash*1000003+stats_.cpu_experts*11+stats_.gpu_experts; for(auto v:use_)hash=hash*1000003+v;
 }
 std::printf("%llu %u %u %u %u\n",(unsigned long long)hash,cache_launches,down_launches,expect_ref,expect_opt);
}'''
def build(name):
 src=paths[name].read_text()
 src=src[src.index('    std::vector<CpuExpert> cpu_jobs;'):src.index('    if (!cpu_jobs.empty()) {')]
 full=stub+src+tail;p=root/(name+'.cpp');p.write_text(full)
 sp.run(['c++','-std=c++20','-O2',str(p),'-o',str(root/name)],check=True)
def run(name,env):return list(map(int,sp.check_output([str(root/name)],env={**os.environ,'STRATA_NEMO_VERIFY_Q8_ONCE':env}).decode().split()))
for n in ('a','b'):build(n)
a=run('a','1');off=run('b','0');b=run('b','1')
assert a==off and a[0]==b[0] and a[2:]==b[2:] and a[1]==a[3] and b[1]==b[4]
print('Original, new default, new opt-in [hash, up quantizations, down quantizations, expected reference and expected opt-in]:',a,off,b)
