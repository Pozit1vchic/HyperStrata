// Standalone correctness oracle for ordered speculative BasinKV attention.
// Compiles the real unmodified inference pool and Nemo kernels, no checkpoint.
#include "basinkv.hpp"
#include "nemochonk_kernels.hpp"
#include "ordered_basin_window.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

static void ck(cudaError_t v, const char* op) {
    if (v != cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(v));
}
struct Stream {
    cudaStream_t s{};
    Stream() { ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream"); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
};
struct Device {
    float *p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, sizeof(float)*n), "allocate"); }
    ~Device() { if(p) cudaFree(p); }
    Device(const Device&) = delete;
};
static void fill(Device& a, size_t count, uint32_t seed) {
    std::vector<float> v(count);
    for (auto& f:v) {
        seed = seed * 1664525u + 1013904223u;
        f = (static_cast<int>(seed >> 16) - 32768) / 16384.f;
    }
    ck(cudaMemcpy(a.p,v.data(),count*sizeof(float),cudaMemcpyHostToDevice),"upload");
}
constexpr int D=256,H=16,K=4,STEPS=24,SAMPLES=K+STEPS+32;
struct Data {
    Device key, value, q, output, partial;
    explicit Data(int n):key(size_t(n)*D),value(size_t(n)*D),q(size_t(SAMPLES)*H*D),output(H*D),partial(H*32*(D+2)) {
        fill(key, size_t(n)*D, 65277); fill(value, size_t(n)*D, 95571); fill(q, size_t(SAMPLES)*H*D, 4875);
    }
};
static std::unique_ptr<BasinKvPool> create(const BasinKvConfig& c) {
    auto p = std::make_unique<BasinKvPool>(); p->init(c); return p;
}
using Row=std::vector<float>;
// Exactly the scalar sparse attention sequence in Nemochonk::attn_basinkv;
// q/k/v are immutable across this speculative window (we do not test their projections).
static Row step(BasinKvPool& p, int pos, int kv_idx, int q_idx, Data& d, cudaStream_t s) {
    const float* q = d.q.p+size_t(q_idx)*H*D;
    p.append_decode_token_f32(0,d.key.p+size_t(kv_idx)*D,d.value.p+size_t(kv_idx)*D,pos,s);
    nemochonk::attend(q,p.hot_k(0),p.hot_v(0),nullptr,0,0,1,p.effective_pos(pos),1,H,D,1.f/16.f,d.output.p,d.partial.p,s);
    p.submit_lookahead_f32(0,q,s);
    Row out(H*D);
    ck(cudaMemcpyAsync(out.data(),d.output.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost,s),"read output");
    ck(cudaStreamSynchronize(s),"join output");
    for(float f:out) if(!std::isfinite(f)) throw std::runtime_error("nonfinite attention output");
    return out;
}
struct Mismatch : std::runtime_error { using std::runtime_error::runtime_error; };
static void eq(const Row& a, const Row& b, int pos, const char* part) {
    size_t i=0;
    for (;i<a.size();++i) if(std::memcmp(&a[i],&b[i],sizeof(float))) break;
    if(i!=a.size()) throw Mismatch(std::string(part)+" at logical position "+std::to_string(pos)+", first component "+std::to_string(i));
}
static void state(BasinKvPool& a, BasinKvPool& b, int len, cudaStream_t s) {
    a.wait_layer_ready(0,s); b.wait_layer_ready(0,s); a.sync_host_state(s); b.sync_host_state(s);
    if(a.seq_len(0)!=len || b.seq_len(0)!=len) throw std::runtime_error("wrong sequence length");
    std::vector<int32_t> x,y,v,w;
    a.read_page_tables(0,x,y,s); b.read_page_tables(0,v,w,s);
    if(x!=v || y!=w) throw Mismatch("resident page table mismatch at len="+std::to_string(len));
    const size_t count=size_t(a.effective_pos(len-1)+1)*D;
    std::vector<uint16_t> left(count),right(count);
    for(bool key : {true,false}){
        ck(cudaMemcpyAsync(left.data(),key?a.hot_k(0):a.hot_v(0),count*2,cudaMemcpyDeviceToHost,s),"read slab A");
        ck(cudaMemcpyAsync(right.data(),key?b.hot_k(0):b.hot_v(0),count*2,cudaMemcpyDeviceToHost,s),"read slab B");
        ck(cudaStreamSynchronize(s),"join read slabs");
        if(left!=right) throw Mismatch("active hot slab mismatch at len="+std::to_string(len));
    }
}
static void run(int start, int& branches, int& compared, bool check_naive, int& naive_tested, int& naive_diffs) {
    BasinKvConfig c;
    c.n_layers=1; c.head_dim=D; c.n_head_q=H; c.n_head_kv=1; c.rope_dim=0;
    basinkv_partition_window(2048,c.block_size,c.sink_blocks,c.sparse_blocks,c.local_blocks);
    c.max_seq_len=start+K+STEPS+1; c.index_mode=BasinIndexMode::kSphereInt4;
    c.host_quant=BasinHostQuant::kWhtInt4;
    Stream ctx; auto s=ctx.s;
    const int ndata=start+SAMPLES+K;
    Data d(ndata); auto anchor=create(c);
    // Warm up the same way, including individual lookaheads before branching.
    const int warm=start-12;
    anchor->append_prefill_chunk_f32(0,d.key.p,d.value.p,0,warm,s);
    for(int t=warm;t<start;++t) step(*anchor,t,t,t-warm,d,s);
    auto clean_oracle=create(c); clean_oracle->copy_from(*anchor,s);
    std::vector<Row> oracle_out;
    for(int i=0;i<K;++i) oracle_out.emplace_back(step(*clean_oracle,start+i,start+i,12+i,d,s));
    bool different=false;
    for(int i=1;i<K;++i) different |= std::memcmp(oracle_out[0].data(),oracle_out[i].data(),H*D*sizeof(float))!=0;
    if(!different) throw std::runtime_error("test data degenerate");
    for(int keep=0;keep<=K;++keep) {
        auto canonical=create(c), scalar=create(c), trial=create(c);
        canonical->copy_from(*anchor,s); scalar->copy_from(*anchor,s); trial->copy_from(*canonical,s);
        Device queued(size_t(K)*H*D);
        nemo_experiment::ordered_basin_window(*trial,0,start,K,d.q.p+size_t(12)*H*D,
            d.key.p+size_t(start)*D,d.value.p+size_t(start)*D,queued.p,d.partial.p,s);
        Row all(size_t(K)*H*D);
        ck(cudaMemcpyAsync(all.data(),queued.p,all.size()*sizeof(float),cudaMemcpyDeviceToHost,s),"read batch");
        ck(cudaStreamSynchronize(s),"join batch");
        for(int i=0;i<K;++i) {
            Row actual(all.begin()+size_t(i)*H*D,all.begin()+size_t(i+1)*H*D);
            eq(actual,oracle_out[i],start+i,"ordered speculative row");
            ++compared;
        }
        // Verify the published state is isolated even after a cold-page boundary.
        state(*canonical,*anchor,start,s);
        auto naive=std::unique_ptr<BasinKvPool>{};
        if(check_naive && keep<K) {
            naive=create(c); naive->copy_from(*trial,s); naive->truncate_layer(0,start+keep,s); ++naive_tested;
        }
        if(keep==K) { canonical.swap(trial); }  // O(1) publication; not O(1) snapshot construction.
        else { trial.reset(); for(int i=0;i<keep;++i) {
            eq(step(*canonical,start+i,start+i,12+i,d,s),oracle_out[i],start+i,"accepted replay"); ++compared;
        } }
        for(int i=0;i<keep;++i) step(*scalar,start+i,start+i,12+i,d,s);
        state(*scalar,*canonical,start+keep,s);
        auto check_naive_branch=[&](auto fn) {
            if(!naive) return;
            try { fn(); }
            catch(const Mismatch& e) {
                ++naive_diffs;
                std::printf("NAIVE_TRUNCATE_DIVERGED start=%d keep=%d: %s\n",start,keep,e.what());
                naive.reset();
            }
        };
        check_naive_branch([&]{state(*scalar,*naive,start+keep,s);});
        // Rejected rows are overwritten by deliberately different QKV; cross at least one later seal.
        for(int j=0;j<STEPS;++j) {
            const int pos=start+keep+j, kv=start+K+11+j, qi=16+j;
            auto expected=step(*scalar,pos,kv,qi,d,s);
            eq(step(*canonical,pos,kv,qi,d,s),expected,pos,"post-commit continuation"); ++compared;
            check_naive_branch([&]{eq(step(*naive,pos,kv,qi,d,s),expected,pos,"truncation-only continuation");});
        }
        state(*scalar,*canonical,start+keep+STEPS,s);
        ++branches;
    }
}
int main(int argc,char** argv) {
    try {
        bool naive=argc==2 && std::string(argv[1])=="--compare-truncate";
        if(argc>1 && !naive) throw std::invalid_argument("supported option: --compare-truncate");
        int count=0; auto err=cudaGetDeviceCount(&count);
        if(err==cudaErrorNoDevice || err==cudaErrorInsufficientDriver || (err==cudaSuccess && !count)) {
            std::fprintf(stderr,"SKIP: no usable NVIDIA GPU/driver; inference NOT tested\n"); return 77;
        }
        ck(err,"enumerate GPUs"); int branches=0, compared=0, naive_tested=0, naive_diffs=0;
        for(int start:{2046,2048,2063,4095}) run(start,branches,compared,naive,naive_tested,naive_diffs);
        if(naive) std::printf("Truncation-only control diverged on %d/%d tested tails (0 is not a universal proof).\n",naive_diffs,naive_tested);
        std::printf("PASS: %d commit/reject branches and %d row comparisons, active slab and page parity\n",branches,compared);
        return 0;
    } catch (const std::exception& e){ std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
