// Standalone correctness test/optional CPU-only timing. No model or CUDA installation needed.
// c++ -std=c++17 -O3 engine/tests/core/expert_cache_host_test.cpp -o cache-test
#include "../../src/poly/expert_cache_host.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
using namespace strata::poly::expert_cache_host;
using std::size_t;
struct Layer { int trade{}; std::vector<std::uint8_t*> slot; };
struct C { int il, e; double value; };
static std::uint8_t allocated;
static void ref_snap(const std::vector<Layer>& layers, size_t ne, std::vector<std::uint8_t>& out,
                     std::vector<int>* trade) {
    out.assign(layers.size()*ne, 0);
    if (trade) trade->resize(layers.size());
    for (size_t il=0; il<layers.size(); ++il) {
        if (trade) (*trade)[il]=layers[il].trade;
        if (layers[il].trade<0) continue;
        for (size_t e=0; e<ne; ++e) if(layers[il].slot[e]) out[il*ne+e]=1;
    }
}
static void full(std::vector<C>& v) {
    std::stable_sort(v.begin(),v.end(),[](C a, C b){return a.value!=b.value ? a.value>b.value : a.e<b.e;});
}
static void parity(const std::vector<C>& v, int sizes, size_t stride, size_t room) {
    auto a=v,b=v;
    bool limited=limit_uniform_growth(b,sizes,stride,room);
    if(limited) {
        assert(sizes==1 && stride);
        full(a);
        a.resize(std::min(a.size(), room/stride));
    }
    assert(a.size()==b.size()); // fallback input must be untouched too
    for(size_t i=0;i<a.size();++i)
        assert(a[i].il==b[i].il && a[i].e==b[i].e && a[i].value==b[i].value);
}
static std::vector<Layer> make_layers(int nl, size_t ne, std::mt19937& rng, unsigned occupancy){
    std::vector<Layer> layers(nl);
    for(auto& L:layers) {
        L.trade = rng()%8 ? int(rng()%2) : -1;
        if(L.trade>=0) {
            L.slot.resize(ne);
            for(auto& s:L.slot) s=rng()%1000<occupancy ? &allocated:nullptr;
        }
    }
    return layers;
}
static void test_loan_rows() {
    unsigned cases=0;
    for(int rows: {32,37,63,64,256,512,2048}) {
        for(int need=0;need<=rows+1;++need) {
            const int rounded=(need<=0 || need>=rows) ? rows : std::min(rows, ((need+255)/256)*256);
            for(int old: {0,32,63,64,256,2048}) for(bool lent: {true,false}) for(bool enabled: {true,false}) {
                const int old_cap=std::min(old,rows);
                const int legacy=lent?rounded:std::max(rounded,old_cap);
                const int result=prompt_loan_rows(enabled,need,rounded,old_cap,lent,32);
                assert(result<=legacy && result>=std::min(rows,need) && (lent || result>=old_cap));
                if (!enabled || need<32 || need>=64) assert(result==legacy);
                if (enabled && need>=32 && need<64 && !lent && old_cap>=64) assert(result==old_cap);
                if (enabled && need>=32 && need<64 && (lent || old_cap<64)) assert(result<64);
                ++cases;
            }
        }
    }
    const size_t ring_stride=2ull*768*4096*17/32, slots=std::min<size_t>(512,(1664ull<<20)/ring_stride);
    assert(slots==512 && slots*ring_stride==(1632ull<<20));
    std::printf("PASS: %u bounded prompt-map capacity states, 1632 MiB modeled ring\n",cases);
}
static void test(){
    test_loan_rows();
    std::mt19937 rng(456);
    std::vector<std::uint8_t> a(328,17),b(38,88);
    std::vector<int> ta,tb;
    unsigned cases=0;
    for(int trial=0;trial<1000;trial++){
        size_t ne=trial%7==0?0:1+rng()%127;
        int nl=trial%21;
        auto layers=make_layers(nl,ne,rng,(trial%5==0)?1000:((trial%7==1)?0:rng()%1000));
        ref_snap(layers,ne,a,&ta); snapshot(layers,ne,b,&tb);
        assert(a==b && ta==tb);
        for(auto& L:layers) if(L.trade>=0) for(auto& s:L.slot) if(rng()%7==0) s=s?nullptr:&allocated;
        ref_snap(layers,ne,a,nullptr); snapshot(layers,ne,b);
        assert(a==b);
        std::vector<C> c;
        for(int il=0;il<nl;++il) for(size_t e=0;e<ne;++e) if(rng()%3)
            c.push_back({il,(int)e,(trial%4)?double(rng()%13):0.0});
        const size_t stride=1+rng()%71;
        for(const size_t room : std::vector<size_t>{0,1,stride-1,stride,stride+1,
                 c.size()/2*stride,(c.size()/2+1)*stride,c.size()*stride,c.size()*stride+17,
                 size_t(rng()%(c.size()+1))*stride+stride/2,SIZE_MAX}) {
            parity(c,1,stride,room); parity(c,2,stride,room); parity(c,1,0,room);
            cases+=3;
        }
    }
    std::printf("PASS: %u prefix/fallback cases, 2000 snapshots (%s)\n",cases,"incl. inactive rows/ties/empty/nonuniform");
}
static volatile size_t guard=0;
template<class F> static double time_us(F&& f,int loops) {
    auto t=std::chrono::steady_clock::now();
    for(int j=0;j<loops;++j) f(j);
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/loops;
}
static void bench(){
    std::mt19937 rng(271828);
    // 28 active MoE rows, four dense rows, exactly shuffled 798 resident slots in total.
    std::vector<Layer> layers(32); std::vector<std::uint8_t*> slots(28*512);
    std::fill_n(slots.begin(),798,&allocated); std::shuffle(slots.begin(),slots.end(),rng);
    size_t r=0;
    for(size_t i=0;i<layers.size();++i){
        auto& L=layers[i]; L.trade=(i%8)?0:-1;
        if(L.trade>=0) { L.slot.assign(slots.begin()+r,slots.begin()+r+512); r+=512; }
    }
    assert(r==slots.size());
    std::vector<C> c;
    for(size_t il=0;il<layers.size();++il) for(int e=0;e<512 && layers[il].trade>=0;++e)
        if(!layers[il].slot[e]) c.push_back({(int)il,e,double(rng()%1000)});
    std::vector<std::uint8_t> out; std::vector<int> tr;
    std::vector<double> a,b,gs,gf;
    for(int pass=0;pass<9;++pass){
      for(int s=0;s<2;s++){
        const bool fast=(s^pass)&1;
        auto u=time_us([&](int j){
            if(fast) snapshot(layers,512,out,&tr); else ref_snap(layers,512,out,&tr);
            guard+=out[(size_t)j%out.size()]+tr[1];
        },1800);
        (fast?b:a).push_back(u);
        auto v=time_us([&](int j){
            auto vs=c;
            const size_t k=37+size_t(j%8);
            if(fast) {const auto ok=limit_uniform_growth(vs,1,9,k*9); (void)ok;}
            else {full(vs); vs.resize(k);}
            guard+=vs.back().e;
        },64);
        (fast?gf:gs).push_back(v);
      }
    }
    auto med=[](std::vector<double>& v){std::sort(v.begin(),v.end());return v[v.size()/2];};
    std::printf("CPU median of 9 (us/op), snapshot legacy %.2f opt %.2f; growth select 37..44 of %zu legacy %.2f opt %.2f (includes vector copy); checksum %zu\n",med(a),med(b),c.size(),med(gs),med(gf),size_t(guard));
}
int main(int argc, char** argv) { test(); if(argc==2 && std::string(argv[1])=="--bench") bench(); }
