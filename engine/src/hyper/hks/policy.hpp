// HyperStrata HKS v2. Independent host policy; deliberately does not depend on CUDA.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <istream>
#include <locale>
#include <limits>
#include <utility>
#include <sstream>
#include <string>
#include <vector>

namespace hyperstrata_internal::hks {
constexpr int pairs = 16, repetitions = 128;
constexpr int64_t max_age = 30LL * 24 * 3600;
enum class Op : int { gate, pre, ffn, recur, attn, conv, moe, pack };
struct Key {
    Op op; int rows, heads, width, mode;
    // Number of resident KV positions through the last query in this call, and sparse keys/query.
    // For recurrent snapshot mode context instead records exact snapshot stride in floats.
    // Zero for operations without an extra geometry. These are exact lengths, not buckets.
    int context=0, topk=0;
    bool operator==(const Key& k) const {return op==k.op && rows==k.rows && heads==k.heads &&
        width==k.width && mode==k.mode && context==k.context && topk==k.topk;}
};
inline const char* dtype(Op op) {
    switch(op){case Op::gate:return "gate.f32-q81";case Op::pre:return "hc3pre.f32-q81";
    case Op::ffn:return "hc3ffn.f32-q81";case Op::recur:return "gdp3.f32-state";
    case Op::attn:return "attn.q32-kv16-out32";
    case Op::conv:return "gdp.conv3norm.f32";case Op::moe:return "moe.q80-q81-hc3";case Op::pack:return "sqrelu.f32-pack8";} return "?";
}
inline bool allowed(Key k) {
    if(k.op==Op::attn){
        if(k.rows<1 || k.rows>64 || k.heads<4 || k.heads>128 || k.heads%4 ||
           k.width!=256 || k.context<k.rows || k.context>131072)return false;
        if(k.rows==1) return k.mode==0 ? k.topk==0 && k.context<=1024 :
            k.mode==1 && k.topk>0 && k.topk<=1024 && k.topk<=k.context;
        // Purely dense multi-row. Bound synthetic qualification cost; never use geometry extrapolation.
        return k.mode==0 && k.topk==0 && k.context<=4096;
    }
    if(k.op==Op::recur){
        if(k.heads!=24 || k.width!=128 || k.mode<0 || k.topk!=0)return false;
        constexpr int min_stride=24*128*128+64;
        if(k.mode!=0)return k.rows>=2 && k.rows<=8 && k.mode<(1<<k.rows) &&
            k.context>=min_stride && k.context<=20000000;
        if(k.context!=0)return false;
        return (k.rows>=1 && k.rows<=8) || k.rows==16 || k.rows==32 || k.rows==64 || k.rows==128 || k.rows==256;
    }
    if(k.context!=0 || k.topk!=0)return false;
    if(k.op==Op::pack)return k.heads==0 && k.width==4096 && k.mode==0 && k.rows>=1 && k.rows<=384;
    if(k.op==Op::conv)return k.heads==24 && k.width==128 && k.mode==0 &&
        ((k.rows>=1 && k.rows<=8)||k.rows==16||k.rows==32||k.rows==64||k.rows==128||k.rows==256);
    if(k.op==Op::moe)return k.rows==1 && k.width==768 && k.heads>=0 && k.heads<=10 &&
        (k.mode==1 || (k.mode==0 && k.heads==10));
    if(k.rows!=1 && k.rows!=64) return false;
    switch(k.op) {
    case Op::gate: return k.rows==1 && k.heads==24 && (k.width==128 || k.width==256) && k.mode==0;
    case Op::pre:  return k.heads==0 && k.width==3072 && (k.mode==10 || k.mode==(k.rows==1?31:15));
    case Op::ffn:  return k.heads==0 && k.width==3072 && k.mode==3;
    case Op::recur:case Op::attn:case Op::conv:case Op::moe:case Op::pack:break;
    }
    return false;
}
// Host launch geometry for the exact 4096-element routed hidden row. The
// CUDA kernel keeps the old 32-lane operation; only block ownership changes.
inline constexpr unsigned pack_slices(int rows) {
    return rows<=16?16u:rows<=64?8u:rows<=128?4u:2u;
}
inline int repeat_for(Key k){
    if(k.op==Op::recur||k.op==Op::conv)return std::max(2,repetitions/std::max(1,k.rows));
    if(k.op==Op::moe)return 32;
    if(k.op==Op::pack)return std::max(3,std::min(128,8192/std::max(k.rows,1)));
    if(k.op!=Op::attn)return repetitions;
    const auto work=int64_t(k.rows)*k.heads*(k.mode ? k.topk : k.context);
    return int(std::max<int64_t>(2,std::min<int64_t>(repetitions,1048576/std::max<int64_t>(1,work))));
}
inline const char* phase_for(Key k){return k.rows==1?"D1":"MULTI";}
struct Identity {
    std::string build, uuid, driver_build, host;
    int sm=0, driver=0, runtime=0;
    bool operator==(const Identity& o) const {
        return build==o.build && uuid==o.uuid && driver_build==o.driver_build && host==o.host &&
               sm==o.sm && driver==o.driver && runtime==o.runtime;
    }
};
struct Times { std::array<double,pairs> old_ns{},new_ns{}; };
inline bool choose(const Times& t) {
    std::array<double,pairs> ratio{};int wins=0;
    for(int i=0;i<pairs;++i) {
        const double a=t.old_ns[i], b=t.new_ns[i];
        if(!(a>0 && b>0 && a<=1e12 && b<=1e12) || !std::isfinite(a)||!std::isfinite(b)) return false;
        ratio[i]=b/a; if(ratio[i]<=0.97) ++wins;
    }
    std::sort(ratio.begin(),ratio.end());
    // 13/16 paired wins by >=3% (one-sided sign tail 0.010635 under iid fair null);
    // also require a >=5% median gain and no >10% regression at rank 15/16.
    return wins>=13 && (ratio[7]+ratio[8])*0.5<=0.95 && ratio[14]<=1.10;
}
struct Record { Key key; Times times; bool fast; Times isolated{}; };
struct Book {
    Identity id; int64_t created=0; std::vector<Record> rows;
    // Bound per-call policy overhead: no scanning all measured contexts on every token.
    std::array<unsigned char,128> slots{};
    static size_t first(Key k){
        uint32_t h=2166136261u;
        for(int v:{int(k.op),k.rows,k.heads,k.width,k.mode,k.context,k.topk}) {h^=uint32_t(v);h*=16777619u;h^=h>>16;}
        return h&127u;
    }
    bool insert(Record r){
        if(rows.size()>=64)return false;
        for(size_t i=first(r.key),n=0;n<slots.size();++n,i=(i+1)&127u){
            if(!slots[i]){rows.push_back(r);slots[i]=static_cast<unsigned char>(rows.size());return true;}
            if(rows[slots[i]-1].key==r.key)return false;
        }
        return false;
    }
    bool eligible(Key k) const {
        for(size_t i=first(k),n=0;n<slots.size();++n,i=(i+1)&127u){
            if(!slots[i])return false;
            const auto& r=rows[slots[i]-1];if(r.key==k)return r.fast;
        }
        return false;
    }
};
inline bool token(const std::string& s,size_t lim) {
    if(s.empty() || s.size()>lim) return false;
    for(unsigned char c:s) if(!((c>='0'&&c<='9')||(c>='a'&&c<='z')||(c>='A'&&c<='Z')||c=='.'||c=='-'||c=='_'))return false;
    return true;
}
inline bool valid_id(const Identity& z){
    if(!token(z.build,160)||z.build=="untracked"||!token(z.driver_build,96)||!token(z.host,128)||z.uuid.size()!=32 ||
       z.uuid=="00000000000000000000000000000000"||z.sm!=120||z.driver<=0||z.runtime<=0) return false;
    return z.uuid.find_first_not_of("0123456789abcdef")==std::string::npos;
}
inline bool read(std::istream& s, Book& out, int64_t now) {
    out={};Book b; std::string h, word, phase, passed;int n,repeat,count;
    s.imbue(std::locale::classic());
    if(!(s>>h>>b.id.build>>b.id.uuid>>b.id.sm>>b.id.driver>>b.id.runtime>>b.id.driver_build>>b.id.host>>b.created>>count)||
       h!="HYPER_HKS_2"||!valid_id(b.id)||count<=0||count>64||now<=0||b.created<=0||b.created>now||
       now-b.created>max_age) return false;
    for(int row=0;row<count;++row){
        Record r{};
        if(!(s>>word>>phase>>r.key.rows>>r.key.heads>>r.key.width>>r.key.mode>>r.key.context>>r.key.topk>>passed>>n>>repeat)||
           passed!="PASS"||n!=pairs||phase!=phase_for(r.key)) return false;
        bool found=false;for(Op op:{Op::gate,Op::pre,Op::ffn,Op::recur,Op::attn,Op::conv,Op::moe,Op::pack}) if(word==dtype(op)){r.key.op=op;found=true;break;}
        if(!found||!allowed(r.key)||repeat!=repeat_for(r.key))return false;
        for(int i=0;i<pairs;++i){
            for(auto* t:{&r.times,&r.isolated}){
                auto& a=t->old_ns[i];auto& v=t->new_ns[i];
                if(!(s>>a>>v)||!(a>0&&a<=1e12&&v>0&&v<=1e12)||!std::isfinite(a)||!std::isfinite(v))return false;
            }
        }
        r.fast=choose(r.times)&&choose(r.isolated);if(!b.insert(r))return false;
    }
    if(!(s>>word)||word!="END" || s>>word) return false;
    out=std::move(b);return true;
}
inline bool load(const char* path,Book& out){
    try{std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)return false;
        const auto n=f.tellg();if(n<=0||n>131072)return false;
        std::string data(static_cast<size_t>(n),'\0');f.seekg(0);if(!f.read(&data[0],n))return false;
        std::istringstream s(data);return read(s,out,std::time(nullptr));
    } catch(...) {return false;}
}
} // namespace hyperstrata_internal::hks
