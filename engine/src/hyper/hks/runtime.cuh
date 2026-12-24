// Host-only implementation compiled in the same TU as Nemo's kernels, NVIDIA CUDA only.
#pragma once
#include "qualification.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include "host_cpu.hpp"
#endif
#ifndef HYPER_HKS_BUILD
#define HYPER_HKS_BUILD "untracked"
#endif
namespace hyperstrata_internal::hks {
namespace detail {
// Do not pull Windows SDK macros, COM/RPC declarations, CPUID intrinsics or
// VERSION APIs into a CUDA translation unit. Only the tracked Windows build
// links the native probe; standalone kernel builds fall back with no new dependency.
#if defined(_WIN32)
#if defined(HYPER_HKS_WIN_PROBE)
std::string win_cpu_identity();
std::string win_driver_build();
inline std::string host_platform(){return win_cpu_identity();}
#else
inline std::string host_platform(){return {};}
#endif
#else
inline std::string host_platform(){return read_cpuid_signature();}
#endif
inline std::string exact_driver(){
#if defined(_WIN32)
#if defined(HYPER_HKS_WIN_PROBE)
    return win_driver_build();
#else
    return {};
#endif
#elif defined(__linux__)
    std::ifstream f("/sys/module/nvidia/version");std::string ver;if(!(f>>ver)||!token(ver,60))return {};
    return "linux-"+ver;
#else
    return {};
#endif
}
struct Cache {int device=-1; Identity id; bool ok=false; mutable int production_match=-1;};
inline const Cache* device(){
    int dev=-1;if(cudaGetDevice(&dev)!=cudaSuccess || dev<0)return nullptr;
    // Cache by ordinal, not merely "last device": threads may alternate GPUs each token.
    static thread_local std::vector<Cache> devices;
    for(const auto& item:devices)if(item.device==dev)return item.ok?&item:nullptr;
    devices.emplace_back();auto& c=devices.back();c.device=dev;
    cudaDeviceProp p{};auto& z=c.id;
    if(cudaGetDeviceProperties(&p,dev)!=cudaSuccess||cudaDriverGetVersion(&z.driver)!=cudaSuccess||
       cudaRuntimeGetVersion(&z.runtime)!=cudaSuccess)return nullptr;
    z.sm=p.major*10+p.minor;
    for(char b:p.uuid.bytes){unsigned n=static_cast<unsigned char>(b);
        constexpr char hex[]="0123456789abcdef";z.uuid+=hex[n>>4];z.uuid+=hex[n&15];}
    static const std::string release=exact_driver();
    static const std::string cpu=host_platform();z.host=cpu;z.build=HYPER_HKS_BUILD;z.driver_build=release;c.ok=valid_id(z);
    return c.ok?&c:nullptr;
}
struct Runtime {
    bool requested=false; Book book;
    Runtime() {
        const auto* path=std::getenv("HYPERSTRATA_HKS_PROFILE"); if(!path||!*path)return;
        requested=true; if(!load(path,book))std::fputs("[HKS] Profile invalid, expired or unavailable; using baseline.\n",stderr);
    }
};
inline const Runtime& runtime(){static const Runtime r;return r;}
struct Trial {int mode=-1;Key key{};unsigned long long hits=0; Book book; };
inline Trial& trial(){static thread_local Trial t;return t;}
}
bool current_identity(Identity& out){try{if(const auto* d=detail::device()){out=d->id;return true;}}catch(...){}return false;}
void qualification_mode(int mode,Key key){
    auto& t=detail::trial();t.mode=mode;t.key=key;t.hits=0;t.book={};
    if(mode==1 && allowed(key)){if(!current_identity(t.book.id))return;t.book.insert({key,{},true});}
}
unsigned long long qualification_visits(){return detail::trial().hits;}
inline bool pick(Key key,bool legacy_manual) noexcept {
    try {
        bool test=false;const Book* book=nullptr;auto& t=detail::trial();
        if(t.mode>=0) {
            if(!(key==t.key))return false;
            if(t.mode==0){++t.hits;return false;}
            test=true;book=&t.book;
        } else {
            const auto& rt=detail::runtime();
            if(!rt.requested)return legacy_manual;
            book=&rt.book;
        }
        if(!book->eligible(key))return false;
        // May change even within a host thread. CUDA API call only for a candidate with a matching row.
        const auto* d=detail::device();if(!d)return false;
        if(test) {
            if(!(d->id==book->id))return false;
            ++t.hits;
        } else {
            // The production book is immutable; only its device ordinal may change mid-thread.
            if(d->production_match<0)d->production_match=(d->id==book->id)?1:0;
            if(!d->production_match)return false;
        }
        return true;
    } catch(...) {return false;}
}
} // namespace hyperstrata_internal::hks
