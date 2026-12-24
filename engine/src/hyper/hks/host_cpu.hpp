// Platform-local CPUID probe. On Windows include only from the native C++ TU, never from NVCC.
#pragma once
#include <cstdio>
#include <string>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__i386__) || defined(__x86_64__))
#include <cpuid.h>
#endif
namespace hyperstrata_internal::hks::detail {
// Host launch cost depends on the CPU: record CPUID vendor, model/stepping, and selected
// ISA masks, not a serial number. Unidentifiable hosts retain the original dispatcher.
inline std::string read_cpuid_signature(){
#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__i386__) || defined(__x86_64__)))
    auto cp=[](unsigned leaf, unsigned v[4]){
#if defined(_MSC_VER)
        int x[4];__cpuidex(x,int(leaf),0); for(int i=0;i<4;i++)v[i]=static_cast<unsigned>(x[i]);
#else
        __cpuid_count(leaf,0,v[0],v[1],v[2],v[3]);
#endif
    };
    unsigned z[4]{},a[4]{},b[4]{};cp(0,z);if(z[0]<1)return {};cp(1,a);if(z[0]>=7)cp(7,b);
    char id[112];std::snprintf(id,sizeof(id),"x86-%08x%08x%08x-%08x-%08x%08x-%08x%08x%08x",
        z[1],z[3],z[2],a[0],a[2],a[3],b[1],b[2],b[3]);return id;
#else
    return {};
#endif
}
} // namespace hyperstrata_internal::hks::detail
