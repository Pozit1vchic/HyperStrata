// Private HKS host probes: compiled with the native Windows C++ compiler, not NVCC.
#ifndef _WIN32
#error HKS win_platform.cpp requires Windows
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winver.h>
#include <string>
#include <vector>
#include "host_cpu.hpp"

namespace hyperstrata_internal::hks::detail {
std::string win_cpu_identity(){return read_cpuid_signature();}
std::string win_driver_build(){
    // Query the system NVIDIA driver DLL file version without external programs, NVML or extras to install.
    wchar_t sys[MAX_PATH+1]={};const auto n=GetSystemDirectoryW(sys,MAX_PATH);
    if(!n||n>=MAX_PATH)return {};
    const std::wstring dll=std::wstring(sys)+L"\\nvcuda.dll";
    HMODULE ver=LoadLibraryExW(L"version.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32); if(!ver)return {};
    struct Close{HMODULE h;~Close(){FreeLibrary(h);}}keep{ver};
    auto sizefn=(decltype(&GetFileVersionInfoSizeW))GetProcAddress(ver,"GetFileVersionInfoSizeW");
    auto infofn=(decltype(&GetFileVersionInfoW))GetProcAddress(ver,"GetFileVersionInfoW");
    auto query=(decltype(&VerQueryValueW))GetProcAddress(ver,"VerQueryValueW");
    if(!sizefn||!infofn||!query)return {};DWORD ignored=0,bytes=sizefn(dll.c_str(),&ignored);
    if(!bytes||bytes>(1u<<20))return {};std::vector<unsigned char> data(bytes);
    if(!infofn(dll.c_str(),0,bytes,data.data()))return {};
    void* ptr=nullptr;UINT len=0;if(!query(data.data(),L"\\",&ptr,&len)||!ptr||len<sizeof(VS_FIXEDFILEINFO))return {};
    auto f=(const VS_FIXEDFILEINFO*)ptr;if(f->dwSignature!=0xfeef04bd)return {};
    return "win-"+std::to_string(f->dwFileVersionMS)+"-"+std::to_string(f->dwFileVersionLS);
}
} // namespace hyperstrata_internal::hks::detail
