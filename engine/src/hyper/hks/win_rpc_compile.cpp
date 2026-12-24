// Opt-in compile-only regression for the Windows RPC/NVCC parser failure in 0.1.0.
// Intentionally include RPC after the public types and before the dispatch header,
// the same split visibility as the reported failing translation unit.
#ifndef _WIN32
#error This compile-only target requires Windows headers
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda_runtime_api.h>
#include "qualification.hpp"
#include <windows.h>
#include <rpc.h>
#include <rpcndr.h>
#include "runtime.cuh"

namespace hyperstrata_internal::hks::compile_guard {
bool dispatch_with_windows_rpc(Key k) { return pick(k,false); }
}
