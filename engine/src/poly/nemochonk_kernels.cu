// src/poly/nemochonk_kernels.cu - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
#include "nemochonk_kernels.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "../hyper/hks/runtime.cuh"
#endif

namespace strata::poly::nemochonk {
namespace {

constexpr int kWarp = 32;

// Opt-in until parity/throughput have been measured on the target card. Never
// change the existing HIP path (including HIP's emulated 32-lane warps).
#if defined(__CUDACC__) && !defined(__HIPCC__)
bool use_decode_v2() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NEMO_CUDA_DECODE_V2");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
#endif

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const char* s = cudaGetErrorString(e);
        throw std::runtime_error(std::string("nemochonk ") + what + ": " + (s ? s : "unknown error"));
    }
}

__global__ void hc3_sum_kernel(const float* __restrict__ r, const float* __restrict__ w, float* __restrict__ cur,
                               int n_embd, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    const float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    float sum = w[0] * p[0] + w[1] * p[n_embd] + w[2] * p[2 * n_embd];
    cur[(size_t) t * n_embd + (size_t) d] = sum;
}

__device__ __forceinline__ float block_sum_n(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int) (blockDim.x / kWarp); ++k) s += part[k];
    __syncthreads();
    return s;
}

__host__ __device__ __forceinline__ int sum_threads_n(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

struct Q81BlockM {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockM) == 36, "q8_1 block size");

__device__ __forceinline__ void q81_store(float xi, int i, void* xq) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    Q81BlockM* y = (Q81BlockM*) xq;
    y[i / 32].qs[i % 32] = q;
    if ((i % 32) == 0) y[i / 32].ds = strata::kernels::q8_1_ds(d, sum);
}

template <bool DUAL>
__global__ void hc3_pre_norm_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                    const float* __restrict__ na, const float* __restrict__ wm,
                                    const float* __restrict__ nm, float* __restrict__ xn,
                                    float* __restrict__ shortcut, void* __restrict__ xq,
                                    void* __restrict__ xq_short, int n_embd, int rows, float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        sa += a * a;
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            sb += b * b;
        }
    }
    sa = block_sum_n(sa, part);
    if (DUAL) sb = block_sum_n(sb, part);
    const float sca = 1.0f / sqrtf(sa / (float) n_embd + eps);
    const float scb = DUAL ? 1.0f / sqrtf(sb / (float) n_embd + eps) : 0.0f;
    float* xa = xn + (size_t) t * (size_t) n_embd;
    float* xs = DUAL ? shortcut + (size_t) t * (size_t) n_embd : nullptr;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        const float xi = na ? a * sca * na[d] : a * sca;
        xa[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            const float xs_i = nm ? b * scb * nm[d] : b * scb;
            xs[d] = xs_i;
            if (xq_short) q81_store(xs_i, t * n_embd + d, xq_short);
        }
    }
}

__global__ void hc3_write_ffn_norm_kernel(float* __restrict__ r, const float* __restrict__ mix,
                                          const float* __restrict__ w, const float* __restrict__ update,
                                          const float* __restrict__ wf, const float* __restrict__ nf,
                                          float* __restrict__ xn, void* __restrict__ xq, int n_embd, int rows,
                                          float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    float* p = r + (size_t) t * 3u * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float r0 = p[d], r1 = p[n_embd + d], r2 = p[2 * n_embd + d];
        const float u = update[(size_t) t * (size_t) n_embd + (size_t) d];
        p[d] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
        p[n_embd + d] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
        p[2 * n_embd + d] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
    }
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* x = xn + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        const float xi = nf ? v * scale * nf[d] : v * scale;
        x[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
bool use_hc3_regs() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NEMO_CUDA_HC3_REGS");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Width 3072 and the original 1024-thread reduction: each lane owns exactly
// three components. Preserve their order until RMS is known instead of
// writing intermediates to or rereading them from the residual buffer.
// Independent reduction slots mean no barriers for recycling shared storage.
template <bool Dual>
__global__ void __launch_bounds__(1024) hc3_pre_regs_kernel(const float* __restrict__ r,
    const float* __restrict__ wa, const float* __restrict__ na, const float* __restrict__ wm,
    const float* __restrict__ nm, float* __restrict__ xn, float* __restrict__ xs,
    void* __restrict__ xq, void* __restrict__ sq, float eps) {
    constexpr int width = 3072, threads = 1024;
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    const size_t base = (size_t) row * width;
    const float* p = r + base * 3;
    float a[3], b[3], sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * threads;
        const float r0 = p[d], r1 = p[d + width], r2 = p[d + width * 2];
        a[j] = wa[0] * r0 + wa[1] * r1 + wa[2] * r2;
        sa += a[j] * a[j];
        if (Dual) {
            b[j] = wm[0] * r0 + wm[1] * r1 + wm[2] * r2;
            sb += b[j] * b[j];
        }
    }
    __shared__ float part_a[32], part_b[32];
    sa = warp_sum(sa);
    if (Dual) sb = warp_sum(sb);
    if ((tid & 31) == 0) {
        part_a[tid >> 5] = sa;
        if (Dual) part_b[tid >> 5] = sb;
    }
    __syncthreads();
    sa = 0.0f; sb = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) {
        sa += part_a[w];
        if (Dual) sb += part_b[w];
    }
    const float a_scale = 1.0f / sqrtf(sa / (float) width + eps);
    const float b_scale = Dual ? 1.0f / sqrtf(sb / (float) width + eps) : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * threads;
        const float av = na ? a[j] * a_scale * na[d] : a[j] * a_scale;
        xn[base + d] = av;
        if (xq) q81_store(av, row * width + d, xq);
        if (Dual) {
            const float bv = nm ? b[j] * b_scale * nm[d] : b[j] * b_scale;
            xs[base + d] = bv;
            if (sq) q81_store(bv, row * width + d, sq);
        }
    }
}

__global__ void __launch_bounds__(1024) hc3_write_ffn_regs_kernel(float* __restrict__ r,
    const float* __restrict__ mix, const float* __restrict__ w, const float* __restrict__ update,
    const float* __restrict__ wf, const float* __restrict__ nf, float* __restrict__ xn,
    void* __restrict__ xq, float eps) {
    constexpr int width = 3072, threads = 1024;
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    const size_t base = (size_t) row * width;
    float* p = r + base * 3;
    float v[3], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * threads;
        const float r0 = p[d], r1 = p[d + width], r2 = p[d + width * 2], u = update[base + d];
        const float y0 = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
        const float y1 = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
        const float y2 = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
        p[d] = y0; p[d + width] = y1; p[d + width * 2] = y2;
        v[j] = wf[0] * y0 + wf[1] * y1 + wf[2] * y2;
        ss += v[j] * v[j];
    }
    __shared__ float part[32];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) ss += part[w];
    const float scale = 1.0f / sqrtf(ss / (float) width + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * threads;
        const float xi = nf ? v[j] * scale * nf[d] : v[j] * scale;
        xn[base + d] = xi;
        if (xq) q81_store(xi, row * width + d, xq);
    }
}
#endif

__global__ void hc3_head_norm_kernel(const float* __restrict__ r, const float* __restrict__ w,
                                     const float* __restrict__ norm, float* __restrict__ h, int n_embd, int rows,
                                     float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* y = h + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        y[d] = norm ? v * scale * norm[d] : v * scale;
    }
}

__global__ void hc3_write_kernel(float* __restrict__ r, const float* __restrict__ mix, const float* __restrict__ w,
                                 const float* __restrict__ update, const float* __restrict__ extra, int n_embd,
                                 int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    float u = update[(size_t) t * n_embd + (size_t) d];
    if (extra) u = u + extra[(size_t) t * n_embd + (size_t) d] * 1.0f;
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
    p[n_embd] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
    p[2 * n_embd] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
}

__global__ void sqrelu_clamp_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = tanhf(x[i] / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    y[i] = z * z;
}

__global__ void l2_norm_rows_kernel(float* __restrict__ x, int width, float eps, float extra_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + (size_t) row * width;
    float v = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += blockDim.x) p[i] *= scale;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

template <int PER, bool PARTIAL = false, bool PREPARED = false>
__global__ void __launch_bounds__(256)
    gdp_recurrence_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vv,
                          const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                          const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out, int rows,
                          int heads, int dim, int v_dim, int r, float* __restrict__ snap, size_t snap_stride,
                          unsigned snaps) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j0 = ((int) blockIdx.x % cols_per_head) * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads) return; // the head is uniform across the CTA
    // Some final output tiles contain fewer than 16 columns. All participating
    // warps still load Q/K and reach every CTA barrier; padded warps own no state.
    const bool has0 = !PARTIAL || j0 < v_dim;
    const bool has1 = j1 < v_dim;
    extern __shared__ float sh[];
    float* qs = sh;                  // dim
    float* ks = sh + dim;            // dim, reused per update

    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    float* col0 = s + ((size_t) h * v_dim + (size_t) (has0 ? j0 : 0)) * (size_t) dim;
    float* col1 = col0 + dim;
    float c0[PER], c1[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = has0 ? col0[lane + k * kWarp] : 0.0f;
        c1[k] = has1 ? col1[lane + k * kWarp] : 0.0f;
    }

    for (int t = 0; t < rows; ++t) {
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
            qs[i] = qn[(size_t) t * k_row + (size_t) h * dim + i];
        __syncthreads();
        float g0 = 0.0f;
        if (lane == 0) {
            if constexpr(PREPARED) g0=alpha[(size_t)t*heads+h];
            else g0=expf(softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]);
        }
        g0 = __shfl_sync(0xffffffffu, g0, 0);
        for (int u = 0; u < r; ++u) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = kn[((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim + i];
            __syncthreads();
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0) {
                const float b=beta[((size_t)t*r+(size_t)u)*heads+h];
                if constexpr(PREPARED) bt=b;
                else bt=1.0f/(1.0f+expf(-b));
            }
            bt = __shfl_sync(0xffffffffu, bt, 0);
            float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk0 += c0[k] * decay * ks[i];
                sk1 += c1[k] * decay * ks[i];
            }
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j0;
            const float v0 = has0 ? vv[vat] : 0.0f;
            const float v1 = has1 ? vv[vat + 1] : 0.0f;
            const float d0 = (v0 - sk0) * bt;
            const float d1 = (v1 - sk1) * bt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c0[k] = c0[k] * decay + ks[i] * d0;
                c1[k] = c1[k] * decay + ks[i] * d1;
                if (u == r - 1) {
                    o0 += c0[k] * qs[i];
                    o1 += c1[k] * qs[i];
                }
            }
            if (u == r - 1) {
                o0 = warp_sum(o0);
                o1 = warp_sum(o1);
                if (lane == 0 && has0) {
                    const size_t oat = (size_t) t * v_row + (size_t) h * v_dim + (size_t) j0;
                    out[oat] = o0;
                    if (has1) out[oat + 1] = o1;
                }
                if (has0 && snap && t < 32 && (snaps & (1u << t))) {
                    const int slot = __popc(snaps & ((1u << t) - 1u));
                    float* sd0 = snap + (size_t) slot * snap_stride + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
                    float* sd1 = sd0 + dim;
#pragma unroll
                    for (int k = 0; k < PER; ++k) {
                        sd0[lane + k * kWarp] = c0[k];
                        if (has1) sd1[lane + k * kWarp] = c1[k];
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        if (has0) col0[lane + k * kWarp] = c0[k];
        if (has1) col1[lane + k * kWarp] = c1[k];
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Every prefill projection produces fresh FP32 gate buffers. Calculate the
// same four scalars exactly once per (token,head) outside the sequential GDP
// loop, instead of evaluating SFU chains in each warp/CTA. These buffers
// have no later consumer of the untransformed values on the admitted path.
__global__ void gdp_prepare_gates3_kernel(float* __restrict__ alpha,float* __restrict__ beta,
                                         const float* __restrict__ dt,const float* __restrict__ ssm_a,
                                         int rows,int heads) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(unsigned)rows*(unsigned)heads)return;
    const unsigned h=i%(unsigned)heads,t=i/(unsigned)heads;
    alpha[i]=expf(softplusf(alpha[i]+dt[h])*ssm_a[h]);
#pragma unroll
    for(unsigned u=0;u<3;++u) {
        const size_t j=((size_t)t*3+u)*(size_t)heads+h;
        beta[j]=1.0f/(1.0f+expf(-beta[j]));
    }
}
// The production Nano geometry is dim=128, r=3. Each warp still owns two
// complete state columns, with the old lane/reduction and Householder order.
// Cache Q and all three K vectors together: no overwrite or CTA barrier
// between updates. The four head gates are uniform across the entire CTA.
template<bool PREPARED=false>
__global__ void __launch_bounds__(256)
gdp_recurrence_stage3_128_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                const float* __restrict__ vv, const float* __restrict__ alpha,
                                const float* __restrict__ beta, const float* __restrict__ dt,
                                const float* __restrict__ ssm_a, float* __restrict__ state,
                                float* __restrict__ out, int rows, int heads, int v_dim,
                                float* __restrict__ snap, size_t snap_stride, unsigned snaps) {
    constexpr int dim = 128, r = 3, per = 4;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    const int h = (int) blockIdx.y;
    const int j = (int) blockIdx.x * 16 + (tid >> 5) * 2;
    const size_t col = ((size_t) h * v_dim + j) * dim;
    const size_t kh = (size_t) h * dim, krow = (size_t) heads * dim;
    const size_t vh = (size_t) h * v_dim + j, vrow = (size_t) heads * v_dim;
    __shared__ float qk[4][dim], gates[1 + r];
    float c0[per], c1[per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const size_t i = col + lane + k * kWarp;
        c0[k] = state[i]; c1[k] = state[i + dim];
    }
    for (int t = 0; t < rows; ++t) {
        const size_t kbase = (size_t) t * r * krow + kh;
        if (tid < dim) {
            qk[0][tid] = qn[(size_t) t * krow + kh + tid];
            qk[2][tid] = kn[kbase + krow + tid];
        } else {
            const int i = tid - dim;
            qk[1][i] = kn[kbase + i];
            qk[3][i] = kn[kbase + 2 * krow + i];
        }
        if (tid == 0) {
            if constexpr(PREPARED) gates[0]=alpha[(size_t)t*heads+h];
            else gates[0]=expf(softplusf(alpha[(size_t)t*heads+h]+dt[h])*ssm_a[h]);
        }
        if (tid < r) {
            const float b=beta[((size_t)t*r+tid)*heads+h];
            if constexpr(PREPARED) gates[1+tid]=b;
            else gates[1+tid]=1.0f/(1.0f+expf(-b));
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < r; ++u) {
            const float decay = (u == 0) ? gates[0] : 1.0f;
            float sk0 = 0.0f, sk1 = 0.0f, kv[per];
#pragma unroll
            for (int k = 0; k < per; ++k) {
                kv[k] = qk[u + 1][lane + k * kWarp];
                sk0 += c0[k] * decay * kv[k];
                sk1 += c1[k] * decay * kv[k];
            }
            sk0 = warp_sum(sk0); sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + u) * vrow + vh;
            const float d0 = (vv[vat] - sk0) * gates[u + 1];
            const float d1 = (vv[vat + 1] - sk1) * gates[u + 1];
#pragma unroll
            for (int k = 0; k < per; ++k) {
                c0[k] = c0[k] * decay + kv[k] * d0;
                c1[k] = c1[k] * decay + kv[k] * d1;
            }
        }
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int k = 0; k < per; ++k) {
            const float q = qk[0][lane + k * kWarp];
            o0 += c0[k] * q; o1 += c1[k] * q;
        }
        o0 = warp_sum(o0); o1 = warp_sum(o1);
        if (lane == 0) {
            out[(size_t) t * vrow + vh] = o0;
            out[(size_t) t * vrow + vh + 1] = o1;
        }
        // Snapshots only use the first 32 rows; the dispatcher keeps longer
        // checkpointed calls on the existing path.
        if (snap && t < 32 && (snaps & (1u << t))) {
            const int slot = __popc(snaps & ((1u << t) - 1u));
            float* dst = snap + (size_t) slot * snap_stride + col;
#pragma unroll
            for (int k = 0; k < per; ++k) {
                const int i = lane + k * kWarp;
                dst[i] = c0[k]; dst[i + dim] = c1[k];
            }
        }
        // Every thread reaches this barrier before any thread overwrites Q/K.
        // On the last (or only) row the shared tile is no longer needed.
        if (t + 1 < rows) __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const size_t i = col + lane + k * kWarp;
        state[i] = c0[k]; state[i + dim] = c1[k];
    }
}
#endif

__global__ void gdp_gate_norm_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                     const float* __restrict__ norm_w, float* __restrict__ y, int rows, int heads,
                                     int v_dim, float eps) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    // NemoChonk's graph multiplies the output by SiLU(gate) before the per-head RMS norm.
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        y[base + (size_t) i] = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
    }
}

__device__ __forceinline__ void load_half8(const __half* __restrict__ p, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

// Vectorized warp attention for a prompt row: one warp per (row, head), each lane holds 8 contiguous values so
// K and V loads are single 16-byte accesses (head_dim 256), two keys unrolled to overlap dot and softmax.
template <bool DENSE, bool PACK_HEADS=false>
__device__ __forceinline__ void attend_row_impl(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                                int sel_stride, int top_k, long long pos, int rows, int n_head,
                                                int head_dim, float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = PACK_HEADS ? (int) blockIdx.y * 4 + ((int) threadIdx.x >> 5) : (int) blockIdx.y;
    const int lane = PACK_HEADS ? ((int) threadIdx.x & 31) : (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const size_t dim = (size_t) head_dim;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    qv[0] = qa.x; qv[1] = qa.y; qv[2] = qa.z; qv[3] = qa.w;
    qv[4] = qb.x; qv[5] = qb.y; qv[6] = qb.z; qv[7] = qb.w;
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long n_keys = DENSE ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = DENSE ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const long long at = pos + t;
    auto one = [&](long long key) {
        if (key < 0 || (!DENSE && key > at)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    long long kk = 0;
    for (; kk + 1 < n_keys; kk += 2) {
        const long long k0 = DENSE ? kk : (long long) srow[kk];
        const long long k1 = DENSE ? kk + 1 : (long long) srow[kk + 1];
        const bool ok0 = k0 >= 0 && (DENSE || k0 <= at);
        const bool ok1 = k1 >= 0 && (DENSE || k1 <= at);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < n_keys) {
        const long long key = DENSE ? kk : (long long) srow[kk];
        one(key);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<float4*>(orow) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(orow + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
}

__global__ void attend_kernel_dense(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                    int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                    float scale, float* out) {
    attend_row_impl<true>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}
__global__ void attend_kernel_sparse(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                     int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                     float scale, float* out) {
    attend_row_impl<false>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Four heads from the same resident causal row share a CTA and request the same K/V addresses.
// Each warp still owns one complete, independent FP32 dot/softmax (no change to reduction order).
__global__ void __launch_bounds__(128)
attend_dense_headpack_kernel(const float* q, const uint16_t* kc, const uint16_t* vc,
                             long long pos, int rows, int heads, float scale, float* out) {
    attend_row_impl<true,true>(q,kc,vc,nullptr,0,0,pos,rows,heads,256,scale,out);
}
#endif

// Generic head_dim (multiple of 32, up to 256): lane reads strided values.
__global__ void attend_kernel_generic(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                      const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                                      int top_k, int dense_rows, long long pos, int rows, int n_head, int head_dim,
                                      float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const int per = head_dim / kWarp;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = 0.0f;
    for (int k = 0; k < per; ++k) qv[k] = qrow[lane + k * kWarp];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    const bool dense = t < dense_rows;
    const long long n_keys = dense ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = dense ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    for (long long kk = 0; kk < n_keys; ++kk) {
        const long long key = dense ? kk : (long long) srow[kk];
        if (key < 0 || key > pos + t) continue;
        const __half* kh = reinterpret_cast<const __half*>(kc) + (size_t) key * (size_t) head_dim;
        const __half* vh = reinterpret_cast<const __half*>(vc) + (size_t) key * (size_t) head_dim;
        float dot = 0.0f;
        for (int k = 0; k < per; ++k) dot += qv[k] * __half2float(kh[lane + k * kWarp]);
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(dot - mn);
        l = l * alpha + p;
        m = mn;
        for (int k = 0; k < per; ++k)
            acc[k] = acc[k] * alpha + p * __half2float(vh[lane + k * kWarp]);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int k = 0; k < per; ++k) orow[lane + k * kWarp] = acc[k] * inv;
}

// Split-K attention for a single decode row: one warp per (head, split), then combine partial softmax statistics
// per head.  head_dim is 256 (8 contiguous values a lane).
constexpr int kAttSplits = 32;

template<bool BATCH_ROWS=false>
__global__ void __launch_bounds__(kWarp)
attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                    const int32_t* __restrict__ sel, int n_keys, int dense, long long pos, int n_head, float scale,
                    int n_splits, int per_split, float* __restrict__ pm, float* __restrict__ pl,
                    float* __restrict__ pacc) {
    const int h = (int) blockIdx.y;
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (h >= n_head) return;
    if constexpr(BATCH_ROWS) {
        const int t=(int)blockIdx.z;
        pos+=t;n_keys=(int)pos+1;
        n_splits=min(kAttSplits,(n_keys+63)/64);per_split=(n_keys+n_splits-1)/n_splits;
        if(s>=n_splits)return;
        q+=(size_t)t*n_head*256;
        // Each row has its own constant-capacity arena. The existing scalar
        // fragment retains its exact per-row split geometry, including the
        // smaller first row if the window crosses a 64-key split boundary.
        const size_t off=(size_t)t*n_head*kAttSplits*258;
        pm+=off;pl+=off;pacc+=off;
    }
#include "nemochonk_attention_split_math.inl"
    const int idx = h * n_splits + s;
    if (lane == 0) {
        pm[idx] = m;
        pl[idx] = l;
    }
    float* dst = pacc + (size_t) idx * dim + lane * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// One CTA per head, one warp per split; identical 64-key split geometry, no atomics
// and no global partial buffers or second launch. Model operands remain resident.
// This trade reduces grid parallelism. It must win a full-dispatch qualification.
__global__ void __launch_bounds__(512,1)
attend_split_fused_cta_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                             const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                             int n_keys, int dense, long long pos, float scale,
                             int splits, int per, float* __restrict__ out) {
    extern __shared__ float4 arena[]; // float4 alignment required by split stores.
    float* pa=reinterpret_cast<float*>(arena);
    float* pm=pa+splits*256; float* pl=pm+splits; float* w=pl+splits;
    const int tid=(int)threadIdx.x, h=(int)blockIdx.x;
    {
        const int s=tid>>5, lane=tid&31, per_split=per;
#include "nemochonk_attention_split_math.inl"
        if(lane==0){pm[s]=m;pl[s]=l;}
        float* dst=pa+s*256+lane*8;
        *reinterpret_cast<float4*>(dst)=make_float4(acc[0],acc[1],acc[2],acc[3]);
        *reinterpret_cast<float4*>(dst+4)=make_float4(acc[4],acc[5],acc[6],acc[7]);
    }
    __syncthreads();
    __shared__ float inv;
    if(tid==0) {
        float mx=-INFINITY;
        for(int s=0;s<splits;s++)mx=fmaxf(mx,pm[s]);
        float L=0.0f;
        for(int s=0;s<splits;s++){
            const float m=pm[s];const float ws=(m==-INFINITY||mx==-INFINITY)?0.0f:__expf(m-mx);
            w[s]=ws;L+=ws*pl[s];
        }
        inv=L>0.0f?1.0f/L:0.0f;
    }
    __syncthreads();
    for(int dim=tid;dim<256;dim+=(int)blockDim.x){
        float sum=0.0f;for(int s=0;s<splits;s++)sum+=w[s]*pa[s*256+dim];
        out[(size_t)h*256+dim]=sum*inv;
    }
}
#endif

template<bool BATCH_ROWS=false>
__global__ void attend_split_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                            const float* __restrict__ pacc, int n_head, int n_splits, int dim,
                                            float* __restrict__ out,long long pos=0) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if constexpr(BATCH_ROWS) {
        const int t=(int)blockIdx.y;
        n_splits=min(kAttSplits,((int)pos+t+1+63)/64);
        const size_t off=(size_t)t*n_head*kAttSplits*258;
        pm+=off;pl+=off;pacc+=off;out+=(size_t)t*n_head*256;
    }
    __shared__ float w[64];
    __shared__ float inv_l;
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, pm[h * n_splits + s]);
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ms = pm[h * n_splits + s];
            const float ws = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(ms - mx);
            w[s] = ws;
            L += ws * pl[h * n_splits + s];
        }
        inv_l = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    if (d < dim) {
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s)
            sum += w[s] * pacc[((size_t) h * n_splits + s) * (size_t) dim + d];
        out[(size_t) h * dim + d] = sum * inv_l;
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Expensive split weights are independent. Compute all of them in one warp,
// but retain the scalar FMA order in both the normalizer and final sum.
// Caller guarantees 1 <= n_splits <= 32, and launches 256 threads per head.
template<bool BATCH_ROWS=false>
__global__ void attend_split_combine_warp_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                                  const float* __restrict__ pacc, int n_splits,
                                                  float* __restrict__ out,int n_head=0,long long pos=0) {
    const int h = (int) blockIdx.x, d = (int) threadIdx.x;
    if constexpr(BATCH_ROWS) {
        const int t=(int)blockIdx.y;
        n_splits=min(kAttSplits,((int)pos+t+1+63)/64);
        const size_t off=(size_t)t*n_head*kAttSplits*258;
        pm+=off;pl+=off;pacc+=off;out+=(size_t)t*n_head*256;
    }
    __shared__ float weight[kWarp], split_l[kWarp], inv_l;
    if (d < kWarp) {
        const int base = h * n_splits;
        const float ms = d < n_splits ? pm[base + d] : -INFINITY;
        const float mx = warp_max(ms);
        if (d < n_splits) {
            weight[d] = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(ms - mx);
            split_l[d] = pl[base + d];
        }
        __syncwarp();
        if (d == 0) {
            float L = 0.0f;
            for (int s = 0; s < n_splits; ++s) L += weight[s] * split_l[s];
            inv_l = L > 0.0f ? 1.0f / L : 0.0f;
        }
    }
    __syncthreads();
    float sum = 0.0f;
    for (int s = 0; s < n_splits; ++s)
        sum += weight[s] * pacc[((size_t) h * n_splits + s) * 256u + d];
    out[(size_t) h * 256u + d] = sum * inv_l;
}
#endif

constexpr int kIdxTile = 32;

// One warp computes the combined 4-head score of keys from a shared 32-key tile: 4 groups of 8 lanes hold the four
// heads, each lane 16 of the 128 values, so all 32 lanes are busy (the generic kernel leaves 28 of 32 lanes idle).
__device__ __forceinline__ float idx4_key_dot(const float* __restrict__ q, float wh, const float4* __restrict__ key,
                                              int sub) {
    float d = 0.0f;
    const float4 a0 = key[0], a1 = key[1], a2 = key[2], a3 = key[3];
    d = q[0] * a0.x;  d += q[1] * a0.y;  d += q[2] * a0.z;  d += q[3] * a0.w;
    d += q[4] * a1.x; d += q[5] * a1.y; d += q[6] * a1.z; d += q[7] * a1.w;
    d += q[8] * a2.x; d += q[9] * a2.y; d += q[10] * a2.z; d += q[11] * a2.w;
    d += q[12] * a3.x; d += q[13] * a3.y; d += q[14] * a3.z; d += q[15] * a3.w;
    d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
    float v = sub == 0 ? fmaxf(d, 0.0f) * wh : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void idx4_load_tile(float4* __restrict__ tile, const uint16_t* __restrict__ keys, int p0,
                                               int cnt, int tid, int stride) {
    const uint2* k2 = reinterpret_cast<const uint2*>(keys);
    for (int i = tid; i < cnt * 32; i += stride) {
        const uint2 v = k2[(size_t) p0 * 32 + (size_t) i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        tile[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void idx_score4_prompt_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score,
                                         int score_stride, int rows, long long pos, float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;
    const int tok = (int) blockIdx.y * warps + warp;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int max_end = (int) (pos + rows);
    const int n = max_end - p0;
    if (n <= 0) return;
    const int cnt = n < kIdxTile ? n : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    if (tok >= rows) return;
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + ((size_t) tok * 4 + (size_t) grp) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[(size_t) tok * 4 + (size_t) grp] * wscale;
    const int n_pool = (int) (pos + tok + 1) - p0;
    if (n_pool <= 0) return;
    float* out = score + (size_t) tok * (size_t) score_stride + p0;
    int j = 0;
    const int lim = n_pool < cnt ? n_pool : cnt;
    for (; j + 1 < lim; j += 2) {
        const float4* k0 = tile + j * 32 + sub * 4;
        const float4* k1 = tile + (j + 1) * 32 + sub * 4;
        const float s0 = idx4_key_dot(qr, wh, k0, sub);
        const float s1 = idx4_key_dot(qr, wh, k1, sub);
        if (lane == 0) {
            out[j] = s0;
            out[j + 1] = s1;
        }
    }
    if (j < lim) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) out[j] = s;
    }
}

__global__ void idx_score4_decode_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score, long long pos,
                                         float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int remaining = (int) (pos + 1) - p0;
    if (remaining <= 0) return;
    const int cnt = remaining < kIdxTile ? remaining : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + (size_t) grp * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[grp] * wscale;
    for (int j = warp; j < cnt; j += 8) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) score[p0 + j] = s;
    }
}

__global__ void idx_score_f16_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                     const uint16_t* __restrict__ keys, float* __restrict__ score, int score_stride,
                                     int dim, int n_head, long long pos, int rows, float wscale) {
    const int tok = (int) blockIdx.y;
    const int p = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tok >= rows) return;
    const int n_pool = (int) (pos + tok + 1);
    if (p >= n_pool) return;
    const __half* kp = reinterpret_cast<const __half*>(keys + (size_t) p * (size_t) dim);
    float s = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float* qr = q + ((size_t) tok * n_head + (size_t) h) * (size_t) dim;
        float d = 0.0f;
        for (int j = 0; j < dim; j += 8) {
            float kf[8];
            load_half8(kp + j, kf);
#pragma unroll
            for (int u = 0; u < 8 && j + u < dim; ++u) d += qr[j + u] * kf[u];
        }
        s += fmaxf(d, 0.0f) * w[(size_t) tok * n_head + (size_t) h] * wscale;
    }
    score[(size_t) tok * (size_t) score_stride + (size_t) p] = s;
}

__global__ void i8_quantize_q8_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                     long long rows, int K, uint8_t* __restrict__ q, float* __restrict__ d) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (long long) ids[row] : row) * ld;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float v = src[(size_t) b * 32 + (size_t) lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

template <bool SplitBlocks>
__global__ void sqrelu_i8_quantize_q8_kernel(const float* __restrict__ x, long long rows, int K,
                                             uint8_t* __restrict__ q, float* __restrict__ d, float limit) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + row * (long long) K;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    // Every scale and its 32 int8 codes are owned by one warp; disjoint
    // z slices are independent. Same shuffle tree, activation and rounding as baseline.
    const int first = SplitBlocks ? int(blockIdx.z) * nw + warp : warp;
    const int step = SplitBlocks ? int(gridDim.z) * nw : nw;
    for (int b = first; b < nb; b += step) {
        const float xi = src[(size_t) b * 32 + (size_t) lane];
        const float t = tanhf(xi / limit);
        const float z = t > 0.0f ? t * limit : 0.0f;
        const float v = z * z;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void gqa_reduce_kernel(const float* __restrict__ delta, const int32_t* __restrict__ tok_off,
                                  const int32_t* __restrict__ idx, const float* __restrict__ w, int n_tokens,
                                  int latent, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int b = tok_off[t], e = tok_off[t + 1];
    if (b >= e) return;
    for (int d = (int) threadIdx.x; d < latent; d += (int) blockDim.x) {
        float s = 0.0f;
        for (int i = b; i < e; ++i) s += w[i] * delta[(size_t) idx[i] * (size_t) latent + (size_t) d];
        out[(size_t) t * (size_t) latent + (size_t) d] += s;
    }
}


// Exact logical boundaries under a smaller physical stage: carry the same
// per-token FP32 accumulator, not a sum of rounded physical-chunk subtotals.
// Preserve the baseline no-write for tokens absent from every piece.
__global__ void gqa_reduce_piece_kernel(const float* delta,const int32_t* tok_off,const int32_t* idx,
        const float* w,int n,int latent,float* out,float* subtotal,int32_t* seen,bool continues,bool finishes) {
    const int t=(int)blockIdx.x;
    if(t>=n)return;
    const int b=tok_off[t],e=tok_off[t+1];
    __shared__ int active;
    if(threadIdx.x==0){active=(b<e)||(continues && seen[t]);seen[t]=active;}
    __syncthreads();
    for(int d=(int)threadIdx.x;d<latent;d+=(int)blockDim.x){
        const size_t ix=(size_t)t*(size_t)latent+(size_t)d;
        float s=continues ? subtotal[ix] : 0.0f;
        for(int i=b;i<e;++i)s+=w[i]*delta[(size_t)idx[i]*(size_t)latent+(size_t)d];
        if(!finishes)subtotal[ix]=s;
        else if(active)out[ix]+=s;
    }
}

// ---- decode fusions -------------------------------------------------------
__global__ void gdp_conv3_silu_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                      const float* __restrict__ vx, float* __restrict__ qs,
                                      float* __restrict__ ks, float* __restrict__ vs,
                                      const float* __restrict__ qw, const float* __restrict__ kw,
                                      const float* __restrict__ vw, float* __restrict__ qo,
                                      float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const float *x, *w;
    float *st, *out;
    int ch;
    if (c < qch) {
        ch = c;
        x = qx + c;
        st = qs + (size_t) c * 3;
        w = qw + (size_t) c * 4;
        out = qo + c;
    } else if (c < qch + kch) {
        ch = c - qch;
        x = kx + ch;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko + ch;
    } else if (c < qch + kch + vch) {
        ch = c - qch - kch;
        x = vx + ch;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo + ch;
    } else {
        return;
    }
    (void) ch;
    const float s0 = st[0], s1 = st[1], s2 = st[2], v = *x;
    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + v * w[3];
    st[0] = s1;
    st[1] = s2;
    st[2] = v;
    *out = y * (1.0f / (1.0f + expf(-y)));
}

__global__ void l2_norm_qk_kernel(float* __restrict__ q, float* __restrict__ k, int q_rows, int width, float eps,
                                  float q_scale, float k_scale) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_q = row < q_rows;
    float* p = is_q ? q + (size_t) row * width : k + (size_t) (row - q_rows) * width;
    const float extra_scale = is_q ? q_scale : k_scale;
    float v = 0.0f;
    for (int i = tid; i < width; i += (int) blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += (int) blockDim.x) p[i] *= scale;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// GDP channel layout: H Q groups, 3H K groups, 3H V groups; width 128.
// Only tile zero reads initial history (first 3 rows). Remaining CTAs read
// exclusively the immutable input, so committing history in tile zero is race-free.
// No temporary Q/K raw result in VRAM, and no separate state write or norm launch.
__global__ void __launch_bounds__(128)
gdp_conv3_norm_fused_kernel(const float* __restrict__ q, const float* __restrict__ k,
                            const float* __restrict__ v, float* __restrict__ state,
                            const float* __restrict__ weights, float* __restrict__ qo,
                            float* __restrict__ ko, float* __restrict__ vo,
                            int rows, int heads, float eps, float q_scale) {
    constexpr int width=128;
    const int group=(int)blockIdx.x, tile=(int)blockIdx.y, lane=(int)threadIdx.x;
    const bool is_q=group<heads, is_k=group>=heads && group<4*heads;
    const int local=is_q?group:(is_k?group-heads:group-4*heads);
    const int channels=(is_q?heads:3*heads)*width;
    const size_t c=(size_t)local*width+lane, gc=(size_t)group*width+lane;
    const float* in=(is_q?q:(is_k?k:v))+c;
    float* out=(is_q?qo:(is_k?ko:vo))+c;
    float* h=state+3*gc;
    const float4 wt=*reinterpret_cast<const float4*>(weights+4*gc);
    const bool initial=tile==0;
    const int first=initial?0:tile+2, end=initial?min(3,rows):first+1;
    float a=initial?h[0]:in[(size_t)(first-3)*channels];
    float b=initial?h[1]:in[(size_t)(first-2)*channels];
    float d=initial?h[2]:in[(size_t)(first-1)*channels];
    __shared__ float part[kWarp];
    for(int t=first;t<end;++t) {
        const float u=in[(size_t)t*channels];
        const float y=a*wt.x+b*wt.y+d*wt.z+u*wt.w;
        a=b;b=d;d=u;
        float z=y*(1.0f/(1.0f+expf(-y)));
        if(is_q||is_k) {
            // Keep the 128-thread baseline reduction: XOR within each warp,
            // then ordered partial sum over the four warps, not a new precision mode.
            float ss=0.0f;ss+=z*z;
            const float norm=(is_q?q_scale:1.0f)/sqrtf(block_sum_n(ss,part)+eps);
            z*=norm;
        }
        out[(size_t)t*channels]=z;
    }
    if(initial) {
        // Every history-reading thread has consumed its own old data; later tiles
        // never read history. For rows<3, a/b/d still contain the old trailing taps.
        if(rows>3){a=in[(size_t)(rows-3)*channels];b=in[(size_t)(rows-2)*channels];d=in[(size_t)(rows-1)*channels];}
        h[0]=a;h[1]=b;h[2]=d;
    }
}
#endif

__global__ void gdp_gate_norm_q8_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                        const float* __restrict__ norm_w, float* __restrict__ y,
                                        void* __restrict__ y_q8, int rows, int heads, int v_dim, float eps) {
    const int row = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    extern __shared__ float sh_g[];   // v_dim values of this head, for the Q8_1 image
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        const float val = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
        y[base + (size_t) i] = val;
        sh_g[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = v_dim / 32;
    for (int b = warp; b < nb; b += nw) {
        const float val = sh_g[b * 32 + lane];
        // q81_store expects the global index of the 32-value block in the output vector
        const int idx = (row * heads + h) * v_dim + b * 32 + lane;
        q81_store(val, idx, y_q8);
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Narrow decode heads: each lane owns at most two values. Keep its gated
// activations in registers through the original 128-thread RMS reduction.
// The Q8_1 block already belongs to that same warp, so no shared transpose
// or second CTA barrier is needed. v_dim is a multiple of 32 and <= 256.
__global__ void gdp_gate_norm_q8_narrow_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                               const float* __restrict__ norm_w, float* __restrict__ y,
                                               void* __restrict__ y_q8, int heads, int v_dim, float eps) {
    const int row = (int) blockIdx.x, h = (int) blockIdx.y, tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + h) * (size_t) v_dim;
    float a[2] = {}, ss = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int i = tid + t * 128;
        if (i < v_dim) {
            const float g = gate[base + i];
            a[t] = o[base + i] * (g / (1.0f + expf(-g)));
            ss += a[t] * a[t];
        }
    }
    __shared__ float part[4];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int i = tid + t * 128;
        if (i < v_dim) {
            const float val = a[t] * inv * norm_w[(size_t) h * v_dim + i];
            y[base + i] = val;
            q81_store(val, (row * heads + h) * v_dim + i, y_q8);
        }
    }
}
#endif

__global__ void sqrelu_q8_kernel(const float* __restrict__ x, void* __restrict__ x_q8, int n, float limit) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    const float t = tanhf(xi / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    q81_store(z * z, i, x_q8);
}

// CUDA-only scalar MXFP4 routed up projection + the existing Q8_1 epilogue.
// This TU deliberately does NOT use --use_fast_math (same as sqrelu_q8_kernel).
// The previous GEMV TU does: explicitly reproduce its FTZ dot/reduction
// boundaries, then use the exact same tanhf/q81_store here. No W/A codec change.
#if defined(__CUDACC__) && !defined(__HIPCC__)
constexpr int kMxUpK=768, kMxUpN=4096, kMxUpBlocks=kMxUpK/32;
constexpr int kMxUpRowsPerWarp=4;
struct MxDecodeUpSlots { const uint8_t* w[32]; };
__device__ __forceinline__ float mx_up_ftz_mul(float a,float b) {
    float r; asm("mul.rn.ftz.f32 %0,%1,%2;" : "=f"(r):"f"(a),"f"(b)); return r;
}
__device__ __forceinline__ float mx_up_ftz_add(float a,float b) {
    float r; asm("add.rn.ftz.f32 %0,%1,%2;" : "=f"(r):"f"(a),"f"(b)); return r;
}
__device__ __forceinline__ float mx_up_ftz_fma0(float a,float b) {
    float r; asm("fma.rn.ftz.f32 %0,%1,%2,%3;" : "=f"(r):"f"(a),"f"(b),"f"(0.0f)); return r;
}
// Byte layout from the same internal MXFP4 codebook as native_mmvq.cu.
__device__ __forceinline__ int2 mx_up_codebook(uint32_t q4) {
    uint32_t v[2];
    const uint32_t sel=0x32103210u | ((q4&0x88888888u)>>1);
#pragma unroll
    for(int i=0;i<2;++i) {
        const uint32_t c=q4>>(16*i);
        const uint32_t l=__byte_perm(0x03020100u,0x0C080604u,c);
        const uint32_t h=__byte_perm(0xFDFEFF00u,0xF4F8FAFCu,c);
        v[i]=__byte_perm(l,h,sel>>(16*i));
    }
    return make_int2(__byte_perm(v[0],v[1],0x6420),__byte_perm(v[0],v[1],0x7531));
}
struct MxUpFragments { int4 q; float d; };
__device__ __forceinline__ MxUpFragments mx_up_input(const Q81BlockM* x,int ib,int iqs) {
    const int* q=reinterpret_cast<const int*>(x[ib].qs)+iqs;
    return {make_int4(q[0],q[4],q[1],q[5]),__low2float(x[ib].ds)};
}
__device__ __forceinline__ float mx_up_partial(const uint8_t* w,int iqs,const MxUpFragments& x) {
    const uintptr_t p=reinterpret_cast<uintptr_t>(w+1+4*iqs);
    const auto* a=reinterpret_cast<const uint32_t*>(p&~uintptr_t(3));
    const unsigned sh=unsigned(p&3)*8u;
    // Aligned row base and 408-byte stride imply these reads stay inside
    // the row, including its last block. Never read a third word if aligned.
    const uint32_t lo=a[0],mid=a[1],hi=a[sh?2:1];
    const int2 c0=mx_up_codebook(__funnelshift_r(lo,mid,sh)),c1=mx_up_codebook(__funnelshift_r(mid,hi,sh));
    int d=STRATA_DP4A(c0.x,x.q.x,0);
    d=STRATA_DP4A(c0.y,x.q.y,d); d=STRATA_DP4A(c1.x,x.q.z,d); d=STRATA_DP4A(c1.y,x.q.w,d);
    const float e=__uint_as_float(w[0]==0?0x00400000u:uint32_t(w[0])<<23);
    const float dw=mx_up_ftz_mul(e,0.5f);
    return mx_up_ftz_fma0(mx_up_ftz_mul(dw,x.d),float(d));
}
__global__ void __launch_bounds__(256) mx_decode_fused_up_kernel(MxDecodeUpSlots slots,const Q81BlockM* __restrict__ x,
                                                                Q81BlockM* __restrict__ q) {
    __shared__ float tile[32];
    const int lane=int(threadIdx.x)&31, warp=int(threadIdx.x)>>5;
    const int row0=int(blockIdx.x)*32+warp*kMxUpRowsPerWarp;
    const int ib=lane>>1, iqs=2*(lane&1);
    const uint8_t* base=slots.w[blockIdx.y]+size_t(row0)*size_t(kMxUpBlocks*17);
    // All four output rows have the same input fragments. Fetch once (the
    // original GEMV loads these from global for every row and logical warp).
    const MxUpFragments x0=mx_up_input(x,ib,iqs);
    MxUpFragments x1{};
    if(lane<16)x1=mx_up_input(x,16+ib,iqs);
#pragma unroll
    for(int r=0;r<kMxUpRowsPerWarp;++r) {
        const uint8_t* w=base+size_t(r)*size_t(kMxUpBlocks*17);
        float a=mx_up_partial(w+17*ib,iqs,x0);
        const float b=lane<16?mx_up_partial(w+17*(16+ib),iqs,x1):0.0f;
        // Match native MMVQ's logical warps 0,1,2,3 in order; 2 and 3
        // have no K block for this exact 24-block geometry.
        a=mx_up_ftz_add(a,b);a=mx_up_ftz_add(a,0.0f);a=mx_up_ftz_add(a,0.0f);
#pragma unroll
        for(int o=16;o>0;o>>=1)a=mx_up_ftz_add(a,__shfl_xor_sync(0xffffffffu,a,o));
        if(lane==0)tile[warp*kMxUpRowsPerWarp+r]=a;
    }
    __syncthreads();
    if(warp==0) {
        // Exact previous sqrelu_q8_kernel math + quantization in the same TU;
        // 32 contiguous outputs in each Q81 block; no intermediate FP32 write/read.
        const float t=tanhf(tile[lane]/16.0f), z=t>0.0f?t*16.0f:0.0f;
        q81_store(z*z,int(blockIdx.y)*kMxUpN+int(blockIdx.x)*32+lane,q);
    }
}
#endif

struct DecodeMoeWeights {
    float w[16];
};

__global__ void decode_moe_combine_norm_f32_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                   const float* __restrict__ cpu_out,
                                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                                   int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) out[d] = sh_x[d] * scale * norm_w[d];
}

__global__ void decode_moe_combine_norm_q8_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                  const float* __restrict__ cpu_out,
                                                  const float* __restrict__ norm_w, void* __restrict__ out_q8,
                                                  int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) sh_x[d] = sh_x[d] * scale * norm_w[d];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = latent / 32;
    for (int b = warp; b < nb; b += nw) {
        const int i = b * 32 + lane;
        q81_store(sh_x[i], i, out_q8);
    }
}

__global__ void store_f16_3_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ ik, uint16_t* __restrict__ kc,
                                   uint16_t* __restrict__ vc, uint16_t* __restrict__ ic, int kv_dim, int idx_dim,
                                   long long pos) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int n0 = kv_dim, n1 = 2 * kv_dim, n2 = 2 * kv_dim + idx_dim;
    if (i < n0) kc[(size_t) pos * kv_dim + i] = __half_as_ushort(__float2half(k[i]));
    else if (i < n1) vc[(size_t) pos * kv_dim + (i - n0)] = __half_as_ushort(__float2half(v[i - n0]));
    else if (i < n2) ic[(size_t) pos * idx_dim + (i - n1)] = __half_as_ushort(__float2half(ik[i - n1]));
}

__global__ void layer_norm_q8_decode_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, float* __restrict__ y, void* __restrict__ y_q8,
                                            int n, float eps) {
    __shared__ float part[kWarp];
    extern __shared__ float sh_l[];
    const int tid = (int) threadIdx.x;
    float s = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) s += x[i];
    const float mean = block_sum_n(s, part) / (float) n;
    float v = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    const float scale = 1.0f / sqrtf(block_sum_n(v, part) / (float) n + eps);
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float val = (x[i] - mean) * scale * w[i] + b[i];
        y[i] = val;
        sh_l[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = n / 32;
    for (int blk = warp; blk < nb; blk += nw) {
        const int i = blk * 32 + lane;
        q81_store(sh_l[i], i, y_q8);
    }
}


struct DecQ80Block {
    __half d;
    int8_t qs[32];
};
struct DecQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(DecQ80Block) == 34 && sizeof(DecQ81Block) == 36, "Q8_0/Q8_1 block sizes");

__device__ __forceinline__ int load_i32_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    const uint32_t value = uint32_t(x[2 * i32]) | (uint32_t(x[2 * i32 + 1]) << 16);
    return (int)value;
#endif
}

__global__ void decode_router_latent_kernel(const float* __restrict__ gate_f32,
                                            const DecQ80Block* __restrict__ latent_q8,
                                            const float* __restrict__ shortcut,
                                            const DecQ81Block* __restrict__ shortcut_q8, float* __restrict__ out,
                                            int n_embd, int n_expert, int latent) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (row < n_expert) {
        const float4* wr = reinterpret_cast<const float4*>(gate_f32 + (size_t) row * (size_t) n_embd);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut);
        const int nv = n_embd / 4;
        float acc = 0.0f;
        for (int i = tid; i < nv; i += (int) blockDim.x) {
            const float4 w = wr[i], x = x4[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
        __shared__ float part[32];
        acc = block_sum_n(acc, part);
        if (tid == 0) out[row] = acc;
    } else {
        const int lr = row - n_expert;
        const int nb = n_embd / 32;
        const DecQ80Block* wrow = latent_q8 + (size_t) lr * (size_t) nb;
        const int kqs = 2 * (tid & 3);
        const int kbx0 = tid >> 2;
        const int step = (int) blockDim.x / 4;
        float acc = 0.0f;
        for (int b = kbx0; b < nb; b += step) {
            const int w0 = load_i32_b2(wrow[b].qs, kqs);
            const int w1 = load_i32_b2(wrow[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(shortcut_q8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wrow[b].d) * __low2float(shortcut_q8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        __shared__ float wsum[8];
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) wsum[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const int nw = (int) (blockDim.x >> 5);
            float s = 0.0f;
            for (int i = 0; i < nw; ++i) s += wsum[i];
            out[row] = s;
        }
    }
}

__global__ void decode_moe_combine_latent_hc3_kernel(
    const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc, const float* __restrict__ cpu_out,
    const float* __restrict__ norm_w, const DecQ80Block* __restrict__ latent_w, float* __restrict__ r,
    const float* __restrict__ fo, const float* __restrict__ mix, const float* __restrict__ wmix, int n_embd,
    int latent, float eps) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += nthreads) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sx[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float sc = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += nthreads) sx[d] = sx[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float u = fo[row] + acc * 1.0f;
            float* p = r + (size_t) row;
            const float r0v = p[0], r1v = p[n_embd], r2v = p[2 * n_embd];
            p[0] = mix[0] * r0v + mix[1] * r1v + mix[2] * r2v + wmix[0] * u;
            p[n_embd] = mix[3] * r0v + mix[4] * r1v + mix[5] * r2v + wmix[1] * u;
            p[2 * n_embd] = mix[6] * r0v + mix[7] * r1v + mix[8] * r2v + wmix[2] * u;
        }
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Identical latent-up DP4A and wide residual update, but consumes a single materialized
// normalized Q8_1 vector instead of recomputing it in each of 64 CTAs.
__global__ void __launch_bounds__(256)
decode_moe_latent_hc3_q81_kernel(const DecQ81Block* __restrict__ xq,
    const DecQ80Block* __restrict__ latent_w,float* __restrict__ r,const float* __restrict__ fo,
    const float* __restrict__ mix,const float* __restrict__ wmix,int n_embd,int latent) {
    const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31, nw=(int)blockDim.x>>5;
    const int nbk=latent/32, rpb=(n_embd+(int)gridDim.x-1)/(int)gridDim.x;
    const int first=(int)blockIdx.x*rpb,last=min(n_embd,first+rpb);
    const int sub=2*(lane&3), b0=lane>>2;
    for(int row=first+warp;row<last;row+=nw){
        const DecQ80Block* wr=latent_w+(size_t)row*nbk;
        float acc=0.0f;
        for(int b=b0;b<nbk;b+=8){
            const int w0=load_i32_b2(wr[b].qs,sub), w1=load_i32_b2(wr[b].qs,sub+1);
            const int* xi=reinterpret_cast<const int*>(xq[b].qs);
            int dot=STRATA_DP4A(w0,xi[sub],0);
            dot=STRATA_DP4A(w1,xi[sub+1],dot);
            acc+=__half2float(wr[b].d)*__low2float(xq[b].ds)*(float)dot;
        }
        acc=warp_sum(acc);
        if(lane==0){
            const float u=fo[row]+acc*1.0f;
            float* p=r+(size_t)row;
            const float a=p[0],b=p[n_embd],c=p[2*n_embd];
            p[0]=mix[0]*a+mix[1]*b+mix[2]*c+wmix[0]*u;
            p[n_embd]=mix[3]*a+mix[4]*b+mix[5]*c+wmix[1]*u;
            p[2*n_embd]=mix[6]*a+mix[7]*b+mix[8]*c+wmix[2]*u;
        }
    }
}
#endif

}  // namespace

void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0) return;
    gdp_conv3_silu_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels);
    check_launch("gdp_conv3_silu_decode");
}

void l2_norm_qk_decode(float* q, float* k, int q_rows, int k_rows, int width, float eps, float q_scale, float k_scale,
                       void* stream) {
    if (q_rows + k_rows <= 0) return;
    l2_norm_qk_kernel<<<q_rows + k_rows, 128, 0, (cudaStream_t) stream>>>(q, k, q_rows, width, eps, q_scale, k_scale);
    check_launch("l2_norm_qk_decode");
}

bool gdp_try_conv3_norm(const float* q,const float* k,const float* v,float* state,
                         const float* weights,float* qc,float* kc,float* vc,
                         int rows,int heads,int dim,int vdim,int rank,float eps,float q_scale,void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if(rows>=1 && rows<=256 && heads>=1 && heads<=64 && dim==128 && vdim==128 && rank==3 &&
        eps==1e-6f && q_scale==1.0f/std::sqrt(128.0f) &&
        q && k && v && state && weights && qc && kc && vc &&
        (reinterpret_cast<uintptr_t>(weights)&15u)==0 &&
        hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::conv,rows,heads,128,0},false)) {
        const dim3 grid((unsigned)(7*heads),(unsigned)std::max(1,rows-2));
        gdp_conv3_norm_fused_kernel<<<grid,128,0,(cudaStream_t)stream>>>(
            q,k,v,state,weights,qc,kc,vc,rows,heads,eps,q_scale);
        check_launch("gdp_conv3_norm_fused");
        return true;
    }
#else
    (void)q;(void)k;(void)v;(void)state;(void)weights;(void)qc;(void)kc;(void)vc;
    (void)rows;(void)heads;(void)dim;(void)vdim;(void)rank;(void)eps;(void)q_scale;(void)stream;
#endif
    return false;
}

void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows,
                      int heads, int v_dim, float eps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (rows == 1 && v_dim > 0 && v_dim <= 256 && (v_dim % 32) == 0 &&
        hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::gate, rows, heads, v_dim, 0}, use_decode_v2())) {
        gdp_gate_norm_q8_narrow_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            o, gate, ssm_norm, y, y_q8, heads, v_dim, eps);
        check_launch("gdp_gate_norm_q8 narrow");
        return;
    }
#endif
    gdp_gate_norm_q8_kernel<<<grid, 128, (size_t) v_dim * sizeof(float), (cudaStream_t) stream>>>(
        o, gate, ssm_norm, y, y_q8, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm_q8");
}

void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_q8_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, x_q8, n, limit);
    check_launch("sqrelu_q8_1");
}

bool mxfp4_decode_fused_up(const void* const* matrices,int count,const void* x,void* out,void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if(!matrices || count<1 || count>32 || !x || !out || !stream ||
       (reinterpret_cast<uintptr_t>(x)&3u) || (reinterpret_cast<uintptr_t>(out)&3u))return false;
    MxDecodeUpSlots slots{};
    for(int j=0;j<count;++j) {
        if(!matrices[j] || (reinterpret_cast<uintptr_t>(matrices[j])&3u))return false;
        slots.w[j]=static_cast<const uint8_t*>(matrices[j]);
    }
    // Caller also checks exact model and eager mode. Verify the current CUDA
    // device, not the ordinal cached for another thread/replica.
    int dev=-1;
    if(cudaGetDevice(&dev)!=cudaSuccess || dev<0 || dev>=64)return false;
    static thread_local unsigned char supported[64]{};
    if(!supported[dev]) {
        int major=0,minor=0;
        if(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)!=cudaSuccess ||
           cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev)!=cudaSuccess)return false;
        supported[dev]=(major==12&&minor==0)?1:2;
    }
    if(supported[dev]!=1)return false;
    mx_decode_fused_up_kernel<<<dim3(kMxUpN/32,unsigned(count)),256,0,static_cast<cudaStream_t>(stream)>>>(slots,
        static_cast<const Q81BlockM*>(x),static_cast<Q81BlockM*>(out));
    check_launch("mxfp4_decode_fused_up");
    return true;
#else
    (void)matrices;(void)count;(void)x;(void)out;(void)stream;
    return false;
#endif
}

void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc < 0 || nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm_q8: invalid expert count");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_q8_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out_q8, latent, eps);
    check_launch("decode_moe_combine_norm_q8");
}

void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                             const float* norm_w, float* out, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc < 0 || nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm: invalid expert count");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_f32_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out, latent, eps);
    check_launch("decode_moe_combine_norm");
}

bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo,
                                   const float* mix, const float* wmix, void* q8_scratch, int n_embd, int latent,
                                   float eps, void* stream) {
    (void) q8_scratch;
    if (n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0 || nc < 0 || nc > 16)
        return false;
    if (!gpu_out || !weights || !norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    DecodeMoeWeights w{};
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    const int blocks = std::min(64, std::max(1, n_embd / 32));
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if(q8_scratch && nc>=0 && n_embd==3072 && latent==768 &&
        (reinterpret_cast<uintptr_t>(q8_scratch)&3u)==0 &&
        hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::moe,1,nc,latent,cpu_out?1:0},false)){
        const cudaStream_t cs=(cudaStream_t)stream;
        decode_moe_combine_norm_q8_kernel<<<1,256,(size_t)latent*sizeof(float),cs>>>(
            gpu_out,w,nc,cpu_out,norm_w,q8_scratch,latent,eps);
        check_launch("decode_moe_combine_norm shared");
        decode_moe_latent_hc3_q81_kernel<<<blocks,256,0,cs>>>(
            (const DecQ81Block*)q8_scratch,(const DecQ80Block*)latent_up_w,r,fo,mix,wmix,n_embd,latent);
        check_launch("decode_moe_latent_hc3_q81");
        return true;
    }
#endif
    decode_moe_combine_latent_hc3_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, (const DecQ80Block*) latent_up_w, r, fo, mix, wmix, n_embd, latent, eps);
    check_launch("decode_moe_combine_latent_hc3");
    return true;
}

bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut,
                          const void* shortcut_q8, float* out, int n_embd, int n_expert, int latent, void* stream) {
    if (!gate_f32 || !latent_q8 || !shortcut || !shortcut_q8 || !out || n_embd <= 0 || (n_embd % 32) != 0 ||
        n_expert <= 0 || latent <= 0 ||
        ((uintptr_t)gate_f32 & 15u) || ((uintptr_t)shortcut & 15u) ||
        ((uintptr_t)latent_q8 & 1u) || ((uintptr_t)shortcut_q8 & 3u))
        return false;
    const int blocks = n_expert + latent;
    decode_router_latent_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        (const float*) gate_f32, (const DecQ80Block*) latent_q8, shortcut, (const DecQ81Block*) shortcut_q8, out,
        n_embd, n_expert, latent);
    check_launch("decode_router_latent");
    return true;
}

void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream) {
    const int total = 2 * kv_dim + idx_dim;
    if (total <= 0) return;
    store_f16_3_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(k, v, idx_k, k_cache, v_cache,
                                                                              idx_keys, kv_dim, idx_dim,
                                                                              (long long) pos);
    check_launch("store_f16_3_decode");
}

void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream) {
    if (n <= 0) return;
    layer_norm_q8_decode_kernel<<<1, 128, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(x, w, b, y, y_q8, n, eps);
    check_launch("layer_norm_q8_decode");
}

void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream,
                  void* xq_short) {
    if (rows <= 0) return;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    const bool dual = shortcut && wm;
    const int io_mode = (dual ? 1 : 0) | (attn_norm ? 2 : 0) | (dual && moe_norm ? 4 : 0) |
                        (xq ? 8 : 0) | (dual && xq_short ? 16 : 0);
    if (n_embd == 3072 && hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::pre, rows, 0, n_embd, io_mode}, use_hc3_regs())) {
        if (shortcut && wm)
            hc3_pre_regs_kernel<true><<<rows, 1024, 0, (cudaStream_t) stream>>>(
                r, wa, attn_norm, wm, moe_norm, xn, shortcut, xq, xq_short, eps);
        else
            hc3_pre_regs_kernel<false><<<rows, 1024, 0, (cudaStream_t) stream>>>(
                r, wa, attn_norm, nullptr, nullptr, xn, nullptr, xq, nullptr, eps);
        check_launch("hc3_pre_norm register path");
        return;
    }
#endif
    const int threads = sum_threads_n(n_embd);
    if (shortcut && wm) {
        hc3_pre_norm_kernel<true><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, wm, moe_norm, xn,
                                                                              shortcut, xq, xq_short, n_embd, rows,
                                                                              eps);
    } else {
        hc3_pre_norm_kernel<false><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, nullptr, nullptr,
                                                                               xn, nullptr, xq, nullptr, n_embd, rows,
                                                                               eps);
    }
    check_launch("hc3_pre_norm");
}

void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (n_embd == 3072 && hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::ffn, rows, 0, n_embd,
                                            (ffn_norm ? 1 : 0) | (xq ? 2 : 0)}, use_hc3_regs())) {
        hc3_write_ffn_regs_kernel<<<rows, 1024, 0, (cudaStream_t) stream>>>(
            r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, eps);
        check_launch("hc3_write_ffn_norm register path");
        return;
    }
#endif
    hc3_write_ffn_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(
        r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, n_embd, rows, eps);
    check_launch("hc3_write_ffn_norm");
}

void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream) {
    if (rows <= 0) return;
    hc3_head_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(r, w_head_read, out_norm, h,
                                                                                   n_embd, rows, eps);
    check_launch("hc3_head_norm");
}

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_sum_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, w, cur, n_embd, rows);
    check_launch("hc3_sum");
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, mix, w, update, extra, n_embd, rows);
    check_launch("hc3_write");
}

void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_clamp_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n, limit);
    check_launch("sqrelu_clamp");
}

void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream) {
    if (rows <= 0) return;
    l2_norm_rows_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(x, width, eps, extra_scale);
    check_launch("l2_norm_rows");
}

void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream,
                    float* snap, size_t snap_stride, unsigned snaps, bool force_generic) {
    (void) eps;
    (void) force_generic; // HIP builds have only the generic arm
    if (rows <= 0 || heads <= 0 || dim <= 0 || v_dim <= 0 || r <= 0) return;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    static const bool stage3 = [] {
        const char* v = std::getenv("STRATA_NEMO_CUDA_GDP_STAGE3");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    const int snap_key=(!snap || !snaps) ? 0 :
        (rows>0 && rows<=8 && snaps<(1u<<rows) && snap_stride<=20000000u ? (int)snaps : -1);
    const int stride_key=snap_key>0?(int)snap_stride:0;
    if (!force_generic && rows > 0 && heads > 0 && heads <= 65535 && dim == 128 && r == 3 &&
        v_dim > 0 && v_dim % 16 == 0 && (!snap || rows <= 32) &&
        hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::recur, rows, heads, v_dim, snap_key,stride_key,0}, stage3)) {
        const dim3 grid((unsigned) v_dim / 16, (unsigned) heads);
        gdp_recurrence_stage3_128_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
            q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, v_dim,
            snap, snap_stride, snaps);
        check_launch("gdp_recurrence stage3");
        return;
    }
#endif
    const int nw = 8;
    const int cols_per_head = (v_dim + nw * 2 - 1) / (nw * 2);
    const unsigned blocks = (unsigned) (heads * cols_per_head);
    const size_t sh = (size_t) 2 * (size_t) dim * sizeof(float);
    const bool partial = (v_dim % 16) != 0;
#define NEMO_GDP_REC(P) \
    do { \
        if(partial) gdp_recurrence_kernel<P,true><<<blocks,256,sh,(cudaStream_t)stream>>>(q_norm,k_norm,v_conv,alpha,beta,dt_bias,ssm_a,state,out,rows,heads,dim,v_dim,r,snap,snap_stride,snaps); \
        else gdp_recurrence_kernel<P,false><<<blocks,256,sh,(cudaStream_t)stream>>>(q_norm,k_norm,v_conv,alpha,beta,dt_bias,ssm_a,state,out,rows,heads,dim,v_dim,r,snap,snap_stride,snaps); \
    } while(0)
    if(dim==32) { NEMO_GDP_REC(1); }
    else if(dim==64) { NEMO_GDP_REC(2); }
    else if(dim==128) { NEMO_GDP_REC(4); }
    else if(dim==256) { NEMO_GDP_REC(8); }
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
#undef NEMO_GDP_REC
    check_launch("gdp_recurrence");
}

bool gdp_recurrence_prefill_prepared(const float* q_norm,const float* k_norm,const float* v_conv,
                                    float* alpha,float* beta,const float* dt_bias,const float* ssm_a,
                                    float* state,float* out,int rows,int heads,int dim,int v_dim,int r,void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    // Admission must finish before the in-place transformation. This entry
    // never accepts a caller's snapshots, guesses, or reusable gate inputs.
    if(!q_norm || !k_norm || !v_conv || !alpha || !beta || !dt_bias || !ssm_a || !state || !out ||
       rows<64 || rows>8192 || heads<=0 || heads>4096 || dim!=128 || r!=3 || v_dim<=0 || v_dim%16 || v_dim>8192)
        return false;
    static const bool stage3=[] { const char* v=std::getenv("STRATA_NEMO_CUDA_GDP_STAGE3");
        return v && v[0]=='1' && v[1]=='\0'; }();
    // Respect precisely the same proven recurrence-arm choice as the ordinary
    // no-snapshot call; this feature replaces only gate evaluation placement.
    const bool use_stage3=hyperstrata_internal::hks::pick(
        {hyperstrata_internal::hks::Op::recur,rows,heads,v_dim,0,0,0},stage3);
    const unsigned total=(unsigned)rows*(unsigned)heads;
    gdp_prepare_gates3_kernel<<<(total+255)/256,256,0,(cudaStream_t)stream>>>(alpha,beta,dt_bias,ssm_a,rows,heads);
    check_launch("GDP prefill prepare gates");
    if(use_stage3) {
        const dim3 grid((unsigned)v_dim/16,(unsigned)heads);
        gdp_recurrence_stage3_128_kernel<true><<<grid,256,0,(cudaStream_t)stream>>>(
            q_norm,k_norm,v_conv,alpha,beta,dt_bias,ssm_a,state,out,rows,heads,v_dim,nullptr,0,0);
    } else {
        const unsigned blocks=(unsigned)heads*(unsigned)(v_dim/16);
        const size_t sh=2u*128u*sizeof(float);
        gdp_recurrence_kernel<4,false,true><<<blocks,256,sh,(cudaStream_t)stream>>>(
            q_norm,k_norm,v_conv,alpha,beta,dt_bias,ssm_a,state,out,rows,heads,128,v_dim,3,nullptr,0,0);
    }
    // A CUDA launch error after gate preparation may not be replayed through
    // the unprepared path: those input buffers now contain prepared scalars.
    check_launch("GDP prefill prepared recurrence");
    return true;
#else
    (void)q_norm;(void)k_norm;(void)v_conv;(void)alpha;(void)beta;(void)dt_bias;(void)ssm_a;
    (void)state;(void)out;(void)rows;(void)heads;(void)dim;(void)v_dim;(void)r;(void)stream;
    return false;
#endif
}

void idx_score_f16(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const unsigned blocks = (unsigned) ((n_pool + 255) / 256);
    const dim3 grid(blocks, (unsigned) rows);
    idx_score_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, w, keys, score, score_stride, dim, n_head,
                                                                  (long long) pos, rows, wscale);
    check_launch("idx_score_f16");
}

void idx_score4(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (rows == 1) {
        const unsigned blocks = (unsigned) ((n_pool + kIdxTile - 1) / kIdxTile);
        idx_score4_decode_kernel<<<blocks, 256, 0, s>>>(q, w, keys, score, (long long) pos, wscale);
        check_launch("idx_score4 decode");
        return;
    }
    int warps = rows < 16 ? rows : 16;
    const dim3 grid((unsigned) ((n_pool + kIdxTile - 1) / kIdxTile), (unsigned) ((rows + warps - 1) / warps));
    idx_score4_prompt_kernel<<<grid, (unsigned) warps * 32, 0, s>>>(q, w, keys, score, score_stride, rows,
                                                                   (long long) pos, wscale);
    check_launch("idx_score4 prompt");
}

void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, ids, ld, rows, K, q, d);
    check_launch("i8_quantize_q8");
}

void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (K == 4096 && rows <= 384 && limit == 16.f &&
        hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::pack,rows,0,4096,0},false)) {
        const unsigned slices = hyperstrata_internal::hks::pack_slices(rows);
        sqrelu_i8_quantize_q8_kernel<true><<<dim3(gx, 1, slices), 256, 0, (cudaStream_t) stream>>>(x, rows, K, q, d, limit);
        check_launch("sqrelu_i8_quantize_q8 tiled");
        return;
    }
#endif
    sqrelu_i8_quantize_q8_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, K, q, d, limit);
    check_launch("sqrelu_i8_quantize_q8");
}

void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens,
                int latent, float* out, void* stream) {
    if (n_tokens <= 0) return;
    gqa_reduce_kernel<<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(delta, tok_off, idx, w, n_tokens,
                                                                             latent, out);
    check_launch("gqa_reduce");
}

void gqa_reduce_piece(const float* delta,const int32_t* tok_off,const int32_t* idx,const float* w,
        int n,int latent,float* out,float* subtotal,int32_t* seen,bool continues,bool finishes,void* stream) {
    if(n<=0)return;
    gqa_reduce_piece_kernel<<<(unsigned)n,256,0,(cudaStream_t)stream>>>(
        delta,tok_off,idx,w,n,latent,out,subtotal,seen,continues,finishes);
    check_launch("gqa_reduce_piece");
}

void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o, gate, ssm_norm, y, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm");
}

void attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            float* partial, void* stream) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("nemochonk attend: head_dim over 256");
    const cudaStream_t s = (cudaStream_t) stream;
    const long long at = (long long) pos;
    static const bool split_on = [] {
        const char* v = std::getenv("STRATA_NEMO_ATTN_SPLIT");
        return !(v && v[0] == '0');
    }();
    if (rows == 1 && head_dim == 256 && partial != nullptr && split_on) {
        const bool dense = dense_rows > 0;
        const int n_keys = dense ? (int) (pos + 1) : top_k;
        const int splits = std::max(1, std::min(kAttSplits, (n_keys + 63) / 64));
        const int per = (n_keys + splits - 1) / splits;
#if defined(__CUDACC__) && !defined(__HIPCC__)
        if (at>=0 && at<131072 && n_keys>0 && n_keys<=1024 && splits<=16 && scale==0.0625f &&
            hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::attn,1,n_head,256,dense?0:1,(int)at+1,dense?0:top_k},false)) {
            const size_t shmem=(size_t)splits*(256+3)*sizeof(float);
            attend_split_fused_cta_kernel<<<(unsigned)n_head,splits*kWarp,shmem,s>>>(
                q,k_cache,v_cache,sel,n_keys,dense?1:0,at,scale,splits,per,out);
            check_launch("attend fused CTA");
            return;
        }
#endif
        float* pm = partial;
        float* pl = pm + (size_t) n_head * splits;
        float* pacc = pl + (size_t) n_head * splits;
        dim3 grid((unsigned) splits, (unsigned) n_head);
        attend_split_kernel<false><<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, n_keys, dense ? 1 : 0, at, n_head, scale,
                                                   splits, per, pm, pl, pacc);
        check_launch("attend split");
#if defined(__CUDACC__) && !defined(__HIPCC__)
        if (use_decode_v2() && splits > 1 && hyperstrata_internal::hks::detail::trial().mode<0 && !hyperstrata_internal::hks::detail::runtime().requested) {
            attend_split_combine_warp_kernel<false><<<(unsigned) n_head, 256, 0, s>>>(pm, pl, pacc, splits, out);
        } else
#endif
        {
            attend_split_combine_kernel<false><<<(unsigned) n_head, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, out);
        }
        check_launch("attend combine");
        return;
    }
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (rows>1 && rows<=64 && dense_rows>=rows && head_dim==256 && at>=0 && at<=4096-rows &&
        scale==0.0625f && hyperstrata_internal::hks::pick({hyperstrata_internal::hks::Op::attn,rows,n_head,256,0,(int)at+rows,0},false)) {
        const dim3 packed((unsigned)rows,(unsigned)((n_head+3)/4));
        attend_dense_headpack_kernel<<<packed,128,0,s>>>(q,k_cache,v_cache,at,rows,n_head,scale,out);
        check_launch("attend dense headpack");
        return;
    }
#endif
    dim3 grid((unsigned) rows, (unsigned) n_head);
    if (head_dim == 256) {
        if (dense_rows >= rows)
            attend_kernel_dense<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                       head_dim, scale, out);
        else if (dense_rows == 0)
            attend_kernel_sparse<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                        head_dim, scale, out);
        else {
            // Mixed dense/sparse rows: dispatch each row subset separately.
            if (dense_rows > 0) {
                dim3 gd((unsigned) dense_rows, (unsigned) n_head);
                attend_kernel_dense<<<gd, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, dense_rows,
                                                         n_head, head_dim, scale, out);
            }
            const int sparse_rows = rows - dense_rows;
            if (sparse_rows > 0) {
                dim3 gs((unsigned) sparse_rows, (unsigned) n_head);
                attend_kernel_sparse<<<gs, kWarp, 0, s>>>(
                    q + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim, k_cache, v_cache,
                    sel + (size_t) dense_rows * (size_t) sel_stride, sel_stride, top_k, at + dense_rows, sparse_rows,
                    n_head, head_dim, scale, out + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim);
            }
        }
    } else {
        attend_kernel_generic<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, dense_rows, at,
                                                     rows, n_head, head_dim, scale, out);
    }
    check_launch("attend");
}

bool attend_hsd_dense_rows(const float* q,const uint16_t* k,const uint16_t* v,
                           int64_t pos,int rows,int heads,int dim,float scale,float* out,
                           float* partial,size_t partial_floats,void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    static const bool split_on=[] {const char* v=std::getenv("STRATA_NEMO_ATTN_SPLIT");return !(v && v[0]=='0');}();
    // When the scalar HKS policy can select a fused CTA, preserve its own
    // row-wise dispatch. Otherwise batch the same scalar or warp combiner. Do not
    // silently swap a calibrated numerical path just to claim fewer launches.
    if(!q || !k || !v || !out || !partial || rows<2 || rows>8 || heads<=0 || heads>4096 ||
       dim!=256 || scale!=0.0625f || pos<=0 || pos>131072-rows || !split_on ||
       hyperstrata_internal::hks::detail::trial().mode>=0 || hyperstrata_internal::hks::detail::runtime().requested)
        return false;
    const size_t pitch=(size_t)heads*kAttSplits;
    if(partial_floats<(size_t)rows*pitch*258)return false;
    const int keys=(int)pos+rows;
    const int splits=(std::min)(kAttSplits,(keys+63)/64);
    const bool warp_combine=use_decode_v2() && pos+1>64;
    // Mixed single-/multi-split row class at position 64: scalar policy
    // chooses different combiners; do not silently substitute either.
    if(use_decode_v2() && !warp_combine && splits>1)return false;
    float* pm=partial;float* pl=pm+pitch;float* acc=pl+pitch;
    const auto s=(cudaStream_t)stream;
    attend_split_kernel<true><<<dim3((unsigned)splits,(unsigned)heads,(unsigned)rows),kWarp,0,s>>>(
        q,k,v,nullptr,keys,1,(long long)pos,heads,scale,splits,(keys+splits-1)/splits,pm,pl,acc);
    check_launch("HSD dense row split");
    const dim3 combine_grid((unsigned)heads,(unsigned)rows);
    if(warp_combine)attend_split_combine_warp_kernel<true><<<combine_grid,256,0,s>>>(
        pm,pl,acc,splits,out,heads,(long long)pos);
    else attend_split_combine_kernel<true><<<combine_grid,256,0,s>>>(
        pm,pl,acc,heads,splits,256,out,(long long)pos);
    check_launch("HSD dense row combine");
    return true;
#else
    (void)q;(void)k;(void)v;(void)pos;(void)rows;(void)heads;(void)dim;(void)scale;(void)out;
    (void)partial;(void)partial_floats;(void)stream;return false;
#endif
}

}  // namespace strata::poly::nemochonk
