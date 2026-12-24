// Canonical GGUF layouts; original offline fitting rules, not ggml byte-for-byte reference encoders.
// Always measure actual packed bytes with the existing inference stack's scalar decoder.
#pragma once
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace hyperstrata_internal::haq {
template <strata::quant::Type T, int W> inline void official_decode(const std::uint8_t *src, float *out) {
    if (!strata::quant::dequant_row(T, src, out, W))
        throw std::runtime_error("native decoding unavailable");
}
inline float store_half(std::uint8_t *at, float x) {
    auto h = strata::quant::fp32_to_fp16(x);
    auto decoded = strata::quant::fp16_to_fp32(h);
    if (!std::isfinite(decoded) || (x != 0 && decoded == 0))
        throw std::runtime_error("scale out of binary16 range");
    std::memcpy(at, &h, 2);
    return decoded;
}
inline int round_limited(double v, int lo, int hi) {
    return static_cast<int>(std::floor(std::clamp(v, static_cast<double>(lo), static_cast<double>(hi)) + .5));
}
// Q2_K: 16 affine 16-weight groups, independent unsigned 4-bit slopes & zero offsets.
inline void q2k_encode(const float *x, void *out, std::int64_t n) {
    auto *p = static_cast<std::uint8_t *>(out);
    for (std::int64_t k = 0; k < n; k += 256, p += 84) {
        std::fill_n(p, 84, 0);
        std::array<float, 16> slopes{}, offs{};
        float maxs = 0, maxo = 0;
        for (int g = 0; g < 16; ++g) {
            float lo = 0, hi = 0;
            for (int j = 0; j < 16; ++j) {
                float v = x[k + 16 * g + j];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            slopes[g] = static_cast<float>((double(hi) - lo) / 3.);
            offs[g] = -lo;
            maxs = std::max(maxs, slopes[g]);
            maxo = std::max(maxo, offs[g]);
        }
        float d = store_half(p + 80, maxs / 15), m = store_half(p + 82, maxo / 15);
        for (int g = 0; g < 16; ++g) {
            int sd = d > 0 ? round_limited(double(slopes[g]) / d, 0, 15) : 0;
            int om = m > 0 ? round_limited(double(offs[g]) / m, 0, 15) : 0;
            p[g] = static_cast<std::uint8_t>(sd | (om << 4));
            double slope = d * sd, off = m * om;
            for (int j = 0; j < 16; ++j) {
                int i = g * 16 + j, b = (i / 128) * 32 + i % 32, shift = 2 * ((i % 128) / 32);
                int q = slope > 0 ? round_limited((x[k + i] + off) / slope, 0, 3) : 0;
                p[16 + b] |= static_cast<std::uint8_t>(q << shift);
            }
        }
    }
}
// Q3_K: signed [-4,3] codes + positive per-16 scale represented as signed six-bit.
inline void q3k_encode(const float *x, void *out, std::int64_t n) {
    auto *p = static_cast<std::uint8_t *>(out);
    for (std::int64_t k = 0; k < n; k += 256, p += 110) {
        std::fill_n(p, 110, 0);
        std::array<float, 16> slope{};
        float mx = 0;
        for (int g = 0; g < 16; ++g) {
            float lo = 0, hi = 0;
            for (int j = 0; j < 16; ++j) {
                float v = x[k + 16 * g + j];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            mx = std::max(mx, slope[g] = std::max(hi / 3, -lo / 4));
        }
        float d = store_half(p + 108, mx / 31);
        for (int g = 0; g < 16; ++g) {
            int sc = d > 0 ? round_limited(double(slope[g]) / d, 0, 31) : 0;
            int biased = sc + 32;
            p[96 + g % 8] |= static_cast<std::uint8_t>((biased & 15) << (4 * (g / 8)));
            p[104 + g % 4] |= static_cast<std::uint8_t>((biased >> 4) << (2 * (g / 4)));
            for (int j = 0; j < 16; ++j) {
                int i = g * 16 + j, b = (i / 128) * 32 + i % 32, shift = 2 * ((i % 128) / 32);
                int q = sc ? round_limited(double(x[k + i]) / (d * sc), -4, 3) : 0;
                if (q >= 0)
                    p[i % 32] |= static_cast<std::uint8_t>(1u << (i / 32));
                p[32 + b] |= static_cast<std::uint8_t>((q & 3) << shift);
            }
        }
    }
}
template <bool NV> inline const auto &scale_table() {
    static const std::array<double, NV ? 127 : 255> table = [] {
        std::array<double, NV ? 127 : 255> a{};
        for (int i = 0; i < static_cast<int>(a.size()); ++i) {
            if constexpr (NV) {
                int e = i >> 3, m = i & 7;
                a[i] = .5 * (e ? std::ldexp(1. + m / 8., e - 7) : std::ldexp(double(m), -9));
            } else
                a[i] = std::ldexp(1., i - 128);
        }
        return a;
    }();
    return table;
}
template <bool NV> inline void fit_fp4(const float *x, std::uint8_t &scale, std::uint8_t *codes) {
    constexpr int width = NV ? 16 : 32;
    constexpr double grid[] = {0, 1, 2, 3, 4, 6, 8, 12};
    double peak = 0;
    for (int i = 0; i < width; ++i)
        peak = std::max(peak, std::abs(double(x[i])));
    if (peak == 0) {
        scale = 0;
        std::fill_n(codes, width / 2, 0);
        return;
    }
    const auto &t = scale_table<NV>();
    int pivot = static_cast<int>(std::lower_bound(t.begin(), t.end(), peak / 12.) - t.begin());
    // Five neighbour encodings, full squared error, lower scale wins ties. All casts follow bounded searches.
    double best = std::numeric_limits<double>::infinity();
    for (int s = std::max(NV ? 1 : 0, pivot - 2); s <= std::min(static_cast<int>(t.size()) - 1, pivot + 2);
         ++s) {
        double err = 0;
        std::array<std::uint8_t, width / 2> tmp{};
        for (int j = 0; j < width; ++j) {
            double v = std::abs(double(x[j])), u = v / t[s];
            int c = 0;
            while (c < 7 && u > (grid[c] + grid[c + 1]) * .5)
                ++c;
            double e = v - t[s] * grid[c];
            err += e * e;
            if (c && std::signbit(x[j]))
                c += 8;
            tmp[j % (width / 2)] |= static_cast<std::uint8_t>(c << (4 * (j / (width / 2))));
        }
        if (err < best) {
            best = err;
            scale = static_cast<std::uint8_t>(s);
            std::copy(tmp.begin(), tmp.end(), codes);
        }
    }
}
template <bool NV> inline void fp4_encode(const float *x, void *out, std::int64_t n) {
    auto *p = static_cast<std::uint8_t *>(out);
    constexpr int rows = NV ? 64 : 32, bytes = NV ? 36 : 17;
    for (std::int64_t k = 0; k < n; k += rows, p += bytes) {
        if constexpr (NV) {
            for (int s = 0; s < 4; ++s)
                fit_fp4<true>(x + k + 16 * s, p[s], p + 4 + 8 * s);
        } else
            fit_fp4<false>(x + k, p[0], p + 1);
    }
}
} // namespace hyperstrata_internal::haq
