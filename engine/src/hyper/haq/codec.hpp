// Canonical GGUF format IDs/layouts. Reuse the engine's reference encoders.
#pragma once
#include "haq.hpp"
#include "native_formats.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace hyperstrata_internal::haq {
struct Codec {
    Format format;
    const char *name;
    int width, bytes;
    double default_limit;
    strata::quant::ActQuantFn encode;
    void (*decode)(const std::uint8_t *, float *);
};
inline void f16_encode(const float *x, void *out, std::int64_t n) {
    auto *p = static_cast<std::uint8_t *>(out);
    for (std::int64_t i = 0; i < n; ++i) {
        auto word = strata::quant::fp32_to_fp16(x[i]);
        std::memcpy(p + 2 * i, &word, 2);
    }
}
inline void bf16_encode(const float *x, void *out, std::int64_t n) {
    auto *p = static_cast<std::uint8_t *>(out);
    for (std::int64_t i = 0; i < n; ++i) {
        auto w = std::bit_cast<std::uint32_t>(x[i]);
        auto word = static_cast<std::uint16_t>((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
        std::memcpy(p + 2 * i, &word, 2);
    }
}
inline void f16_decode(const std::uint8_t *p, float *x) { *x = strata::fp16_to_fp32(strata::read_u16(p)); }
inline void bf16_decode(const std::uint8_t *p, float *x) { *x = strata::bf16_to_fp32(strata::read_u16(p)); }
inline constexpr Codec codecs[] = {
    {Format::F16, "fp16", 1, 2, 0.001, f16_encode, f16_decode},
    {Format::BF16, "bf16", 1, 2, 0.005, bf16_encode, bf16_decode},
    {Format::Q8_0, "q8_0", 32, 34, 0.02, strata::quant::quantize_q8_0_ref, strata::dequantize_q8_0},
    {Format::Q6_K, "q6_k", 256, 210, 0.05, strata::quant::quantize_q6_K_ref, strata::dequantize_q6_K},
    {Format::Q5_0, "q5_0", 32, 22, 0.08, strata::quant::quantize_q5_0_ref, strata::dequantize_q5_0},
    {Format::Q4_0, "q4_0", 32, 18, 0.15, strata::quant::quantize_q4_0_ref, strata::dequantize_q4_0},
    {Format::Q2_K, "q2_k", 256, 84, 0.40, q2k_encode, official_decode<strata::quant::Type::Q2_K, 256>},
    {Format::Q3_K, "q3_k", 256, 110, 0.22, q3k_encode, strata::dequantize_q3_K},
    {Format::Q5_K, "q5_k", 256, 176, 0.08, strata::quant::quantize_q5_K_ref, strata::dequantize_q5_K},
    {Format::MXFP4, "mxfp4", 32, 17, 0.19, fp4_encode<false>,
     official_decode<strata::quant::Type::MXFP4, 32>},
    {Format::NVFP4, "nvfp4", 64, 36, 0.19, fp4_encode<true>, official_decode<strata::quant::Type::NVFP4, 64>},
    {Format::IQ4_NL, "iq4_nl", 32, 18, 0.15, strata::quant::quantize_iq4_nl_ref, strata::dequantize_iq4_nl}};
inline const Codec &codec(Format f) {
    for (auto &c : codecs)
        if (c.format == f)
            return c;
    throw std::invalid_argument("unsupported target format");
}
inline void preflight(const Codec &c, const float *x, int n) {
    if (c.width == 1 || c.format == Format::Q2_K || c.format == Format::Q3_K || c.format == Format::MXFP4 ||
        c.format == Format::NVFP4)
        return; // finite/underflow post-check handles single-value encodings
    for (int j = 0; j < n; j += c.width) {
        float peak = 0;
        for (int i = 0; i < c.width; ++i)
            peak = std::max(peak, std::abs(x[j + i]));
        if (peak == 0)
            continue;
        if (c.format == Format::Q6_K || c.format == Format::Q5_K || c.format == Format::IQ4_NL) {
            // Weighted search includes powers and sums of products. Keep intermediate
            // values within the reference kernel's numerical regime; no special-value casts.
            if (peak < 1.e-6f || peak > 256.f)
                throw std::runtime_error("block outside qualified reference-encoder input range");
        } else {
            const float scale = peak / (c.format == Format::Q8_0   ? 127.f
                                        : c.format == Format::Q5_0 ? 16.f
                                                                   : 8.f);
            auto h = strata::quant::fp32_to_fp16(scale);
            if (!h || h >= 0x7c00u || !std::isfinite(1.f / scale))
                throw std::runtime_error("nonzero block scale not representable");
        }
    }
}
} // namespace hyperstrata_internal::haq
