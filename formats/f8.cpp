#include "formats/f8.hpp"

#include "common/check.hpp"

#include <cfenv>
#include <cmath>
#include <cstring>

namespace strix {

float f8_code_value(uint8_t code) {
    STRIX_CHECK((code & 0x7Fu) != 0x7Fu, "f8_code_value: code 0x", std::hex, (int)code, std::dec,
                " is an E4M3 NaN");
    // From the format's definition: bias 7, 3 mantissa bits; exponent 0 is subnormal (2^-6 * m / 8).
    const int exponent = (code >> 3) & 0xF, mantissa = code & 0x7;
    const float magnitude = exponent == 0 ? std::ldexp((float)mantissa / 8.0f, -6)
                                          : std::ldexp(1.0f + (float)mantissa / 8.0f, exponent - 7);
    return (code & 0x80u) ? -magnitude : magnitude;
}

void check_f8(const F8Weight &w, const char *what) {
    STRIX_CHECK(w.N >= 1 && w.K >= kF8Group && w.K % kF8Group == 0, what, ": FP8 shape [", w.N, ", ", w.K,
                "], expected N >= 1 and K a positive multiple of ", kF8Group);
    const size_t groups = (size_t)(w.N * (w.K / kF8Group));
    STRIX_CHECK(w.q.size() == (size_t)(w.N * w.K), what, ": FP8 code array has ", w.q.size(),
                " bytes, expected N*K = ", w.N * w.K);
    STRIX_CHECK(w.scale_high.size() == groups && w.scale_low.size() == groups, what, ": FP8 scale halves have ",
                w.scale_high.size(), " / ", w.scale_low.size(), " entries, expected N*K/128 = ", groups);
    for (size_t i = 0; i < w.q.size(); ++i)
        STRIX_CHECK((w.q[i] & 0x7Fu) != 0x7Fu, what, ": FP8 code ", i, " (row ", (int64_t)i / w.K, ") is an E4M3 NaN");
    for (size_t g = 0; g < groups; ++g) {
        const uint32_t bits = ((uint32_t)w.scale_high[g] << 16) | w.scale_low[g];
        float s;
        std::memcpy(&s, &bits, 4);
        STRIX_CHECK(std::isfinite(s) && s > 0.0f, what, ": FP8 group ", g, " has scale ", s,
                    ", expected finite and positive");
    }
}

F8Weight f8_from_blocks(const uint8_t *codes, const float *block_scales, int64_t rows, int64_t K, const char *what) {
    STRIX_CHECK(codes != nullptr && block_scales != nullptr, what, ": f8_from_blocks: null input");
    STRIX_CHECK(rows >= kF8Group && K >= kF8Group && rows % kF8Group == 0 && K % kF8Group == 0, what,
                ": f8_from_blocks: shape [", rows, ", ", K, "], expected multiples of ", kF8Group);
    F8Weight w;
    w.N = rows, w.K = K;
    w.q.assign(codes, codes + rows * K);
    const int64_t groups = K / kF8Group;
    w.scale_high.resize((size_t)(rows * groups));
    w.scale_low.resize((size_t)(rows * groups));
    for (int64_t n = 0; n < rows; ++n)
        for (int64_t g = 0; g < groups; ++g) {
            uint32_t bits;
            std::memcpy(&bits, &block_scales[(n / kF8Group) * groups + g], 4);
            w.scale_high[(size_t)(n * groups + g)] = (uint16_t)(bits >> 16);
            w.scale_low[(size_t)(n * groups + g)] = (uint16_t)(bits & 0xFFFFu);
        }
    check_f8(w, what);
    return w;
}

void append_rows_f8(F8Weight &dst, const F8Weight &src, const char *what) {
    check_f8(src, what);
    if (dst.N == 0) {
        dst = src;
        return;
    }
    STRIX_CHECK(dst.K == src.K, what, ": append_rows_f8: K ", src.K, " differs from the destination's ", dst.K);
    dst.q.insert(dst.q.end(), src.q.begin(), src.q.end());
    dst.scale_high.insert(dst.scale_high.end(), src.scale_high.begin(), src.scale_high.end());
    dst.scale_low.insert(dst.scale_low.end(), src.scale_low.begin(), src.scale_low.end());
    dst.N += src.N;
}

uint8_t f8_encode(float x) {
    STRIX_CHECK(std::isfinite(x), "f8_encode: non-finite input ", x);
    STRIX_CHECK(std::fegetround() == FE_TONEAREST, "f8_encode: FP rounding mode isn't round-to-nearest-even");
    const uint8_t sign = std::signbit(x) ? 0x80u : 0u;
    const float a = std::fabs(x);
    if (a >= 448.0f) return sign | 0x7Eu;  // the largest finite value (exponent field 15, mantissa 6)
    if (a < 0x1p-6f) {
        // Subnormal range: steps of 2^-9; codes 0..8 are exactly q * 2^-9 (code 8 is the smallest normal, 2^-6).
        return sign | (uint8_t)std::nearbyint(a * 0x1p9f);
    }
    int e = 0;
    const float m = std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
    int exponent = e - 1;               // a = (2m) * 2^exponent, 2m in [1, 2)
    int mantissa = (int)std::nearbyint((2.0f * m - 1.0f) * 8.0f);  // exact scaling; one rounding
    if (mantissa == 8) mantissa = 0, ++exponent;
    const int field = exponent + 7;
    if (field > 15 || (field == 15 && mantissa > 6)) return sign | 0x7Eu;
    return sign | (uint8_t)((field << 3) | mantissa);
}

F8Weight quantize_f8(const float *w, int64_t N, int64_t K) {
    STRIX_CHECK(w != nullptr, "quantize_f8: input is null");
    STRIX_CHECK(N >= 1 && K >= kF8Group && K % kF8Group == 0, "quantize_f8: shape [", N, ", ", K,
                "], expected N >= 1 and K a positive multiple of ", kF8Group);
    F8Weight out;
    out.N = N, out.K = K;
    out.q.resize((size_t)(N * K));
    const int64_t groups = K / kF8Group;
    out.scale_high.resize((size_t)(N * groups));
    out.scale_low.resize((size_t)(N * groups));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < groups; ++g) {
            const float *grp = w + n * K + g * kF8Group;
            float amax = 0.0f;
            for (int64_t i = 0; i < kF8Group; ++i) {
                STRIX_CHECK(std::isfinite(grp[i]), "quantize_f8: non-finite weight ", grp[i], " at [", n, ", ",
                            g * kF8Group + i, "]");
                amax = std::fmax(amax, std::fabs(grp[i]));
            }
            const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
            uint32_t bits;
            std::memcpy(&bits, &scale, 4);
            out.scale_high[(size_t)(n * groups + g)] = (uint16_t)(bits >> 16);
            out.scale_low[(size_t)(n * groups + g)] = (uint16_t)(bits & 0xFFFFu);
            for (int64_t i = 0; i < kF8Group; ++i) out.q[(size_t)(n * K + g * kF8Group + i)] = f8_encode(grp[i] / scale);
        }
    return out;
}

std::vector<float> dequantize_f8(const F8Weight &w) {
    check_f8(w, "dequantize_f8");
    std::vector<float> out((size_t)(w.N * w.K));
    const int64_t groups = w.K / kF8Group;
    for (int64_t n = 0; n < w.N; ++n)
        for (int64_t k = 0; k < w.K; ++k) {
            const size_t g = (size_t)(n * groups + k / kF8Group);
            const uint32_t bits = ((uint32_t)w.scale_high[g] << 16) | w.scale_low[g];
            float s;
            std::memcpy(&s, &bits, 4);
            out[(size_t)(n * w.K + k)] = f8_code_value(w.q[(size_t)(n * w.K + k)]) * s;
        }
    return out;
}

}  // namespace strix
