#pragma once

// F8: an FP8 checkpoint's routed experts kept as published (Qwen's FP8 release and its derivatives), for the native
// FP8 expert kernels. The checkpoint stores each expert's [rows, K] weight as OCP E4M3 codes ("fn": no infinities,
// 0x7F / 0xFF are NaN) with one FP32 scale per 128 x 128 block; here the codes are kept as they are and each block's
// scale is repeated for each of its rows, so the format is indexed as Q8 with groups of 128 along K:
//   q           [N, K] bytes: the E4M3 codes, row-major
//   scale_high  [N, K/128] uint16: the FP32 scale's high 16 bits, scale_low [N, K/128]: its low 16 bits
//   w[n, k] = e4m3(q[n, k]) * scale[n, k / 128], the product in FP32
// The two halves keep the scale exactly (they fill the Q8 scale and min slots: strixw's F8RowMajor encoding has
// Q8RowMajor's components). 8.25 bits a weight.

#include <cstdint>
#include <vector>

namespace strix {

constexpr int64_t kF8Group = 128;
// FP8 rows' value of QWeightView::bits and of the expert kernels' BITS parameter (kernels/qsplit.hpp), kept apart from
// every real bit count so that no Q8 path can take FP8 rows for its own.
constexpr int kBitsF8 = 0xF8;

struct F8Weight {
    int64_t N = 0, K = 0;
    std::vector<uint8_t> q;              // N * K E4M3 codes
    std::vector<uint16_t> scale_high;    // N * K / 128
    std::vector<uint16_t> scale_low;     // N * K / 128

    size_t bytes() const { return q.size() + 2 * scale_high.size() + 2 * scale_low.size(); }
};

// An E4M3 code's value (exact in FP32); throws on the NaN codes 0x7F and 0xFF.
float f8_code_value(uint8_t code);
// Throws unless the arrays are consistent with N and K (K % 128 == 0), the codes have no NaN and every scale is
// finite and positive.
void check_f8(const F8Weight &w, const char *what);
// The [rows, K] weight of a 128 x 128 block-scaled checkpoint tensor: codes [rows, K] and block scales
// [rows / 128, K / 128] FP32. rows and K must be multiples of 128.
F8Weight f8_from_blocks(const uint8_t *codes, const float *block_scales, int64_t rows, int64_t K, const char *what);
// Appends src's rows below dst's (dst empty = copy). Throws unless K matches.
void append_rows_f8(F8Weight &dst, const F8Weight &src, const char *what);
// The E4M3 code nearest to x (round half to even), saturating at +-448; x must be finite. The decode's inverse:
// f8_code_value(f8_encode(f8_code_value(c))) == f8_code_value(c) for every non-NaN code.
uint8_t f8_encode(float x);
// w [N, K] FP32 as FP8 with one scale per row and group of 128 (amax / 448): for tests and synthetic weights - real
// FP8 weights come from a checkpoint (f8_from_blocks).
F8Weight quantize_f8(const float *w, int64_t N, int64_t K);
// Dequantized FP32 [N, K]: the exact values the kernels use.
std::vector<float> dequantize_f8(const F8Weight &w);

}  // namespace strix
