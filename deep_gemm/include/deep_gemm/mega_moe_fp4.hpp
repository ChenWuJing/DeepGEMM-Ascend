#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <simt_api/math_functions.h>  // scalar expf for SIMT vector functions

namespace deep_gemm::mega_moe::fp4 {

// MXFP4 (E2M1) ladder midpoint thresholds; kept identical to tests/generators.py so the
// host-side reference and the kernel agree.
constexpr float kE2M1Max = 6.0f;

// Quantized tile width is always BLOCK_N; only the M chunk varies with the pipeline.
constexpr uint32_t kFp4BlockN = 256;
constexpr uint32_t kChannelsPerGroup = 32;   // MX group size
constexpr uint32_t kGroupsPerBlock = (kFp4BlockN / 2) / kChannelsPerGroup;  // 4

// One thread per (row, 32-channel group). Single template parameter keeps the
// __launch_bounds__ macro free of splitting commas.
template <uint32_t kStoreBlockM>
__aicore__ constexpr uint32_t swiglu_quant_threads() {
    return kStoreBlockM * kGroupsPerBlock;
}

// SwiGLU of one channel: clamp, gate * up / (1 + exp(-gate)), router weight.
__simt_callee__ inline float swiglu_channel(float gate, float up, float clamp, float route_weight) {
    gate = gate < clamp ? gate : clamp;
    up = up < clamp ? up : clamp;
    up = up > -clamp ? up : -clamp;
    return gate / (1.0f + expf(-gate)) * up * route_weight;
}

// Round an absolute value already scaled into [0, 6] to its E2M1 code.
__simt_callee__ inline uint32_t encode_e2m1(float magnitude) {
    uint32_t code = 0;
    if (magnitude > 0.25f) code = 1;
    if (magnitude > 0.75f) code = 2;
    if (magnitude > 1.25f) code = 3;
    if (magnitude > 1.75f) code = 4;
    if (magnitude > 2.5f)  code = 5;
    if (magnitude > 3.5f)  code = 6;
    if (magnitude > 5.0f)  code = 7;
    return code;
}

// UE8M0 exponent of 2^exp = ceil_pow2(max(amax, 1e-4) / divisor); clamps the amax, matching
// quantize_activations_fp4 and the E4M3 VF.
__simt_callee__ inline uint32_t quantize_sf_exponent(float amax) {
    const float clamped = amax > 1e-4f ? amax : 1e-4f;
    const float ratio = clamped / kE2M1Max;
    const uint32_t bits = __builtin_bit_cast(uint32_t, ratio);
    uint32_t exponent = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0)
        ++ exponent;
    exponent = exponent < 1u ? 1u : exponent;
    return exponent > 254u ? 254u : exponent;
}

// Linear1 epilogue for routed experts under A4: SwiGLU + MXFP4 quantization.
// One thread owns one (row, 32-channel group): 16 packed bytes plus one SF byte.
template <uint32_t kStoreBlockM>
__simt_vf__ __aicore__ __launch_bounds__(swiglu_quant_threads<kStoreBlockM>())
void swiglu_quant(__gm__ bfloat16_t* accum, __gm__ uint8_t* sf_bytes,
                  __gm__ uint8_t* output, __gm__ float* route_weights,
                  uint32_t num_rows, uint64_t dst_row_stride_bytes,
                  uint32_t sf_pair_stride_rows, uint32_t sf_pair_bytes,
                  float activation_clamp, bool apply_route_weight) {
    constexpr uint32_t kHalfN = kFp4BlockN / 2;
    constexpr uint32_t kBytesPerGroup = kChannelsPerGroup / 2;  // two E2M1 per byte
    static_assert(layout::BLOCK_N == kFp4BlockN, "epilogue tile width is fixed");
    static_assert(kGroupsPerBlock * kChannelsPerGroup == kHalfN, "groups must tile the tile");

    const uint32_t thread_idx = threadIdx.x;
    const uint32_t row = thread_idx / kGroupsPerBlock;
    const uint32_t group_idx = thread_idx % kGroupsPerBlock;
    if (row >= num_rows)
        return;

    const uint32_t col_base = group_idx * kChannelsPerGroup;
    __gm__ bfloat16_t* gate_ptr = accum + row * kFp4BlockN + col_base;
    __gm__ bfloat16_t* up_ptr = accum + row * kFp4BlockN + kHalfN + col_base;
    const float route_weight = apply_route_weight ? asc_ldcg(route_weights + row) : 1.0f;


    float amax = 0.0f;
    for (uint32_t channel_idx = 0; channel_idx < kChannelsPerGroup; ++ channel_idx) {
        const float value = swiglu_channel(static_cast<float>(gate_ptr[channel_idx]),
                                           static_cast<float>(up_ptr[channel_idx]),
                                           activation_clamp, route_weight);
        const float magnitude = value < 0.0f ? -value : value;
        amax = magnitude > amax ? magnitude : amax;
    }

    const uint32_t sf_exp = quantize_sf_exponent(amax);
    const float inv_scale = __builtin_bit_cast(float, static_cast<uint32_t>(254u - sf_exp) << 23);

    __gm__ uint32_t* dst = reinterpret_cast<__gm__ uint32_t*>(
        output + static_cast<uint64_t>(row) * dst_row_stride_bytes + group_idx * kBytesPerGroup);
    for (uint32_t word_idx = 0; word_idx < kBytesPerGroup / 4; ++ word_idx) {
        uint32_t word = 0;
        for (uint32_t pair_idx = 0; pair_idx < 4; ++ pair_idx) {
            const uint32_t channel = word_idx * 8 + pair_idx * 2;
            const float low = swiglu_channel(static_cast<float>(gate_ptr[channel]),
                                             static_cast<float>(up_ptr[channel]),
                                             activation_clamp, route_weight);
            const float high = swiglu_channel(static_cast<float>(gate_ptr[channel + 1]),
                                              static_cast<float>(up_ptr[channel + 1]),
                                              activation_clamp, route_weight);
            const uint32_t low_code = encode_e2m1((low < 0.0f ? -low : low) * inv_scale) |
                                      (low < 0.0f ? 8u : 0u);
            const uint32_t high_code = encode_e2m1((high < 0.0f ? -high : high) * inv_scale) |
                                       (high < 0.0f ? 8u : 0u);
            // A zero code must not carry the sign bit
            word |= ((low_code == 8u ? 0u : low_code) | ((high_code == 8u ? 0u : high_code) << 4))
                    << (8 * pair_idx);
        }
        asc_stcg(dst + word_idx, word);
    }

    __gm__ uint8_t* sf_row = sf_bytes + static_cast<uint64_t>(group_idx / 2) * sf_pair_stride_rows * sf_pair_bytes
                             + static_cast<uint64_t>(row) * sf_pair_bytes + (group_idx % 2);
    asc_stcg(sf_row, static_cast<uint8_t>(sf_exp));
}



// ---- SIMD Linear1 epilogue quantizer: SwiGLU + MXFP4, in place in UB ----
// Mirrors simd/mega_moe.hpp::vf_swiglu_quant, but scales by 1/6 (E2M1 range) and converts
// with the hardware bf16 -> packed E2M1 intrinsic.
template <bool kApplyRouteWeight, uint32_t kStoreBlockM>
__simd_vf__ inline void vf_swiglu_quant_fp4(__ubuf__ bfloat16_t* input, __ubuf__ uint8_t* output,
                                            __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
                                            __ubuf__ bfloat16_t* scratch,
                                            uint32_t valid_m, float activation_clamp) {
    constexpr uint32_t kNumRowsPerIteration = 2;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR;
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;
    // E2M1: 6.0 = 1.5 * 2^2 -> max exponent 2, significand carry above 1.5, min SF exponent 1
    constexpr uint32_t kSFOffset = (2u << 23) - (0x7FFFFFu - 0x400000u);
    constexpr uint32_t kMinSFBits = (1u << 23) + kSFOffset;

    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = output;

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
            asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
        }
        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(route_weight[0], route_weights, 1);
            asc_loadalign_brc_postupdate(route_weight[1], route_weights, 1);
        }
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
            asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
            asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
            asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight)
                asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;
            vector_uint32_t bits[2];
            asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair_idx], pair_mask_b32);
            asc_reduce_max(bits[1], bits[0], high_group_mask_b32);
            asc_reduce_max(bits[0], bits[0], group_mask_b32);
            asc_duplicate(bits[0], bits[0], pair_mask_b32);
            asc_duplicate(bits[1], bits[1], pair_mask_b32);
            // UE8M0 exponent of max(amax, 1e-4) / 6, rounded up to a power of two.
            // 6 is not a power of two, so scale by 1/6 first and then take ceil_pow2: the
            // "subtract log2(divisor)" shortcut used for E4M3 (448 = 1.75 * 2^8) does not apply.
            asc_select(bits[0], bits[0], bits[1], group_mask_b32);
            asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pair_mask_b32);
            asc_mul_scalar(reinterpret_cast<vector_float&>(bits[0]),
                           reinterpret_cast<vector_float&>(bits[0]), 1.0f / kE2M1Max, pair_mask_b32);
            asc_add_scalar(bits[0], bits[0], 0x007fffffu, pair_mask_b32);   // ceil to 2^k
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);     // store the true exponent
            vector_uint32_t inv_scale_bits, sf_exp_bits;
            asc_shiftleft_scalar(sf_exp_bits, bits[0], 23, pair_mask_b32);
            // inv = 2^(127 - e) = (254 - e) << 23, matching the stored UE8M0 exponent e
            asc_sub(inv_scale_bits, inv_scale_bias, sf_exp_bits, pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + sf_pair_idx * kStoreBlockM,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx + m_offset);
        }
        // Per row: merge the two 64-channel halves into one 128-lane bf16 vector and convert
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            vector_bfloat16_t bf16_lo, bf16_hi;
            vector_uint16_t bf16_row, unused_bf16;
            asc_float2bfloat16_rn(bf16_lo, value[m_offset * kNumPairsPerRow], pair_mask_b32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(bf16_hi, value[m_offset * kNumPairsPerRow + 1], pair_mask_b32, ASC_POSITION_EVEN);
            // Best variant so far (diff 0.37): merge via deintlv, as math::cast_fp32 does
            asc_deintlv(bf16_row, unused_bf16,
                        reinterpret_cast<vector_uint16_t&>(bf16_lo),
                        reinterpret_cast<vector_uint16_t&>(bf16_hi));
            // 128 bf16 lanes -> 64 packed E2M1 bytes; the mask must cover all 128 lanes
            const vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
            vector_fp4x2_e2m1_t fp4_row = asc_bfloat162e2m1x2_rn(
                reinterpret_cast<vector_bfloat16_t&>(bf16_row), mask_b16, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                        reinterpret_cast<vector_uint32_t&>(fp4_row), pair_mask_b32);
            output_ptr += layout::BLOCK_N / 4;  // 128 channels -> 64 packed bytes
        }
    }
}

} // namespace deep_gemm::mega_moe::fp4
