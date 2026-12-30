// common.glsl — Shared Vulkan 1.4 / RDNA 3/4 compute shader primitives for nimblechonkRDNA.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32Buf { float data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F32RO { float data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer F32CohBuf { float data[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vec4RO { vec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly coherent buffer Vec4CohRO { vec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32Buf { uint data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32RO { uint data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer U32CohBuf { uint data[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64Buf { uint64_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U64RO { uint64_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer U8Buf { uint8_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer U8RO { uint8_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16Buf { uint16_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer U16RO { uint16_t data[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Uvec2RO { uvec2 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Uvec4RO { uvec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Uvec4Buf { uvec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F16Vec2RO { f16vec2 data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F16Vec2Buf { f16vec2 data[]; };

// OCP E2M1 magnitude+sign LUT (nibble 0..15)
const float E2M1_LUT[16] = float[16](
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

// OCP E4M3 (float8_e4m3fn) branchless ALU byte -> fp32 decode (0 LDS, 0 bank conflicts, 100% bit-exact!)
float decode_e4m3(uint b) {
    uint s  = (b & 0x80u) << 24u;
    uint em = b & 0x7Fu;
    uint nb = s | ((em << 20u) + 0x3C000000u);
    uint sb = s | floatBitsToUint(float(em) * 0.001953125);
    return uintBitsToFloat((em < 8u) ? sb : ((em == 0x7Fu) ? 0u : nb));
}

// OCP E2M1 branchless ALU nibble -> fp32 decode (0 LDS, 0 bank conflicts, 100% bit-exact for all 16 values!)
float decode_e2m1(uint nib) {
    uint s = (nib & 8u) << 28u;
    uint m = nib & 7u;
    uint fb = (m >= 2u) ? ((m << 22u) + 0x3F000000u) : (m * 0x3F000000u);
    return uintBitsToFloat(s | fb);
}

vec4 decode_e4m3x4(uint w) {
    return vec4(decode_e4m3( w         & 0xFFu),
                decode_e4m3((w >>  8u) & 0xFFu),
                decode_e4m3((w >> 16u) & 0xFFu),
                decode_e4m3((w >> 24u) & 0xFFu));
}

vec4 decode_e2m1x4(uint w16) {
    return vec4(decode_e2m1( w16        & 0xFu),
                decode_e2m1((w16 >> 4u) & 0xFu),
                decode_e2m1((w16 >> 8u) & 0xFu),
                decode_e2m1((w16 >>12u) & 0xFu));
}

// Exact two-factor E8M0 scale: 2^(s - 127) = e8m0_sc1(s) * e8m0_sc2(s) for all s in 0..255.
// Both factors are normal finite floats, so 0.0 * sc1 * sc2 == 0.0 even for s = 255!
float e8m0_sc1(uint s) { return uintBitsToFloat(((s >> 1u) + 64u) << 23u); }
float e8m0_sc2(uint s) { return uintBitsToFloat(((s - (s >> 1u)) + 63u) << 23u); }

// Clamped squared ReLU activation: relu(clamp * tanh(a / clamp))^2, NaN -> +0.0
float clamped_relu2(float a, float clamp_val) {
    if (!(a > 0.0)) return 0.0;
    float x = a / clamp_val;
    float th;
    if (x >= 9.0) {
        th = 1.0;
    } else if (x < 0.001) {
        // Avoid catastrophic cancellation in (1 - exp(-2x)) near 0
        th = x - (x * x * x) * (1.0 / 3.0);
    } else {
        float e = exp(-2.0 * x);
        th = (1.0 - e) / (1.0 + e);
    }
    float t = clamp_val * th;
    return t * t;
}
