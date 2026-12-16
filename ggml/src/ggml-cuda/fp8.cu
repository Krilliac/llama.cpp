#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "fp8.cuh"

#if (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080) || (defined(GGML_USE_HIP) && defined(GGML_HIP_HIPBLASLT))

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(GGML_USE_HIP)
#define GGML_CUDA_LT_R_32F     HIP_R_32F
#define GGML_CUDA_LT_R_16BF    HIP_R_16BF
#define GGML_CUDA_LT_R_16F     HIP_R_16F
#define GGML_CUDA_LT_R_8F_E4M3 HIP_R_8F_E4M3
#else
#define GGML_CUDA_LT_R_32F     CUDA_R_32F
#define GGML_CUDA_LT_R_16BF    CUDA_R_16BF
#define GGML_CUDA_LT_R_16F     CUDA_R_16F
#define GGML_CUDA_LT_R_8F_E4M3 CUDA_R_8F_E4M3
#endif

static constexpr int FP8_QUANT_BLOCK_SIZE  = 256;
static constexpr int FP8_REDUCE_MAX_BLOCKS = 256; // must be <= FP8_QUANT_BLOCK_SIZE

static __device__ __forceinline__ float fp8_abs_finite(float x) {
    const float value = fabsf(x);
    return isfinite(value) ? value : 448.0f;
}

template <typename src_t>
static __device__ __forceinline__ float2 fp8_unpack2_to_f32(uint32_t u) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        return ggml_cuda_cast<float2>(*reinterpret_cast<const nv_bfloat162 *>(&u));
    } else if constexpr (std::is_same_v<src_t, half>) {
        return __half22float2(*reinterpret_cast<const half2 *>(&u));
    } else {
        static_assert(std::is_same_v<src_t, void>, "unsupported 16-bit src_t");
    }
}

// Single-block fused amax + quantize for small contiguous 16B-aligned F32 tensors (1 kernel launch, stays in L1/L2).
static __global__ void fp8_quantize_single_block_f32(
        const float4 * __restrict__ x4, uint32_t * __restrict__ y4, float * __restrict__ scale, int64_t n4) {
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n4; i += FP8_QUANT_BLOCK_SIZE) {
        const float4 v = x4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fp8_abs_finite(v.x), fp8_abs_finite(v.y)),
                                 fmaxf(fp8_abs_finite(v.z), fp8_abs_finite(v.w))));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);
    const float d     = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv_d = amax > 0.0f ? 448.0f / amax : 1.0f;
    if (threadIdx.x == 0) {
        *scale = d;
    }

    for (int64_t i = threadIdx.x; i < n4; i += FP8_QUANT_BLOCK_SIZE) {
        const float4 v = x4[i];
        y4[i] = ggml_cuda_fp32x4_to_f8_e4m3x4(v.x * inv_d, v.y * inv_d, v.z * inv_d, v.w * inv_d);
    }
}

// Pass 1 (large contiguous 16B-aligned F32): vectorized float4 amax into <= 256 partials.
static __global__ void fp8_amax_partials_f32_vec(const float4 * __restrict__ x4, int64_t n4, float * __restrict__ partials) {
    float amax = 0.0f;
    const int64_t stride = (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < n4; i += stride) {
        const float4 v = x4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fp8_abs_finite(v.x), fp8_abs_finite(v.y)),
                                 fmaxf(fp8_abs_finite(v.z), fp8_abs_finite(v.w))));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

// Pass 2 (large contiguous 16B-aligned F32): in-block final amax reduction + vectorized float4 -> uint32_t FP8x4 quantize.
static __global__ void fp8_quantize_f32_vec(
        const float4 * __restrict__ x4, uint32_t * __restrict__ y4,
        const float * __restrict__ partials, int reduce_blocks, float * __restrict__ scale, int64_t n4) {
    float amax = threadIdx.x < reduce_blocks ? partials[threadIdx.x] : 0.0f;
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);

    const float d     = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv_d = amax > 0.0f ? 448.0f / amax : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale = d;
    }

    const int64_t stride = (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < n4; i += stride) {
        const float4 v = x4[i];
        y4[i] = ggml_cuda_fp32x4_to_f8_e4m3x4(v.x * inv_d, v.y * inv_d, v.z * inv_d, v.w * inv_d);
    }
}

// Single-block fused amax + quantize for small contiguous 16B-aligned BF16/F16 tensors (uint4 = 8 elems -> uint2 = 8 FP8 bytes).
template <typename src_t>
static __global__ void fp8_quantize_single_block_16(
        const uint4 * __restrict__ x8, uint2 * __restrict__ y8, float * __restrict__ scale, int64_t n8) {
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n8; i += FP8_QUANT_BLOCK_SIZE) {
        const uint4 raw = x8[i];
        const float2 f0 = fp8_unpack2_to_f32<src_t>(raw.x);
        const float2 f1 = fp8_unpack2_to_f32<src_t>(raw.y);
        const float2 f2 = fp8_unpack2_to_f32<src_t>(raw.z);
        const float2 f3 = fp8_unpack2_to_f32<src_t>(raw.w);
        const float m01 = fmaxf(fmaxf(fp8_abs_finite(f0.x), fp8_abs_finite(f0.y)),
                                fmaxf(fp8_abs_finite(f1.x), fp8_abs_finite(f1.y)));
        const float m23 = fmaxf(fmaxf(fp8_abs_finite(f2.x), fp8_abs_finite(f2.y)),
                                fmaxf(fp8_abs_finite(f3.x), fp8_abs_finite(f3.y)));
        amax = fmaxf(amax, fmaxf(m01, m23));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);
    const float d     = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv_d = amax > 0.0f ? 448.0f / amax : 1.0f;
    if (threadIdx.x == 0) {
        *scale = d;
    }

    for (int64_t i = threadIdx.x; i < n8; i += FP8_QUANT_BLOCK_SIZE) {
        const uint4 raw = x8[i];
        const float2 f0 = fp8_unpack2_to_f32<src_t>(raw.x);
        const float2 f1 = fp8_unpack2_to_f32<src_t>(raw.y);
        const float2 f2 = fp8_unpack2_to_f32<src_t>(raw.z);
        const float2 f3 = fp8_unpack2_to_f32<src_t>(raw.w);
        y8[i] = make_uint2(
            ggml_cuda_fp32x4_to_f8_e4m3x4(f0.x * inv_d, f0.y * inv_d, f1.x * inv_d, f1.y * inv_d),
            ggml_cuda_fp32x4_to_f8_e4m3x4(f2.x * inv_d, f2.y * inv_d, f3.x * inv_d, f3.y * inv_d));
    }
}

// Pass 1 (large contiguous 16B-aligned BF16/F16): vectorized uint4 (8 elems) amax into <= 256 partials.
template <typename src_t>
static __global__ void fp8_amax_partials_16_vec(const uint4 * __restrict__ x8, int64_t n8, float * __restrict__ partials) {
    float amax = 0.0f;
    const int64_t stride = (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < n8; i += stride) {
        const uint4 raw = x8[i];
        const float2 f0 = fp8_unpack2_to_f32<src_t>(raw.x);
        const float2 f1 = fp8_unpack2_to_f32<src_t>(raw.y);
        const float2 f2 = fp8_unpack2_to_f32<src_t>(raw.z);
        const float2 f3 = fp8_unpack2_to_f32<src_t>(raw.w);
        const float m01 = fmaxf(fmaxf(fp8_abs_finite(f0.x), fp8_abs_finite(f0.y)),
                                fmaxf(fp8_abs_finite(f1.x), fp8_abs_finite(f1.y)));
        const float m23 = fmaxf(fmaxf(fp8_abs_finite(f2.x), fp8_abs_finite(f2.y)),
                                fmaxf(fp8_abs_finite(f3.x), fp8_abs_finite(f3.y)));
        amax = fmaxf(amax, fmaxf(m01, m23));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

// Pass 2 (large contiguous 16B-aligned BF16/F16): in-block final amax reduction + uint4 -> uint2 FP8x8 quantize.
template <typename src_t>
static __global__ void fp8_quantize_16_vec(
        const uint4 * __restrict__ x8, uint2 * __restrict__ y8,
        const float * __restrict__ partials, int reduce_blocks, float * __restrict__ scale, int64_t n8) {
    float amax = threadIdx.x < reduce_blocks ? partials[threadIdx.x] : 0.0f;
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);

    const float d     = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv_d = amax > 0.0f ? 448.0f / amax : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale = d;
    }

    const int64_t stride = (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < n8; i += stride) {
        const uint4 raw = x8[i];
        const float2 f0 = fp8_unpack2_to_f32<src_t>(raw.x);
        const float2 f1 = fp8_unpack2_to_f32<src_t>(raw.y);
        const float2 f2 = fp8_unpack2_to_f32<src_t>(raw.z);
        const float2 f3 = fp8_unpack2_to_f32<src_t>(raw.w);
        y8[i] = make_uint2(
            ggml_cuda_fp32x4_to_f8_e4m3x4(f0.x * inv_d, f0.y * inv_d, f1.x * inv_d, f1.y * inv_d),
            ggml_cuda_fp32x4_to_f8_e4m3x4(f2.x * inv_d, f2.y * inv_d, f3.x * inv_d, f3.y * inv_d));
    }
}

// Fallback strided / unaligned path (2 kernels, no fp8_amax_final).
template <typename src_t>
struct fp8_abs_src {
    const src_t * x;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t s1;
    int64_t s2;
    int64_t s3;

    __device__ float operator()(int64_t i) const {
        const int64_t i0 = i % ne0;
        i /= ne0;
        const int64_t i1 = i % ne1;
        i /= ne1;
        const int64_t i2 = i % ne2;
        const int64_t i3 = i / ne2;
        return fp8_abs_finite(ggml_cuda_cast<float>(x[i0 + i1*s1 + i2*s2 + i3*s3]));
    }
};

template <typename src_t>
static __global__ void fp8_amax_partials_nc(fp8_abs_src<src_t> src, int64_t ne, float * __restrict__ partials) {
    float amax = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < ne; i += (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE) {
        amax = fmaxf(amax, src(i));
    }

    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

template <typename src_t>
static __global__ void quantize_fp8_e4m3_nc(
        const src_t * __restrict__ x, uint8_t * __restrict__ y, const float * __restrict__ partials, int reduce_blocks,
        float * __restrict__ scale, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne, int64_t s1, int64_t s2, int64_t s3) {
    float amax = threadIdx.x < reduce_blocks ? partials[threadIdx.x] : 0.0f;
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, FP8_QUANT_BLOCK_SIZE>(amax, shared);

    const float d     = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv_d = amax > 0.0f ? 448.0f / amax : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale = d;
    }

    const int64_t stride = (int64_t) gridDim.x * FP8_QUANT_BLOCK_SIZE;
    for (int64_t i = (int64_t) blockIdx.x * FP8_QUANT_BLOCK_SIZE + threadIdx.x; i < ne; i += stride) {
        int64_t tmp = i / ne0;
        const int64_t i0 = i - tmp*ne0;
        const int64_t i1 = tmp % ne1;
        tmp /= ne1;
        const int64_t i2 = tmp % ne2;
        const int64_t i3 = tmp / ne2;

        y[i] = ggml_cuda_fp32_to_f8_e4m3(ggml_cuda_cast<float>(x[i0 + i1*s1 + i2*s2 + i3*s3]) * inv_d);
    }
}

// src1 (F32, BF16, or F16) to FP8 with one scale for the whole tensor: amax / 448
template <typename src_t>
static void fp8_quantize_src1(
        ggml_backend_cuda_context & ctx, const src_t * x, uint8_t * y, float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne, int64_t s1, int64_t s2, int64_t s3, cudaStream_t stream) {
    const bool is_contiguous = (s1 == ne0) && (s2 == ne0 * ne1) && (s3 == ne0 * ne1 * ne2);
    const bool aligned_16    = ((reinterpret_cast<uintptr_t>(x) % 16) == 0) && ((reinterpret_cast<uintptr_t>(y) % 8) == 0);

    if constexpr (std::is_same_v<src_t, float>) {
        if (is_contiguous && aligned_16 && (ne % 4 == 0)) {
            const int64_t n4 = ne / 4;
            if (n4 <= 2048) {
                fp8_quantize_single_block_f32<<<1, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(
                    (const float4 *) x, (uint32_t *) y, scale, n4);
                return;
            }
            const int reduce_blocks = (int) std::min<int64_t>((n4 + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, FP8_REDUCE_MAX_BLOCKS);
            const int quant_blocks  = (int) std::min<int64_t>((n4 + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, 2048);
            ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), reduce_blocks);
            fp8_amax_partials_f32_vec<<<reduce_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>((const float4 *) x, n4, reduce_tmp.ptr);
            fp8_quantize_f32_vec<<<quant_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(
                (const float4 *) x, (uint32_t *) y, reduce_tmp.ptr, reduce_blocks, scale, n4);
            return;
        }
    } else {
        if (is_contiguous && aligned_16 && (ne % 8 == 0)) {
            const int64_t n8 = ne / 8;
            if (n8 <= 2048) {
                fp8_quantize_single_block_16<src_t><<<1, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(
                    (const uint4 *) x, (uint2 *) y, scale, n8);
                return;
            }
            const int reduce_blocks = (int) std::min<int64_t>((n8 + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, FP8_REDUCE_MAX_BLOCKS);
            const int quant_blocks  = (int) std::min<int64_t>((n8 + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, 2048);
            ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), reduce_blocks);
            fp8_amax_partials_16_vec<src_t><<<reduce_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>((const uint4 *) x, n8, reduce_tmp.ptr);
            fp8_quantize_16_vec<src_t><<<quant_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(
                (const uint4 *) x, (uint2 *) y, reduce_tmp.ptr, reduce_blocks, scale, n8);
            return;
        }
    }

    const fp8_abs_src<src_t> abs_src = { x, ne0, ne1, ne2, s1, s2, s3 };
    const int reduce_blocks = (int) std::min<int64_t>((ne + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, FP8_REDUCE_MAX_BLOCKS);
    const int quant_blocks  = (int) std::min<int64_t>((ne + FP8_QUANT_BLOCK_SIZE - 1) / FP8_QUANT_BLOCK_SIZE, 2048);
    ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), reduce_blocks);
    fp8_amax_partials_nc<<<reduce_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(abs_src, ne, reduce_tmp.ptr);
    quantize_fp8_e4m3_nc<<<quant_blocks, FP8_QUANT_BLOCK_SIZE, 0, stream>>>(
        x, y, reduce_tmp.ptr, reduce_blocks, scale, ne0, ne1, ne2, ne, s1, s2, s3);
}

static void fp8_set_batch(cublasLtMatrixLayout_t desc, int32_t count, int64_t stride) {
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
}

static void fp8_destroy_matmul(
        cublasLtMatmulDesc_t op_desc, cublasLtMatrixLayout_t a_desc, cublasLtMatrixLayout_t b_desc,
        cublasLtMatrixLayout_t d_desc) {
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
}

static cudaDataType_t fp8_lt_dst_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return GGML_CUDA_LT_R_32F;
        case GGML_TYPE_BF16: return GGML_CUDA_LT_R_16BF;
        case GGML_TYPE_F16:  return GGML_CUDA_LT_R_16F;
        default:             GGML_ABORT("unsupported FP8 dst type");
    }
}

struct fp8_matmul_plan_key {
    int       device;
    int64_t   m;
    int64_t   n;
    int64_t   k;
    int64_t   batch_count;
    int64_t   stride_a;
    ggml_type dst_type;
    bool      has_wscale;

    bool operator==(const fp8_matmul_plan_key & o) const {
        return device == o.device && m == o.m && n == o.n && k == o.k &&
               batch_count == o.batch_count && stride_a == o.stride_a &&
               dst_type == o.dst_type && has_wscale == o.has_wscale;
    }
};

struct fp8_matmul_plan_key_hash {
    size_t operator()(const fp8_matmul_plan_key & k) const noexcept {
        size_t h = std::hash<int>{}(k.device);
        auto mix = [&h](uint64_t v) {
            h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix((uint64_t) k.m);
        mix((uint64_t) k.n);
        mix((uint64_t) k.k);
        mix((uint64_t) k.batch_count);
        mix((uint64_t) k.stride_a);
        mix((uint64_t) k.dst_type);
        mix((uint64_t) k.has_wscale);
        return h;
    }
};

struct fp8_matmul_plan {
    cublasLtMatmulDesc_t            op_desc   = nullptr;
    cublasLtMatrixLayout_t          a_desc    = nullptr;
    cublasLtMatrixLayout_t          b_desc    = nullptr;
    cublasLtMatrixLayout_t          d_desc    = nullptr;
    cublasLtMatmulHeuristicResult_t heuristic = {};
    bool                            valid     = false;
};

struct fp8_device_plan_cache {
    static constexpr size_t MAX_ENTRIES = 256;

    std::mutex mtx;
    std::unordered_map<fp8_matmul_plan_key, fp8_matmul_plan, fp8_matmul_plan_key_hash> map;
    std::vector<fp8_matmul_plan_key> order;
    size_t evict_cursor = 0;
};

static fp8_device_plan_cache & fp8_get_plan_cache(const int device) {
    // Intentionally heap-allocated to avoid destroying HIP/CUDA descriptors during static teardown after runtime shutdown.
    static fp8_device_plan_cache * caches = new fp8_device_plan_cache[GGML_CUDA_MAX_DEVICES]();
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return caches[device];
}

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fp8_mma_hardware_available(cc) || src0->type != GGML_TYPE_F8_E4M3 ||
            (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16 && dst->type != GGML_TYPE_F16) ||
            !ggml_is_contiguous(dst) || src0->ne[0] % 16 != 0 || src0->ne[1] % 16 != 0 ||
            src0->nb[0] != sizeof(uint8_t) || src0->nb[1] != (size_t) src0->ne[0] || src1->nb[0] != ggml_type_size(src1->type) ||
            !ggml_cuda_is_aligned(src0, 16) || !ggml_cuda_is_aligned(dst, 16)) {
        return false;
    }

    GGML_ASSERT(!weight_scale || (weight_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(weight_scale) && ggml_nelements(weight_scale) == 1));

    GGML_TENSOR_BINARY_OP_LOCALS
    GGML_ASSERT(ne10 == ne00);
    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    // src1 batches that share a src0 matrix are adjacent in the compact src1 copy and in dst, fold them into N
    const int64_t n = ne11*(ne02 == 1 ? r2*r3 : r2);

    // batch the remaining matmuls with a fixed src0 stride, or issue one batched call per i3 if there is none
    int64_t batch_count = ne02;
    int64_t stride_a    = nb02;
    int64_t n_calls     = ne13;
    if (ne02 == 1) {
        batch_count = ne03;
        stride_a    = nb03;
        n_calls     = 1;
    } else if (r3 == 1 && (ne03 == 1 || nb03 == ne02*nb02)) {
        batch_count = ne02*ne03;
        n_calls     = 1;
    }

    const fp8_matmul_plan_key key = {
        ctx.device,
        ne01,
        n,
        ne00,
        batch_count,
        batch_count > 1 ? stride_a : 0,
        dst->type,
        weight_scale != nullptr,
    };

    cudaStream_t stream = ctx.stream();
    const int64_t ne_src1 = ggml_nelements(src1);
    ggml_cuda_pool_alloc<uint8_t> src1_fp8(ctx.pool(), ne_src1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool(), 1);

    auto quantize_src1 = [&]() {
        const int64_t s11 = nb11 / nb10;
        const int64_t s12 = nb12 / nb10;
        const int64_t s13 = nb13 / nb10;
        if (src1->type == GGML_TYPE_BF16) {
            fp8_quantize_src1(ctx, (const nv_bfloat16 *) src1->data, src1_fp8.ptr, src1_scale.ptr,
                ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
        } else if (src1->type == GGML_TYPE_F16) {
            fp8_quantize_src1(ctx, (const half *) src1->data, src1_fp8.ptr, src1_scale.ptr,
                ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
        } else {
            GGML_ASSERT(src1->type == GGML_TYPE_F32);
            fp8_quantize_src1(ctx, (const float *) src1->data, src1_fp8.ptr, src1_scale.ptr,
                ne10, ne11, ne12, ne_src1, s11, s12, s13, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    fp8_device_plan_cache & cache = fp8_get_plan_cache(ctx.device);
    std::lock_guard<std::mutex> lock(cache.mtx);

    bool src1_quantized = false;
    auto it = cache.map.find(key);
    if (it == cache.map.end()) {
        if (cache.map.size() >= fp8_device_plan_cache::MAX_ENTRIES) {
            const fp8_matmul_plan_key & evict_key = cache.order[cache.evict_cursor];
            auto ev_it = cache.map.find(evict_key);
            if (ev_it != cache.map.end()) {
                if (ev_it->second.valid) {
                    fp8_destroy_matmul(ev_it->second.op_desc, ev_it->second.a_desc, ev_it->second.b_desc, ev_it->second.d_desc);
                }
                cache.map.erase(ev_it);
            }
            cache.order[cache.evict_cursor] = key;
            cache.evict_cursor = (cache.evict_cursor + 1) % fp8_device_plan_cache::MAX_ENTRIES;
        } else {
            cache.order.push_back(key);
        }

        fp8_matmul_plan plan;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, GGML_CUDA_LT_R_32F));
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &src1_scale.ptr, sizeof(src1_scale.ptr)));
        if (weight_scale) {
            const float * scale_ptr = (const float *) weight_scale->data;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_ptr, sizeof(scale_ptr)));
        }

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, GGML_CUDA_LT_R_8F_E4M3, ne00, ne01, ne00));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, GGML_CUDA_LT_R_8F_E4M3, ne10, n, ne10));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.d_desc, fp8_lt_dst_type(dst->type), ne0, n, ne0));
        if (batch_count > 1) {
            fp8_set_batch(plan.a_desc, batch_count, stride_a);
            fp8_set_batch(plan.b_desc, batch_count, ne10*n);
            fp8_set_batch(plan.d_desc, batch_count, ne0*n);
        }

        cublasLtMatmulPreference_t preference;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        const size_t max_workspace = 32 * 1024 * 1024;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof(max_workspace)));
        constexpr int MAX_HEURISTICS = 24;
        cublasLtMatmulHeuristicResult_t heuristics[MAX_HEURISTICS];
        int returned = 0;
        const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
            ctx.cublaslt_handle(), plan.op_desc, plan.a_desc, plan.b_desc, plan.d_desc, plan.d_desc,
            preference, MAX_HEURISTICS, heuristics, &returned);
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));

        int n_valid = 0;
        cublasLtMatmulHeuristicResult_t valid_h[MAX_HEURISTICS];
        if (status == CUBLAS_STATUS_SUCCESS) {
            for (int hi = 0; hi < returned && hi < MAX_HEURISTICS; ++hi) {
                if (heuristics[hi].state == CUBLAS_STATUS_SUCCESS && heuristics[hi].workspaceSize <= max_workspace) {
                    valid_h[n_valid++] = heuristics[hi];
                }
            }
        }

        if (n_valid == 0) {
            fp8_destroy_matmul(plan.op_desc, plan.a_desc, plan.b_desc, plan.d_desc);
            plan = {};
            plan.valid = false;
        } else {
            plan.heuristic = valid_h[0];
            plan.valid = true;

#if defined(GGML_USE_HIP)
            // On ROCm/hipBLASLt (notably gfx1200 where heuristics fall back to MatchingTag::Others),
            // heuristic[0] can be 2-3x slower than another top-K Tensile solution. Time candidates once per shape outside graph capture.
            static const bool tune_enabled = (getenv("GGML_HIP_FP8_NO_TUNE") == nullptr);
            static const bool tune_debug   = (getenv("GGML_HIP_FP8_TUNE_DEBUG") != nullptr);
            const int64_t total_ops = ne01 * n * ne00 * batch_count * n_calls;
            hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
            const bool not_capturing = (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
                                        cap_status == hipStreamCaptureStatusNone);
            if (tune_enabled && not_capturing && n_valid > 1 && total_ops >= 128LL * 1024 * 1024) {
                quantize_src1();
                src1_quantized = true;

                size_t max_ws = 0;
                for (int ci = 0; ci < n_valid; ++ci) {
                    max_ws = std::max(max_ws, valid_h[ci].workspaceSize);
                }
                ggml_cuda_pool_alloc<uint8_t> tune_ws(ctx.pool());
                void * tune_ws_ptr = max_ws > 0 ? tune_ws.alloc(max_ws) : nullptr;

                hipEvent_t ev_start = nullptr;
                hipEvent_t ev_stop  = nullptr;
                CUDA_CHECK(hipEventCreate(&ev_start));
                CUDA_CHECK(hipEventCreate(&ev_stop));

                const float t_alpha = 1.0f;
                const float t_beta  = 0.0f;
                const int n_timed = total_ops >= 30000000000LL ? 2 : (total_ops >= 2000000000LL ? 3 : 6);
                float best_ms  = 1e30f;
                float algo0_ms = -1.0f;
                int best_idx   = 0;

                for (int ci = 0; ci < n_valid; ++ci) {
                    void * ci_ws = valid_h[ci].workspaceSize > 0 ? tune_ws_ptr : nullptr;
                    const cublasStatus_t w_st = cublasLtMatmul(
                        ctx.cublaslt_handle(), plan.op_desc, &t_alpha,
                        src0->data, plan.a_desc, src1_fp8.ptr, plan.b_desc,
                        &t_beta, dst->data, plan.d_desc, dst->data, plan.d_desc,
                        &valid_h[ci].algo, ci_ws, valid_h[ci].workspaceSize, stream);
                    if (w_st != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    CUDA_CHECK(hipEventRecord(ev_start, stream));
                    bool ok = true;
                    for (int rep = 0; rep < n_timed; ++rep) {
                        if (cublasLtMatmul(
                                ctx.cublaslt_handle(), plan.op_desc, &t_alpha,
                                src0->data, plan.a_desc, src1_fp8.ptr, plan.b_desc,
                                &t_beta, dst->data, plan.d_desc, dst->data, plan.d_desc,
                                &valid_h[ci].algo, ci_ws, valid_h[ci].workspaceSize, stream) != CUBLAS_STATUS_SUCCESS) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        continue;
                    }
                    CUDA_CHECK(hipEventRecord(ev_stop, stream));
                    CUDA_CHECK(hipEventSynchronize(ev_stop));
                    float ms = 0.0f;
                    CUDA_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
                    ms /= (float) n_timed;
                    if (ci == 0) {
                        algo0_ms = ms;
                    }
                    if (ms > 0.0f && ms < best_ms) {
                        best_ms = ms;
                        best_idx = ci;
                        plan.heuristic = valid_h[ci];
                    }
                }

                if (tune_debug) {
                    const double tflops = best_ms > 0.0f ? (2.0 * (double) ne01 * (double) n * (double) ne00 * (double) batch_count) / ((double) best_ms * 1e9) : 0.0;
                    fprintf(stderr, "[fp8-tune] m=%lld n=%lld k=%lld batch=%lld dst=%d n_valid=%d algo0=%.3fms best=%d(ws=%zu) %.3fms (%.2f TF)\n",
                        (long long) ne01, (long long) n, (long long) ne00, (long long) batch_count,
                        (int) dst->type, n_valid, algo0_ms, best_idx, plan.heuristic.workspaceSize, best_ms, tflops);
                }

                CUDA_CHECK(hipEventDestroy(ev_stop));
                CUDA_CHECK(hipEventDestroy(ev_start));
            }
#endif
        }
        it = cache.map.emplace(key, plan).first;
    } else if (it->second.valid) {
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            it->second.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &src1_scale.ptr, sizeof(src1_scale.ptr)));
        if (weight_scale) {
            const float * scale_ptr = (const float *) weight_scale->data;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                it->second.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_ptr, sizeof(scale_ptr)));
        }
    }

    const fp8_matmul_plan & plan = it->second;
    if (!plan.valid) {
        return false;
    }

    if (!src1_quantized) {
        quantize_src1();
    }

    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool());
    void * workspace_ptr = plan.heuristic.workspaceSize > 0 ? workspace.alloc(plan.heuristic.workspaceSize) : nullptr;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int64_t i3 = 0; i3 < n_calls; ++i3) {
        const char * a = (const char *) src0->data + (i3/r3)*nb03;
        const uint8_t * b = src1_fp8.ptr + i3*ne12*ne11*ne10;
        void * d = (char *) dst->data + i3*dst->nb[3];
        CUBLAS_CHECK(cublasLtMatmul(ctx.cublaslt_handle(), plan.op_desc, &alpha, a, plan.a_desc, b, plan.b_desc,
            &beta, d, plan.d_desc, d, plan.d_desc, &plan.heuristic.algo, workspace_ptr, plan.heuristic.workspaceSize, stream));
    }

    return true;
}

#else

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale);
    return false;
}

#endif
