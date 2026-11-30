#include "common.cuh"
#include "ggml.h"
#include "softmax.cuh"

#ifdef GGML_USE_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#endif // GGML_USE_HIP

#include <cstdint>
#include <utility>

template <typename T>
static __device__ __forceinline__ float t2f32(T val) {
    return (float) val;
}

template <>
__device__ float __forceinline__ t2f32<half>(half val) {
    return __half2float(val);
}

struct soft_max_params {

    int64_t nheads;
    uint32_t n_head_log2;
    int64_t ncols;
    int64_t nrows_x;
    int64_t nrows_y;
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    int64_t nb11;
    int64_t nb12;
    int64_t nb13;

    int64_t ne12;
    int64_t ne13;
    float scale;
    float max_bias;
    float m0;
    float m1;
};

// Fast block reduction using a dedicated small static shared buffer and narrow warp reduction.
// Using separate shared buffers for MAX and SUM eliminates the extra __syncthreads() barrier
// between the two reductions in register-only kernels.
template <int BLOCK_SIZE>
static __device__ __forceinline__ float fast_block_reduce_max(float val, float * buf) {
    val = warp_reduce_max<WARP_SIZE>(val);
    if constexpr (BLOCK_SIZE > WARP_SIZE) {
        constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            buf[warp_id] = val;
        }
        __syncthreads();
        val = (lane_id < NWARPS) ? buf[lane_id] : -INFINITY;
        val = warp_reduce_max<NWARPS>(val);
        val = __shfl_sync(0xffffffff, val, 0);
    }
    return val;
}

template <int BLOCK_SIZE>
static __device__ __forceinline__ float fast_block_reduce_sum(float val, float * buf) {
    val = warp_reduce_sum<WARP_SIZE>(val);
    if constexpr (BLOCK_SIZE > WARP_SIZE) {
        constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            buf[warp_id] = val;
        }
        __syncthreads();
        val = (lane_id < NWARPS) ? buf[lane_id] : 0.0f;
        val = warp_reduce_sum<NWARPS>(val);
        val = __shfl_sync(0xffffffff, val, 0);
    }
    return val;
}

// Register-only softmax forward kernel for any dynamic ncols <= BLOCK_SIZE * MAX_ILP.
// Eliminates 100% of intermediate shared-memory vals[] staging (both power-of-2 and
// non-power-of-2 ncols such as 15, 16, 1023, 1024, etc.), uses compact block sizes
// (32 / 128 / 256) to minimize barrier overhead & maximize ILP/occupancy, and uses
// separate tiny static smem buffers for MAX and SUM to avoid any extra __syncthreads().
template <int BLOCK_SIZE, int MAX_ILP, bool EXACT_FIT, typename T>
static __global__ void soft_max_f32_reg(
        const float * x, const T * mask, const float * sinks, float * dst, const soft_max_params p) {
    const int ncols = (int) p.ncols;
    const int tid   = threadIdx.x;

    const int64_t i03 = blockIdx.z;
    const int64_t i02 = blockIdx.y;
    const int64_t i01 = blockIdx.x;
    const int rowx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;

    const int64_t i11 = i01;
    const int64_t i12 = i02 % p.ne12;
    const int64_t i13 = i03 % p.ne13;

    x    += int64_t(rowx) * ncols;
    mask += (i11*p.nb11 + i12*p.nb12 + i13*p.nb13) / sizeof(T) * (mask != nullptr);
    dst  += int64_t(rowx) * ncols;

    const float slope = get_alibi_slope(p.max_bias, i02, p.n_head_log2, p.m0, p.m1);

    constexpr int NWARPS = BLOCK_SIZE > WARP_SIZE ? (BLOCK_SIZE / WARP_SIZE) : 1;
    __shared__ float buf_max[NWARPS];
    __shared__ float buf_sum[NWARPS];

    float max_val = sinks ? sinks[i02] : -INFINITY;
    float local_vals[MAX_ILP];

    // Phase 1: load elements into registers and compute thread-local max.
#pragma unroll
    for (int i = 0; i < MAX_ILP; ++i) {
        const int col = i * BLOCK_SIZE + tid;
        if (EXACT_FIT || col < ncols) {
            const float val = x[col] * p.scale + (mask ? slope * t2f32(mask[col]) : 0.0f);
            local_vals[i] = val;
            max_val = fmaxf(max_val, val);
        }
    }

    max_val = fast_block_reduce_max<BLOCK_SIZE>(max_val, buf_max);

    // Phase 2: exponentiate in registers and accumulate thread-local sum.
    // Separate buf_max / buf_sum means no extra __syncthreads() is required here.
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_ILP; ++i) {
        const int col = i * BLOCK_SIZE + tid;
        if (EXACT_FIT || col < ncols) {
            const float val = expf(local_vals[i] - max_val);
            local_vals[i] = val;
            sum += val;
        }
    }

    sum = fast_block_reduce_sum<BLOCK_SIZE>(sum, buf_sum);

    if (sinks) {
        sum += expf(sinks[i02] - max_val);
    }

    const float inv_sum = 1.0f / sum;

    // Phase 3: normalize from registers and write dst once.
#pragma unroll
    for (int i = 0; i < MAX_ILP; ++i) {
        const int col = i * BLOCK_SIZE + tid;
        if (EXACT_FIT || col < ncols) {
            dst[col] = local_vals[i] * inv_sum;
        }
    }
}

// 2-pass Online Softmax for large ncols (> 4096, non-cooperative path).
// Eliminates all intermediate global-memory dst[] staging (was 3 writes + 2 reads of dst[],
// now 0 intermediate writes and 1 final write of dst[]). Safe for inplace (x == dst).
template <int BLOCK_SIZE, typename T>
static __global__ void soft_max_f32_online(
        const float * x, const T * mask, const float * sinks, float * dst, const soft_max_params p) {
    const int ncols = (int) p.ncols;
    const int tid   = threadIdx.x;

    const int64_t i03 = blockIdx.z;
    const int64_t i02 = blockIdx.y;
    const int64_t i01 = blockIdx.x;
    const int rowx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;

    const int64_t i11 = i01;
    const int64_t i12 = i02 % p.ne12;
    const int64_t i13 = i03 % p.ne13;

    x    += int64_t(rowx) * ncols;
    mask += (i11*p.nb11 + i12*p.nb12 + i13*p.nb13) / sizeof(T) * (mask != nullptr);
    dst  += int64_t(rowx) * ncols;

    const float slope = get_alibi_slope(p.max_bias, i02, p.n_head_log2, p.m0, p.m1);

    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float buf_max[NWARPS];
    __shared__ float buf_sum[NWARPS];

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: single pass computing online (local_max, local_sum) in registers — zero dst[] writes.
    constexpr int UNROLL = 4;
    const int stride = BLOCK_SIZE * UNROLL;
    int col0 = tid;
    for (; col0 + (UNROLL - 1) * BLOCK_SIZE < ncols; col0 += stride) {
        float vs[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int c = col0 + u * BLOCK_SIZE;
            vs[u] = x[c] * p.scale + (mask ? slope * t2f32(mask[c]) : 0.0f);
        }
        float chunk_max = local_max;
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            chunk_max = fmaxf(chunk_max, vs[u]);
        }
        if (chunk_max > -INFINITY) {
            if (chunk_max > local_max) {
                local_sum = (local_max > -INFINITY) ? (local_sum * expf(local_max - chunk_max)) : 0.0f;
                local_max = chunk_max;
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                local_sum += expf(vs[u] - local_max);
            }
        }
    }
    for (; col0 < ncols; col0 += BLOCK_SIZE) {
        const float val = x[col0] * p.scale + (mask ? slope * t2f32(mask[col0]) : 0.0f);
        if (val > local_max) {
            local_sum = (local_max > -INFINITY) ? (local_sum * expf(local_max - val) + 1.0f) : 1.0f;
            local_max = val;
        } else if (val > -INFINITY) {
            local_sum += expf(val - local_max);
        }
    }

    float global_max = fast_block_reduce_max<BLOCK_SIZE>(local_max, buf_max);
    if (sinks) {
        global_max = fmaxf(global_max, sinks[i02]);
    }

    const float rescaled = (local_max > -INFINITY) ? (local_sum * expf(local_max - global_max)) : 0.0f;
    float global_sum = fast_block_reduce_sum<BLOCK_SIZE>(rescaled, buf_sum);
    if (sinks) {
        global_sum += expf(sinks[i02] - global_max);
    }

    const float inv_sum = 1.0f / global_sum;

    // Pass 2: compute normalized softmax directly from L2-hot x/mask and write dst once.
    col0 = tid;
    for (; col0 + (UNROLL - 1) * BLOCK_SIZE < ncols; col0 += stride) {
        float vs[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int c = col0 + u * BLOCK_SIZE;
            vs[u] = x[c] * p.scale + (mask ? slope * t2f32(mask[c]) : 0.0f);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int c = col0 + u * BLOCK_SIZE;
            dst[c] = expf(vs[u] - global_max) * inv_sum;
        }
    }
    for (; col0 < ncols; col0 += BLOCK_SIZE) {
        const float val = x[col0] * p.scale + (mask ? slope * t2f32(mask[col0]) : 0.0f);
        dst[col0] = expf(val - global_max) * inv_sum;
    }
}

// Cooperative grid-wide Online Softmax for very long rows (e.g., vocab softmax).
// Reduces 3 passes + 2 g.sync() + 2 global dst[] writes/reads down to 2 passes + 1 g.sync() + 1 dst[] write.
static __device__ void soft_max_f32_parallelize_cols_single_row(const float * x,
                                                                float * dst,
                                                                float * __restrict__ tmp_maxs,
                                                                float * __restrict__ tmp_sums,
                                                                const soft_max_params p) {
    namespace cg = cooperative_groups;

    const cg::grid_group g = cg::this_grid();

    const int tid               = threadIdx.x;
    const int col_start         = blockIdx.x * blockDim.x + tid;
    const int n_elem_per_thread = 4;

    float     local_vals[n_elem_per_thread];
    float     local_max = -INFINITY;
    float     local_sum = 0.0f;
    const int step_size = gridDim.x * blockDim.x;
    __shared__ float buf_max[8];
    __shared__ float buf_sum[8];

    // Pass 1: online (local_max, local_sum) in registers — zero dst[] writes.
    for (int col = col_start; col < p.ncols; col += step_size * n_elem_per_thread) {
        float chunk_max = local_max;
#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col + i * step_size;
            local_vals[i] = idx < p.ncols ? x[idx] : -INFINITY;
            chunk_max = fmaxf(chunk_max, local_vals[i]);
        }
        if (chunk_max > -INFINITY) {
            if (chunk_max > local_max) {
                local_sum = (local_max > -INFINITY) ? (local_sum * expf(local_max - chunk_max)) : 0.0f;
                local_max = chunk_max;
            }
#pragma unroll
            for (int i = 0; i < n_elem_per_thread; i++) {
                const int idx = col + i * step_size;
                if (idx < p.ncols) {
                    local_sum += expf(local_vals[i] - local_max);
                }
            }
        }
    }

    // CTA-level online reduction
    const float cta_max = fast_block_reduce_max<8 * WARP_SIZE>(local_max, buf_max);
    const float cta_rescaled = (local_max > -INFINITY) ? (local_sum * expf(local_max - cta_max)) : 0.0f;
    const float cta_sum = fast_block_reduce_sum<8 * WARP_SIZE>(cta_rescaled, buf_sum);

    if (tid == 0) {
        tmp_maxs[blockIdx.x] = cta_max;
        tmp_sums[blockIdx.x] = cta_sum;
    }
    g.sync();

    // Combine CTA-level (max, sum) across the grid after a SINGLE g.sync()!
    // Use separate shared buffers (buf_max2/buf_sum2) so no extra __syncthreads() is needed
    // between the CTA-level reduce and the grid-level reduce.
    __shared__ float buf_max2[8];
    __shared__ float buf_sum2[8];
    assert(gridDim.x <= blockDim.x);
    const float m_i = (tid < gridDim.x) ? tmp_maxs[tid] : -INFINITY;
    const float s_i = (tid < gridDim.x) ? tmp_sums[tid] : 0.0f;
    const float global_max = fast_block_reduce_max<8 * WARP_SIZE>(m_i, buf_max2);
    const float s_rescaled = (m_i > -INFINITY) ? (s_i * expf(m_i - global_max)) : 0.0f;
    const float global_sum = fast_block_reduce_sum<8 * WARP_SIZE>(s_rescaled, buf_sum2);
    const float inv_sum = 1.0f / global_sum;

    // Pass 2: compute normalized output and write dst ONCE.
    for (int col = col_start; col < p.ncols; col += step_size * n_elem_per_thread) {
#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col + i * step_size;
            local_vals[i] = idx < p.ncols ? x[idx] : -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col + i * step_size;
            if (idx < p.ncols) {
                dst[idx] = expf(local_vals[i] - global_max) * inv_sum;
            }
        }
    }
}

__launch_bounds__(8*WARP_SIZE, 1) static __global__ void soft_max_f32_parallelize_cols(const float * x,
                                                     float * dst,
                                                     float * __restrict__ tmp_maxs,
                                                     float * __restrict__ tmp_sums,
                                                     const soft_max_params p) {
    for (int rowx = 0; rowx < p.ne01 * p.ne02 * p.ne03; rowx++) {
        soft_max_f32_parallelize_cols_single_row(x + int64_t(rowx) * p.ncols, dst + int64_t(rowx) * p.ncols, tmp_maxs,
                                                 tmp_sums, p);
    }
}

template <int ncols_template = 0, int block_size_template = 0>
static __global__ void soft_max_back_f32(
        const float * grad, const float * dstf, float * dst, const int ncols, const float scale) {
    const int tid  = threadIdx.x;
    const int rowx = blockIdx.x;

    const int actual_ncols = (ncols_template == 0) ? ncols : ncols_template;
    const int block_size   = (block_size_template == 0) ? blockDim.x : block_size_template;

    grad += int64_t(rowx) * actual_ncols;
    dstf += int64_t(rowx) * actual_ncols;
    dst  += int64_t(rowx) * actual_ncols;

    constexpr int ILP = (ncols_template > 0 && block_size_template > 0)
                        ? (ncols_template + block_size_template - 1) / block_size_template
                        : 0;

    constexpr int MAX_REG_BACK = 16;

    float dgf_dot = 0.0f;
    extern __shared__ float buf_iw[];

    if constexpr (ILP > 0 && ILP <= MAX_REG_BACK) {
        float r_grad[ILP];
        float r_dstf[ILP];

        #pragma unroll
        for (int i = 0; i < ILP; ++i) {
            const int col = i * block_size + tid;
            if (col < ncols_template) {
                r_grad[i] = grad[col];
                r_dstf[i] = dstf[col];
                dgf_dot += r_grad[i] * r_dstf[i];
            }
        }

        dgf_dot = block_reduce<block_reduce_method::SUM, block_size_template>(dgf_dot, buf_iw);

        #pragma unroll
        for (int i = 0; i < ILP; ++i) {
            const int col = i * block_size + tid;
            if (col < ncols_template) {
                dst[col] = scale * (r_grad[i] - dgf_dot) * r_dstf[i];
            }
        }
    } else {
        for (int col = tid; col < actual_ncols; col += block_size) {
            dgf_dot += grad[col] * dstf[col];
        }

        dgf_dot = block_reduce<block_reduce_method::SUM, 0>(dgf_dot, buf_iw);

        for (int col = tid; col < actual_ncols; col += block_size) {
            dst[col] = scale * (grad[col] - dgf_dot) * dstf[col];
        }
    }
}

template <typename T>
static void soft_max_f32_cuda(const float *                                x,
                              const T *                                    mask,
                              const float *                                sinks,
                              float *                                      dst,
                              const soft_max_params &                      params,
                              cudaStream_t                                 stream,
                              [[maybe_unused]] ggml_backend_cuda_context & ctx) {
    const int64_t ncols_x = params.ncols;
    const dim3 block_nums(params.ne01, params.ne02, params.ne03);
    static_assert(CUDA_SOFT_MAX_BLOCK_SIZE == 1024, "These values need to be adjusted.");

    // Register-only dispatch covering ALL ncols <= 4096 (both power-of-2 and dynamic sizes),
    // with zero dynamic shared memory and compact warp counts.
    if (ncols_x <= 32) {
        if (ncols_x == 32) {
            soft_max_f32_reg<32, 1, true, T><<<block_nums, dim3(32, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        } else {
            soft_max_f32_reg<32, 1, false, T><<<block_nums, dim3(32, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        }
        return;
    }
    if (ncols_x <= 128) {
        soft_max_f32_reg<64, 2, false, T><<<block_nums, dim3(64, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        return;
    }
    if (ncols_x <= 512) {
        soft_max_f32_reg<128, 4, false, T><<<block_nums, dim3(128, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        return;
    }
    if (ncols_x <= 1024) {
        if (ncols_x == 1024) {
            soft_max_f32_reg<256, 4, true, T><<<block_nums, dim3(256, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        } else {
            soft_max_f32_reg<256, 4, false, T><<<block_nums, dim3(256, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        }
        return;
    }
    if (ncols_x <= 2048) {
        soft_max_f32_reg<256, 8, false, T><<<block_nums, dim3(256, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        return;
    }
    if (ncols_x <= 4096) {
        soft_max_f32_reg<256, 16, false, T><<<block_nums, dim3(256, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
        return;
    }

    const int id = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[id].supports_cooperative_launch &&
        ncols_x / (params.ne01 * params.ne02 * params.ne03) > 8192 && mask == nullptr && sinks == nullptr &&
        params.scale == 1.0f && params.max_bias == 0.0f) {
        ggml_cuda_pool_alloc<float> tmp_maxs_alloc(ctx.pool(), ggml_cuda_info().devices[id].nsm * sizeof(float));
        ggml_cuda_pool_alloc<float> tmp_sums_alloc(ctx.pool(), ggml_cuda_info().devices[id].nsm * sizeof(float));

        void * kernel_args[] = { (void *) &x, (void *) &dst, (void *) &tmp_maxs_alloc.ptr,
                                 (void *) &tmp_sums_alloc.ptr, (void *) const_cast<soft_max_params *>(&params) };
        CUDA_CHECK(cudaLaunchCooperativeKernel((void *) soft_max_f32_parallelize_cols,
                                               dim3(ggml_cuda_info().devices[id].nsm, 1, 1),
                                               dim3(WARP_SIZE * 8, 1, 1), kernel_args, 0, stream));
    } else {
        soft_max_f32_online<1024, T><<<block_nums, dim3(1024, 1, 1), 0, stream>>>(x, mask, sinks, dst, params);
    }
}

static void soft_max_back_f32_cuda(
    const float * grad, const float * dstf, float * dst,
    const int ncols, const int nrows, const float scale, cudaStream_t stream) {

    int nth = WARP_SIZE;
    while (nth < ncols && nth < 1024) nth *= 2;

    const dim3 block_dims(nth, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t nbytes_shared = WARP_SIZE * sizeof(float);

    switch (ncols) {
        case 15:
            soft_max_back_f32<15, 32><<<block_nums, 32, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        case 16:
            soft_max_back_f32<16, 32><<<block_nums, 32, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        case 128:
            soft_max_back_f32<128, 128><<<block_nums, 128, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        case 256:
            soft_max_back_f32<256, 256><<<block_nums, 256, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        case 1023:
            soft_max_back_f32<1023, 1024><<<block_nums, 1024, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        case 1024:
            soft_max_back_f32<1024, 1024><<<block_nums, 1024, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
        default:
            soft_max_back_f32<0, 0><<<block_nums, block_dims, nbytes_shared, stream>>>(grad, dstf, dst, ncols, scale);
            break;
    }
}

void ggml_cuda_op_soft_max(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *) src0->data;
    const void  * src1_d = src1 ? (const void *) src1->data : nullptr;
    const void  * src2_d = src2 ? (const void *) src2->data : nullptr;
    float       *  dst_d = (float *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(!src1 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32);

    const int64_t nrows_x = ggml_nrows(src0);
    const int64_t nrows_y = src0->ne[1];
    const int64_t ne00    = src0->ne[0];

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    soft_max_params params = {};
    params.nheads      = src0->ne[2];
    params.n_head_log2 = n_head_log2;
    params.ncols       = ne00;
    params.nrows_x     = nrows_x;
    params.nrows_y     = nrows_y;
    params.ne00        = src0->ne[0];
    params.ne01        = src0->ne[1];
    params.ne02        = src0->ne[2];
    params.ne03        = src0->ne[3];
    params.nb11        = nb11;
    params.nb12        = nb12;
    params.nb13        = nb13;
    params.ne12        = ne12;
    params.ne13        = ne13;
    params.scale       = scale;
    params.max_bias    = max_bias;
    params.m0          = m0;
    params.m1          = m1;

    if (use_f16) {
        soft_max_f32_cuda(src0_d, (const half *) src1_d, (const float *) src2_d, dst_d, params, stream, ctx);
    } else {
        soft_max_f32_cuda(src0_d, (const float *) src1_d, (const float *) src2_d, dst_d, params, stream, ctx);
    }
}

void ggml_cuda_op_soft_max_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    soft_max_back_f32_cuda(src0_d, src1_d, dst_d, ncols, nrows, scale, stream);
}
