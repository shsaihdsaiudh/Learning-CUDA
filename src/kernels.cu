#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(PLATFORM_METAX)
#include <common/maca_fp16.h>
#elif defined(PLATFORM_MOORE)
#include <musa_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#include "../tester/utils.h"

#if defined(PLATFORM_METAX)
#define DEVICE_MALLOC mcMalloc
#define DEVICE_MEMCPY mcMemcpy
#define DEVICE_MEMSET mcMemset
#define DEVICE_FREE mcFree
#define DEVICE_GET_LAST_ERROR mcGetLastError
#define DEVICE_MEMCPY_HOST_TO_DEVICE mcMemcpyHostToDevice
#define DEVICE_MEMCPY_DEVICE_TO_HOST mcMemcpyDeviceToHost
#elif defined(PLATFORM_MOORE)
#define DEVICE_MALLOC musaMalloc
#define DEVICE_MEMCPY musaMemcpy
#define DEVICE_MEMSET musaMemset
#define DEVICE_FREE musaFree
#define DEVICE_GET_LAST_ERROR musaGetLastError
#define DEVICE_MEMCPY_HOST_TO_DEVICE musaMemcpyHostToDevice
#define DEVICE_MEMCPY_DEVICE_TO_HOST musaMemcpyDeviceToHost
#else
#define DEVICE_MALLOC cudaMalloc
#define DEVICE_MEMCPY cudaMemcpy
#define DEVICE_MEMSET cudaMemset
#define DEVICE_FREE cudaFree
#define DEVICE_GET_LAST_ERROR cudaGetLastError
#define DEVICE_MEMCPY_HOST_TO_DEVICE cudaMemcpyHostToDevice
#define DEVICE_MEMCPY_DEVICE_TO_HOST cudaMemcpyDeviceToHost
#endif

namespace {

// One block handles one row of the RMSNorm input. A fixed power-of-two block
// size keeps the in-block tree reduction valid regardless of hidden_dim.
constexpr int kRmsNormBlockSize = 256;
#if defined(PLATFORM_METAX)
constexpr int kDefaultSubwarpSize = 64;
#else
// CoreX exposes a CUDA-compatible 32-lane logical shuffle partition even
// though the hardware warp is wider. Keeping Iluvatar at this proven width
// also keeps the 32-bit shuffle mask valid.
constexpr int kDefaultSubwarpSize = 32;
#endif
constexpr int kDefaultAttentionWarpsPerBlock = 4;
constexpr int kAttentionBlockSize =
    kDefaultSubwarpSize * kDefaultAttentionWarpsPerBlock;
#if defined(PLATFORM_NVIDIA)
constexpr int kHalfAttentionWarpsPerBlock = 8;
#else
constexpr int kHalfAttentionWarpsPerBlock =
    kDefaultAttentionWarpsPerBlock;
#endif

// fp16-safe host<->float conversion helpers, shared by rmsNorm and attention.
// `static_cast<half>` is not portable across all vendor fp16 headers, so route
// half through the explicit intrinsics and keep other types as a plain cast.
template <typename T>
__device__ __forceinline__ float toFloat(T value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float toFloat<half>(half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float value) {
  return static_cast<T>(value);
}

template <>
__device__ __forceinline__ half fromFloat<half>(float value) {
  return __float2half_rn(value);
}

// RMSNorm over the last dimension. Each block owns one row and cooperatively
// computes the sum of squares, then rescales every element:
//
//   mean_square = sum_j input[i, j]^2 / hidden_dim
//   output[i, j] = input[i, j] * rsqrt(mean_square + eps) * weight[j]
//
// All accumulation is performed in float even for the half specialization so
// the mean-square is not degraded by low-precision summation.
template <typename T>
__global__ void rmsNormKernel(const T* __restrict__ input,
                              const T* __restrict__ weight,
                              T* __restrict__ output, size_t hidden_dim,
                              float eps) {
  __shared__ float partial_sums[kRmsNormBlockSize];

  const size_t row = blockIdx.x;
  const size_t row_base = row * hidden_dim;

  // Pass 1: each thread accumulates the squares of its strided slice.
  float thread_sum = 0.0f;
  for (size_t col = threadIdx.x; col < hidden_dim; col += blockDim.x) {
    const float value = toFloat(input[row_base + col]);
    thread_sum = fmaf(value, value, thread_sum);
  }
  partial_sums[threadIdx.x] = thread_sum;
  __syncthreads();

  // In-block tree reduction to obtain the row's total sum of squares.
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + offset];
    }
    __syncthreads();
  }

  // Broadcast the reciprocal RMS scale to every thread via shared memory.
  __shared__ float inverse_rms;
  if (threadIdx.x == 0) {
    const float mean_square =
        partial_sums[0] / static_cast<float>(hidden_dim);
    inverse_rms = rsqrtf(mean_square + eps);
  }
  __syncthreads();

  // Pass 2: rescale each element and apply the per-column weight.
  for (size_t col = threadIdx.x; col < hidden_dim; col += blockDim.x) {
    const float value = toFloat(input[row_base + col]);
    const float scaled = value * inverse_rms * toFloat(weight[col]);
    output[row_base + col] = fromFloat<T>(scaled);
  }
}

size_t checkedProduct(std::initializer_list<size_t> dimensions) {
  size_t product = 1;
  for (const size_t dimension : dimensions) {
    if (dimension != 0 &&
        product > std::numeric_limits<size_t>::max() / dimension) {
      throw std::overflow_error("tensor dimensions overflow size_t");
    }
    product *= dimension;
  }
  return product;
}

// ---------------------------------------------------------------------------
// Flash-attention kernel selection
//
// Three kernels trade off numerical order against memory efficiency. The
// launch helpers below pick one per (data type, platform, head_dim):
//
//   warpFlashAttentionKernel  - warp-per-row online softmax. Coalesced K/V
//                               loads + shuffle reductions. Used for `half`
//                               on every platform (the looser half tolerance
//                               makes the parallel reduction order safe).
//   tiledFlashAttentionKernel - warp-per-row, but each lane computes one
//                               key's dot product in the reference's
//                               dimension order. Trades coalescing for float
//                               accuracy. Used for `float` on all platforms
//                               except the Moore small-row case below.
//   flashAttentionKernel      - block-per-row, keeps only one row's scores in
//                               shared memory. Used (a) as the portable
//                               fallback for uncommon head_dim (not a power of
//                               two up to 128), and (b) on Moore when the row
//                               fits the 48KB shared-memory budget, where its
//                               strict two-pass float order matches the tester.
// ---------------------------------------------------------------------------
template <typename T, int kHeadDim, int kWarpsPerBlock, int kSubwarpSize>
__global__ __launch_bounds__(kSubwarpSize * kWarpsPerBlock) void
warpFlashAttentionKernel(const T* __restrict__ query,
                         const T* __restrict__ key,
                         const T* __restrict__ value,
                         T* __restrict__ output, int target_seq_len,
                         int src_seq_len, int query_heads, int kv_heads,
                         bool is_causal, size_t row_count) {
  // Independent warps share a block. A warp owns one [B, T, Hq] row, keeps Q
  // and the output accumulator in registers, and applies online softmax while
  // walking K/V. No O(T*S) score tensor is materialized.
  const int lane = threadIdx.x & (kSubwarpSize - 1);
  const int warp = threadIdx.x / kSubwarpSize;
  const size_t row_index =
      static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (row_index >= row_count) {
    return;
  }

  const int query_head = static_cast<int>(row_index % query_heads);
  const size_t sequence_row = row_index / query_heads;
  const int query_index = static_cast<int>(sequence_row % target_seq_len);
  const int batch_index = static_cast<int>(sequence_row / target_seq_len);
  const int kv_head = query_head / (query_heads / kv_heads);
  const size_t query_base = row_index * kHeadDim;

  constexpr int kValuesPerLane =
      (kHeadDim + kSubwarpSize - 1) / kSubwarpSize;
  float query_values[kValuesPerLane];
  float output_values[kValuesPerLane];
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dimension = lane + item * kSubwarpSize;
    query_values[item] =
        dimension < kHeadDim
            ? toFloat(query[query_base + dimension])
            : 0.0f;
    output_values[item] = 0.0f;
  }

  float running_max = -INFINITY;
  float normalizer = 0.0f;
  const int key_count =
      is_causal && query_index + 1 < src_seq_len ? query_index + 1
                                                 : src_seq_len;
  const float score_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));
#if defined(PLATFORM_METAX)
  constexpr maca_uint64_t kFullWarpMask = ~maca_uint64_t{0};
#else
  constexpr unsigned kFullWarpMask = 0xffffffffu;
#endif

  for (int key_index = 0; key_index < key_count; ++key_index) {
    const size_t kv_base =
        ((static_cast<size_t>(batch_index) * src_seq_len + key_index) *
             kv_heads +
         kv_head) *
        kHeadDim;

    float score = 0.0f;
#pragma unroll
    for (int item = 0; item < kValuesPerLane; ++item) {
      const int dimension = lane + item * kSubwarpSize;
      if (dimension < kHeadDim) {
        score = fmaf(query_values[item],
                     toFloat(key[kv_base + dimension]), score);
      }
    }
#pragma unroll
    for (int offset = kSubwarpSize / 2; offset > 0; offset /= 2) {
      score +=
          __shfl_down_sync(kFullWarpMask, score, offset, kSubwarpSize);
    }

    float previous_scale = 0.0f;
    float current_weight = 0.0f;
    if (lane == 0) {
      score *= score_scale;
      // Exactly one exponential is needed per key. When a new maximum is
      // found, previous output/normalizer values are rescaled in place.
      if (score > running_max) {
        previous_scale = expf(running_max - score);
        current_weight = 1.0f;
        running_max = score;
        normalizer = normalizer * previous_scale + 1.0f;
      } else {
        previous_scale = 1.0f;
        current_weight = expf(score - running_max);
        normalizer += current_weight;
      }
    }
    previous_scale =
        __shfl_sync(kFullWarpMask, previous_scale, 0, kSubwarpSize);
    current_weight =
        __shfl_sync(kFullWarpMask, current_weight, 0, kSubwarpSize);

#pragma unroll
    for (int item = 0; item < kValuesPerLane; ++item) {
      const int dimension = lane + item * kSubwarpSize;
      if (dimension < kHeadDim) {
        output_values[item] =
            fmaf(current_weight, toFloat(value[kv_base + dimension]),
                 output_values[item] * previous_scale);
      }
    }
  }

  float inverse_normalizer = lane == 0 ? 1.0f / normalizer : 0.0f;
  inverse_normalizer =
      __shfl_sync(kFullWarpMask, inverse_normalizer, 0, kSubwarpSize);
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dimension = lane + item * kSubwarpSize;
    if (dimension < kHeadDim) {
      output[query_base + dimension] =
          fromFloat<T>(output_values[item] * inverse_normalizer);
    }
  }
}

template <typename T, int kHeadDim, int kWarpsPerBlock, int kSubwarpSize>
__global__ __launch_bounds__(kSubwarpSize * kWarpsPerBlock) void
tiledFlashAttentionKernel(const T* __restrict__ query,
                          const T* __restrict__ key,
                          const T* __restrict__ value,
                          T* __restrict__ output, int target_seq_len,
                          int src_seq_len, int query_heads, int kv_heads,
                          bool is_causal, size_t row_count) {
  // A lane computes one QK score at a time, preserving the reference's
  // dimension order. The warp then consumes a tile of scores together.
  // This keeps float accuracy without serializing different source tokens.
  const int lane = threadIdx.x & (kSubwarpSize - 1);
  const int warp = threadIdx.x / kSubwarpSize;
  const size_t row_index =
      static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (row_index >= row_count) {
    return;
  }

  const int query_head = static_cast<int>(row_index % query_heads);
  const size_t sequence_row = row_index / query_heads;
  const int query_index = static_cast<int>(sequence_row % target_seq_len);
  const int batch_index = static_cast<int>(sequence_row / target_seq_len);
  const int kv_head = query_head / (query_heads / kv_heads);
  const size_t query_base = row_index * kHeadDim;

  __shared__ float shared_query[kWarpsPerBlock][kHeadDim];
  __shared__ float shared_weights[kWarpsPerBlock][kSubwarpSize];
  constexpr int kValuesPerLane =
      (kHeadDim + kSubwarpSize - 1) / kSubwarpSize;
  float output_values[kValuesPerLane] = {};
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dimension = lane + item * kSubwarpSize;
    if (dimension < kHeadDim) {
      shared_query[warp][dimension] =
          toFloat(query[query_base + dimension]);
    }
  }
#if defined(PLATFORM_METAX)
  constexpr maca_uint64_t kFullWarpMask = ~maca_uint64_t{0};
#else
  constexpr unsigned kFullWarpMask = 0xffffffffu;
#endif
  __syncwarp(kFullWarpMask);

  const int key_count =
      is_causal && query_index + 1 < src_seq_len ? query_index + 1
                                                 : src_seq_len;
  const float score_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));
  float running_max = -INFINITY;
  float normalizer = 0.0f;

  for (int key_tile = 0; key_tile < key_count; key_tile += kSubwarpSize) {
    const int remaining_keys = key_count - key_tile;
    const int tile_size =
        remaining_keys < kSubwarpSize ? remaining_keys : kSubwarpSize;
    const int key_index = key_tile + lane;
    float score = -INFINITY;
    if (key_index < key_count) {
      const size_t key_base =
          ((static_cast<size_t>(batch_index) * src_seq_len + key_index) *
               kv_heads +
           kv_head) *
          kHeadDim;
      score = 0.0f;
#pragma unroll
      for (int dimension = 0; dimension < kHeadDim; ++dimension) {
        score = fmaf(shared_query[warp][dimension],
                     toFloat(key[key_base + dimension]), score);
      }
      score *= score_scale;
    }

    float tile_max = score;
#pragma unroll
    for (int offset = kSubwarpSize / 2; offset > 0; offset /= 2) {
      tile_max = fmaxf(
          tile_max,
          __shfl_down_sync(kFullWarpMask, tile_max, offset, kSubwarpSize));
    }

    float next_max = 0.0f;
    float previous_scale = 0.0f;
    if (lane == 0) {
      next_max = fmaxf(running_max, tile_max);
      previous_scale = expf(running_max - next_max);
      normalizer *= previous_scale;
      running_max = next_max;
    }
    next_max = __shfl_sync(kFullWarpMask, next_max, 0, kSubwarpSize);
    previous_scale =
        __shfl_sync(kFullWarpMask, previous_scale, 0, kSubwarpSize);

#pragma unroll
    for (int item = 0; item < kValuesPerLane; ++item) {
      output_values[item] *= previous_scale;
    }

    // Exponentials are independent, so calculate one per lane. Lane 0 still
    // accumulates the resulting weights in source-token order to preserve the
    // reference's floating-point summation behavior.
    if (lane < tile_size) {
      shared_weights[warp][lane] = expf(score - next_max);
    }
    __syncwarp(kFullWarpMask);
    if (lane == 0) {
      for (int owner = 0; owner < tile_size; ++owner) {
        normalizer += shared_weights[warp][owner];
      }
    }

#pragma unroll
    for (int item = 0; item < kValuesPerLane; ++item) {
      const int dimension = lane + item * kSubwarpSize;
      if (dimension < kHeadDim) {
        float accumulator = output_values[item];
        for (int item_key = 0; item_key < tile_size; ++item_key) {
          const int value_key = key_tile + item_key;
          const size_t value_index =
              ((static_cast<size_t>(batch_index) * src_seq_len + value_key) *
                   kv_heads +
               kv_head) *
                  kHeadDim +
              dimension;
          accumulator =
              fmaf(shared_weights[warp][item_key],
                   toFloat(value[value_index]), accumulator);
        }
        output_values[item] = accumulator;
      }
    }
  }

  float inverse_normalizer = lane == 0 ? 1.0f / normalizer : 0.0f;
  inverse_normalizer =
      __shfl_sync(kFullWarpMask, inverse_normalizer, 0, kSubwarpSize);
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dimension = lane + item * kSubwarpSize;
    if (dimension < kHeadDim) {
      output[query_base + dimension] =
          fromFloat<T>(output_values[item] * inverse_normalizer);
    }
  }
}

template <typename T>
__global__ void flashAttentionKernel(const T* query, const T* key,
                                     const T* value, T* output,
                                     int target_seq_len, int src_seq_len,
                                     int query_heads, int kv_heads,
                                     int head_dim, bool is_causal) {
  // A block owns one query row. Only that row's scores are kept in shared
  // memory, so the full target_seq_len x src_seq_len matrix is never stored.
  extern __shared__ float row_storage[];
  float* query_row = row_storage;
  float* scores = query_row + head_dim;

  __shared__ float running_max;
  __shared__ float normalizer;

  const int query_index = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch_index = blockIdx.z;
  const int group_size = query_heads / kv_heads;
  const int kv_head = query_head / group_size;

  const size_t query_base =
      ((static_cast<size_t>(batch_index) * target_seq_len + query_index) *
           query_heads +
       query_head) *
      head_dim;
  for (int dimension = threadIdx.x; dimension < head_dim;
       dimension += blockDim.x) {
    query_row[dimension] = toFloat(query[query_base + dimension]);
  }
  if (threadIdx.x == 0) {
    running_max = -INFINITY;
    normalizer = 0.0f;
  }
  __syncthreads();

  const int key_count =
      is_causal && query_index + 1 < src_seq_len ? query_index + 1
                                                 : src_seq_len;
  const float score_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  for (int key_index = 0; key_index < key_count; ++key_index) {
    const size_t key_base =
        ((static_cast<size_t>(batch_index) * src_seq_len + key_index) *
             kv_heads +
         kv_head) *
        head_dim;

    if (threadIdx.x == 0) {
      // The reference accumulates dimensions in order. Matching that order
      // avoids the larger roundoff error of a parallel reduction in float.
      float dot_product = 0.0f;
      for (int dimension = 0; dimension < head_dim; ++dimension) {
        dot_product =
            fmaf(query_row[dimension],
                 toFloat(key[key_base + dimension]), dot_product);
      }
      const float score = dot_product * score_scale;
      scores[key_index] = score;
      running_max = fmaxf(running_max, score);
    }
    __syncthreads();
  }

  // Match the reference's stable softmax order to limit float roundoff.
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int key_index = 0; key_index < key_count; ++key_index) {
      const float weight = expf(scores[key_index] - running_max);
      scores[key_index] = weight;
      sum += weight;
    }
    normalizer = sum;
  }
  __syncthreads();

#if defined(PLATFORM_MOORE)
  // Numerical-parity workaround for MUSA. Normalizing each weight *before* the
  // value accumulation (here) versus scaling the accumulated sum by
  // 1/normalizer *after* (the #else path below) is algebraically identical and
  // only differs in float rounding. On Moore the post-scaling form drifted
  // outside the tester tolerance, so we pre-normalize the weights instead. The
  // output store below is therefore left unscaled on this platform.
  if (threadIdx.x == 0) {
    for (int key_index = 0; key_index < key_count; ++key_index) {
      scores[key_index] = scores[key_index] / normalizer;
    }
  }
  __syncthreads();
#endif

  const float inverse_normalizer = 1.0f / normalizer;
  for (int dimension = threadIdx.x; dimension < head_dim;
       dimension += blockDim.x) {
    float weighted_sum = 0.0f;
    for (int key_index = 0; key_index < key_count; ++key_index) {
      const size_t value_index =
          ((static_cast<size_t>(batch_index) * src_seq_len + key_index) *
               kv_heads +
           kv_head) *
              head_dim +
          dimension;
      weighted_sum = fmaf(scores[key_index],
                          toFloat(value[value_index]), weighted_sum);
    }
#if defined(PLATFORM_MOORE)
    output[query_base + dimension] = fromFloat<T>(weighted_sum);
#else
    output[query_base + dimension] =
        fromFloat<T>(weighted_sum * inverse_normalizer);
#endif
  }
}

template <int kHeadDim, int kWarpsPerBlock, int kSubwarpSize>
void launchTypedFlashAttention(const float* query, const float* key,
                               const float* value, float* output,
                               int target_seq_len, int src_seq_len,
                               int query_heads, int kv_heads, bool is_causal,
                               size_t row_count) {
#if defined(PLATFORM_MOORE)
  const int batch_size = static_cast<int>(
      row_count / (static_cast<size_t>(target_seq_len) * query_heads));
  const dim3 grid(target_seq_len, query_heads, batch_size);
  const size_t shared_memory_bytes =
      (static_cast<size_t>(kHeadDim) + src_seq_len) * sizeof(float);
  // Preserve the tester's strict two-pass float accumulation order whenever
  // the row fits in the portable per-block shared-memory budget. For longer
  // source sequences, fall back to the bounded-memory tiled implementation
  // instead of failing the kernel launch due to excessive dynamic shared
  // memory.
  constexpr size_t kPortableSharedMemoryBytes = 48u * 1024u;
  if (shared_memory_bytes <= kPortableSharedMemoryBytes) {
    flashAttentionKernel<float><<<grid, kAttentionBlockSize,
                                  shared_memory_bytes>>>(
        query, key, value, output, target_seq_len, src_seq_len, query_heads,
        kv_heads, kHeadDim, is_causal);
  } else {
    const size_t block_count =
        (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock;
    tiledFlashAttentionKernel<float, kHeadDim, kWarpsPerBlock, kSubwarpSize>
        <<<static_cast<unsigned int>(block_count),
           kSubwarpSize * kWarpsPerBlock>>>(
            query, key, value, output, target_seq_len, src_seq_len,
            query_heads, kv_heads, is_causal, row_count);
  }
#else
  const size_t block_count =
      (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock;
  tiledFlashAttentionKernel<float, kHeadDim, kWarpsPerBlock, kSubwarpSize>
      <<<static_cast<unsigned int>(block_count),
         kSubwarpSize * kWarpsPerBlock>>>(
          query, key, value, output, target_seq_len, src_seq_len, query_heads,
          kv_heads, is_causal, row_count);
#endif
}

template <int kHeadDim, int kWarpsPerBlock, int kSubwarpSize>
void launchTypedFlashAttention(const half* query, const half* key,
                               const half* value, half* output,
                               int target_seq_len, int src_seq_len,
                               int query_heads, int kv_heads, bool is_causal,
                               size_t row_count) {
  const size_t block_count =
      (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock;
  warpFlashAttentionKernel<half, kHeadDim, kWarpsPerBlock, kSubwarpSize>
      <<<static_cast<unsigned int>(block_count),
         kSubwarpSize * kWarpsPerBlock>>>(
          query, key, value, output, target_seq_len, src_seq_len, query_heads,
          kv_heads, is_causal, row_count);
}

template <typename T, int kHeadDim>
void launchWarpFlashAttention(const T* query, const T* key, const T* value,
                              T* output, int target_seq_len, int src_seq_len,
                              int query_heads, int kv_heads, bool is_causal,
                              size_t row_count) {
  constexpr int kSubwarpSize = kDefaultSubwarpSize;
  constexpr int kWarpsPerBlock =
      std::is_same<T, half>::value ? kHalfAttentionWarpsPerBlock
                                   : kDefaultAttentionWarpsPerBlock;
  launchTypedFlashAttention<kHeadDim, kWarpsPerBlock, kSubwarpSize>(
      query, key, value, output, target_seq_len, src_seq_len, query_heads,
      kv_heads, is_causal, row_count);
}

}  // namespace

/**
 * @brief Computes RMSNorm over the last dimension of a 2D tensor.
 *
 * The input is a row-major matrix with shape [rows, hidden_dim]. For each row
 * i and column j:
 *
 *   output[i, j] = input[i, j] * rsqrt(mean(input[i, :]^2) + eps) * weight[j]
 *
 * The output vector is preallocated with rows * hidden_dim elements.
 *
 * @tparam T Data type of input, weight, and output tensors.
 * @param[in] h_input Flattened input matrix of shape [rows, hidden_dim].
 * @param[in] h_weight Per-column scale vector of shape [hidden_dim].
 * @param[out] h_output Flattened output matrix of shape [rows, hidden_dim].
 * @param[in] rows Number of rows/tokens.
 * @param[in] hidden_dim Size of the normalized dimension.
 * @param[in] eps Numerical stability epsilon.
 */
template <typename T>
void rmsNorm(const std::vector<T>& h_input, const std::vector<T>& h_weight,
             std::vector<T>& h_output, size_t rows, size_t hidden_dim,
             float eps) {
  const size_t element_count = checkedProduct({rows, hidden_dim});
  if (h_input.size() != element_count) {
    throw std::invalid_argument("input size does not match rmsNorm dimensions");
  }
  if (h_weight.size() != hidden_dim) {
    throw std::invalid_argument("weight size does not match hidden_dim");
  }

  h_output.resize(element_count);
  // Nothing to normalize when either dimension is empty. hidden_dim == 0 would
  // also divide by zero in the kernel, so bail out here.
  if (element_count == 0 || hidden_dim == 0) {
    return;
  }

  // input, weight, and output share one device allocation to minimize calls.
  const size_t buffer_elements = 2 * element_count + hidden_dim;
  T* d_buffer = nullptr;
  RUNTIME_CHECK(DEVICE_MALLOC(&d_buffer, buffer_elements * sizeof(T)));
  T* const d_input = d_buffer;
  T* const d_output = d_input + element_count;
  T* const d_weight = d_output + element_count;
  RUNTIME_CHECK(DEVICE_MEMCPY(d_input, h_input.data(),
                              element_count * sizeof(T),
                              DEVICE_MEMCPY_HOST_TO_DEVICE));
  RUNTIME_CHECK(DEVICE_MEMCPY(d_weight, h_weight.data(),
                              hidden_dim * sizeof(T),
                              DEVICE_MEMCPY_HOST_TO_DEVICE));

  // One block per row. A fixed power-of-two block keeps the tree reduction
  // valid; threads with no column contribute a zero square.
  rmsNormKernel<T><<<static_cast<unsigned int>(rows), kRmsNormBlockSize>>>(
      d_input, d_weight, d_output, hidden_dim, eps);
  RUNTIME_CHECK(DEVICE_GET_LAST_ERROR());

  RUNTIME_CHECK(DEVICE_MEMCPY(h_output.data(), d_output,
                              element_count * sizeof(T),
                              DEVICE_MEMCPY_DEVICE_TO_HOST));
  RUNTIME_CHECK(DEVICE_FREE(d_buffer));
}

/**
 * @brief Computes flash attention for given query, key, and value tensors.
 * 
 * @tparam T Data type (float) for input/output tensors
 * @param[in] h_q Query tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] h_k Key tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[in] h_v Value tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[out] h_o Output attention tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] batch_size Batch dimension size
 * @param[in] target_seq_len Target sequence length
 * @param[in] src_seq_len Source sequence length  
 * @param[in] query_heads Number of query attention heads
 * @param[in] kv_heads Number of key/value heads (supports grouped query attention)
 * @param[in] head_dim Dimension size of each attention head
 * @param[in] is_causal Whether to apply causal masking
 */
template <typename T>
void flashAttention(const std::vector<T>& h_q, const std::vector<T>& h_k,
                     const std::vector<T>& h_v, std::vector<T>& h_o,
                     int batch_size, int target_seq_len, int src_seq_len,
                     int query_heads, int kv_heads, int head_dim,
                     bool is_causal) {
  if (batch_size < 0 || target_seq_len < 0 || src_seq_len < 0 ||
      query_heads <= 0 || kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument(
        "batch/sequence dimensions must be non-negative and head dimensions "
        "must be positive");
  }
  if (query_heads % kv_heads != 0) {
    throw std::invalid_argument("query_heads must be divisible by kv_heads");
  }

  const size_t q_elements = checkedProduct(
      {static_cast<size_t>(batch_size), static_cast<size_t>(target_seq_len),
       static_cast<size_t>(query_heads), static_cast<size_t>(head_dim)});
  const size_t kv_elements = checkedProduct(
      {static_cast<size_t>(batch_size), static_cast<size_t>(src_seq_len),
       static_cast<size_t>(kv_heads), static_cast<size_t>(head_dim)});
  if (h_q.size() != q_elements || h_k.size() != kv_elements ||
      h_v.size() != kv_elements) {
    throw std::invalid_argument("input size does not match attention dimensions");
  }

  h_o.resize(q_elements);
  if (q_elements == 0) {
    return;
  }
  if (src_seq_len == 0) {
    std::fill(h_o.begin(), h_o.end(), T{});
    return;
  }

  const size_t max_elements =
      std::numeric_limits<size_t>::max() / sizeof(T);
  if (q_elements > max_elements / 2 ||
      kv_elements > max_elements / 2 - q_elements) {
    throw std::overflow_error("attention allocation size overflows size_t");
  }
  const size_t allocation_elements = 2 * (q_elements + kv_elements);
  T* d_buffer = nullptr;
  RUNTIME_CHECK(DEVICE_MALLOC(&d_buffer, allocation_elements * sizeof(T)));
  T* const d_q = d_buffer;
  T* const d_o = d_q + q_elements;
  T* const d_k = d_o + q_elements;
  T* const d_v = d_k + kv_elements;
  RUNTIME_CHECK(DEVICE_MEMCPY(d_q, h_q.data(), q_elements * sizeof(T),
                              DEVICE_MEMCPY_HOST_TO_DEVICE));
  RUNTIME_CHECK(DEVICE_MEMCPY(d_k, h_k.data(), kv_elements * sizeof(T),
                              DEVICE_MEMCPY_HOST_TO_DEVICE));
  RUNTIME_CHECK(DEVICE_MEMCPY(d_v, h_v.data(), kv_elements * sizeof(T),
                              DEVICE_MEMCPY_HOST_TO_DEVICE));

  const size_t row_count =
      static_cast<size_t>(batch_size) * target_seq_len * query_heads;
  switch (head_dim) {
    case 1:
      launchWarpFlashAttention<T, 1>(d_q, d_k, d_v, d_o, target_seq_len,
                                     src_seq_len, query_heads, kv_heads,
                                     is_causal, row_count);
      break;
    case 2:
      launchWarpFlashAttention<T, 2>(d_q, d_k, d_v, d_o, target_seq_len,
                                     src_seq_len, query_heads, kv_heads,
                                     is_causal, row_count);
      break;
    case 4:
      launchWarpFlashAttention<T, 4>(d_q, d_k, d_v, d_o, target_seq_len,
                                     src_seq_len, query_heads, kv_heads,
                                     is_causal, row_count);
      break;
    case 8:
      launchWarpFlashAttention<T, 8>(d_q, d_k, d_v, d_o, target_seq_len,
                                     src_seq_len, query_heads, kv_heads,
                                     is_causal, row_count);
      break;
    case 16:
      launchWarpFlashAttention<T, 16>(d_q, d_k, d_v, d_o, target_seq_len,
                                      src_seq_len, query_heads, kv_heads,
                                      is_causal, row_count);
      break;
    case 32:
      launchWarpFlashAttention<T, 32>(d_q, d_k, d_v, d_o, target_seq_len,
                                      src_seq_len, query_heads, kv_heads,
                                      is_causal, row_count);
      break;
    case 64:
      launchWarpFlashAttention<T, 64>(d_q, d_k, d_v, d_o, target_seq_len,
                                      src_seq_len, query_heads, kv_heads,
                                      is_causal, row_count);
      break;
    case 128:
      launchWarpFlashAttention<T, 128>(d_q, d_k, d_v, d_o, target_seq_len,
                                       src_seq_len, query_heads, kv_heads,
                                       is_causal, row_count);
      break;
    default: {
      // Keep arbitrary head dimensions correct. The score-buffer fallback is
      // slower, but avoids imposing a public API restriction for uncommon D.
      const dim3 grid(target_seq_len, query_heads, batch_size);
      const size_t shared_memory_bytes =
          (static_cast<size_t>(head_dim) + src_seq_len) * sizeof(float);
      flashAttentionKernel<<<grid, kAttentionBlockSize, shared_memory_bytes>>>(
          d_q, d_k, d_v, d_o, target_seq_len, src_seq_len, query_heads,
          kv_heads, head_dim, is_causal);
      break;
    }
  }
  RUNTIME_CHECK(DEVICE_GET_LAST_ERROR());
  RUNTIME_CHECK(DEVICE_MEMCPY(h_o.data(), d_o, q_elements * sizeof(T),
                              DEVICE_MEMCPY_DEVICE_TO_HOST));

  RUNTIME_CHECK(DEVICE_FREE(d_buffer));
}

// *********************************************************************
// Explicit Template Instantiations (REQUIRED FOR LINKING WITH TESTER.O)
// DO NOT MODIFY THIS SECTION
// *********************************************************************
template void rmsNorm<float>(const std::vector<float>&, const std::vector<float>&,
  std::vector<float>&, size_t, size_t, float);
template void rmsNorm<half>(const std::vector<half>&, const std::vector<half>&,
  std::vector<half>&, size_t, size_t, float);
template void flashAttention<float>(const std::vector<float>&, const std::vector<float>&,
  const std::vector<float>&, std::vector<float>&,
  int, int, int, int, int, int, bool);
template void flashAttention<half>(const std::vector<half>&, const std::vector<half>&,
  const std::vector<half>&, std::vector<half>&,
  int, int, int, int, int, int, bool);
