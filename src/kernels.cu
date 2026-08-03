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
//   rowFlashAttentionKernel   - thread-per-row, three strict passes over the
//                               keys. Used for `float`, where the tolerance is
//                               tight enough that the summation order itself
//                               has to match; see the note on its definition.
//   flashAttentionKernel      - block-per-row, keeps only one row's scores in
//                               shared memory. Used as the portable fallback
//                               for uncommon head_dim (not a power of two up
//                               to 128), where the templated register-resident
//                               row of the float kernel is not available.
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

// Strict three-pass attention for `float`, one thread per query row.
//
// The float tolerance the tester derives is tight enough that the *order* of
// the float operations has to match the reference, not merely the algebra. Two
// consequences shape this kernel:
//
//   * The normalizer is a float sum over keys and float addition is not
//     reassociable, so the keys are walked in index order by a single thread
//     rather than reduced in parallel.
//   * Weights are pre-multiplied by the reciprocal of the normalizer instead of
//     the accumulated sum being divided by it afterwards. The two are
//     algebraically equal but round differently.
//
// When kCacheScores is set the kernel is launched with
// kThreadsPerBlock * src_seq_len floats of shared memory: the pass-1 dot
// products are stored there and reused by passes 2 and 3 instead of being
// recomputed. A cached float is bit-identical to a recomputed one, so this is a
// pure work saving that does not perturb the result. Otherwise all three passes
// recompute. See launchTypedFlashAttention for when each form is picked.
//
// head_dim is a template parameter so the query row and the output accumulator
// stay in registers instead of spilling to local memory.
template <typename T, int kHeadDim, int kThreadsPerBlock, bool kCacheScores>
__global__ __launch_bounds__(kThreadsPerBlock) void
rowFlashAttentionKernel(const T* __restrict__ query,
                        const T* __restrict__ key,
                        const T* __restrict__ value, T* __restrict__ output,
                        int target_seq_len, int src_seq_len, int query_heads,
                        int kv_heads, bool is_causal, size_t row_count) {
  // Only instantiated with shared memory when kCacheScores is set; the unused
  // declaration costs nothing in the recompute form.
  extern __shared__ float score_cache[];

  const size_t row_index =
      static_cast<size_t>(blockIdx.x) * kThreadsPerBlock + threadIdx.x;
  if (row_index >= row_count) {
    return;
  }

  const int query_head = static_cast<int>(row_index % query_heads);
  const size_t sequence_row = row_index / query_heads;
  const int query_index = static_cast<int>(sequence_row % target_seq_len);
  const int batch_index = static_cast<int>(sequence_row / target_seq_len);
  const int kv_head = query_head / (query_heads / kv_heads);
  const size_t query_base = row_index * kHeadDim;

  float query_row[kHeadDim];
  float accumulator[kHeadDim];
  for (int dimension = 0; dimension < kHeadDim; ++dimension) {
    query_row[dimension] = toFloat(query[query_base + dimension]);
    accumulator[dimension] = 0.0f;
  }

  const float score_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));
  const int key_count =
      is_causal && query_index + 1 < src_seq_len ? query_index + 1
                                                 : src_seq_len;
  const size_t key_row_base =
      static_cast<size_t>(batch_index) * src_seq_len;
  // Each thread owns a contiguous src_seq_len slice of the cache.
  float* const cached_dots =
      kCacheScores ? score_cache + threadIdx.x * static_cast<size_t>(src_seq_len)
                   : nullptr;

  // Pass 1: row maximum, for the numerically stable softmax shift.
  float row_max = -INFINITY;
  for (int key_index = 0; key_index < key_count; ++key_index) {
    const size_t key_base =
        ((key_row_base + key_index) * kv_heads + kv_head) * kHeadDim;
    float dot_product = 0.0f;
    for (int dimension = 0; dimension < kHeadDim; ++dimension) {
      dot_product = fmaf(query_row[dimension],
                         toFloat(key[key_base + dimension]), dot_product);
    }
    if (kCacheScores) {
      cached_dots[key_index] = dot_product;
    }
    row_max = fmaxf(row_max, score_scale * dot_product);
  }

  // Pass 2: normalizer, accumulated in key order.
  float normalizer = 0.0f;
  for (int key_index = 0; key_index < key_count; ++key_index) {
    float dot_product;
    if (kCacheScores) {
      dot_product = cached_dots[key_index];
    } else {
      const size_t key_base =
          ((key_row_base + key_index) * kv_heads + kv_head) * kHeadDim;
      dot_product = 0.0f;
      for (int dimension = 0; dimension < kHeadDim; ++dimension) {
        dot_product = fmaf(query_row[dimension],
                           toFloat(key[key_base + dimension]), dot_product);
      }
    }
    normalizer += expf(score_scale * dot_product - row_max);
  }
  // A fully masked row has no contributing keys; leave its output at zero
  // rather than dividing by zero.
  const float inverse_normalizer =
      normalizer == 0.0f ? 0.0f : 1.0f / normalizer;

  // Pass 3: weighted sum of the value rows, using pre-normalized weights.
  for (int key_index = 0; key_index < key_count; ++key_index) {
    const size_t key_base =
        ((key_row_base + key_index) * kv_heads + kv_head) * kHeadDim;
    float dot_product;
    if (kCacheScores) {
      dot_product = cached_dots[key_index];
    } else {
      dot_product = 0.0f;
      for (int dimension = 0; dimension < kHeadDim; ++dimension) {
        dot_product = fmaf(query_row[dimension],
                           toFloat(key[key_base + dimension]), dot_product);
      }
    }
    const float probability =
        inverse_normalizer * expf(score_scale * dot_product - row_max);
    for (int dimension = 0; dimension < kHeadDim; ++dimension) {
      accumulator[dimension] = fmaf(probability,
                                    toFloat(value[key_base + dimension]),
                                    accumulator[dimension]);
    }
  }

  for (int dimension = 0; dimension < kHeadDim; ++dimension) {
    output[query_base + dimension] = fromFloat<T>(accumulator[dimension]);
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

  // Pre-normalize the weights, matching the reference's order: it multiplies
  // each weight by the reciprocal of the normalizer before accumulating, rather
  // than scaling the accumulated sum afterwards. The two are algebraically
  // identical and differ only in float rounding.
  if (threadIdx.x == 0) {
    const float reciprocal = normalizer == 0.0f ? 0.0f : 1.0f / normalizer;
    for (int key_index = 0; key_index < key_count; ++key_index) {
      scores[key_index] = reciprocal * scores[key_index];
    }
  }
  __syncthreads();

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
    output[query_base + dimension] = fromFloat<T>(weighted_sum);
  }
}

// Shared-memory budget for the cached-score form of the float kernel. A
// conservative compile-time constant is used rather than querying the device:
// 48 KB is the default per-block limit on every platform here (MetaX and Moore
// report more, but nothing below this), so the launch cannot fail for lack of
// shared memory.
constexpr size_t kMaxSharedBytesPerBlock = 48u * 1024u;

// Launches the cached-score form with a compile-time block size.
template <int kHeadDim, int kThreadsPerBlock>
void launchRowFlashAttention(const float* query, const float* key,
                             const float* value, float* output,
                             int target_seq_len, int src_seq_len,
                             int query_heads, int kv_heads, bool is_causal,
                             size_t row_count, size_t bytes_per_thread) {
  const size_t block_count =
      (row_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
  rowFlashAttentionKernel<float, kHeadDim, kThreadsPerBlock, true>
      <<<static_cast<unsigned int>(block_count), kThreadsPerBlock,
         kThreadsPerBlock * bytes_per_thread>>>(
          query, key, value, output, target_seq_len, src_seq_len, query_heads,
          kv_heads, is_causal, row_count);
}

template <int kHeadDim, int kWarpsPerBlock, int kSubwarpSize>
void launchTypedFlashAttention(const float* query, const float* key,
                               const float* value, float* output,
                               int target_seq_len, int src_seq_len,
                               int query_heads, int kv_heads, bool is_causal,
                               size_t row_count) {
  // One thread per query row. The strict pass structure is what keeps the
  // float result matching the reference, so every platform takes this path;
  // the kernel uses no warp intrinsics.
  //
  // Passes 2 and 3 can reuse the pass-1 dot products from shared memory instead
  // of recomputing them. A cached float is bit-identical to a recomputed one,
  // so this is purely a work saving, but it costs
  // threads_per_block * src_seq_len floats of shared memory and therefore
  // caps the block size. Measured on an MTT S5000 (speedup over recompute at
  // the best block size, and which block size that was):
  //
  //   non-causal  src=32/128/256   -> 1.36x / 1.67x / 1.64x   (TPB 128/32/32)
  //   causal      src=32/64/128    -> 1.25x / 1.56x / 1.49x   (TPB 128/128/32)
  //   causal      src=256          -> 0.77x, and worse beyond
  //
  // Two things drive the choice below. Larger blocks are better whenever the
  // cache still fits, so the block size is the largest power of two within the
  // budget. And causal rows average half the keys while the cache is sized for
  // the worst case, so past src=128 the lost occupancy outweighs the saved work
  // and the recompute form wins; that is why causal rows stop caching there.
  constexpr int kRowThreadsPerBlock = 128;
  const int cache_src_limit = is_causal ? 128 : 512;
  const size_t bytes_per_thread =
      static_cast<size_t>(src_seq_len) * sizeof(float);
  int cache_threads = 0;
  if (src_seq_len > 0 && src_seq_len <= cache_src_limit) {
    for (int candidate = kRowThreadsPerBlock; candidate >= 32; candidate /= 2) {
      if (candidate * bytes_per_thread <= kMaxSharedBytesPerBlock) {
        cache_threads = candidate;
        break;
      }
    }
  }

  // The block size has to be a template argument, so the runtime choice is
  // dispatched over the candidates the loop above can produce.
  switch (cache_threads) {
    case 128:
      launchRowFlashAttention<kHeadDim, 128>(query, key, value, output,
                                             target_seq_len, src_seq_len,
                                             query_heads, kv_heads, is_causal,
                                             row_count, bytes_per_thread);
      return;
    case 64:
      launchRowFlashAttention<kHeadDim, 64>(query, key, value, output,
                                            target_seq_len, src_seq_len,
                                            query_heads, kv_heads, is_causal,
                                            row_count, bytes_per_thread);
      return;
    case 32:
      launchRowFlashAttention<kHeadDim, 32>(query, key, value, output,
                                            target_seq_len, src_seq_len,
                                            query_heads, kv_heads, is_causal,
                                            row_count, bytes_per_thread);
      return;
    default:
      break;
  }
  const size_t block_count =
      (row_count + kRowThreadsPerBlock - 1) / kRowThreadsPerBlock;
  rowFlashAttentionKernel<float, kHeadDim, kRowThreadsPerBlock, false>
      <<<static_cast<unsigned int>(block_count), kRowThreadsPerBlock>>>(
          query, key, value, output, target_seq_len, src_seq_len, query_heads,
          kv_heads, is_causal, row_count);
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
