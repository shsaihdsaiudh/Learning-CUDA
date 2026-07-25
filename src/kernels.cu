#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cuda_fp16.h>

#include "../tester/utils.h"

namespace {

constexpr int kTraceBlockSize = 256;
constexpr int kAttentionBlockSize = 64;

template <typename T>
__global__ void traceKernel(const T* input, T* result, size_t diagonal_size,
                            size_t cols) {
  __shared__ T partial_sums[kTraceBlockSize];

  const size_t thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  T thread_sum = T(0);
  for (size_t i = thread_index; i < diagonal_size; i += stride) {
    thread_sum += input[i * cols + i];
  }
  partial_sums[threadIdx.x] = thread_sum;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    atomicAdd(result, partial_sums[0]);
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

template <typename T>
__device__ __forceinline__ float attentionToFloat(T value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float attentionToFloat<half>(half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T attentionFromFloat(float value) {
  return static_cast<T>(value);
}

template <>
__device__ __forceinline__ half attentionFromFloat<half>(float value) {
  return __float2half_rn(value);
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
    query_row[dimension] = attentionToFloat(query[query_base + dimension]);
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
                 attentionToFloat(key[key_base + dimension]), dot_product);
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
                          attentionToFloat(value[value_index]), weighted_sum);
    }
    output[query_base + dimension] =
        attentionFromFloat<T>(weighted_sum * inverse_normalizer);
  }
}

}  // namespace

/**
 * @brief Computes the trace of a matrix.
 *
 * The trace of a matrix is defined as the sum of its diagonal elements.
 * This function expects a flattened row-major matrix stored in a
 * std::vector. If the matrix is not square, the trace will sum up
 * elements along the main diagonal up to the smaller of rows or cols.
 *
 * @tparam T The numeric type of matrix elements (e.g., float, int).
 * @param h_input A flattened matrix of size rows * cols.
 * @param rows Number of rows in the matrix.
 * @param cols Number of columns in the matrix.
 * @return The trace (sum of diagonal values) of the matrix.
 */
template <typename T>
T trace(const std::vector<T>& h_input, size_t rows, size_t cols) {
  if (rows != 0 && cols > std::numeric_limits<size_t>::max() / rows) {
    throw std::invalid_argument("matrix dimensions overflow size_t");
  }
  if (h_input.size() != rows * cols) {
    throw std::invalid_argument("input size does not match matrix dimensions");
  }

  const size_t diagonal_size = std::min(rows, cols);
  if (diagonal_size == 0) {
    return T(0);
  }

  T* d_input = nullptr;
  T* d_result = nullptr;
  RUNTIME_CHECK(cudaMalloc(&d_input, h_input.size() * sizeof(T)));
  RUNTIME_CHECK(cudaMalloc(&d_result, sizeof(T)));
  RUNTIME_CHECK(cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(T),
                           cudaMemcpyHostToDevice));
  RUNTIME_CHECK(cudaMemset(d_result, 0, sizeof(T)));

  const size_t required_blocks =
      (diagonal_size + kTraceBlockSize - 1) / kTraceBlockSize;
  const int block_count =
      static_cast<int>(std::min<size_t>(required_blocks, 256));
  traceKernel<<<block_count, kTraceBlockSize>>>(d_input, d_result,
                                                diagonal_size, cols);
  RUNTIME_CHECK(cudaGetLastError());

  T result = T(0);
  RUNTIME_CHECK(
      cudaMemcpy(&result, d_result, sizeof(T), cudaMemcpyDeviceToHost));
  RUNTIME_CHECK(cudaFree(d_result));
  RUNTIME_CHECK(cudaFree(d_input));
  return result;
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
                    int query_heads, int kv_heads, int head_dim, bool is_causal) {       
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

  T* d_q = nullptr;
  T* d_k = nullptr;
  T* d_v = nullptr;
  T* d_o = nullptr;
  RUNTIME_CHECK(cudaMalloc(&d_q, q_elements * sizeof(T)));
  RUNTIME_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(T)));
  RUNTIME_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(T)));
  RUNTIME_CHECK(cudaMalloc(&d_o, q_elements * sizeof(T)));
  RUNTIME_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(T),
                           cudaMemcpyHostToDevice));
  RUNTIME_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(T),
                           cudaMemcpyHostToDevice));
  RUNTIME_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(T),
                           cudaMemcpyHostToDevice));

  const dim3 grid(target_seq_len, query_heads, batch_size);
  const size_t shared_memory_bytes =
      (static_cast<size_t>(head_dim) + src_seq_len) * sizeof(float);
  flashAttentionKernel<<<grid, kAttentionBlockSize, shared_memory_bytes>>>(
      d_q, d_k, d_v, d_o, target_seq_len, src_seq_len, query_heads, kv_heads,
      head_dim, is_causal);
  RUNTIME_CHECK(cudaGetLastError());
  RUNTIME_CHECK(cudaMemcpy(h_o.data(), d_o, q_elements * sizeof(T),
                           cudaMemcpyDeviceToHost));

  RUNTIME_CHECK(cudaFree(d_o));
  RUNTIME_CHECK(cudaFree(d_v));
  RUNTIME_CHECK(cudaFree(d_k));
  RUNTIME_CHECK(cudaFree(d_q));
}

// *********************************************************************
// Explicit Template Instantiations (REQUIRED FOR LINKING WITH TESTER.O)
// DO NOT MODIFY THIS SECTION
// *********************************************************************
template int trace<int>(const std::vector<int>&, size_t, size_t);
template float trace<float>(const std::vector<float>&, size_t, size_t);
template void flashAttention<float>(const std::vector<float>&, const std::vector<float>&,
  const std::vector<float>&, std::vector<float>&,
  int, int, int, int, int, int, bool);
template void flashAttention<half>(const std::vector<half>&, const std::vector<half>&,
  const std::vector<half>&, std::vector<half>&,
  int, int, int, int, int, int, bool);
