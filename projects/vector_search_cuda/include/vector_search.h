#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vs {

enum class DType : std::uint32_t { kFp32 = 1, kFp16 = 2 };
enum class Metric : std::uint32_t { kL2 = 1 };

struct VectorDataset {
  std::uint64_t count = 0;
  std::uint32_t dim = 0;
  DType source_dtype = DType::kFp32;
  Metric metric = Metric::kL2;
  // Host representation is FP32 row-major. FP16 files are converted on load.
  std::vector<float> values;
};

struct SearchConfig {
  std::uint32_t top_k = 10;
  std::string search_mode = "exact";
  std::uint32_t batch_size = 128;
  std::uint32_t nlist = 4096;
  std::uint32_t nprobe = 16;
  std::uint32_t kmeans_iters = 12;
  std::uint32_t train_size = 65536;
  std::uint64_t seed = 2026;
};

struct SearchResult {
  std::uint64_t num_queries = 0;
  std::uint32_t top_k = 0;
  Metric metric = Metric::kL2;
  std::vector<std::uint64_t> ids;
  std::vector<float> scores;
};

struct SearchMetrics {
  double build_ms = 0.0;
  double total_ms = 0.0;
  double gpu_ms = 0.0;
  double qps = 0.0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double cpu_baseline_ms = 0.0;
  double speedup_vs_cpu = 0.0;
  std::size_t peak_device_bytes = 0;
};

struct QualityMetrics {
  double recall_at_k = 0.0;
  double mean_distance_error = 0.0;
};

struct IvfIndexData {
  std::uint64_t count = 0;
  std::uint32_t dim = 0;
  std::uint32_t nlist = 0;
  Metric metric = Metric::kL2;
  // Centroids are row-major. Reordered vectors are dimension-major.
  std::vector<float> centroids;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint32_t> original_ids;
  std::vector<float> vectors_soa;
};

VectorDataset load_vectors(const std::string& path, bool is_query);
void save_vectors(const std::string& path, const VectorDataset& data,
                  bool is_query, DType dtype);
SearchConfig load_config(const std::string& path);
void save_results(const std::string& path, const SearchResult& result);
SearchResult load_results(const std::string& path);
void save_index(const std::string& path, const IvfIndexData& index);
IvfIndexData load_index(const std::string& path);
void save_performance_log(const std::string& path,
                          const SearchConfig& config,
                          const SearchMetrics& metrics);
void save_quality_log(const std::string& path,
                      const SearchConfig& config,
                      const QualityMetrics& metrics);

SearchResult cpu_exact_search(const VectorDataset& database,
                              const VectorDataset& queries,
                              std::uint32_t top_k,
                              SearchMetrics* metrics = nullptr);
QualityMetrics measure_quality(const SearchResult& approximate,
                               const SearchResult& ground_truth);

class FlatGpuIndex {
 public:
  explicit FlatGpuIndex(const VectorDataset& database);
  ~FlatGpuIndex();
  FlatGpuIndex(const FlatGpuIndex&) = delete;
  FlatGpuIndex& operator=(const FlatGpuIndex&) = delete;

  SearchResult search(const VectorDataset& queries, std::uint32_t top_k,
                      std::uint32_t batch_size,
                      SearchMetrics* metrics = nullptr) const;

 private:
  std::uint64_t count_ = 0;
  std::uint32_t dim_ = 0;
  float* device_vectors_soa_ = nullptr;
};

IvfIndexData build_ivf_flat(const VectorDataset& database,
                            const SearchConfig& config,
                            SearchMetrics* metrics = nullptr);

class IvfGpuIndex {
 public:
  explicit IvfGpuIndex(const IvfIndexData& index);
  ~IvfGpuIndex();
  IvfGpuIndex(const IvfGpuIndex&) = delete;
  IvfGpuIndex& operator=(const IvfGpuIndex&) = delete;

  SearchResult search(const VectorDataset& queries, std::uint32_t top_k,
                      std::uint32_t nprobe, std::uint32_t batch_size,
                      SearchMetrics* metrics = nullptr) const;

 private:
  std::uint64_t count_ = 0;
  std::uint32_t dim_ = 0;
  std::uint32_t nlist_ = 0;
  std::vector<std::uint64_t> host_offsets_;
  float* device_vectors_soa_ = nullptr;
  std::uint64_t* device_offsets_ = nullptr;
  std::uint32_t* device_ids_ = nullptr;
  FlatGpuIndex* centroid_index_ = nullptr;
};

bool cuda_available(std::string* reason = nullptr);

}  // namespace vs
