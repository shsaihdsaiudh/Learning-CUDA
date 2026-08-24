#include "vector_search.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace vs {

IvfIndexData build_ivf_flat(const VectorDataset& database,
                            const SearchConfig& config,
                            SearchMetrics* metrics) {
  if (database.count == 0 || database.dim == 0 ||
      database.values.size() != database.count * database.dim) {
    throw std::runtime_error("invalid database");
  }
  if (database.count > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("IVF index supports at most UINT32_MAX vectors");
  }
  if (config.nlist == 0 || config.nlist > database.count || config.kmeans_iters == 0 ||
      config.batch_size == 0) {
    throw std::runtime_error("invalid IVF build parameters");
  }
  const auto begin = std::chrono::steady_clock::now();
  const std::uint64_t train_count = std::min<std::uint64_t>(
      database.count, std::max<std::uint64_t>(config.nlist, config.train_size));

  std::vector<std::uint32_t> shuffled(database.count);
  std::iota(shuffled.begin(), shuffled.end(), 0u);
  std::mt19937_64 random(config.seed);
  std::shuffle(shuffled.begin(), shuffled.end(), random);

  VectorDataset training;
  training.count = train_count;
  training.dim = database.dim;
  training.metric = Metric::kL2;
  training.values.resize(static_cast<std::size_t>(train_count) * database.dim);
  for (std::uint64_t i = 0; i < train_count; ++i) {
    const std::size_t source = static_cast<std::size_t>(shuffled[i]) * database.dim;
    const std::size_t destination = static_cast<std::size_t>(i) * database.dim;
    std::copy_n(database.values.data() + source, database.dim,
                training.values.data() + destination);
  }
  shuffled.clear();
  shuffled.shrink_to_fit();

  VectorDataset centroids;
  centroids.count = config.nlist;
  centroids.dim = database.dim;
  centroids.metric = Metric::kL2;
  centroids.values.resize(static_cast<std::size_t>(config.nlist) * database.dim);
  for (std::uint32_t c = 0; c < config.nlist; ++c) {
    const std::uint64_t sample = static_cast<std::uint64_t>(c) * train_count / config.nlist;
    std::copy_n(training.values.data() + static_cast<std::size_t>(sample) * database.dim,
                database.dim,
                centroids.values.data() + static_cast<std::size_t>(c) * database.dim);
  }

  std::vector<double> sums(static_cast<std::size_t>(config.nlist) * database.dim);
  std::vector<std::uint64_t> counts(config.nlist);
  for (std::uint32_t iteration = 0; iteration < config.kmeans_iters; ++iteration) {
    FlatGpuIndex centroid_gpu(centroids);
    const SearchResult assignments = centroid_gpu.search(training, 1, config.batch_size);
    std::fill(sums.begin(), sums.end(), 0.0);
    std::fill(counts.begin(), counts.end(), 0);
    for (std::uint64_t i = 0; i < train_count; ++i) {
      const auto cluster = static_cast<std::uint32_t>(assignments.ids[i]);
      ++counts[cluster];
      const float* value = training.values.data() + static_cast<std::size_t>(i) * database.dim;
      double* sum = sums.data() + static_cast<std::size_t>(cluster) * database.dim;
      for (std::uint32_t d = 0; d < database.dim; ++d) sum[d] += value[d];
    }
    for (std::uint32_t c = 0; c < config.nlist; ++c) {
      if (counts[c] == 0) continue;
      float* centroid = centroids.values.data() + static_cast<std::size_t>(c) * database.dim;
      const double* sum = sums.data() + static_cast<std::size_t>(c) * database.dim;
      const double inverse = 1.0 / static_cast<double>(counts[c]);
      for (std::uint32_t d = 0; d < database.dim; ++d) {
        centroid[d] = static_cast<float>(sum[d] * inverse);
      }
    }
  }

  FlatGpuIndex final_centroids(centroids);
  const SearchResult assignments = final_centroids.search(database, 1, config.batch_size);
  counts.assign(config.nlist, 0);
  for (const auto id : assignments.ids) ++counts.at(id);

  IvfIndexData index;
  index.count = database.count;
  index.dim = database.dim;
  index.nlist = config.nlist;
  index.metric = Metric::kL2;
  index.centroids = std::move(centroids.values);
  index.offsets.resize(static_cast<std::size_t>(config.nlist) + 1, 0);
  for (std::uint32_t c = 0; c < config.nlist; ++c) {
    index.offsets[c + 1] = index.offsets[c] + counts[c];
  }
  std::vector<std::uint64_t> cursors(index.offsets.begin(), index.offsets.end() - 1);
  index.original_ids.resize(database.count);
  index.vectors_soa.resize(static_cast<std::size_t>(database.count) * database.dim);
  for (std::uint64_t original = 0; original < database.count; ++original) {
    const auto cluster = static_cast<std::uint32_t>(assignments.ids[original]);
    const std::uint64_t position = cursors[cluster]++;
    index.original_ids[position] = static_cast<std::uint32_t>(original);
    for (std::uint32_t d = 0; d < database.dim; ++d) {
      index.vectors_soa[static_cast<std::uint64_t>(d) * database.count + position] =
          database.values[static_cast<std::size_t>(original) * database.dim + d];
    }
  }

  if (metrics) {
    metrics->build_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    metrics->peak_device_bytes = static_cast<std::size_t>(database.count) * database.dim * sizeof(float);
  }
  return index;
}

}  // namespace vs
