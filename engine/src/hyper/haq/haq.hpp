// HyperStrata HAQ v1: experimental offline representations. No automatic inference policy.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>
namespace hyperstrata_internal::haq {
enum class Format : std::uint32_t {
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40
};
Format format_from_name(const std::string &);
double default_limit(Format);
struct Request {
    std::string model, tensor;
    std::filesystem::path cache;
    Format format = Format::Q8_0;
    double max_rel_rmse = 0.02; // full tensor relative L2 reconstruction gate, NOT a model quality bound
};
struct Entry {
    std::string key, source_sha256, payload_sha256;
    std::uint32_t source_type = 0, target_type = 0, rank = 0;
    std::array<std::uint64_t, 4> dims{};
    std::uint64_t elements = 0, bytes = 0;
    double rel_rmse = 0, max_abs = 0;
    bool cache_hit = false;
};
Entry quantize(const Request &req);
std::vector<Entry> inspect(const std::filesystem::path &cache, const std::string &key = {});
void clean(const std::filesystem::path &cache, const std::string &key);
class Worker {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    explicit Worker(std::size_t queue_capacity = 2, std::size_t concurrency = 1);
    ~Worker(); // drains pending jobs, then joins
    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;
    std::future<Entry> submit(Request req); // bounded backlog; queue-full throws, never runs inline
};
} // namespace hyperstrata_internal::haq
