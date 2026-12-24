// Device-independent loader bridge. The caller chooses the native op; this code never enqueues GPU work.
#pragma once
#include "haq.hpp"
#include <cstddef>
#include <optional>
#include <utility>
namespace hyperstrata_internal::haq {
struct SourceView {
    const std::uint8_t *data;
    std::size_t bytes;
    std::uint32_t type;
    const std::vector<std::uint64_t> &shape;
};
using ModelViews = std::vector<std::pair<const std::uint8_t *, std::size_t>>;
struct NativePayload {
    Entry entry;
    std::vector<std::uint8_t> data;
};
std::uint64_t representation_bytes(const SourceView &, Format);
std::optional<NativePayload> read_native(const std::filesystem::path &, const SourceView &, Format,
                                         double max_rmse, const std::string &required_key = {},
                                         const std::string &required_payload = {});
std::string fingerprint(const ModelViews &);
std::string fingerprint_file_set(const std::string &first_shard);
struct Binding {
    std::string name, key, payload, model, exe, dataset, gpu_uuid;
    Format format = Format::Q8_0;
    int sm = 0, driver = 0, runtime = 0;
    double limit = 0;
};
struct NativeConfig {
    std::filesystem::path cache;
    std::optional<Binding> binding;
};
// Unset = no interception. Optional binding must attest EXACTLY one independently qualified Nemo matrix.
const NativeConfig &native_config();
void verify_deployment(const Binding &, const ModelViews &);
} // namespace hyperstrata_internal::haq
