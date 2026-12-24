// Create a local proof of byte-identical GGUF ranges. Does not write either model.
#include "storage_plan.hpp"
namespace {
int prepare(const std::filesystem::path &spec, const std::filesystem::path &out) {
    try {
        if (std::filesystem::exists(out)) {
            std::fprintf(stderr, "Output already exists; choose a NEW receipt.\n");
            return 2;
        }
        std::string err;
        std::vector<hyperstrata::storage::Range> ranges;
        if (!hyperstrata::storage::verify(spec, ranges, err)) {
            std::fprintf(stderr, "Not verified: %s\n", err.c_str());
            return 2;
        }
        auto data = hyperstrata::storage::receipt_text(ranges);
#if defined(_MSC_VER)
        FILE *f = nullptr;
        (void)_wfopen_s(&f, out.c_str(), L"wbx");
#elif defined(_WIN32)
        auto f = _wfopen(out.c_str(), L"wbx");
#else
        auto f = std::fopen(out.c_str(), "wbx");
#endif
        if (!f) {
            std::fprintf(stderr, "Cannot exclusively create receipt.\n");
            return 2;
        }
        const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
        const int c = std::fclose(f);
        if (!ok || c) {
            std::error_code ec;
            std::filesystem::remove(out, ec);
            return 2;
        }
        std::fprintf(stderr, "Verified %zu range(s); no original or mirror file modified.\n", ranges.size());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Storage preparation failed: %s\n", e.what());
        return 2;
    }
}
} // namespace
#ifdef _MSC_VER
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    if (argc != 3) {
        std::fprintf(stderr, "hyper-storage-prepare RANGE_SPEC.tsv NEW_RECEIPT.tsv\n");
        return 2;
    }
    return prepare(std::filesystem::path(argv[1]), std::filesystem::path(argv[2]));
}
