// Device-independent, actual file reads. The topology function is injected only in this test,
// to validate two-lane scheduling separately from physical device discovery / bandwidth.
#include "../../src/hyper/memory/storage_plan.hpp"
#include <iostream>
namespace st = hyperstrata::storage;
namespace fs = std::filesystem;
static std::string fake_disk(const std::string &p) {
    return p.find("replica") != std::string::npos ? "test-B" : "test-A";
}
static std::string same_disk(const std::string &) {
    return "test-A";
}
static void check(bool v, const char *why) {
    if (!v)
        throw std::runtime_error(why);
}
struct Temp {
    fs::path dir;
    Temp() {
        for (int i = 0; i < 32; ++i) {
            auto n = std::chrono::steady_clock::now().time_since_epoch().count();
            auto p = fs::temp_directory_path() / ("hms-io-fixture-" + std::to_string(n) + "-" + std::to_string(i));
            if (fs::create_directory(p)) {
                dir = p;
                return;
            }
        }
        throw std::runtime_error("temp dir");
    }
    ~Temp() {
        std::error_code e;
        fs::remove_all(dir, e);
    }
};
int main() {
    try {
        Temp tmp;
        auto s = tmp.dir / "source.gguf", r = tmp.dir / "replica.bin", spec = tmp.dir / "ranges.tsv";
        constexpr size_t n = 8u * 1024u * 1024u, lo = 4099, sz = n - 9007, roff = 157;
        std::vector<uint8_t> b(n);
        for (size_t i = 0; i < n; ++i)
            b[i] = (uint8_t)(i / 313 + i % 173);
        {
            std::ofstream f(s, std::ios::binary);
            f.write((char *)b.data(), (std::streamsize)b.size());
        }
        {
            std::ofstream f(r, std::ios::binary);
            std::string pad(roff, 'x');
            f << pad;
            f.write((char *)b.data() + lo, sz);
        }
        {
            std::ofstream f(spec, std::ios::binary);
            f << "HMS-RANGES-1\r\n"
              << st::utf8(s) << '\t' << lo << '\t' << sz << '\t' << st::utf8(r) << '\t' << roff << "\r\n";
        }
        std::string e;
        std::vector<st::Range> ranges;
        check(st::verify(spec, ranges, e), "offline exact compare failed");
        auto rec = tmp.dir / "receipt";
        {
            std::ofstream out(rec, std::ios::binary);
            out << st::receipt_text(ranges);
        }
        std::vector<st::Range> receipt;
        check(st::read_table(rec, true, receipt, e) && receipt.size() == 1, "receipt parse");
        // Make equal service weights so each virtual device actually gets work.
        receipt[0].copy_rate = receipt[0].source_rate = 10;
        st::Bulk f{st::utf8(s), {}, receipt[0].source_stamp};
        std::vector<uint8_t> dst(n, 255);
        for (size_t pos = 0; pos < n;) {
            size_t k = std::min(n - pos, size_t(113117));
            f.spans.push_back({{pos, k, dst.data() + pos}, dst.data()});
            pos += k;
        }
        st::Result res;
        check(!st::run({f}, receipt, 2, false, res, e, same_disk), "same physical disk selected");
        auto wrong = f; wrong.source_stamp += "different";
        check(!st::run({wrong}, receipt, 2, false, res, e, fake_disk), "wrong mmap identity accepted");
        auto overlapping = f; overlapping.spans.push_back(f.spans.front());
        check(!st::run({overlapping}, receipt, 2, false, res, e, fake_disk), "overlapping output accepted");
        check(!st::run({f}, receipt, 33, false, res, e, fake_disk), "invalid depth selected");
        check(st::run({f}, receipt, 2, false, res, e, fake_disk), "parallel range read failed");
        check(res.lanes == 2 && res.replica_bytes > 0 && res.replica_bytes < sz && res.io.total_bytes == n,
              "accounting");
        check(dst == b, "bytes differ");
        {
            std::ofstream o(r, std::ios::binary | std::ios::app);
            o.put('x');
        }
        check(!st::run({f}, receipt, 1, false, res, e, fake_disk), "stale receipt accepted");
        {
            std::fstream o(r, std::ios::in | std::ios::out | std::ios::binary);
            o.seekp(roff + 13);
            o.put((char)(b[lo + 13] ^ 0xff));
        }
        ranges.clear();
        check(!st::verify(spec, ranges, e), "same length/content mismatch accepted");
        std::cout << "byte identity, partial replica mapping, stale/mismatch handling, duplicate disk and depth guards "
                     "passed; no physical SSD benchmark\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
