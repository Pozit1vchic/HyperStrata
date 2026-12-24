#include "../../src/hyper/memory/read_priority.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <filesystem>
#include <string>
#include <mutex>
#include <thread>
#include <vector>
using namespace hyperstrata::memory;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x);                                   \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (false)

struct Job {
    int ix;
    size_t n;
    int32_t s;
    bool demand;
    bool operator==(const Job &b) const { return ix == b.ix && n == b.n && s == b.s && demand == b.demand; }
};
void property_checks() {
    uint32_t seed = 12345678;
    auto random = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return seed;
    };
    for (int rep = 0; rep < 5000; ++rep) {
        size_t already = random() % 6, todo = random() % 40;
        std::deque<Job> q, expected;
        std::vector<int32_t> ids;
        for (int i = 0; i < 8; i++)
            ids.push_back((int32_t)(random() % 40));
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (size_t i = 0; i < already; ++i)
            q.push_back({(int)i, static_cast<size_t>(random() % 4096 + 1), (int32_t)i, true});
        expected = q;
        for (size_t i = 0; i < todo; i++)
            q.push_back({(int)(already + i), static_cast<size_t>(random() % 4096 + 1),
                         (int32_t)(random() % 40), false});
        size_t count = 0;
        uint64_t bytes = 0;
        for (auto j : q)
            if (!j.demand && std::binary_search(ids.begin(), ids.end(), j.s)) {
                j.demand = true;
                ++count;
                bytes += j.n;
                expected.push_back(j);
            }
        for (const auto &j : q)
            if (!j.demand && !std::binary_search(ids.begin(), ids.end(), j.s))
                expected.push_back(j);
        auto p = prioritize_demanded_reads(q, ids.data(), ids.size());
        CHECK(q == expected && p.pieces == count && p.bytes == bytes);
        CHECK(prioritize_demanded_reads(q, ids.data(), ids.size()).pieces == 0 && q == expected);
    }
    std::deque<Job> big(4097, Job{1, 100, 3, false});
    auto old = big;
    int32_t target = 3;
    CHECK(prioritize_demanded_reads(big, &target, 1).pieces == 0 && big == old);
    big.pop_front();
    CHECK(prioritize_demanded_reads(big, &target, 1).pieces == 4096);
    CHECK(prioritize_demanded_reads(big, nullptr, 0).pieces == 0);
}
struct Result {
    int place;
    std::vector<int> seen;
};
Result concurrent_file_test(bool promote) {
    // One deterministic in-flight piece, a concurrently adopted tail request, and one real file.
    // The test runner supplies a temporary working directory. OS page caching is allowed.
    const auto base = std::filesystem::temp_directory_path();
    const auto label = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::filesystem::path dir;
    for (unsigned tries = 0; tries < 64; ++tries) {
        auto candidate = base / ("hyper-hms-test-" + label + "-" + std::to_string(tries));
        if (std::filesystem::create_directory(candidate)) {
            dir = candidate;
            break;
        }
    }
    CHECK(!dir.empty());
    const auto file = dir / "pieces.bin";
    std::deque<Job> q;
    std::mutex m;
    std::condition_variable cv;
    bool taken = false, ready = false;
    constexpr int pieces = 96, width = 128;
    constexpr int desired = 23;
    for (int i = 0; i < pieces; i++)
        q.push_back({i, width, i / 4, i < 4});
    std::vector<int> seen(pieces);
    int place = 0, served = 0;
    unsigned char data[width]{};
    {
        std::ofstream f(file, std::ios::binary);
        for (int i = 0; i < pieces; i++) {
            std::fill_n(data, width, (unsigned char)i);
            f.write((char *)data, width);
        }
        CHECK(f.good());
    }
    std::thread consumer([&] {
        std::ifstream f(file, std::ios::binary);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                if (q.empty())
                    break;
                j = q.front();
                q.pop_front();
                if (!taken) {
                    taken = true;
                    cv.notify_one();
                    cv.wait(l, [&] { return ready; });
                }
            }
            f.seekg((std::streamoff)j.ix * width);
            f.read((char *)data, width);
            CHECK(f.gcount() == width);
            for (auto b : data)
                CHECK(b == (unsigned char)j.ix);
            ++seen[j.ix];
            ++served;
            if (j.s == desired)
                place = served;
        }
    });
    {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return taken; });
        const int32_t id = desired;
        if (promote) {
            auto r = prioritize_demanded_reads(q, &id, 1);
            CHECK(r.pieces == 4 && r.bytes == 4 * width);
            CHECK(q.front().ix == 1); // real earlier demand still goes first, in-flight ix=0 is not present
        }
        ready = true;
    }
    cv.notify_one();
    consumer.join();
    CHECK(served == pieces);
    for (auto count : seen)
        CHECK(count == 1);
    CHECK(std::filesystem::remove(file));
    CHECK(std::filesystem::remove(dir));
    return {place, seen};
}
int main() {
    property_checks();
    const auto old = concurrent_file_test(false), now = concurrent_file_test(true);
    CHECK(old.place == 96 && now.place == 8 && old.seen == now.seen);
    std::puts("HMS priority OK: 5000 seeded queue schedules; same 12288 file bytes, each of 96 pieces once; "
              "last demanded piece served at #8 vs #96 (synthetic order, not NVMe latency)");
}
