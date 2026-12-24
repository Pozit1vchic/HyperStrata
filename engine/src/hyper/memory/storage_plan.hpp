// Local, optional GGUF bulk-read scheduling. No file writes by the runtime. No compute/representation changes.
#pragma once
#include "../../poly/win_direct_io.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <stdexcept>
#include <functional>
#include <iterator>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#elif defined(__linux__)
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

namespace hyperstrata::storage {
namespace fs = std::filesystem;
using strata::poly::DirectAccessHint;
using strata::poly::DirectIoReader;
using strata::poly::DirectReadSpan;
using strata::poly::DirectReadStats;
using Clock = std::chrono::steady_clock;
inline std::string utf8(const fs::path &p) {
    auto u = p.u8string();
    return {u.begin(), u.end()};
}
inline fs::path from_utf8(const std::string &p) {
#if defined(__cpp_char8_t)
    std::u8string u(p.begin(), p.end());
    return fs::path(u);
#else
    return fs::u8path(p);
#endif
}
inline bool local_absolute(const std::string &p) {
    // The local optional layout should not cause a remote lookup.
    if (p.empty() || p.rfind(R"(\\)", 0) == 0 || p.rfind("//", 0) == 0)
        return false;
#ifdef _WIN32
    auto path = from_utf8(p);
    return path.is_absolute() && GetDriveTypeW(path.root_path().c_str()) == DRIVE_FIXED;
#else
    return from_utf8(p).is_absolute(); // POSIX physical-disk probing separately rejects non-local block devices
#endif
}
inline std::string canonical(const std::string &p) {
    if (p.empty())
        return {};
    std::error_code ec;
    auto c = fs::canonical(from_utf8(p), ec);
    if (ec)
        return {};
    auto u = utf8(c);
#ifdef _WIN32
    if (u.rfind(R"(\\?\)", 0) == 0 && u.size() > 6 && u[5] == ':')
        u.erase(0, 4);
#endif
    return local_absolute(u) ? u : std::string();
}
inline fs::path env_plan() {
#ifdef _WIN32
    const DWORD n = GetEnvironmentVariableW(L"HYPER_HMS_STORAGE_PLAN", nullptr, 0);
    if (!n || n > 32768)
        return {};
    std::wstring s(n, L'\0');
    auto k = GetEnvironmentVariableW(L"HYPER_HMS_STORAGE_PLAN", s.data(), n);
    if (!k || k >= n)
        return {};
    s.resize(k);
    return fs::path(s);
#else
    const char *p = std::getenv("HYPER_HMS_STORAGE_PLAN");
    return p ? fs::path(p) : fs::path();
#endif
}
inline bool num(const std::string &s, uint64_t &v) {
    auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return !s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
inline bool valid_range(uint64_t a, uint64_t n, uint64_t size) {
    return n && a <= size && n <= size - a;
}
inline int read_depth() {
    const char *s = std::getenv("HYPER_HMS_IO_DEPTH");
    if (!s || !*s)
        return 8;
    uint64_t n = 0;
    return num(s, n) && n >= 1 && n <= 32 ? (int)n : 0;
}
inline bool enabled() {
    const char *e = std::getenv("HYPER_HMS_SPLIT_IO");
    return (e && std::string(e) == "1") || !env_plan().empty();
}
// Return only identifiable, elementary backing disks, not partitions, letters or paths.
// Unknown, virtual, network and multi-device mappings fall back to the original path.
inline std::string physical_disk(const std::string &file) {
#ifdef _WIN32
    auto f = from_utf8(file);
    wchar_t vol[32768]{}, name[128]{};
    if (!GetVolumePathNameW(f.c_str(), vol, 32768) || GetDriveTypeW(vol) != DRIVE_FIXED ||
        !GetVolumeNameForVolumeMountPointW(vol, name, 128))
        return {};
    std::wstring id(name);
    if (!id.empty() && id.back() == L'\\')
        id.pop_back();
    auto h = CreateFileW(id.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return {};
    VOLUME_DISK_EXTENTS ext{};
    DWORD n = 0;
    bool ok =
        DeviceIoControl(h, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, nullptr, 0, &ext, sizeof(ext), &n, nullptr) != FALSE;
    CloseHandle(h);
    if (!ok || ext.NumberOfDiskExtents != 1)
        return {};
    // A drive letter/volume GUID need not imply another SSD. Group partitions and
    // namespaces exposing the same reported serial; do not parallelize a virtual/RAID device.
    auto devname = std::wstring(LR"(\\.\PhysicalDrive)") + std::to_wstring(ext.Extents[0].DiskNumber);
    HANDLE drive =
        CreateFileW(devname.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (drive == INVALID_HANDLE_VALUE)
        return {};
    STORAGE_PROPERTY_QUERY query{};
    query.PropertyId = StorageDeviceProperty;
    query.QueryType = PropertyStandardQuery;
    alignas(STORAGE_DEVICE_DESCRIPTOR) std::array<unsigned char, 4096> buf{};
    DWORD got = 0;
    ok = DeviceIoControl(drive, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), buf.data(), (DWORD)buf.size(),
                         &got, nullptr) != FALSE;
    CloseHandle(drive);
    if (!ok || got < sizeof(STORAGE_DEVICE_DESCRIPTOR) || got > buf.size())
        return {};
    auto *desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(buf.data());
    if (desc->BusType != BusTypeNvme && desc->BusType != BusTypeSata && desc->BusType != BusTypeAta &&
        desc->BusType != BusTypeSas)
        return {};
    if (!desc->SerialNumberOffset || desc->SerialNumberOffset >= got)
        return {};
    auto begin = buf.begin() + desc->SerialNumberOffset;
    auto end = std::find(begin, buf.begin() + got, 0);
    if (end == buf.begin() + got)
        return {};
    while (begin != end && *begin == ' ')
        ++begin;
    while (end != begin && *(end - 1) == ' ')
        --end;
    if (begin == end)
        return {};
    return "physical:" + std::string(begin, end);
#elif defined(__linux__)
    struct stat s{};
    if (stat(file.c_str(), &s))
        return {};
    std::error_code ec;
    auto dev = fs::canonical(
        fs::path("/sys/dev/block") / (std::to_string(major(s.st_dev)) + ":" + std::to_string(minor(s.st_dev))), ec);
    if (ec || dev.string().find("/virtual/") != std::string::npos)
        return {};
    if (fs::exists(dev / "partition", ec))
        dev = dev.parent_path();
    if (ec || !fs::exists(dev / "device", ec) || ec)
        return {};
    auto backing = fs::canonical(dev / "device", ec);
    return ec ? "" : backing.string();
#else
    (void)file;
    return {};
#endif
}
struct Range {
    std::string source, copy, source_stamp, copy_stamp;
    uint64_t start = 0, bytes = 0, at = 0, source_rate = 0, copy_rate = 0;
};
inline std::vector<std::string> split_line(const std::string &line) {
    std::vector<std::string> fields;
    size_t p = 0;
    for (;;) {
        auto k = line.find('\t', p);
        fields.push_back(line.substr(p, k == std::string::npos ? k : k - p));
        if (k == std::string::npos)
            break;
        p = k + 1;
    }
    return fields;
}
// Accidental-edit / truncation detector for our own local receipts, not an authentication scheme.
inline uint64_t table_sum(uint64_t state, const std::string &line) {
    for (unsigned char c : line) {
        state ^= c;
        state *= 1099511628211ull;
    }
    state ^= (unsigned char)'\n';
    return state * 1099511628211ull;
}
constexpr uint64_t table_start = 14695981039346656037ull;
inline bool read_table(const fs::path &file, bool receipt, std::vector<Range> &v, std::string &err) {
    std::error_code ec;
    auto size = fs::file_size(file, ec);
    if (ec || size > 1024 * 1024) {
        err = "plan missing or larger than 1 MiB";
        return false;
    }
    std::ifstream in(file, std::ios::binary);
    std::string line;
    auto getline_cr = [&]() {
        if (!std::getline(in, line))
            return false;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        return true;
    };
    if (!getline_cr()) {
        err = "missing header";
        return false;
    }
    if (line.size() >= 3 && (uint8_t)line[0] == 0xef && (uint8_t)line[1] == 0xbb && (uint8_t)line[2] == 0xbf)
        line.erase(0, 3);
    uint64_t wanted = 0, actual = table_start;
    auto hdr = split_line(line);
    if (receipt ? (hdr.size() != 2 || hdr[0] != "HMS-VERIFIED-1" || !num(hdr[1], wanted)) : line != "HMS-RANGES-1") {
        err = "wrong plan header";
        return false;
    }
    while (getline_cr()) {
        if (line.empty() || line.front() == '#')
            continue;
        if (receipt)
            actual = table_sum(actual, line);
        auto f = split_line(line);
        Range r{};
        if (v.size() >= 256 || f.size() != (receipt ? 9u : 5u) || line.find('\0') != std::string::npos) {
            err = "malformed range record";
            return false;
        }
        if (!local_absolute(f[0]) || !local_absolute(f[3])) {
            err = "absolute local source/copy paths required";
            return false;
        }
        r.source = canonical(f[0]);
        r.copy = canonical(f[3]);
        if (r.source.empty() || r.copy.empty() || r.source == r.copy || !num(f[1], r.start) || !num(f[2], r.bytes) ||
            !r.bytes || !num(f[4], r.at) || r.start > UINT64_MAX - r.bytes || r.at > UINT64_MAX - r.bytes) {
            err = "invalid range or path";
            return false;
        }
        if (receipt) {
            r.source_stamp = f[5];
            r.copy_stamp = f[6];
            if (r.source_stamp.empty() || r.copy_stamp.empty() || !num(f[7], r.source_rate) ||
                !num(f[8], r.copy_rate) || !r.source_rate || !r.copy_rate || r.source_rate > 1000000000000ull ||
                r.copy_rate > 1000000000000ull) {
                err = "invalid identity or measured rate";
                return false;
            }
        }
        v.push_back(std::move(r));
    }
    if (!in.eof() || v.empty() || (receipt && actual != wanted)) {
        err = "incomplete, changed or empty plan";
        return false;
    }
    return true;
}
inline void add_stats(DirectReadStats &a, const DirectReadStats &b) {
    a.total_bytes += b.total_bytes;
    a.direct_bytes += b.direct_bytes;
    a.bounce_bytes += b.bounce_bytes;
    a.fallback_bytes += b.fallback_bytes;
    a.bounce_pieces += b.bounce_pieces;
    a.direct_pieces += b.direct_pieces;
    a.unbuffered = (a.total_bytes == b.total_bytes || a.unbuffered) && b.unbuffered && b.fallback_bytes == 0;
}
// Byte-for-byte offline preparation. The runtime trusts this local receipt and rechecks handle identities;
// storage is immutable while a model is loaded, as with ordinary GGUF mmaps. No copied upstream code.
inline bool verify(const fs::path &spec, std::vector<Range> &out, std::string &err) {
    if (!read_table(spec, false, out, err))
        return false;
    constexpr size_t chunk = 4u << 20;
    auto deleter = [](uint8_t *p) { DirectIoReader::free_aligned(p); };
    std::unique_ptr<uint8_t, decltype(deleter)> a((uint8_t *)DirectIoReader::alloc_aligned(chunk), deleter),
        b((uint8_t *)DirectIoReader::alloc_aligned(chunk), deleter);
    if (!a || !b) {
        err = "verification buffer allocation failed";
        return false;
    }
    for (auto &r : out) {
        DirectIoReader x, y;
        if (!x.open(r.source, err, 2, false, DirectAccessHint::kSequential, 4, true) ||
            !y.open(r.copy, err, 2, false, DirectAccessHint::kSequential, 4, true) ||
            !valid_range(r.start, r.bytes, x.file_size()) || !valid_range(r.at, r.bytes, y.file_size())) {
            err = "range is unavailable/outside file";
            return false;
        }
        r.source_stamp = x.file_stamp();
        r.copy_stamp = y.file_stamp();
        if (r.source_stamp.empty() || r.copy_stamp.empty() || r.source_stamp == r.copy_stamp) {
            err = "unidentified source or copy is the same file";
            return false;
        }
        uint64_t xn = 0, yn = 0;
        for (uint64_t k = 0; k < r.bytes;) {
            auto n = (size_t)std::min<uint64_t>(chunk, r.bytes - k);
            auto t = Clock::now();
            if (!x.read_at(r.start + k, a.get(), n, err))
                return false;
            auto t1 = Clock::now();
            if (!y.read_at(r.at + k, b.get(), n, err))
                return false;
            auto t2 = Clock::now();
            xn += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t).count();
            yn += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
            if (!std::equal(a.get(), a.get() + n, b.get())) {
                err = "different bytes in replica";
                return false;
            }
            k += n;
        }
        if (x.file_stamp() != r.source_stamp || y.file_stamp() != r.copy_stamp) {
            err = "file changed during verification";
            return false;
        }
        auto rate = [&](uint64_t ns) {
            return (uint64_t)std::clamp((double)r.bytes * 1e9 / std::max((double)ns, 1.), 1., 1e12);
        };
        r.source_rate = rate(xn);
        r.copy_rate = rate(yn);
        std::fprintf(stderr,
                     "verified %llu bytes; read service %.1f/%.1f MB/s (not decode), handles unbuffered=%d/%d\n",
                     (unsigned long long)r.bytes, r.source_rate / 1e6, r.copy_rate / 1e6, int(x.bypasses_cache()),
                     int(y.bypasses_cache()));
    }
    return true;
}
inline std::string receipt_text(const std::vector<Range> &table) {
    std::string body;
    uint64_t sum = table_start;
    for (const auto &r : table) {
        auto line = r.source + "\t" + std::to_string(r.start) + "\t" + std::to_string(r.bytes) + "\t" + r.copy + "\t" +
                    std::to_string(r.at) + "\t" + r.source_stamp + "\t" + r.copy_stamp + "\t" +
                    std::to_string(r.source_rate) + "\t" + std::to_string(r.copy_rate);
        sum = table_sum(sum, line);
        body += line + "\n";
    }
    return "HMS-VERIFIED-1\t" + std::to_string(sum) + "\n" + body;
}
struct OwnedSpan {
    DirectReadSpan span{};
    const uint8_t *owner = nullptr;
}; // an actual common destination allocation, never a guess
struct Bulk {
    std::string path;
    std::vector<OwnedSpan> spans;
    std::string source_stamp; // original mapped model handle, mandatory for real storage calls
};
struct Result {
    DirectReadStats io{};
    size_t lanes = 0, submissions = 0, merged = 0;
    uint64_t replica_bytes = 0;
};
// An original split or a verified good replica can be picked. On error (including a changed copy) discard
// the whole tentative result; caller re-reads all destinations by the original successful mapping path.
using DiskId = std::string (*)(const std::string &);
inline bool run(const std::vector<Bulk> &files, const std::vector<Range> &table, int depth, bool mapped, Result &res,
                std::string &err, DiskId disk = physical_disk) {
    if (depth < 1 || depth > 32 || files.empty() || files.size() > 32) {
        err = "unsupported input/queue depth";
        return false;
    }
    struct Target {
        std::string path, device, stamp;
        uint64_t rate = 1000000000ull;
        std::vector<OwnedSpan> pending;
        std::vector<DirectReadSpan> spans;
        std::unique_ptr<DirectIoReader> reader;
        DirectReadStats stats{};
        bool good = false;
        bool mapped_origin = false;
    };
    std::vector<Target> targets;
    std::map<std::string, size_t> index;
    std::map<std::string, uint64_t> queued;
    auto get = [&](const std::string &path) -> size_t {
        if (auto it = index.find(path); it != index.end())
            return it->second;
        size_t i = targets.size();
        if (i == 8)
            throw std::runtime_error("too many storage files");
        Target t;
        t.path = path;
        t.device = disk(path);
        targets.push_back(std::move(t));
        index[path] = i;
        return i;
    };
    std::vector<size_t> origins;
    origins.reserve(files.size());
    std::map<std::string, std::vector<const Range *>> eligible;
    for (const auto &f : files) {
        if (f.spans.empty()) {
            origins.push_back(SIZE_MAX);
            continue;
        }
        auto name = canonical(f.path);
        if (name.empty())
            return false;
        auto i = get(name);
        origins.push_back(i);
        if (targets[i].device.empty())
            return false;
        if (f.source_stamp.empty() || (!targets[i].stamp.empty() && targets[i].stamp != f.source_stamp)) {
            err = "source does not match the model's mapped file";
            return false;
        }
        targets[i].stamp = f.source_stamp;
        targets[i].mapped_origin = true;
        for (const auto &r : table)
            if (r.source == name) {
                auto j = get(r.copy);
                if (targets[j].device.empty() || targets[i].device == targets[j].device)
                    continue;
                if ((!targets[i].stamp.empty() && targets[i].stamp != r.source_stamp) ||
                    (!targets[j].stamp.empty() && targets[j].stamp != r.copy_stamp)) {
                    err = "mixed versions of file";
                    return false;
                }
                targets[i].stamp = r.source_stamp;
                targets[i].rate = r.source_rate;
                targets[j].stamp = r.copy_stamp;
                targets[j].rate = r.copy_rate;
                eligible[name].push_back(&r);
            }
    }
    // Without different physical disks no new handles, scratch buffers or worker threads are allocated.
    std::map<std::string, bool> ids;
    for (const auto &t : targets)
        if (!t.device.empty())
            ids[t.device] = true;
    if (ids.size() < 2 || ids.size() > 4)
        return false;
    // Every eligible vector is in source-offset order. Skip ranges that have
    // ended via binary search on prefix maximal ends (handles overlapping copies).
    struct Coverage {
        std::vector<uint64_t> max_end;
    };
    std::map<std::string, Coverage> coverage;
    for (auto &[name, ranges] : eligible) {
        std::sort(ranges.begin(), ranges.end(), [](const Range *a, const Range *b) { return a->start < b->start; });
        auto &ends = coverage[name].max_end;
        ends.reserve(ranges.size());
        for (auto r : ranges)
            ends.push_back(std::max(ends.empty() ? uint64_t(0) : ends.back(), r->start + r->bytes));
    }
    size_t pieces = 0;
    Result result{};
    for (size_t fi = 0; fi < files.size(); ++fi) {
        size_t i = origins[fi];
        if (i == SIZE_MAX)
            continue;
        const auto &ranges = eligible[targets[i].path];
        const auto &ends = coverage[targets[i].path].max_end;
        for (auto item : files[fi].spans) {
            auto span = item.span;
            if (!span.length)
                continue;
            if (!span.dst || span.offset > UINT64_MAX - span.length)
                return false;
            while (span.length) {
                uint64_t n = std::min<uint64_t>(span.length, 4u << 20);
                size_t best = i;
                uint64_t off = span.offset;
                // Search only overlapping and the next range. The prefix maximum
                // makes skipping old intervals safe even when full and partial copies overlap.
                const size_t first = (size_t)(std::upper_bound(ends.begin(), ends.end(), span.offset) - ends.begin());
                size_t covered = first;
                for (; covered < ranges.size(); ++covered) {
                    auto r = ranges[covered];
                    if (r->start > span.offset) {
                        n = std::min(n, r->start - span.offset);
                        break;
                    }
                    if (r->start + r->bytes > span.offset)
                        n = std::min(n, r->start + r->bytes - span.offset);
                }
                auto score = [&](size_t k) {
                    return (double(queued[targets[k].device]) + double(n)) / double(targets[k].rate);
                };
                for (size_t ri = first; ri < covered; ++ri) {
                    auto r = ranges[ri];
                    if (span.offset - r->start < r->bytes) {
                        size_t j = index.at(r->copy);
                        if (score(j) < score(best)) {
                            best = j;
                            off = r->at + (span.offset - r->start);
                        }
                    }
                }
                if (++pieces > 2500000 || queued[targets[best].device] > UINT64_MAX - n) {
                    err = "oversized bulk request";
                    return false;
                }
                queued[targets[best].device] += n;
                if (best != i)
                    result.replica_bytes += n;
                targets[best].pending.push_back({{off, n, span.dst}, item.owner});
                span.offset += n;
                span.dst += (size_t)n;
                span.length -= n;
            }
        }
    }
    // Enforce the caller's non-overlapping destination lease. Multiple lanes must
    // never DMA/read to overlapping virtual ranges, even for matching source bytes.
    std::vector<std::pair<uintptr_t, uintptr_t>> destinations;
    destinations.reserve(pieces);
    for (const auto &t : targets)
        for (const auto &item : t.pending) {
            const auto p = (uintptr_t)item.span.dst;
            const auto len = item.span.length;
            if (len > UINTPTR_MAX - p) {
                err = "destination overflow";
                return false;
            }
            destinations.emplace_back(p, p + (uintptr_t)len);
        }
    std::sort(destinations.begin(), destinations.end());
    for (size_t j = 1; j < destinations.size(); ++j)
        if (destinations[j - 1].second > destinations[j].first) {
            err = "overlapping destinations";
            return false;
        }
    // A verified source is checked even if every byte was assigned to its replica.
    for (auto &t : targets)
        if (!t.pending.empty() || !t.stamp.empty()) {
            t.reader = std::make_unique<DirectIoReader>();
            if (!t.reader->open(t.path, err, std::min(4, depth), mapped && t.mapped_origin,
                                DirectAccessHint::kSequential, depth, true) ||
                (!t.stamp.empty() && t.reader->file_stamp() != t.stamp)) {
                err = "storage file or receipt is stale";
                return false;
            }
        }
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t ti = 0; ti < targets.size(); ++ti) {
        auto &t = targets[ti];
        if (t.pending.empty())
            continue;
        std::sort(t.pending.begin(), t.pending.end(), [](auto a, auto b) { return a.span.offset < b.span.offset; });
        const uint8_t *last_owner = nullptr;
        for (auto item : t.pending) {
            auto v = item.span;
            if (item.owner && item.owner == last_owner && !t.spans.empty()) {
                auto &last = t.spans.back();
                if (last.offset + last.length == v.offset && last.dst + last.length == v.dst &&
                    last.length + v.length <= 16u * 1024u * 1024u) {
                    last.length += v.length;
                    ++result.merged;
                    continue;
                }
            }
            t.spans.push_back(v);
            last_owner = item.owner;
        }
        result.submissions += t.spans.size();
        groups[t.device].push_back(ti);
    }
    if (groups.size() < 2)
        return false;
    auto worker = [&](const std::vector<size_t> &entries) {
        try {
            for (auto k : entries) {
                auto &t = targets[k];
                std::string e;
                t.good = t.reader->read_batch(t.spans.data(), t.spans.size(), e, &t.stats);
                if (!t.good)
                    break;
            }
        } catch (...) { /* join all work and fall back without publishing partial reads */
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(groups.size() - 1);
    auto first = groups.begin();
    try {
        for (auto g = std::next(first); g != groups.end(); ++g)
            threads.emplace_back(worker, std::cref(g->second));
    } catch (...) {
        for (auto &t : threads)
            t.join();
        err = "cannot start disk lane";
        return false;
    }
    worker(first->second);
    for (auto &t : threads)
        t.join();
    for (auto &t : targets) {
        if (!t.stamp.empty() && t.reader->file_stamp() != t.stamp) {
            err = "storage changed during read";
            return false;
        }
        if (!t.spans.empty()) {
            if (!t.good) {
                err = "one or more disk lanes failed";
                return false;
            }
            add_stats(result.io, t.stats);
        }
    }
    result.lanes = groups.size();
    res = result;
    return true;
}
inline bool configured_batch(const std::vector<Bulk> &files, bool mapped, Result &result) {
    try {
        std::string err;
        std::vector<Range> ranges;
        auto p = env_plan();
        bool ok =
            (p.empty() || read_table(p, true, ranges, err)) && run(files, ranges, read_depth(), mapped, result, err);
        if (ok)
            std::fprintf(
                stderr,
                "hyper-hms-storage: independent_devices=%zu read_B=%llu replica_B=%llu coalesced=%zu qdepth=%d\n",
                result.lanes, (unsigned long long)result.io.total_bytes, (unsigned long long)result.replica_bytes,
                result.merged, read_depth());
        else if (!err.empty())
            std::fprintf(stderr, "hyper-hms-storage: original reads retained: %s\n", err.c_str());
        return ok;
    } catch (const std::exception &) {
        std::fprintf(stderr, "hyper-hms-storage: planner unavailable, using original reads\n");
        return false;
    }
}
} // namespace hyperstrata::storage
