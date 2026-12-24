// Fixed-size, local, advisory I/O history. No weights, tokens, text or absolute paths in the payload.
#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <string>
#include <cstdint>
#include <cstring>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#else
#include <fcntl.h>
#include <unistd.h>
#endif
namespace hyperstrata::memory {
// Windows environment strings are UTF-16. getenv()+u8path() interprets the ANSI code
// page as UTF-8 and loses ordinary non-ASCII user directory names on Windows.
inline std::filesystem::path configured_history_directory() {
#ifdef _WIN32
    constexpr wchar_t name[] = L"HYPER_HMS_HISTORY_DIR";
    const DWORD needed = ::GetEnvironmentVariableW(name, nullptr, 0);
    if (needed <= 1 || needed > 32768) return {};
    std::wstring value(needed, L'\0');
    const DWORD copied = ::GetEnvironmentVariableW(name, value.data(), needed);
    if (!copied || copied >= needed) return {}; // unset/changed while sizing; this cache is optional
    value.resize(copied);
    return std::filesystem::path(value);
#else
    const char* dir = std::getenv("HYPER_HMS_HISTORY_DIR");
    return dir && *dir ? std::filesystem::path(dir) : std::filesystem::path{};
#endif
}
struct RankHistory {
    static constexpr size_t header = 24, payload = 256u * 16u * 3u;
    std::array<uint8_t, header + payload> b{};
    void put(size_t off, uint64_t x, int width) {
        for (int i = 0; i < width; ++i)
            b[off + (size_t)i] = uint8_t(x >> (8 * i));
    }
    void identify(uint64_t fp, uint32_t nl, uint32_t ne) {
        std::memcpy(b.data(), "HMSRANK1", 8);
        put(8, fp, 8);
        put(16, nl, 4);
        put(20, ne, 4);
    }
    bool read(const std::filesystem::path &path, uint64_t fp, uint32_t nl, uint32_t ne) {
        std::ifstream f(path, std::ios::binary);
        if (!f.read((char *)b.data(), b.size()) || f.peek() != std::char_traits<char>::eof())
            return false;
        RankHistory expected;
        expected.identify(fp, nl, ne);
        if (std::memcmp(b.data(), expected.b.data(), header))
            return false;
        for (size_t i = header; i < b.size(); i += 3)
            if (b[i] > 128 || b[i + 1] > b[i] || b[i + 2] > b[i + 1])
                return false;
        return true;
    }
    // Never truncate the previous file or follow an existing staging symlink. Failure before rename leaves
    // the previous complete file intact. Competing stores are last-writer-wins, not a cross-process merge.
    bool write(const std::filesystem::path &path) const {
        std::filesystem::path tmp;
#ifdef _WIN32
        HANDLE handle = INVALID_HANDLE_VALUE;
#else
        int fd = -1;
#endif
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 12; ++i) {
            tmp = path;
            tmp += ".tmp-" + std::to_string(now) + "-" + std::to_string(i);
#ifdef _WIN32
            // CREATE_NEW is wide-path, exclusive and never truncates an existing staging file.
            handle = ::CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle != INVALID_HANDLE_VALUE) break;
            const DWORD err = ::GetLastError();
            if (err != ERROR_FILE_EXISTS && err != ERROR_ALREADY_EXISTS) return false;
#else
            fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
            if (fd >= 0) break;
#endif
        }
        bool ok = false;
#ifdef _WIN32
        if (handle == INVALID_HANDLE_VALUE) return false;
        static_assert(header + payload <= UINT32_MAX);
        DWORD transferred = 0;
        const auto count = static_cast<DWORD>(b.size());
        const bool wrote = ::WriteFile(handle, b.data(), count, &transferred, nullptr) && transferred == count;
        const bool closed = ::CloseHandle(handle) != FALSE;
        ok = wrote && closed;
#else
        if (fd < 0) return false;
        FILE *f = ::fdopen(fd, "wb");
        if (!f)
            ::close(fd);
        if (f) {
            const bool written = std::fwrite(b.data(), 1, b.size(), f) == b.size();
            const int closed = std::fclose(f);
            ok = written && !closed;
        }
#endif
        std::error_code ec;
        if (ok) {
#ifdef _WIN32
            ok = MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) !=
                 0;
#else
            std::filesystem::rename(tmp, path, ec);
            ok = !ec;
#endif
        }
        if (!ok)
            std::filesystem::remove(tmp, ec);
        return ok;
    }
};
} // namespace hyperstrata::memory
