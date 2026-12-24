#pragma once
// Immutable model-file identity from the *opened native handle*, never pathname stat.
#include <cstdint>
#include <cstdio>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace strata::artifact {
#ifdef _WIN32
inline std::string opened_stamp(HANDLE file) {
    BY_HANDLE_FILE_INFORMATION i{};
    if (!GetFileInformationByHandle(file, &i) || (i.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        return {};
    const auto pair = [](DWORD hi, DWORD lo) { return ((uint64_t)hi << 32) | lo; };
    char b[200]{};
    const int n =
        std::snprintf(b, sizeof(b), "w:%llu:%llu:%llu:%llu:%llu", (unsigned long long)i.dwVolumeSerialNumber,
                      (unsigned long long)pair(i.nFileIndexHigh, i.nFileIndexLow),
                      (unsigned long long)pair(i.nFileSizeHigh, i.nFileSizeLow),
                      (unsigned long long)pair(i.ftLastWriteTime.dwHighDateTime, i.ftLastWriteTime.dwLowDateTime),
                      (unsigned long long)pair(i.ftCreationTime.dwHighDateTime, i.ftCreationTime.dwLowDateTime));
    return n > 0 && n < (int)sizeof(b) ? std::string(b, (size_t)n) : std::string();
}
#else
inline std::string opened_stamp(int fd) {
    struct stat i{};
    if (::fstat(fd, &i) || !S_ISREG(i.st_mode))
        return {};
#if defined(__APPLE__)
    const auto m = i.st_mtimespec, c = i.st_ctimespec;
#else
    const auto m = i.st_mtim, c = i.st_ctim;
#endif
    char b[200]{};
    const int n = std::snprintf(b, sizeof(b), "p:%llu:%llu:%llu:%lld:%ld:%lld:%ld", (unsigned long long)i.st_dev,
                                (unsigned long long)i.st_ino, (unsigned long long)i.st_size, (long long)m.tv_sec,
                                (long)m.tv_nsec, (long long)c.tv_sec, (long)c.tv_nsec);
    return n > 0 && n < (int)sizeof(b) ? std::string(b, (size_t)n) : std::string();
}
#endif
} // namespace strata::artifact
