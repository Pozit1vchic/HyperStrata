// See docs/hyperstrata/HAQ.md for the v1 integrity (not authentication) / ownership contract.
#include "haq.hpp"
#include "codec.hpp"
#include "native.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include <locale>
#include <sstream>
extern "C" {
#include "sha256/sha256.h" // already vendored, public domain; no new dependency
}
#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
namespace hyperstrata_internal::haq {
namespace fs = std::filesystem;
namespace {
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Bytes32 = std::array<U8, 32>;
using Header = std::array<U8, 184>;
constexpr U32 layout_version = 1;
constexpr std::array<U8, 8> magic = {'H', 'A', 'Q', 'C', 'A', 'C', 'H', 'E'};
constexpr std::size_t io_chunk = 256 * 1024;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 && sizeof(double) == 8);
[[noreturn]] void fail(const std::string &msg) { throw std::runtime_error(msg); }
class Hash {
    sha256_t h{};

  public:
    Hash() { sha256_init(&h); }
    void add(const void *p, std::size_t n) { sha256_update(&h, static_cast<const U8 *>(p), n); }
    Bytes32 finish() {
        Bytes32 d{};
        sha256_final(&h, d.data());
        return d;
    }
};
Bytes32 digest(const void *p, std::size_t n) {
    Hash h;
    h.add(p, n);
    return h.finish();
}
std::string hex(const U8 *b) {
    static constexpr char t[] = "0123456789abcdef";
    std::string r(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        r[2 * i] = t[b[i] >> 4];
        r[2 * i + 1] = t[b[i] & 15];
    }
    return r;
}
bool valid_key(const std::string &k) {
    return k.size() == 64 && std::all_of(k.begin(), k.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}
template <class T> void put(Header &h, int off, T x) { std::memcpy(h.data() + off, &x, sizeof(T)); }
template <class T> T get(const Header &h, int off) {
    T x;
    std::memcpy(&x, h.data() + off, sizeof(T));
    return x;
}
U64 checked_mul(U64 a, U64 b) {
    if (!b || !a || a > std::numeric_limits<U64>::max() / b)
        fail("zero or overflowing shape");
    return a * b;
}
U64 encoded_bytes(U32 f, U64 n) {
    const auto &c = codec(static_cast<Format>(f));
    if (n % c.width)
        fail("invalid quant layout");
    return checked_mul(n / c.width, c.bytes);
}
void no_link(const fs::path &p) {
    if (fs::is_symlink(fs::symlink_status(p)))
        fail("cache symlinks are refused");
#ifdef _WIN32
    DWORD a = GetFileAttributesW(p.c_str());
    if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT))
        fail("cache reparse points are refused");
#endif
}
fs::path store_dir(const fs::path &cache, bool create) {
    if (cache.empty())
        fail("explicit --cache directory required");
    auto root = fs::absolute(cache).lexically_normal();
    if (root == root.root_path())
        fail("root directory is not a cache");
    auto d = root / "haq-v1";
    fs::path x = d.root_path();
    for (const auto &part : d.relative_path()) {
        x /= part;
        no_link(x);
    }
    if (create)
        fs::create_directories(d);
    if (!fs::is_directory(d))
        fail("cache does not exist: expected <cache>/haq-v1");
    return d;
}
Entry unpack(const Header &h) {
    if (!std::equal(magic.begin(), magic.end(), h.begin()) || get<U32>(h, 8) != layout_version)
        fail("unrecognized HAQ record");
    auto seal = digest(h.data(), 152);
    if (!std::equal(seal.begin(), seal.end(), h.begin() + 152))
        fail("HAQ header digest mismatch");
    Entry e;
    e.key = hex(digest(h.data(), 104).data());
    e.source_sha256 = hex(h.data() + 72);
    e.payload_sha256 = hex(h.data() + 104);
    e.source_type = get<U32>(h, 12);
    e.target_type = get<U32>(h, 16);
    e.rank = get<U32>(h, 20);
    if ((e.source_type != 0 && e.source_type != 1 && e.source_type != 30) || e.rank < 1 || e.rank > 4)
        fail("invalid HAQ source metadata");
    U64 n = 1;
    for (U32 i = 0; i < 4; i++) {
        e.dims[i] = get<U64>(h, 24 + 8 * i);
        if (i < e.rank)
            n = checked_mul(n, e.dims[i]);
        else if (e.dims[i])
            fail("noncanonical shape");
    }
    e.elements = get<U64>(h, 56);
    e.bytes = get<U64>(h, 64);
    if (e.dims[0] % codec(static_cast<Format>(e.target_type)).width || n != e.elements ||
        e.bytes != encoded_bytes(e.target_type, n))
        fail("invalid HAQ record extent");
    e.rel_rmse = get<double>(h, 136);
    e.max_abs = get<double>(h, 144);
    if (!std::isfinite(e.rel_rmse) || e.rel_rmse < 0 || !std::isfinite(e.max_abs) || e.max_abs < 0)
        fail("invalid HAQ quality metadata");
    return e;
}
Entry verify_file(const fs::path &d, const std::string &key, std::vector<U8> *data = nullptr,
                  U64 expected_bytes = 0) {
    if (!valid_key(key))
        fail("invalid key: expected 64 lowercase hex characters");
    auto p = d / (key + ".haq");
    no_link(p);
    if (!fs::is_regular_file(p))
        fail("cache entry not found");
    auto size = fs::file_size(p);
    std::ifstream in(p, std::ios::binary);
    Header h{};
    if (!in.read(reinterpret_cast<char *>(h.data()), h.size()))
        fail("truncated HAQ header");
    auto e = unpack(h);
    if (e.key != key || size < h.size() || size - h.size() != e.bytes)
        fail("cache key or size mismatch");
    if (data) {
        if (!expected_bytes || e.bytes != expected_bytes || e.bytes > (U64(256) << 20))
            fail("native cache payload exceeds selected extent/budget");
        data->resize(static_cast<std::size_t>(e.bytes));
    }
    std::array<char, io_chunk> buf{};
    Hash hash;
    for (U64 left = e.bytes; left;) {
        auto n = std::min<U64>(left, buf.size());
        char *dest = data ? reinterpret_cast<char *>(data->data() + (e.bytes - left)) : buf.data();
        if (!in.read(dest, static_cast<std::streamsize>(n)))
            fail("truncated cache payload");
        hash.add(dest, static_cast<std::size_t>(n));
        left -= n;
    }
    if (hex(hash.finish().data()) != e.payload_sha256)
        fail("cache payload digest mismatch");
    e.cache_hit = true;
    return e;
}
void admit(const Entry &e, double limit) {
    if (e.rel_rmse > limit)
        fail("rejected: tensor relative RMSE exceeds limit (" + std::to_string(e.rel_rmse) + " > " +
             std::to_string(limit) + ")");
}
struct Staging {
    fs::path dir, file;
    explicit Staging(const fs::path &base) {
        static std::atomic<U64> seq{};
#ifdef _WIN32
        auto pid = GetCurrentProcessId();
#else
        auto pid = getpid();
#endif
        for (int i = 0; i < 32; i++) {
            const auto s = seq.fetch_add(1);
            const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            auto candidate = base / (".stage-" + std::to_string(pid) + "-" + std::to_string(now) + "-" +
                                     std::to_string(s));
            if (fs::create_directory(candidate)) {
                dir = candidate;
                file = dir / "value.tmp";
                return;
            }
        }
        fail("unable to create private staging directory");
    }
    ~Staging() {
        std::error_code ec;
        fs::remove(file, ec);
        fs::remove(dir, ec);
    } // Never recursive.
};
} // namespace
std::uint64_t representation_bytes(const SourceView &s, Format f) {
    auto &c = codec(f);
    if ((s.type != 0 && s.type != 1 && s.type != 30) || s.shape.empty() || s.shape.size() > 4 ||
        s.shape[0] % c.width)
        fail("invalid source tensor shape/precision for native HAQ");
    U64 n = 1;
    for (auto d : s.shape)
        n = checked_mul(n, d);
    if (checked_mul(n, s.type == 0 ? 4 : 2) != s.bytes)
        fail("native source size mismatch");
    return encoded_bytes(static_cast<U32>(f), n);
}
std::optional<NativePayload> read_native(const fs::path &cache, const SourceView &s, Format f, double limit,
                                         const std::string &key, const std::string &payload) {
    const U64 out = representation_bytes(s, f);
    if (out > (U64(256) << 20) && key.empty())
        return std::nullopt;
    if (out > (U64(256) << 20) || !s.data || !std::isfinite(limit) || limit < 0 || limit > 1)
        fail("invalid native HAQ request/budget");
    // A cold/missing optional cache is a miss. The opener rejects reparse paths on hits.
    if (key.empty() && !fs::exists(cache / "haq-v1"))
        return std::nullopt;
    const auto d = store_dir(cache, false);
    const auto sha = digest(s.data, s.bytes);
    Header h{};
    std::copy(magic.begin(), magic.end(), h.begin());
    put(h, 8, layout_version);
    put(h, 12, s.type);
    put(h, 16, static_cast<U32>(f));
    put(h, 20, static_cast<U32>(s.shape.size()));
    for (std::size_t i = 0; i < s.shape.size(); ++i)
        put(h, 24 + 8 * static_cast<int>(i), s.shape[i]);
    put(h, 56, static_cast<U64>(s.bytes / (s.type == 0 ? 4 : 2)));
    put(h, 64, out);
    std::copy(sha.begin(), sha.end(), h.begin() + 72);
    auto actual = hex(digest(h.data(), 104).data());
    if (!key.empty() && actual != key)
        fail("qualified key and mapped source differ");
    auto path = d / (actual + ".haq");
    no_link(path);
    if (!fs::exists(path) && key.empty())
        return std::nullopt;
    NativePayload r;
    r.entry = verify_file(d, actual, &r.data, out);
    if (!payload.empty() && r.entry.payload_sha256 != payload)
        fail("qualified payload digest mismatch");
    admit(r.entry, limit);
    return r;
}
std::string fingerprint(const ModelViews &v) {
    if (v.empty() || v.size() > 4096)
        fail("invalid model views");
    Hash h;
    const char domain[] = "HyperStrata.HAQ.model.v1";
    h.add(domain, sizeof(domain));
    U64 n = v.size();
    h.add(&n, sizeof(n));
    for (auto [ptr, size] : v) {
        if (!ptr || !size)
            fail("all model shards must be addressable to qualify");
        U64 sz = size;
        h.add(&sz, sizeof(sz));
        const auto d = digest(ptr, size);
        h.add(d.data(), d.size());
    }
    return hex(h.finish().data());
}
std::string fingerprint_file_set(const std::string &model) {
    const auto g = strata::GgufModel::open(model);
    ModelViews views;
    for (std::size_t i = 0; i < g.size(); ++i) {
        auto &f = g.shard(i);
        if (f.tensors().empty())
            fail("empty shard not addressable for model fingerprint");
        auto &t = f.tensors().front();
        if (!g.in_bounds(t, i))
            fail("cannot establish mapped GGUF base");
        views.emplace_back(f.tensor_data(t) - t.offset - f.data_start(),
                           static_cast<std::size_t>(f.file_size()));
    }
    return fingerprint(views);
}
static std::string current_exe_hash() {
#if defined(_WIN32)
    std::vector<wchar_t> b(32768);
    auto n = GetModuleFileNameW(nullptr, b.data(), static_cast<DWORD>(b.size()));
    if (!n || n >= b.size())
        fail("cannot identify running engine executable");
    fs::path path(std::wstring(b.data(), n));
#elif defined(__linux__)
    fs::path path = "/proc/self/exe";
#else
    fail("qualified bindings unsupported on this OS");
    fs::path path;
#endif
    std::ifstream in(path, std::ios::binary);
    if (!in)
        fail("cannot read running engine");
    std::array<char, io_chunk> buf{};
    Hash hash;
    while (in.read(buf.data(), buf.size()) || in.gcount())
        hash.add(buf.data(), static_cast<size_t>(in.gcount()));
    if (!in.eof())
        fail("failed to hash running engine");
    return hex(hash.finish().data());
}
void verify_deployment(const Binding &b, const ModelViews &v) {
    if (current_exe_hash() != b.exe)
        fail("qualified engine executable differs");
    if (fingerprint(v) != b.model)
        fail("qualified model differs");
}
const NativeConfig &native_config() {
    static const NativeConfig cached = [] {
        NativeConfig c;
        const char *cache = std::getenv("HYPERSTRATA_HAQ_CACHE");
        if (cache && *cache)
            c.cache = fs::path(cache);
        const char *path = std::getenv("HYPERSTRATA_HAQ_BINDING");
        if (!path || !*path)
            return c;
        if (c.cache.empty())
            fail("qualified binding requires HYPERSTRATA_HAQ_CACHE");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const std::streamoff bytes = in.tellg();
        if (bytes <= 0 || bytes > 8192)
            fail("invalid HAQ binding size");
        std::string raw(static_cast<std::size_t>(bytes), '\0');
        in.seekg(0);
        if (!in.read(raw.data(), static_cast<std::streamsize>(bytes)))
            fail("unable to read HAQ binding");
        std::istringstream x(raw);
        x.imbue(std::locale::classic());
        Binding b;
        std::string tag, format, extra, pass;
        std::uint64_t eval_tokens = 0;
        double ref_ppl = 0, trial_ppl = 0;
        if (!(x >> tag >> b.model >> b.exe >> b.gpu_uuid >> b.sm >> b.driver >> b.runtime >> b.dataset >>
              eval_tokens >> ref_ppl >> trial_ppl >> b.name >> format >> b.key >> b.payload >> b.limit >>
              pass) ||
            x >> extra || tag != "HYPER_HAQ_BINDING_1" || pass != "LOGITS_PASS" || !valid_key(b.model) ||
            !valid_key(b.exe) || b.gpu_uuid.size() != 32 ||
            b.gpu_uuid.find_first_not_of("0123456789abcdef") != std::string::npos ||
            b.gpu_uuid == "00000000000000000000000000000000" || b.sm < 50 || b.sm > 999 || b.driver <= 0 ||
            b.runtime <= 0 || !valid_key(b.dataset) || !valid_key(b.key) || !valid_key(b.payload) ||
            eval_tokens < 4096 || eval_tokens > 1000000000 || !std::isfinite(ref_ppl) ||
            !std::isfinite(trial_ppl) || ref_ppl < 1 || trial_ppl < 1 || ref_ppl > 1e8 || trial_ppl > 1e8 ||
            trial_ppl / ref_ppl > 1.01 || !std::isfinite(b.limit) || b.limit < 0)
            fail("invalid/missing external logits/PPL qualification");
        b.format = format_from_name(format);
        if (b.format != Format::Q8_0 && b.format != Format::Q5_0 && b.format != Format::Q4_0)
            fail("unsupported native Nemo binding type");
        if (b.limit > default_limit(b.format))
            fail("binding exceeds conservative tensor error budget");
        auto dot = b.name.find('.', 4);
        if (b.name.compare(0, 4, "blk.") || dot == std::string::npos || dot == 4 || dot > 9 ||
            b.name.find_first_not_of("0123456789", 4) != dot ||
            (b.name.substr(dot) != ".ffn_up.weight" && b.name.substr(dot) != ".ffn_down.weight"))
            fail("only explicit single Nemo dense FFN up/down allowed");
        c.binding = std::move(b);
        return c;
    }();
    return cached;
}
Format format_from_name(const std::string &name) {
    for (const auto &c : codecs)
        if (name == c.name)
            return c.format;
    fail("unknown target format: " + name);
}
double default_limit(Format f) { return codec(f).default_limit; }
Entry quantize(const Request &r) {
    if (!std::isfinite(r.max_rel_rmse) || r.max_rel_rmse < 0 || r.max_rel_rmse > 1)
        fail("max-rel-rmse must be finite and in [0,1]");
    if (r.tensor.empty() || r.model.empty())
        fail("model and tensor are required");
    const auto &c = codec(r.format);
    auto model = strata::GgufModel::open(r.model);
    std::size_t shard = 0;
    auto *t = model.find(r.tensor, &shard);
    if (!t)
        fail("tensor not found in GGUF model");
    if (t->type != 0 && t->type != 1 && t->type != 30)
        fail("source must be original F32/F16/BF16; requantization is refused");
    if (!model.in_bounds(*t, shard) || t->shape[0] % c.width)
        fail("source tensor out of bounds or row width is not divisible by target block size");
    const auto &g = model.shard(shard);
    if (!g.alignment() || (g.alignment() & (g.alignment() - 1)) || g.alignment() > 1024 * 1024 ||
        t->offset % g.alignment())
        fail("invalid GGUF tensor alignment");
    const U64 n = t->elements(), input_bytes = strata::tensor_payload_bytes(*t);
    // In addition to file bounds, refuse tensor ranges crossing another tensor's start.
    for (const auto &other : g.tensors())
        if (&other != t) {
            if (other.offset == t->offset ||
                (other.offset > t->offset && other.offset - t->offset < input_bytes))
                fail("overlapping GGUF tensor offsets");
            if (other.offset < t->offset) {
                auto b = strata::tensor_payload_bytes(other);
                if (b > t->offset - other.offset)
                    fail("overlapping GGUF tensor extents");
            }
        }
    const U8 *data = g.tensor_data(*t);
    auto src = digest(data, static_cast<std::size_t>(input_bytes));
    const auto fmt = static_cast<U32>(r.format);
    const U64 out_bytes = encoded_bytes(fmt, n);
    Header h{};
    std::copy(magic.begin(), magic.end(), h.begin());
    put(h, 8, layout_version);
    put(h, 12, t->type);
    put(h, 16, fmt);
    put(h, 20, static_cast<U32>(t->shape.size()));
    for (std::size_t i = 0; i < t->shape.size(); ++i)
        put(h, 24 + 8 * static_cast<int>(i), t->shape[i]);
    put(h, 56, n);
    put(h, 64, out_bytes);
    std::copy(src.begin(), src.end(), h.begin() + 72);
    const auto key = hex(digest(h.data(), 104).data());
    const auto d = store_dir(r.cache, true);
    auto final = d / (key + ".haq");
    no_link(final);
    if (fs::exists(final)) {
        auto e = verify_file(d, key);
        admit(e, r.max_rel_rmse);
        return e;
    }
    Staging stage(d);
    std::ofstream out(stage.file, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char *>(h.data()), h.size());
    const int unit = t->type == 0 ? 4 : 2;
    constexpr int batch = 8192;
    std::array<float, batch> values{};
    alignas(64) std::array<U8, batch * 2> packed{};
    std::array<float, 256> decoded{};
    double squared_error = 0, energy = 0, max_abs_error = 0;
    Hash payload, observed_source;
    // The full tensor is never copied. Compute error from exactly the published packed bytes.
    for (U64 start = 0; start < n;) {
        int count = static_cast<int>(std::min<U64>(n - start, batch));
        const U8 *input = data + start * unit;
        observed_source.add(input, count * unit);
        for (int i = 0; i < count; i++) {
            const auto p = input + i * unit;
            float v;
            if (t->type == 0)
                std::memcpy(&v, p, 4);
            else {
                auto w = strata::read_u16(p);
                v = t->type == 1 ? strata::fp16_to_fp32(w) : strata::bf16_to_fp32(w);
            }
            if (!std::isfinite(v))
                fail("non-finite source value");
            values[i] = v;
        }
        preflight(c, values.data(), count);
        c.encode(values.data(), packed.data(), count);
        for (int j = 0; j < count; j += c.width) {
            c.decode(packed.data() + (j / c.width) * c.bytes, decoded.data());
            bool any_original = false, any_decoded = false;
            for (int z = 0; z < c.width; ++z) {
                if (!std::isfinite(decoded[z]))
                    fail("non-finite reconstruction");
                any_original |= values[j + z] != 0;
                any_decoded |= decoded[z] != 0;
                const double v = values[j + z], err = decoded[z] - v;
                squared_error += err * err;
                energy += v * v;
                max_abs_error = std::max(max_abs_error, std::abs(err));
            }
            if (any_original && !any_decoded)
                fail("nonzero block erased by target precision");
        }
        auto bytes = count / c.width * c.bytes;
        out.write(reinterpret_cast<const char *>(packed.data()), bytes);
        payload.add(packed.data(), bytes);
        start += count;
    }
    if (observed_source.finish() != src)
        fail("source changed during conversion; retry with a stable GGUF");
    auto ph = payload.finish();
    std::copy(ph.begin(), ph.end(), h.begin() + 104);
    put(h, 136, energy > 0 ? std::sqrt(squared_error / energy) : 0.0);
    put(h, 144, max_abs_error);
    auto seal = digest(h.data(), 152);
    std::copy(seal.begin(), seal.end(), h.begin() + 152);
    auto e = unpack(h);
    admit(e, r.max_rel_rmse);
    out.seekp(0);
    out.write(reinterpret_cast<const char *>(h.data()), h.size());
    out.flush();
    out.close();
    // Atomic, no-replace publication on the same filesystem. A concurrent winner is always revalidated.
    std::error_code ec;
    fs::create_hard_link(stage.file, final, ec);
    if (ec) {
        if (fs::exists(final)) {
            auto winner = verify_file(d, key);
            admit(winner, r.max_rel_rmse);
            return winner;
        }
        fail("cannot atomically publish cache object (requires hard-link capable storage): " + ec.message());
    }
    return e;
}
std::vector<Entry> inspect(const fs::path &cache, const std::string &key) {
    const auto d = store_dir(cache, false);
    if (!key.empty())
        return {verify_file(d, key)};
    std::vector<std::string> names;
    for (const auto &f : fs::directory_iterator(d)) {
        auto n = f.path().filename().string();
        if (n.size() == 68 && n.substr(64) == ".haq" && valid_key(n.substr(0, 64)))
            names.push_back(n.substr(0, 64));
    }
    std::sort(names.begin(), names.end());
    std::vector<Entry> out;
    out.reserve(names.size());
    for (const auto &n : names)
        out.push_back(verify_file(d, n));
    return out;
}
void clean(const fs::path &cache, const std::string &key) {
    auto d = store_dir(cache, false);
    (void)verify_file(d, key);
    if (!fs::remove(d / (key + ".haq")))
        fail("record disappeared before clean");
}
struct Worker::Impl {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::packaged_task<Entry()>> jobs;
    bool stop = false;
    const std::size_t cap;
    std::vector<std::thread> threads;
    void run() {
#ifdef _WIN32
        (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
        // Linux nice is per-thread; never raise priority or modify the caller.
        auto tid = static_cast<id_t>(syscall(SYS_gettid));
        errno = 0;
        int old = getpriority(PRIO_PROCESS, tid);
        if (!errno && old < 5)
            (void)setpriority(PRIO_PROCESS, tid, 5);
#endif
        for (;;) {
            std::packaged_task<Entry()> job;
            {
                std::unique_lock lock(m);
                cv.wait(lock, [this] { return stop || !jobs.empty(); });
                if (stop && jobs.empty())
                    return;
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    }
    explicit Impl(std::size_t c, std::size_t concurrency) : cap(c) {
        try {
            threads.reserve(concurrency);
            for (std::size_t i = 0; i < concurrency; ++i)
                threads.emplace_back([this] { run(); });
        } catch (...) {
            {
                std::lock_guard lock(m);
                stop = true;
            }
            cv.notify_all();
            for (auto &t : threads)
                t.join();
            throw;
        }
    }
    ~Impl() {
        {
            std::lock_guard lock(m);
            stop = true;
        }
        cv.notify_all();
        for (auto &t : threads)
            t.join();
    }
};
Worker::Worker(std::size_t c, std::size_t concurrency) {
    if (c == 0 || c > 1024)
        fail("invalid HAQ queue depth");
    if (concurrency == 0 || concurrency > 16)
        fail("invalid HAQ concurrency (1..16)");
    p = std::make_unique<Impl>(c, concurrency);
}
Worker::~Worker() = default;
std::future<Entry> Worker::submit(Request r) {
    std::packaged_task<Entry()> task([r = std::move(r)] { return quantize(r); });
    auto result = task.get_future();
    {
        std::lock_guard lock(p->m);
        if (p->jobs.size() >= p->cap || p->stop)
            fail("HAQ worker backlog full or stopping");
        p->jobs.push_back(std::move(task));
    }
    p->cv.notify_one();
    return result;
}
} // namespace hyperstrata_internal::haq
