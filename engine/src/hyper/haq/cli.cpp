#include "haq.hpp"
#include "native.hpp"
#include "policy.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace hyperstrata_internal::haq;
static constexpr const char *usage =
    "hyperstrata-quantize quantize --model FILE --tensor NAME --format fp16|bf16|q8_0|q6_k|q5_k|q5_0|q4_0|iq4_nl|q3_k|q2_k|mxfp4|nvfp4 "
    "--cache DIR [--max-rel-rmse "
    "VALUE]\n"
    "hyperstrata-quantize prepare --model FILE --cache DIR --plan FILE [--workers 1..16] [--telemetry FILE]\n"
    "hyperstrata-quantize fingerprint --model FILE\n"
    "hyperstrata-quantize cache inspect --cache DIR [--key HEX]\n"
    "hyperstrata-quantize cache clean --cache DIR --key HEX\n"
    "Result: experimental tensor representation only. No weights are installed or applied to inference.\n";
static std::string escape(std::string_view s) {
    std::string out = "\"";
    constexpr char digits[] = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c < 32 || c > 126) {
            out += "\\u00";
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 15]);
        } else
            out.push_back(c);
    }
    return out + '"';
}
static void print_entry(const Entry &e) {
    std::cout << "{\"key\":" << escape(e.key) << ",\"source_sha256\":" << escape(e.source_sha256)
              << ",\"payload_sha256\":" << escape(e.payload_sha256) << ",\"source_type\":" << e.source_type
              << ",\"target_type\":" << e.target_type << ",\"shape\":[";
    for (unsigned i = 0; i < e.rank; ++i)
        std::cout << (i ? "," : "") << e.dims[i];
    std::cout << "],\"elements\":" << e.elements << ",\"payload_bytes\":" << e.bytes
              << ",\"relative_rmse\":" << std::setprecision(17) << e.rel_rmse
              << ",\"max_abs_error\":" << e.max_abs << ",\"cache_hit\":" << (e.cache_hit ? "true" : "false")
              << ",\"inference_qualified\":false}";
}
static bool finite_limit(double v) { return std::isfinite(v) && v >= 0 && v <= 1; }
static void prepare(const std::map<std::string, std::string> &opts) {
    auto required = [&](const char *k) {
        auto it = opts.find(k);
        if (it == opts.end() || it->second.empty())
            throw std::runtime_error(std::string("missing ") + k);
        return it->second;
    };
    using Jobs = std::map<std::string, Request>;
    Jobs jobs;
    auto model = required("--model"), cache = required("--cache");
    auto plan = required("--plan");
    std::ifstream input(plan);
    if (!input)
        throw std::runtime_error("cannot open preparation plan");
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        if (line.size() > 2048 || jobs.size() >= 256)
            throw std::runtime_error("HAQ plan too large");
        Request r;
        r.model = model;
        r.cache = cache;
        std::string fmt, extra;
        std::istringstream x(line);
        x.imbue(std::locale::classic());
        if (!(x >> r.tensor >> fmt))
            throw std::runtime_error("expected tensor format [rmse]");
        r.format = format_from_name(fmt);
        r.max_rel_rmse = default_limit(r.format);
        if ((x >> std::ws).peek() != std::char_traits<char>::eof() && !(x >> r.max_rel_rmse))
            throw std::runtime_error("bad preparation error threshold");
        if (x >> extra || !finite_limit(r.max_rel_rmse) || !jobs.emplace(r.tensor, r).second)
            throw std::runtime_error("duplicate/invalid tensor in plan");
    }
    if (!input.eof() || jobs.empty())
        throw std::runtime_error("empty or unreadable preparation plan");
    unsigned int threads = std::min(4u, std::max(1u, std::thread::hardware_concurrency() / 4));
    if (opts.contains("--workers")) {
        auto t = required("--workers");
        if (t.empty() || t.size() > 2 || t.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("workers must be an integer");
        threads = std::stoul(t);
        if (threads < 1 || threads > 16)
            throw std::runtime_error("workers must be in [1,16]");
    }
    threads = std::min<unsigned>(threads, static_cast<unsigned>(jobs.size()));
    Worker worker(threads, threads);
    std::deque<std::pair<std::string, std::future<Entry>>> pending;
    std::set<std::string> requested;
    auto drain = [&] {
        auto &[name, f] = pending.front();
        auto value = f.get();
        std::cout << "{\"tensor\":" << escape(name) << ",\"prepared\":";
        print_entry(value);
        std::cout << "}\n" << std::flush;
        pending.pop_front();
    };
    auto queue = [&](const std::string &name) {
        if (!requested.insert(name).second)
            return;
        if (pending.size() >= threads)
            drain();
        pending.emplace_back(name, worker.submit(jobs.at(name)));
    };
    if (opts.contains("--telemetry")) {
        auto path = required("--telemetry");
        std::ifstream file;
        if (path != "-") {
            file.open(path);
            if (!file)
                throw std::runtime_error("cannot open telemetry");
        }
        std::istream &stream = path == "-" ? std::cin : file;
        std::map<std::string, Hysteresis> policy;
        while (std::getline(stream, line)) {
            if (line.empty() || line[0] == '#')
                continue;
            if (line.size() > 2048)
                throw std::runtime_error("telemetry row too long");
            std::string name, extra;
            Observation o;
            std::istringstream x(line);
            x.imbue(std::locale::classic());
            if (line.find('-') != std::string::npos && line.find(" -") != std::string::npos)
                throw std::runtime_error("negative telemetry not allowed");
            if (!(x >> name >> o.time_ms >> o.free_bytes >> o.budget_bytes >> o.original_bytes >>
                  o.packed_bytes >> o.bandwidth_mib_s >> o.conversion_ms >> o.predicted_reads >>
                  o.sensitivity) ||
                x >> extra || !jobs.contains(name))
                throw std::runtime_error("bad HAQ telemetry or unlisted tensor");
            auto advice = policy[name].observe(o);
            if (advice == Advice::prepare) {
                std::cout << "{\"tensor\":" << escape(name) << ",\"policy\":\"prepare-compact\"}\n"
                          << std::flush;
                queue(name);
            } else if (advice == Advice::prefer_original)
                std::cout << "{\"tensor\":" << escape(name) << ",\"policy\":\"prefer-immutable-original\"}\n"
                          << std::flush;
        }
        if (!stream.eof())
            throw std::runtime_error("telemetry read failed");
    } else
        for (const auto &[name, _] : jobs)
            queue(name);
    while (!pending.empty())
        drain();
}
int main(int argc, char **argv) {
    try {
        if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
            std::cout << usage;
            return 0;
        }
        if (argc < 2)
            throw std::runtime_error(usage);
        std::string action = argv[1];
        int at = 2;
        if (action == "cache" && argc > 2) {
            action = std::string("cache ") + argv[2];
            at++;
        }
        if (action != "prepare" && action != "fingerprint" && action != "quantize" &&
            action != "cache inspect" && action != "cache clean")
            throw std::runtime_error(usage);
        std::map<std::string, std::string> opts;
        for (; at < argc; at += 2) {
            std::string k = argv[at];
            const bool ok =
                (action == "fingerprint" && k == "--model") ||
                (action == "prepare" && (k == "--model" || k == "--cache" || k == "--plan" ||
                                         k == "--workers" || k == "--telemetry")) ||
                (action == "quantize" && (k == "--model" || k == "--cache" || k == "--tensor" ||
                                          k == "--format" || k == "--max-rel-rmse")) ||
                ((action == "cache inspect" || action == "cache clean") && (k == "--cache" || k == "--key"));
            if (at + 1 >= argc || !ok || !opts.emplace(k, argv[at + 1]).second)
                throw std::runtime_error("invalid/duplicate option: " + k);
        }
        auto arg = [&](const std::string &k) {
            auto it = opts.find(k);
            if (it == opts.end() || it->second.empty())
                throw std::runtime_error("missing " + k);
            return it->second;
        };
        if (action == "fingerprint") {
            std::cout << "{\"haq_model_sha256\":" << escape(fingerprint_file_set(arg("--model"))) << "}\n";
            return 0;
        }
        if (action == "prepare") {
            prepare(opts);
            return 0;
        }
        auto path = arg("--cache");
        if (action == "cache clean") {
            auto k = arg("--key");
            clean(path, k);
            std::cout << "{\"removed\":" << escape(k) << "}\n";
            return 0;
        }
        if (action == "cache inspect") {
            auto entries = inspect(path, opts.contains("--key") ? arg("--key") : "");
            std::cout << "{\"entries\":[";
            bool first = true;
            for (const auto &e : entries) {
                if (!first)
                    std::cout << ',';
                print_entry(e);
                first = false;
            }
            std::cout << "]}\n";
            return 0;
        }
        Request r;
        r.cache = path;
        r.model = arg("--model");
        r.tensor = arg("--tensor");
        r.format = format_from_name(arg("--format"));
        r.max_rel_rmse = default_limit(r.format);
        if (opts.contains("--max-rel-rmse")) {
            std::string s = arg("--max-rel-rmse");
            std::size_t n = 0;
            r.max_rel_rmse = std::stod(s, &n);
            if (n != s.size())
                throw std::runtime_error("invalid max-rel-rmse");
        }
        Worker worker;
        auto result = worker.submit(std::move(r));
        print_entry(result.get());
        std::cout << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "{\"error\":" << escape(e.what()) << "}\n";
        return 1;
    }
}
