#include "haq.hpp"
#include <cstdio>
#include <exception>
#include <future>
#include <vector>
// Futures must deliver failure; destruction drains all accepted work, even after an individual job fails.
int main() {
    using namespace hyperstrata_internal::haq;
    try {
        Worker invalid(0);
        return 1;
    } catch (const std::exception &) {
    }
    std::vector<std::future<Entry>> wait;
    {
        Worker w(16);
        for (int i = 0; i < 12; i++)
            wait.emplace_back(w.submit(Request{}));
    }
    int errors = 0;
    for (auto &f : wait) {
        try {
            (void)f.get();
        } catch (const std::exception &) {
            ++errors;
        }
    }
    if (errors != 12)
        return 2;
    std::puts("HAQ worker: 12 propagated job failures drained; invalid queue refused");
    return 0;
}
