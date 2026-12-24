// Audit-only consumer of public GGUF/GGML APIs. No model or GPU required.
#include "ggml.h"
#include "gguf.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ggml_context *w = ggml_init({1u << 20u, nullptr, false});
    if (!w) return 3;
    ggml_tensor *t = ggml_new_tensor_2d(w, GGML_TYPE_F32, 32, 3);
    std::array<float, 96> data{};
    for (size_t i = 0; i != data.size(); ++i) data[i] = (float(int(i)-48)) / 16.f;
    memcpy(t->data, data.data(), sizeof(data));
    ggml_set_name(t, "audit.tensor");
    auto *f = gguf_init_empty(); gguf_set_val_str(f, "general.architecture", "audit-fixture");
    gguf_add_tensor(f, t); bool ok = gguf_write_to_file(f, argv[1], false);
    gguf_free(f); ggml_free(w); if (!ok) return 4;
    ggml_context *r = nullptr; auto *g = gguf_init_from_file(argv[1], {false, &r});
    if (!r || !g) return 5;
    ggml_tensor *u = ggml_get_tensor(r, "audit.tensor");
    int64_t k = gguf_find_key(g, "general.architecture");
    ok = k >= 0 && !strcmp(gguf_get_val_str(g,k),"audit-fixture")
      && gguf_get_n_tensors(g) == 1 && u && u->type == GGML_TYPE_F32 && u->ne[0] == 32
      && u->ne[1] == 3 && ggml_nbytes(u) == sizeof(data) && !memcmp(data.data(),u->data,sizeof(data));
    printf("GGUF v%d alignment=%zu bytes=%zu MXFP4[%lld]=%zu NVFP4[%lld]=%zu roundtrip=%s\n",
           gguf_get_version(g), gguf_get_alignment(g),sizeof(data),
           (long long)ggml_blck_size(GGML_TYPE_MXFP4), ggml_type_size(GGML_TYPE_MXFP4),
           (long long)ggml_blck_size(GGML_TYPE_NVFP4), ggml_type_size(GGML_TYPE_NVFP4), ok?"OK":"FAIL");
    gguf_free(g); ggml_free(r); return ok ? 0 : 6;
}
