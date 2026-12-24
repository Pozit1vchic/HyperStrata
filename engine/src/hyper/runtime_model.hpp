#pragma once
// HyperStrata HUR foundation: read-only model descriptor shared with the
// native GGUF reader, never instantiates a second inference runtime.
#include "strata/artifact/gguf_reader.hpp"
#include "model_adapters.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyperstrata::hur {
inline constexpr const char* product_version = "0.1.10-dev";
inline constexpr unsigned descriptor_schema = 1;

inline std::string quoted_json(const std::string& value) {
    std::ostringstream s;
    s << '"';
    constexpr char hex[] = "0123456789abcdef";
    for(unsigned char c:value) {
        if(c=='"' || c=='\\') s << '\\' << static_cast<char>(c);
        else if(c<0x20) s << "\\u00" << hex[c>>4] << hex[c&15];
        else s << static_cast<char>(c);
    }
    s << '"';
    return s.str();
}
inline uint64_t checked_sum(uint64_t a,uint64_t b) {
    if (b > (std::numeric_limits<uint64_t>::max)()-a)
        throw std::runtime_error("GGUF size/parameter total overflow");
    return a+b;
}
inline uint64_t checked_elements(const std::vector<uint64_t>& shape) {
    uint64_t n=1;
    for(uint64_t d:shape) {
        if(!d || n>(std::numeric_limits<uint64_t>::max)()/d)
            throw std::runtime_error("invalid/overflowing GGUF tensor shape");
        n*=d;
    }
    return n;
}

struct TensorClass {
    uint64_t count=0, elements=0, known_payload_bytes=0, unknown_payload=0;
};
struct ModelDescriptor {
    std::string architecture;
    uint64_t shard_count=0, file_bytes=0, tensor_count=0, total_elements=0;
    uint64_t known_payload_bytes=0, unknown_payload=0;
    uint64_t declared_context=0, declared_experts=0, declared_experts_used=0, declared_nextn=0;
    std::map<uint32_t,TensorClass> types;
};

// Reject clearly malformed counts before mapping/allocating the directory.
// This is an inspection guard, not a model weight integrity or security proof.
inline void check_header_counts(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    uint8_t h[24]{};
    if(!in.read(reinterpret_cast<char*>(h),sizeof h))
        throw std::runtime_error("short/missing GGUF header");
    auto little=[&](size_t at,size_t n)->uint64_t{
        uint64_t x=0; for(size_t i=0;i<n;++i)x|=uint64_t(h[at+i])<<(8*i);return x;
    };
    if(little(0,4)!=0x46554747u || little(4,4)!=3)
        throw std::runtime_error("unsupported GGUF header/version (requires GGUF v3)");
    const auto tensors=little(8,8),meta=little(16,8);
    if(tensors>1000000 || meta>1000000)
        throw std::runtime_error("GGUF directory counts exceed HUR inspection limit");
}
inline uint64_t metadata_uint(const strata::GgufFile& m,const std::string& key) {
    const auto* v=m.get(key);
    if(!v || !v->is_num() || v->type==strata::MetaType::F32 || v->type==strata::MetaType::F64
       || v->type==strata::MetaType::BOOL) return 0;
    // The GGUF reader sign-extends integer payloads into uint64_t. A valid
    // nonnegative signed value is not missing metadata; reject only negatives.
    if(v->type==strata::MetaType::I8 || v->type==strata::MetaType::I16 ||
       v->type==strata::MetaType::I32 || v->type==strata::MetaType::I64) {
        if(v->u>uint64_t((std::numeric_limits<int64_t>::max)())) return 0;
    }
    return v->u;
}

// GgufModel validates split indices/total and rejects duplicate tensor names.
// It uses the SAME mmap-based metadata reader as the engine, NOT a converter.
inline ModelDescriptor inspect_model(const std::string& path) {
    const auto paths=strata::gguf_split_paths(path);
    for(const auto& p:paths) check_header_counts(p);
    const strata::GgufModel model(paths);
    ModelDescriptor r;
    r.shard_count=model.size();
    auto* a=model.meta().get("general.architecture");
    if(!a || a->type!=strata::MetaType::STRING || a->s.empty())
        throw std::runtime_error("GGUF missing general.architecture");
    r.architecture=a->s;
    r.declared_context=metadata_uint(model.meta(),r.architecture+".context_length");
    r.declared_experts=metadata_uint(model.meta(),r.architecture+".expert_count");
    r.declared_experts_used=metadata_uint(model.meta(),r.architecture+".expert_used_count");
    r.declared_nextn=metadata_uint(model.meta(),r.architecture+".nextn_predict_layers");
    for(size_t si=0;si<model.size();++si) {
        const auto& g=model.shard(si);
        r.file_bytes=checked_sum(r.file_bytes,g.file_size());
        for(const auto& t:g.tensors()) {
            const auto elements=checked_elements(t.shape);
            const auto bytes=strata::tensor_payload_bytes(t);
            auto& c=r.types[t.type];
            ++r.tensor_count; ++c.count;
            c.elements=checked_sum(c.elements,elements);
            r.total_elements=checked_sum(r.total_elements,elements);
            if(!bytes) {
                int be=0,bb=0;
                if(strata::block_geometry(t.type,be,bb))
                    throw std::runtime_error("invalid known tensor geometry: "+t.name);
                ++r.unknown_payload; ++c.unknown_payload;
                continue;
            }
            if(!model.in_bounds(t,si)) throw std::runtime_error("tensor outside file: "+t.name);
            c.known_payload_bytes=checked_sum(c.known_payload_bytes,bytes);
            r.known_payload_bytes=checked_sum(r.known_payload_bytes,bytes);
        }
    }
    return r;
}

inline std::string model_json(const ModelDescriptor& m) {
    std::ostringstream out;
    const auto* adapter=adapter_for(m.architecture);
    out << "{\"schema\":" << descriptor_schema
        << ",\"product\":\"HyperStrata\""
        << ",\"version\":" << quoted_json(product_version)
        << ",\"architecture\":" << quoted_json(m.architecture)
        << ",\"known_native_adapter\":" << (adapter?"true":"false")
        << ",\"native_adapter\":" << quoted_json(adapter?std::string(adapter->canonical):std::string())
        << ",\"expected_image_projector_family\":" << quoted_json(adapter?std::string(adapter->image_family):std::string())
        << ",\"shards\":" << m.shard_count << ",\"file_bytes\":" << m.file_bytes
        << ",\"tensor_count\":" << m.tensor_count << ",\"elements\":" << m.total_elements
        << ",\"known_payload_bytes\":" << m.known_payload_bytes
        << ",\"unknown_payload_tensors\":" << m.unknown_payload
        << ",\"declared_context\":" << m.declared_context << ",\"declared_experts\":" << m.declared_experts
        << ",\"declared_experts_used\":" << m.declared_experts_used << ",\"declared_nextn_layers\":" << m.declared_nextn
        << ",\"tensor_types\":[";
    bool first=true;
    for(const auto& [id,c]:m.types) {
        if(!first) out << ',';
        first=false;
        out << "{\"id\":"<<id<<",\"name\":"<<quoted_json(strata::ggml_type_name(id))
            <<",\"count\":"<<c.count<<",\"elements\":"<<c.elements<<",\"known_payload_bytes\":"<<c.known_payload_bytes
            <<",\"unknown_payload\":"<<c.unknown_payload<<"}";
    }
    out << "],\"note\":\"Metadata inspection only; declared context and tensor types are not a device-fit, GPU capability, weight-hash, or inference correctness guarantee.\"}";
    return out.str();
}

inline std::string runtime_info_json() {
    std::ostringstream out;
    out << "{\"product\":\"HyperStrata\",\"version\":" << quoted_json(product_version)
        << ",\"native_protocol\":\"strata-poly-compatible\",\"base\":\"PolyStrata PR890 + user VNNI + Nemo200\","
           "\"model_descriptor_schema\":1,\"model_containers\":[\"GGUF\",\"sharded GGUF\"],\"native_adapter_registry\":[";
    bool first=true;
    for(const auto& a:adapters) {
        if(!first) out<<',';
        first=false;
        out << "{\"architecture\":" << quoted_json(std::string(a.architecture))
            << ",\"adapter\":" << quoted_json(std::string(a.canonical))
            << ",\"expected_image_projector_family\":" << quoted_json(std::string(a.image_family)) << '}';
    }
    out << "],\"gpu_validation\":\"not implied by this command; model and backend restrictions still apply\"}";
    return out.str();
}
inline int inspect_model_cli(const char* path) {
    try {
        const auto report=model_json(inspect_model(path));
        std::puts(report.c_str());
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"hyperstrata inspect-model: %s\n",e.what());
        return 2;
    }
}
} // namespace hyperstrata::hur
