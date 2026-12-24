#pragma once
#include <array>
#include <string_view>

namespace hyperstrata::hur {
// Central registration for the actual native model implementations.
// Compatible architecture metadata does not guarantee that every quant,
// subvariant, or device configuration can run: Engine::open still validates it.
enum class ModelFamily {
    Unknown, Glm5Next, Qwen35, Qwen4, Gemma4, Nemochonk, DeepSeek4,
    Lfm2Moe, Flint, Kolibri1, Inkling2, Laguna
};
struct Adapter {
    std::string_view architecture;
    ModelFamily family;
    std::string_view canonical;
    std::string_view image_family; // expected model-dependent projector, not a universal promise
};
inline constexpr std::array adapters{
    Adapter{"glm5-next",ModelFamily::Glm5Next,"glm5-next",""},
    Adapter{"glm5next",ModelFamily::Glm5Next,"glm5-next",""},
    Adapter{"qwen35moe",ModelFamily::Qwen35,"qwen35moe","qwen3vl_merger"},
    Adapter{"clover_moe",ModelFamily::Qwen35,"clover_moe",""},
    Adapter{"qwen4exp",ModelFamily::Qwen4,"qwen4exp","qwen3vl_merger"},
    Adapter{"gemma4",ModelFamily::Gemma4,"gemma4","gemma4v"},
    Adapter{"nemochonk",ModelFamily::Nemochonk,"nemochonk","pixtral"},
    Adapter{"deepseek4",ModelFamily::DeepSeek4,"deepseek4",""},
    Adapter{"lfm2moe",ModelFamily::Lfm2Moe,"lfm2moe",""},
    Adapter{"flint",ModelFamily::Flint,"flint",""},
    Adapter{"kolibri1",ModelFamily::Kolibri1,"kolibri1",""},
    Adapter{"inkling2_loop",ModelFamily::Inkling2,"inkling2_loop","inkling2v"},
    Adapter{"inkling2",ModelFamily::Inkling2,"inkling2_loop","inkling2v"},
    Adapter{"laguna",ModelFamily::Laguna,"laguna",""}
};
inline constexpr const Adapter* adapter_for(std::string_view arch) {
    for(const auto& a:adapters)if(a.architecture==arch)return &a;
    return nullptr;
}
inline constexpr ModelFamily model_family(std::string_view arch) {
    const auto* a=adapter_for(arch);return a?a->family:ModelFamily::Unknown;
}
} // namespace hyperstrata::hur
