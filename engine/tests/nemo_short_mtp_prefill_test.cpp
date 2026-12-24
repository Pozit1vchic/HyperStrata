#include "../src/poly/nemochonk_prompt_handoff.hpp"
#include <cassert>
#include <limits>
#include <initializer_list>
using strata::poly::NemoShortPrompt;
constexpr NemoShortPrompt good{true,true,true,true,true,true,true,true,true,61};
static_assert(good.grouped());
int main() {
    using M=bool NemoShortPrompt::*;
    for (M field : {&NemoShortPrompt::enabled, &NemoShortPrompt::sm120, &NemoShortPrompt::draft_loaded,
        &NemoShortPrompt::pipe, &NemoShortPrompt::target_read, &NemoShortPrompt::solo,
        &NemoShortPrompt::ordinary, &NemoShortPrompt::mx_shape, &NemoShortPrompt::buffers}) {
        auto s=good; s.*field=false; assert(!s.grouped());
    }
    for (int n : {-1,0,1,2,3,4,18,61,62,63,64,65,128,2048,std::numeric_limits<int>::max()}) {
        auto s=good; s.rows=n; assert(s.grouped()==(n>=2 && n<64));
    }
}
