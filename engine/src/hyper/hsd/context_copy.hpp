// Request-local, bounded speculative *proposal* source. Never a source of target tokens.
// No cross-request state, no model/disk I/O. Only stores offsets into append-only history.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyperstrata::hsd {
class ContextCopy {
    static constexpr std::size_t kGram=6, kLookback=8192, kSlots=4096, kMaxOffer=3;
    using Pair=std::array<std::size_t,2>;
    std::array<Pair,kSlots> bucket_{};   // zero is not a valid match end
    std::size_t next_=kGram;
    static std::size_t bucket(const std::vector<int32_t>& h,std::size_t end) noexcept {
        uint32_t f=2166136261u;
        for(std::size_t i=end-kGram;i<end;++i) f=(f^static_cast<uint32_t>(h[i]))*16777619u;
        return (f^(f>>16))&(kSlots-1);
    }
public:
    // Return only a complete continuation; bytes after any mismatch are merely guesses.
    // Hashes choose buckets, not equality. Compare exact ID suffix and all bounds before copying.
    bool propose(const std::vector<int32_t>& h,int width,int vocab,int32_t* dst) noexcept {
        const auto n=h.size();
        if(width<1 || width>int(kMaxOffer) || vocab<=0 || !dst || n<kGram*2+kMaxOffer)return false;
        const auto floor=n>kLookback?n-kLookback:0;
        next_=(std::max)(next_,floor+kGram);
        // Keep both the key and its full continuation before the current six-token suffix.
        // Fixed lag independent of the requested width keeps insertion strictly monotonic.
        const auto stop=n-kGram-kMaxOffer;
        for(;next_<=stop;++next_) {
            auto& b=bucket_[bucket(h,next_)]; b[1]=b[0];b[0]=next_;
        }
        const auto& b=bucket_[bucket(h,n)];
        std::size_t chosen=0,score=0; bool ambiguous=false;
        for(const auto end:b) {
            if(end<floor+kGram || end>stop)continue;
            std::size_t same=0;
            while(same<24 && same<end-floor && h[end-1-same]==h[n-1-same])++same;
            if(same<kGram)continue;
            bool valid=true;
            for(int j=0;j<width;++j)if(h[end+std::size_t(j)]<0 || h[end+std::size_t(j)]>=vocab)valid=false;
            if(!valid)continue;
            if(same>score){chosen=end;score=same;ambiguous=false;}
            else if(same==score && !std::equal(h.data()+chosen,h.data()+chosen+width,h.data()+end))ambiguous=true;
        }
        if(!chosen || ambiguous)return false;
        std::copy_n(h.data()+chosen,width,dst);return true;
    }
};
}
