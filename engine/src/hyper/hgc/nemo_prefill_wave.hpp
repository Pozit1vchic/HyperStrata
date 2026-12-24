// Copyright (c) HyperStrata contributors. SPDX-License-Identifier: MIT
// Pure host-side decisions. Shapes are already bounded by Nemo's allocated route/chunk capacity.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace hyperstrata::hgc {
struct PromptWire {
    std::size_t bounds=0, up=0, down=0, rows=0, token_off=0, index=0, weights=0, bytes=0;
};
inline PromptWire packed_wire(int mats,int rows,int tokens) noexcept {
    PromptWire p{};
    auto put=[&](std::size_t n,std::size_t unit) {
        const auto off=p.bytes; p.bytes=(off+n*unit+15)&~std::size_t(15); return off;
    };
    p.bounds=put(std::size_t(mats)+1,4); p.up=put(mats,8); p.down=put(mats,8);
    p.rows=put(rows,4); p.token_off=put(std::size_t(tokens)+1,4); p.index=put(rows,4); p.weights=put(rows,4);
    return p;
}
struct TileBand {
    int cut=0, head=0, tail=0; // cut==0 => legacy single launch with the original max_rows
    int removed_y_at_128=0;   // number of 128-route y tiles absent in plan, not GPU time or throughput
    int removed_active_rows=0; // logical padded activation rows, only for experimental class split
};
// Exact MXFP4 shape only (caller guards SM120, workspace and weights). The
// previous band planner held NJ fixed for numerical conservatism. A separately
// qualified candidate may choose a narrower NJ for the low-count tail. Keep
// absolute bounds, token order and W/quantization/reduce buffers unchanged.
// Find the best SINGLE contiguous cut in O(4*mats), preserving weight-pass count.
inline TileBand class_bands(const int* counts,int mats,int peak) noexcept {
    constexpr int cap=1024;
    if(!counts || mats<2 || mats>cap || peak<17 || peak>8192)return {};
    constexpr int widths[4]={16,32,64,128};
    const auto cls=[](int n){return n<=16?0:n<=32?1:n<=64?2:3;};
    using Costs=std::array<int,4>;
    Costs total{},prefix{};
    std::array<int,cap+1> suffix{};
    for(int i=mats-1;i>=0;--i) {
        const int c=counts[i];
        if(c<=0 || c>peak)return {};
        suffix[i]=(std::max)(suffix[i+1],c);
        for(int j=0;j<4;++j)total[j]+=(c+widths[j]-1)/widths[j];
    }
    if(suffix[0]!=peak)return {};
    const int base=cls(peak), base_cta=total[base], base_rows=base_cta*widths[base];
    int prefix_peak=0;
    TileBand best{};
    for(int cut=1;cut<mats;++cut) {
        const int c=counts[cut-1];
        prefix_peak=(std::max)(prefix_peak,c);
        for(int j=0;j<4;++j)prefix[j]+=(c+widths[j]-1)/widths[j];
        const int a=cls(prefix_peak),b=cls(suffix[cut]);
        if(a==b)continue;
        const int na=prefix[a],nb=total[b]-prefix[b];
        if(na+nb>base_cta)continue; // do not trade saved padding for extra weight reads
        const int saved=base_rows-na*widths[a]-nb*widths[b];
        // Require substantial compute padding reduction before adding one up
        // and one down launch: 25% and at least 256 activation-row equivalents.
        if(saved<256 || saved*4<base_rows || saved<=best.removed_active_rows)continue;
        best={cut,prefix_peak,suffix[cut],0,saved};
    }
    return best;
}
// i8m_launch_type picks NJ from the advertised max_rows (1..16 / 17..32 / 33..64 / 65+).
// Keep that class, allocation, W base, arithmetic and output rows invariant. Bounds remain absolute.
inline TileBand tile_bands(const int* counts,int mats,int peak,int narrow_output) noexcept {
    if(!counts || mats<3 || mats>256 || peak<=128 || narrow_output<128) return {};
    std::array<int,257> tail{};
    for(int i=mats-1;i>=0;--i) tail[i]=(std::max)(tail[i+1],counts[i]);
    if(tail[0]!=peak) return {};
    const auto tiles=[](int x,int tile){return (x+tile-1)/tile;};
    const int base=mats*tiles(peak,128);
    TileBand best{};
    int prefix=0;
    for(int cut=1;cut<mats;++cut){
        prefix=(std::max)(prefix,counts[cut-1]);
        const int a=(std::max)(65,prefix), b=(std::max)(65,tail[cut]);
        const int saved=base-(cut*tiles(a,128)+(mats-cut)*tiles(b,128));
        if(saved<=best.removed_y_at_128 || saved*4<base || saved*(narrow_output/128)<128)continue;
        bool useful=true;
        for(int tile=16;tile<=64;tile*=2) {
            const int old=mats*tiles(peak,tile), now=cut*tiles(a,tile)+(mats-cut)*tiles(b,tile);
            if((old-now)*4<old){useful=false;break;}
        }
        if(useful)best={cut,a,b,saved};
    }
    return best;
}
} // namespace hyperstrata::hgc
