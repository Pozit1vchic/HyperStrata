// Included in engine.cpp inside strata::poly. Never mutate the baseline
// mirror until every extra raw-weight backing page is valid. Only the single
// target engine thread at startup enters here, before model requests.
void Engine::try_immutable_mirror() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const auto* key=std::getenv("HYPER_HMS_IMMUTABLE_MIRROR");
    if(!key || std::strcmp(key,"1")!=0) return;
    if(hms_immutable_mirror_ || mirror_of_.empty() || pool_ || card_far_ || split_ ||
       opt_.batch || opt_.lock_experts || draft_ || block_guess_ || freeze_experts_ ||
       n_layer_!=40 || n_moe_!=28 || n_expert_!=512 || n_used_!=10 || n_swap_<=0) return;
    int major=0,minor=0;
    if(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device_)!=cudaSuccess ||
       cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device_)!=cudaSuccess ||
       major!=12 || minor!=0) return;
    const auto t0=Clock::now();
    struct Hot { const uint8_t* src; size_t key; };
    std::vector<Hot> hot;
    size_t stride=0;
    const size_t ne=(size_t)n_expert_;
    if(mirror_of_.size()!=layers_.size()*ne) return;
    for(size_t il=0;il<layers_.size();++il) {
        const auto& L=layers_[il];
        if(!L.moe) continue;
        if(L.trade<0 || L.slot.size()!=ne || L.mxfp8_slots || L.u_bytes ||
           L.gu_type!=(int)quant::Type::MXFP4 || L.d_type!=(int)quant::Type::MXFP4 ||
           L.gu2()+L.d_bytes>L.slot_bytes || !L.slot_bytes ||
           (stride && stride!=L.slot_bytes)) return;
        stride=L.slot_bytes;
        for(size_t e=0;e<ne;++e) {
            if(mirror_of_[il*ne+e]) continue;
            if(!L.slot[e]) return; // a pre-existing, unbacked cold expert
            hot.push_back({L.slot[e],il*ne+e});
        }
    }
    const size_t need=saturating_mul_sz(hot.size(),stride);
    const size_t floor=std::max(size_t(4)<<30,(size_t)host_min_free_bytes_);
    // On Windows this is bounded by both physical and process commit
    // headroom; also respects cgroup room on Linux.
    if(!stride || need==SIZE_MAX || ram_available()<saturating_add_sz(need,floor)) {
        std::fprintf(stderr,"HyperStrata: immutable mirror skipped (headroom; preserve normal cache)\n");
        return;
    }
    std::sort(hot.begin(),hot.end(),[](const Hot& a,const Hot& b){
        return reinterpret_cast<uintptr_t>(a.src)<reinterpret_cast<uintptr_t>(b.src);
    });
    const size_t per=std::max<size_t>(1,(size_t(32)<<20)/stride);
    const size_t blocks=(hot.size()+per-1)/per;
    std::vector<MirrorPiece> extra;
    extra.reserve(blocks);
    mirror_blocks_.reserve(mirror_blocks_.size()+blocks);
    struct Cleanup {
        std::vector<MirrorPiece>& extra;
        ~Cleanup(){ free_pieces(extra); }
    } guard{extra};
    // All allocations and authoritative synchronous copies precede the
    // non-throwing commit. Never release a pinned page with outstanding DMA.
    sync_st("immutable mirror startup");
    for(size_t i=0;i<hot.size();) {
        const size_t n=std::min(per,hot.size()-i), bytes=n*stride;
        if(ram_available()<saturating_add_sz(bytes,floor)) {
            std::fprintf(stderr,"HyperStrata: immutable mirror skipped (headroom changed)\n");
            return;
        }
        uint8_t* p=nullptr;
        const auto alloc=cudaHostAlloc((void**)&p,bytes,cudaHostAllocMapped|cudaHostAllocPortable);
        if(alloc!=cudaSuccess) {
            if(alloc!=cudaErrorMemoryAllocation) ck(alloc,"immutable mirror pinned allocation");
            (void)cudaGetLastError();
            std::fprintf(stderr,"HyperStrata: immutable mirror skipped (pinned allocation declined)\n");
            return;
        }
        extra.push_back({p,bytes,false,false});
        for(size_t first=0;first<n;) {
            size_t end=first+1;
            // Group only real adjacent source addresses inside the expert
            // arena. Slots neither change nor execute until this load returns.
            while(end<n && reinterpret_cast<uintptr_t>(hot[i+end].src)-
                  reinterpret_cast<uintptr_t>(hot[i+end-1].src)==stride) ++end;
            ck(cudaMemcpy(p+first*stride,hot[i+first].src,(end-first)*stride,
                          cudaMemcpyDeviceToHost),"immutable expert backing copy");
            first=end;
        }
        i+=n;
    }
    for(size_t k=0;k<hot.size();++k) mirror_of_[hot[k].key]=extra[k/per].base+(k%per)*stride;
    for(const auto& block:extra) mirror_blocks_.push_back(block);
    extra.clear(); // ownership now exclusively mirror_blocks_
    hms_immutable_mirror_=true;
    std::fprintf(stderr,"HyperStrata: immutable mirror ready, added %zu hot experts, one-time D2H=%zu bytes, startup %.2f ms; normal H2D still required\n",
                 hot.size(),need,ms_since(t0));
#endif
}
