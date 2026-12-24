// Included in poly/engine.cpp after the exact immutable mirror. Only the
// native Nemo single-target startup can opt in; no compute or router change.
bool Engine::hms_raw_swap_scope() const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!swap_ || n_swap_<1 || n_trade_!=1 || split_ || next_ || opt_.batch ||
        pool_ || soft_mmap_ || card_far_ || draft_ || block_guess_ || freeze_experts_ || hep_ || h_bell_ ||
        opt_.lock_experts || ecard_ || cold_lut_active() || mirror_of_.empty() ||
        n_layer_!=40 || n_moe_!=28 || n_expert_!=512 || n_used_!=10 ||
        mirror_stride_.size()!=1 || mirror_spare_.size()!=1 || layers_.size()!=(size_t)n_layer_)
        return false;
    const auto* a=gg_ ? gg_->get("general.architecture") : nullptr;
    if (!a || a->s!="nemochonk" || mirror_of_.size()!=layers_.size()*(size_t)n_expert_)return false;
    size_t stride=0, gate=0, down=0;
    for(const auto& L:layers_) {
        if(!L.moe)continue;
        if(L.trade!=0 || L.slot.size()!=(size_t)n_expert_ || L.mxfp8_slots || L.u_bytes ||
           L.gu_type!=(int)quant::Type::MXFP4 || L.d_type!=(int)quant::Type::MXFP4 ||
           !L.slot_bytes || L.gu2()+L.d_bytes>L.slot_bytes ||
           L.slot_bytes>mirror_stride_[0] ||
           (stride && (stride!=L.slot_bytes || gate!=L.gu2() || down!=L.d_bytes)))return false;
        stride=L.slot_bytes;gate=L.gu2();down=L.d_bytes;
        for(size_t e=0;e<L.slot.size();++e) {
            const size_t il=(size_t)(&L-layers_.data());
            if(!L.slot[e] && !mirror_of_[il*(size_t)n_expert_+e])return false;
        }
    }
    int major=0,minor=0;
    return stride && cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device_)==cudaSuccess &&
        cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device_)==cudaSuccess && major==12 && minor==0;
#else
    return false;
#endif
}

void Engine::try_elastic_mirror() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const auto* flag=std::getenv("HYPER_HMS_ELASTIC_MIRROR");
    if(!flag || std::strcmp(flag,"1") || hms_immutable_mirror_ || !hms_raw_swap_scope())return;
    // Preserve the full-mirror baseline and its swap spares, adding at most
    // 1 GiB of reusable pinned slots. Unlike full immutable backing, do not
    // read every initially resident expert back from VRAM: fill spares with
    // normal real eviction copies, then reuse until a donor is reclaimed.
    const size_t stride=mirror_stride_[0];
    const size_t floor=std::max(size_t(4)<<30,(size_t)host_min_free_bytes_);
    const size_t avail=ram_available();
    if(!stride || avail<=floor)return;
    const size_t nmax=std::min({(size_t)std::max(0,cached_), (size_t(1)<<30)/stride,(avail-floor)/stride});
    if(nmax<16) {
        std::fprintf(stderr,"HyperStrata: elastic mirror refused (<16 extra slots under host/commit floor)\n");
        return;
    }
    size_t free_before=0,total=0;
    if(cudaMemGetInfo(&free_before,&total)!=cudaSuccess) {
        (void)cudaGetLastError();return;
    }
    const size_t device_floor=std::min(free_before,(size_t)std::max(128,reserve_mib_)<<20);
    const size_t per=std::max<size_t>(1,(size_t(32)<<20)/stride);
    std::vector<MirrorPiece> extra;
    extra.reserve((nmax+per-1)/per);
    std::vector<MirrorRetained> tickets;
    tickets.resize(kHmsMirrorTickets+nmax);
    mirror_blocks_.reserve(mirror_blocks_.size()+(nmax+per-1)/per);
    // Initial mirror spares plus all future returning extra slots. No vector
    // growth in normal give/take, including when a donor gives its slot back.
    const size_t backed=(size_t)std::count_if(mirror_of_.begin(),mirror_of_.end(),[](const auto* p){return p!=nullptr;});
    mirror_spare_[0].reserve(mirror_spare_[0].size()+backed+nmax);
    struct Unwind { std::vector<MirrorPiece>& extra; ~Unwind(){free_pieces(extra);} } rollback{extra};
    size_t n=0;
    while(n<nmax) {
        const size_t take=std::min(per,nmax-n);
        const size_t bytes=take*stride;
        if(ram_available()<saturating_add_sz(bytes,floor))break;
        uint8_t* p=nullptr;
        cudaError_t rc=cudaHostAlloc((void**)&p,bytes,cudaHostAllocMapped|cudaHostAllocPortable);
        if(rc!=cudaSuccess) {
            if(rc!=cudaErrorMemoryAllocation)ck(rc,"elastic mirror pinned allocation");
            (void)cudaGetLastError();break;
        }
        size_t free_now=0,total_now=0;
        // The extra mapping can incur a WDDM driver VRAM charge. Never buy
        // backing by consuming the existing requested device reserve.
        rc=cudaMemGetInfo(&free_now,&total_now);
        if(rc!=cudaSuccess || total_now!=total || free_now<device_floor || ram_available()<floor) {
            (void)cudaFreeHost(p);(void)cudaGetLastError();break;
        }
        extra.push_back({p,bytes,false,false});
        n+=take;
    }
    if(n<16) {
        std::fprintf(stderr,"HyperStrata: elastic mirror refused (pinned allocation/device headroom)\n");
        return;
    }
    tickets.resize(kHmsMirrorTickets+n);
    // Everything below has pre-reserved capacity, and transfers ownership
    // only after admission. The follower has no queued jobs during startup.
    for(const auto& m:extra) {
        for(size_t i=0;i<m.bytes;i+=stride)mirror_spare_[0].push_back(m.base+i);
        mirror_blocks_.push_back(m);
    }
    extra.clear();
    hms_mirror_retained_=std::move(tickets);
    hms_retain_mirror_=hms_elastic_mirror_=true;
    stats_.hms_elastic_capacity_bytes=(int64_t)(n*stride);
    std::fprintf(stderr,"HyperStrata: elastic exact mirror +%zu slots/%zu bytes; retain resident copies adaptively\n",n,n*stride);
#endif
}

void Engine::try_duplex_swaps() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const auto* flag=std::getenv("HYPER_HMS_DUPLEX_SWAPS");
    if(!flag || std::strcmp(flag,"1") || swap_out_st_ || hep_ || hms_immutable_mirror_ ||
       n_swap_<2 || !hms_raw_swap_scope())return;
    // No micro-benchmark; device capability query only. Actual overlap is
    // decided by CUDA/WDDM and not inferred from merely having two engines.
    int engines=0;
    if(cudaDeviceGetAttribute(&engines,cudaDevAttrAsyncEngineCount,device_)!=cudaSuccess || engines<2) {
        (void)cudaGetLastError();return;
    }
    cudaStream_t stream=nullptr;
    auto rc=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
    if(rc!=cudaSuccess){(void)cudaGetLastError();return;}
    for(int j=0;j<n_swap_;++j) {
        rc=cudaEventCreateWithFlags(&swap_[(size_t)j].evicted,cudaEventDisableTiming);
        if(rc!=cudaSuccess)break;
    }
    if(rc!=cudaSuccess) {
        for(int j=0;j<n_swap_;++j) {
            auto& e=swap_[(size_t)j].evicted;
            if(e){(void)cudaEventDestroy(e);e=nullptr;}
        }
        (void)cudaStreamDestroy(stream);(void)cudaGetLastError();
        return;
    }
    // Published before first request, read only by the follower after
    // kAsked's release/acquire publication. A successful done event is
    // downstream of both transfers, so existing VMM retirement still holds.
    swap_out_st_=stream;
    std::fprintf(stderr,"HyperStrata: duplex swap stream admitted (separate D2H + dependent H2D; overlap unmeasured)\n");
#endif
}
