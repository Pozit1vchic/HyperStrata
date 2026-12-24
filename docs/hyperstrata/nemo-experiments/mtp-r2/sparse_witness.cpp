// CPU feasibility witness, not a simulator of GPU scheduling or a GPU benchmark.
#include "basinkv.hpp"
#include <iostream>
int main() {
    using namespace strata::poly;
    BasinKvConfig c;
    c.n_layers=8; c.n_head_q=16; c.n_head_kv=1; c.head_dim=256; c.rope_dim=0;
    c.max_seq_len=262144; c.index_mode=BasinIndexMode::kSphereInt4;
    c.host_quant=BasinHostQuant::kWhtInt4;
    basinkv_partition_window(2048,c.block_size,c.sink_blocks,c.sparse_blocks,c.local_blocks);
    basinkv_validate_config(c);
    // Construct V after selecting any fixed admissible hot set of R rows.
    // Selection reads Q and K, not V. With zero queries, all attention logits are zero.
    const int R=c.resident_tokens(), N=2*R;
    double hot_sum=0.,full_sum=0.;
    for(int i=0;i<N;++i) {
        const double v=(i<R ? 0.:1.); // relabel rows in the selected set first
        if(i<R) hot_sum+=v;
        full_sum+=v;
    }
    const auto f=basinkv_estimate_footprint(c);
    std::cout<<"hot="<<hot_sum/R<<" dense="<<full_sum/N<<" R="<<R<<" N="<<N
             <<" cold_host_MiB="<<f.host_pinned_bytes/(1024.*1024.)
             <<" device_MiB="<<f.gpu_total_bytes/(1024.*1024.)<<"\n";
    return (R==2048 && hot_sum/R==0. && full_sum/N==0.5) ? 0 : 1;
}
