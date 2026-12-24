#include "../../src/hyper/hsd/policy.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>
using namespace hyperstrata::hsd;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(0)
int main(){
    Policy p;
    auto d=[&](int64_t pos,int64_t remaining,bool ok=true,int sparse=2048){
        return p.decide(8,pos,262144,remaining,sparse,ok,true,false,false,false);};
    for(int i=0;i<6;++i) {
        CHECK(d(i,20).reason==Fence::calibration);
        p.observe(Arm::scalar,0,0,1,16,true,false,8);
    }
    CHECK(d(100,50).cap==2);
    // An unusually slow prefill/graph compilation or a generation ending inside a window is not a training sample.
    for(int i=0;i<12;++i)p.observe(Arm::mtp,3,2,2,500,false,false,8);
    CHECK(!p.stat(Arm::mtp).parked && p.limit(Arm::mtp,8)==2 && p.stat(Arm::mtp).usable==0);
    for(int i=0;i<4;++i)p.observe(Arm::mtp,1,1,2,18,true,false,8);
    CHECK(p.limit(Arm::mtp,8)==3);
    for(int i=0;i<4;++i)p.observe(Arm::mtp,2,2,3,20,true,false,8);
    CHECK(p.limit(Arm::mtp,8)==4);
    CHECK(d(2046,50).cap==2);CHECK(d(2047,50).reason==Fence::boundary);
    CHECK(d(2048,50).cap==1);CHECK(d(200,20,false).reason==Fence::unqualified);
    CHECK(d(200,1).cap==1);CHECK(d(262144,20).reason==Fence::no_room);
    CHECK(p.decide(8,-1,262144,20,0,true,true,true,true,true).cap==1);
    // A 100%-accepted window slower than scalar gets parked; high acceptance isn't a speed measurement.
    for(int i=0;i<8;++i)p.observe(Arm::mtp,2,2,3,50,true,false,8);
    CHECK(p.stat(Arm::mtp).parked);CHECK(d(200,25).cap==1);
    CHECK(p.decide(8,200,1000,25,0,true,true,false,false,true).cap==1);
    CHECK(p.limit(Arm::lookup,8)==2); // loser does not switch off an independent source
    CHECK(p.decide(4,200,1000,25,0,true,true,false,true,false).cap==2);
    auto before=p.stat(Arm::lookup).rounds;
    p.observe(Arm::lookup,1,2,3,5,true,false,4);
    p.observe(Arm::lookup,1,1,2,std::numeric_limits<double>::quiet_NaN(),true,false,4);
    CHECK(before==p.stat(Arm::lookup).rounds);
    // One slow cold scalar round used to make a losing MTP arm look profitable indefinitely.
    Policy robust,legacy(false);
    for(auto* controller : {&robust,&legacy}) {
        for(int i=0;i<6;++i) controller->observe(Arm::scalar,0,0,1,i==0?1000.:10.,true,false,4);
        for(int i=0;i<8;++i) controller->observe(Arm::mtp,1,1,2,24.,true,false,4);
    }
    CHECK(robust.scalar_control_ms()==10. && robust.stat(Arm::mtp).parked);
    CHECK(legacy.scalar_control_ms()>100. && !legacy.stat(Arm::mtp).parked);
    // New genuine controls phase out stale history; failed GPU admission isn't a scalar control.
    for(int i=0;i<9;++i) robust.observe(Arm::scalar,0,0,1,20.,true,false,4);
    robust.observe(Arm::scalar,0,0,1,250.,false,false,4);
    CHECK(robust.scalar_control_ms()==20.);
    Policy q;CHECK(q.stat(Arm::mtp).rounds==0);
    for(int i=0;i<6;++i)q.observe(Arm::scalar,0,0,1,12,true,false,4);
    CHECK(q.decide(4,100,1000,40,0,true,true,true,true,true).cap==3);
    CHECK(q.can_tree(3)&&!q.can_tree(4));
    for(int i=0;i<8;++i)q.observe(Arm::tree,2,0,1,15,true,true,4);
    CHECK(!q.can_tree(3));CHECK(q.limit(Arm::block_draft,4)==2);
    CHECK(q.stat(Arm::tree).rejected_rounds==8);
    for(int i=2;i<=32;++i) {
        const auto z=q.decide(4,100,1000,40,0,true,true,true,true,true);
        if(i==32)CHECK(z.reason==Fence::calibration);
    }
    Policy choose;
    for(int i=0;i<6;++i) choose.observe(Arm::scalar,0,0,1,20,true,false,8);
    (void)choose.decide(8,10,1000,64,0,true,true,true,true,true);
    for(int i=0;i<7;++i) {
        choose.observe(Arm::lookup,1,1,2,16,true,false,8);
        choose.observe(Arm::block_draft,1,1,2,27,true,false,8);
    }
    CHECK(!choose.prefer(Arm::lookup,Arm::block_draft));
    choose.observe(Arm::lookup,1,1,2,16,true,false,8);choose.observe(Arm::block_draft,1,1,2,27,true,false,8);
    CHECK(choose.prefer(Arm::lookup,Arm::block_draft));CHECK(!choose.prefer(Arm::block_draft,Arm::lookup));
    for(int i=2;i<=16;++i)(void)choose.decide(8,10,1000,64,0,true,true,true,true,true);
    CHECK(!choose.prefer(Arm::lookup,Arm::block_draft)); // exploration
    // Context length/budget safety for 48k boundary, eligibility and window combinations.
    int n=0;
    for(int pos=2020;pos<2070;++pos)for(int cap=1;cap<=16;++cap)for(int left=1;left<=30;++left)
     for(bool qualified:{false,true}){
        auto z=q.decide(cap,pos,2060,left,2048,qualified,true,true,true,true);
        CHECK(z.cap>=1&&z.cap<=cap);
        if(z.cap>1) CHECK(qualified&&z.cap<=left&&pos+z.cap<=2048&&pos+z.cap<=2060);
        ++n;
     }
    std::printf("HSD policy OK: %d boundary cases + calibration/independent parking/ratings\n",n);
}
