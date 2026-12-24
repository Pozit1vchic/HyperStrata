#include "policy.hpp"
#include <iostream>
#include <stdexcept>
using namespace hyperstrata_internal::hks;
void require(bool b){if(!b)throw std::runtime_error("HKS policy test failed");}
std::string fixture(std::string row="",int count=1,int age=0) {
    // Fabricated host-only unit-test inputs; never exported as calibrated profiles.
    std::ostringstream s;s<<"HYPER_HKS_2 test-abc 0123456789abcdef0123456789abcdef 120 13050 12090 linux-x x86-fixture "<<4000000-age<<" "<<count<<"\n";
    for(int r=0;r<count;++r){s<<(row.empty()?"gate.f32-q81 D1 1 24 128 0 0 0 PASS 16 128":row);
        for(int i=0;i<16;++i)s<<" 100 75 110 80";
        s<<"\n";}s<<"END\n";return s.str();
}
bool parse(const std::string& data, Book& b){std::istringstream s(data);return read(s,b,4000000);}
int main(){
    Book b; auto good=fixture();require(parse(good,b)); Key g{Op::gate,1,24,128,0};
    require(b.eligible(g));require(!b.eligible({Op::gate,1,24,256,0}));
    auto id=b.id;for(int z=0;z<7;++z){auto other=id;switch(z){case 0:++other.sm;break;case 1:++other.runtime;break;
        case 2:other.uuid[0]='f';break;case 3:other.driver_build+="x";break;case 4:other.build+="x";break;case 5:++other.driver;break;case 6:other.host+="x";break;}
        require(!(other==id));}
    for(const auto& row:{"gate.f32-q81 B64 1 24 128 0 0 0 PASS 16 128","gate.f32-q81 D1 1 24 128 0 0 0 FAIL 16 128",
        "gate.f32-q81 D1 1 24 128 0 0 0 PASS 4 128","gate.f32-q81 D1 1 24 128 0 0 0 PASS 16 13",
        "gate.f32-q81 D1 1 24 127 0 0 0 PASS 16 128","gdp3.f32-state D1 1 24 128 1 0 0 PASS 16 128",
        "hc3pre.f32-q81 D1 1 0 3072 3 0 0 PASS 16 128","bad.op D1 1 24 128 0 0 0 PASS 16 128"})require(!parse(fixture(row),b));
    require(!parse(fixture("",2),b));require(!parse(fixture("",1,max_age+2),b));require(!parse(fixture("",1,-60),b));
    require(!parse(good+"surprise",b));require(!parse(good.substr(0,good.size()-5),b));require(b.rows.empty());
    for(const auto& malformed:{"nan","inf","0","-7","1e9999","1000000000001"}){
        std::string s=good;auto pos=s.find(" 100 75");s.replace(pos+1,3,malformed);require(!parse(s,b));}
    Key att{Op::attn,1,16,256,1,4096,256};require(allowed(att));require(repeat_for(att)==128);
    auto arow=fixture("attn.q32-kv16-out32 D1 1 16 256 1 4096 256 PASS 16 128");require(parse(arow,b)&&b.eligible(att));
    for(auto different:{Key{Op::attn,1,16,256,1,4097,256},Key{Op::attn,1,16,256,1,4096,257},
        Key{Op::attn,1,24,256,1,4096,256},Key{Op::attn,2,16,256,1,4096,256}})require(!b.eligible(different));
    require(!allowed({Op::attn,1,16,256,0,1025,0}));require(!allowed({Op::attn,2,16,256,1,4096,256}));
    require(!allowed({Op::attn,2,16,256,0,1,0}));require(!allowed({Op::ffn,1,0,3072,3,7,0}));
    auto slow=good;for(size_t i=0;(i=slow.find("110 80",i))!=std::string::npos;i+=7)slow.replace(i,6,"110 115");
    require(parse(slow,b)&&!b.eligible(g)); // Queued win cannot override measured isolated loss.
    Book table;for(int ctx=1;ctx<=64;++ctx)require(table.insert({{Op::attn,1,16,256,0,ctx,0},{},(ctx%2)==0,{}}));
    for(int ctx=1;ctx<=64;++ctx)require(table.eligible({Op::attn,1,16,256,0,ctx,0})==((ctx%2)==0));
    require(!table.insert({{Op::attn,1,16,256,0,65,0},{},true,{}}));
    constexpr int stride=32*(24*128*128+3*7*24*128);
    Key snapshot{Op::recur,8,24,128,127,stride,0};
    require(allowed(snapshot));require(!allowed({Op::recur,8,24,128,256,stride,0}));
    require(!allowed({Op::recur,8,24,128,127,0,0}));require(!allowed({Op::recur,64,24,128,1,stride,0}));
    require(allowed({Op::conv,128,24,128,0}));require(!allowed({Op::conv,128,24,128,1}));
    require(allowed({Op::moe,1,7,768,1}));require(!allowed({Op::moe,1,7,768,0}));
    for(int rows=1;rows<=384;rows++){
        std::array<unsigned,4096/32> owners{};
        auto slices=pack_slices(rows);
        for(unsigned z=0;z<slices;++z)
            for(unsigned warp=0;warp<8;++warp)
                for(unsigned q=z*8+warp;q<owners.size();q+=slices*8)++owners[q];
        require(std::all_of(owners.begin(),owners.end(),[](unsigned n){return n==1;}));
    }
    Key pack{Op::pack,62,0,4096,0};require(allowed(pack));
    require(!allowed({Op::pack,0,0,4096,0})&&!allowed({Op::pack,385,0,4096,0}));
    require(!allowed({Op::pack,62,1,4096,0})&&!allowed({Op::pack,62,0,768,0}));
    require(parse(fixture("sqrelu.f32-pack8 MULTI 62 0 4096 0 0 0 PASS 16 128"),b));
    require(b.eligible(pack)&&!b.eligible({Op::pack,61,0,4096,0}));
    Book profiles;require(profiles.insert({snapshot,{},true,{}}));require(profiles.eligible(snapshot));
    auto other_snap=snapshot;other_snap.context++;require(!profiles.eligible(other_snap));
    other_snap=snapshot;other_snap.mode--;require(!profiles.eligible(other_snap));
    Times t;t.old_ns.fill(100);t.new_ns.fill(94);require(choose(t));t.new_ns.fill(96);require(!choose(t));
    t.new_ns.fill(90);for(int i=0;i<3;++i)t.new_ns[i]=102;require(choose(t));t.new_ns[3]=102;require(!choose(t));
    t.new_ns.fill(90);t.new_ns[0]=111;t.new_ns[1]=111;require(!choose(t));t.new_ns[1]=100;require(choose(t));
    t.new_ns[0]=std::numeric_limits<double>::quiet_NaN();require(!choose(t));
    std::cout<<"PASS: HKS bounded format, exact shapes, age/device/build, paired evidence and fallback\n";
}
