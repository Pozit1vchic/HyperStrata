#pragma once
#include "policy.hpp"
#include <charconv>
#include <cstdio>
#include <fstream>
#ifdef _WIN32
#include <filesystem>
#include <string_view>
#endif
#include <locale>
#include <sstream>
#include <string>

namespace hyperstrata::hsd {
// Offline audit for actual stderr produced with --hyper-hsd-trace. Does not generate or replay tokens.
inline int replay_file(const char* path) {
    std::ifstream in;
#ifdef _WIN32
    // The UTF-8 manifest preserves argv. Hand a native wide path to the stream as well;
    // a caller's C locale must not reinterpret a Unicode filename through another code page.
    try {
#if defined(__cpp_char8_t)
        const std::string_view bytes(path);
        in.open(std::filesystem::path(std::u8string(bytes.begin(),bytes.end())));
#else
        in.open(std::filesystem::u8path(path));
#endif
    } catch (const std::filesystem::filesystem_error&) {
        std::fprintf(stderr,"HSD replay: invalid UTF-8 trace path\n");return 2;
    }
#else
    in.open(path);
#endif
    if(!in) {std::fprintf(stderr,"HSD replay: cannot open trace\n");return 2;}
    Policy policy; bool begun=false; uint64_t nlines=0,sessions=0,rounds=0,rejections=0,committed_total=0;
    uint64_t request_rounds=0,request_commits=0;
    int64_t prev=-1, next_left=-1; int ctx=0,sparse=0,eligible=0,neural=0,block=0,lookup=0,tree=0,ordered=0,batched=0,batch_fences=0; bool may_pause=false;bool wide8=false;
    auto bad=[&](const char* why){std::fprintf(stderr,"HSD replay: line %llu: %s\n",(unsigned long long)nlines,why);return 2;};
    for(std::array<char,4096> buf{};;) {
        in.getline(buf.data(),static_cast<std::streamsize>(buf.size()));
        if(in.bad()) return bad("I/O error");
        if(in.eof() && in.gcount()==0) break;
        ++nlines;
        std::string line(buf.data());
        if(!line.empty() && line.back()=='\r') line.pop_back(); // replay a Windows stderr capture on Linux
        const bool begin=line.rfind("HSD_BEGIN ",0)==0, row=line.rfind("HSD1 ",0)==0, end=line.rfind("HSD_END ",0)==0, pause=line.rfind("HSD_PAUSE ",0)==0;
        if(in.fail()&&!in.eof()) {
            if(begin||row||end||pause) return bad("oversized HSD record");
            in.clear();in.ignore((std::numeric_limits<std::streamsize>::max)(),'\n');continue;
        }
        if(!begin && !row && !end && !pause) continue;
        if(pause) {
            const bool scalar_pause=ordered && !batched && line=="HSD_PAUSE ordered-budget-or-gap";
            const bool batch_pause=batched && batch_fences>=8 && line=="HSD_PAUSE batch-fence-limit";
            if(!begun || !may_pause || (!scalar_pause && !batch_pause))
                return bad("invalid isolated-proposer pause");
            policy.park_token_draft();may_pause=false;continue;
        }
        may_pause=false;
        if(line.size()>2048) return bad("oversized HSD record");
        std::istringstream ss(line);ss.imbue(std::locale::classic());std::string field;ss>>field;
        auto get=[&](const char* key,std::string& value) {
            if(!(ss>>field)) return false;
            const std::string prefix=std::string(key)+"=";
            if(field.rfind(prefix,0)!=0 || field.size()==prefix.size()) return false;
            value=field.substr(prefix.size());return true;
        };
        auto integer=[&](const char* k,auto& n) {
            std::string v; if(!get(k,v)) return false;
            const auto result=std::from_chars(v.data(),v.data()+v.size(),n);
            return result.ec==std::errc{}&&result.ptr==v.data()+v.size();
        };
        auto bit=[&](const char* k,int& b){return integer(k,b)&&(b==0||b==1);};
        if(end) {
            uint64_t rs=0,cs=0;
            if(!begun || !integer("rounds",rs)||!integer("committed",cs)||ss>>field||
               rs!=request_rounds||cs!=request_commits) return bad("missing or inconsistent end of request");
            begun=false;continue;
        }
        if(begin) {
            if(begun) return bad("unterminated previous request");
            if(!integer("ctx",ctx)||ctx<1 || !integer("sparse",sparse)||sparse<0 ||
               !bit("eligible",eligible)||!bit("neural",neural)||!bit("block",block)||
               !bit("lookup",lookup)||!bit("tree",tree)) return bad("bad request header");
            ordered=batched=batch_fences=0; wide8=false; bool p50=false, reprice=false, width_probe=false;
            while(ss>>field) {
                if(field=="wide8=1" && !wide8) { wide8=true;continue; }
                if(field=="width-probe=1" && !width_probe) { width_probe=true; continue; }
                if(field=="reprice=1" && !reprice) { reprice=true; continue; }
                if(field=="control=p50" && !p50) { p50=true; continue; }
                if(ordered || (field!="ordered=1" && field!="batched=1") ||
                   sparse<1 || !neural || block || lookup || tree) return bad("invalid policy or geometry");
                ordered=1;batched=field=="batched=1";
            }
            if((reprice || width_probe || wide8) &&
               (!batched || !p50 || (int(reprice)+int(width_probe)+int(wide8)>1)))
                return bad("cost experiments require batched MTP and local controls, one at a time");
            begun=true;prev=next_left=-1;request_rounds=request_commits=0;policy=Policy{p50,reprice,width_probe,wide8};++sessions;continue;
        }
        int64_t pos,left;int native,cap,offers,accepted,committed,reject,qual;std::string a,reason,millis;
        if(!begun || !integer("pos",pos)||pos<0||pos>=ctx || !integer("left",left)||left<1 ||
           !integer("native",native)||native<1||native>128 || !integer("cap",cap)||cap<1||cap>native ||
           !get("arm",a)||!get("reason",reason)||!integer("offered",offers)||offers<0||offers>=cap||
           !integer("accepted",accepted)||accepted<0||accepted>offers||
           !integer("committed",committed)||committed<1||committed>accepted+1||committed>ctx-pos||
           !bit("reject",reject)||!bit("qualified",qual)||!get("ms",millis)||ss>>field) return bad("bad round");
        std::istringstream ns(millis);ns.imbue(std::locale::classic());double ms;char extra;
        if(!(ns>>ms)||(ns>>extra)||!std::isfinite(ms)||ms<=0) return bad("invalid measurement");
        Arm arm=Arm::count;
        for(unsigned i=0;i<unsigned(Arm::count);++i) if(a==label(static_cast<Arm>(i))) arm=static_cast<Arm>(i);
        if(arm==Arm::count || (arm==Arm::scalar && (offers||reject||committed!=1)) ||
           (arm==Arm::mtp && (!neural||block)) || (arm==Arm::block_draft && (!neural||!block)) ||
           (arm==Arm::lookup && !lookup) || (arm==Arm::tree && (!tree||!neural)) ||
           (reject && (accepted>=offers || !offers)) || (qual && committed!=accepted+1)) return bad("bad strategy/counts");
        if(prev>=0 && (pos!=prev || left!=next_left)) return bad("non-contiguous target commits or budget");
        prev=pos+committed;next_left=left-committed;
        if(ordered && native>(wide8?8:4)) return bad("isolated-proposer width exceeds supported geometry");
        const auto d=policy.decide(native,pos,ctx,left,sparse,eligible,neural,block,lookup,tree,ordered);
        if(cap!=d.cap || reason!=label(d.reason)) return bad("cap/qualification differs from policy replay");
        if((offers && arm!=Arm::tree && offers+1>policy.limit(arm,cap)) ||
           (arm==Arm::tree && !policy.can_tree(offers+1))) return bad("per-source cap exceeded");
        // Aborted plan, elapsed time changes per machine; no inference throughput is predicted here.
        policy.observe(arm,offers,accepted,committed,ms,qual,reject,native,cap);
        if(batched && arm==Arm::mtp) {
            if(!offers || pos%16==0 || pos%16+offers+1>16)
                return bad("grouped HSD crosses an open-block boundary");
            if(wide8 && (offers+1!=cap || pos+offers+1>sparse || (cap!=2 && cap!=4 && cap!=8)))
                return bad("HSD8 actual row class must fit the dense open block");
            batch_fences=0;
        } else if(batched && arm==Arm::scalar && cap>=2) {
            ++batch_fences;
        }
        may_pause=(!batched && ordered && arm==Arm::mtp && !offers && !qual) ||
                  (batched && arm==Arm::scalar && cap>=2 && batch_fences>=8);
        ++rounds;++request_rounds;request_commits+=committed;rejections+=reject;committed_total+=committed;
    }
    if(begun||!in.eof()||!sessions||!rounds) return bad("no complete request/round or I/O error");
    std::printf("{\"valid_trace\":true,\"requests\":%llu,\"rounds\":%llu,\"committed\":%llu,\"genuine_rejects\":%llu}\n",
        (unsigned long long)sessions,(unsigned long long)rounds,(unsigned long long)committed_total,(unsigned long long)rejections);
    return 0;
}
}
