#include "runtime_model.hpp"
#include <cstring>
int main(int argc,char** argv) {
    if(argc==2 && !std::strcmp(argv[1],"--hyper-runtime-info")) {
        std::puts(hyperstrata::hur::runtime_info_json().c_str());return 0;
    }
    if(argc==2)return hyperstrata::hur::inspect_model_cli(argv[1]);
    if(argc==3 && !std::strcmp(argv[1],"--inspect-model"))return hyperstrata::hur::inspect_model_cli(argv[2]);
    std::fprintf(stderr,"usage: hyperstrata-inspect MODEL.gguf\n");
    return 2;
}
