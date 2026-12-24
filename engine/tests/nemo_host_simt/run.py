#!/usr/bin/env python3
'''POSIX/x86-64 CPU check of actual kernel bodies; no CUDA device or model needed.
Host SIMT has different intrinsics and math from a GPU; it cannot replace the
GPU parity tests, detect all GPU races, or benchmark GPU throughput.
Usage: python3 engine/tests/nemo_host_simt/run.py --cuda-include /usr/local/cuda/include
'''
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

here=Path(__file__).resolve().parent
engine=here.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cuda-include',type=Path,default=Path('/usr/local/cuda/include'))
args=parser.parse_args()
if os.name!='posix':
    parser.error('This optional ucontext-based host check needs a POSIX host; use the CUDA tests on Windows.')
if not (args.cuda_include/'cuda_fp16.h').is_file():
    parser.error('Pass a CUDA include directory containing cuda_fp16.h (the GPU itself is not used).')
src=(engine/'src/poly/nemochonk_kernels.cu').read_text(encoding="utf-8")
names=['block_sum_n','q81_store','hc3_pre_norm_kernel','hc3_write_ffn_norm_kernel','hc3_pre_regs_kernel','hc3_write_ffn_regs_kernel','softplusf','gdp_recurrence_kernel','gdp_recurrence_stage3_128_kernel','gdp_gate_norm_q8_kernel','gdp_gate_norm_q8_narrow_kernel','attend_split_combine_kernel','attend_split_combine_warp_kernel']
import re
def func(n):
 pat=r'(?ms)^(?:template\s*<[^>]+>\n)?(?:__device__\s+__forceinline__\s+|__global__\s+(?:void\s+)?(?:__launch_bounds__\(\d+\)\s+)?)(?:float\s+|void\s+)?'+n+r'\s*\('
 m=re.search(pat,src)
 if not m:raise ValueError(n)
 start=m.start(); i=src.index('{',m.end());bal=1;end=i+1
 while bal:
  bal+=(src[end]=='{')-(src[end]=='}');end+=1
 s=src[start:end]
 return s.replace('extern __shared__ float sh[];','').replace('extern __shared__ float sh_g[];','').replace('__global__','').replace('__device__','').replace('__forceinline__','inline').replace('__restrict__','__restrict').replace('__launch_bounds__(1024)','').replace('__launch_bounds__(256)','')
out='#include "hosthead.hpp"\nstruct Q81BlockM{ __half2 ds; int8_t qs[32];}; static_assert(sizeof(Q81BlockM)==36);\n'
out+='\n'.join(func(n) for n in names)

with tempfile.TemporaryDirectory(prefix='nemo-simt-') as td:
    dest=Path(td)
    (dest/'prod.inc').write_text(out)
    exe=dest/'nemo_simt'
    # Strict host arithmetic avoids comparing whichever x86 SIMD contractions
    # GCC happens to choose. NVCC's target-specific FMA instructions are
    # exercised separately by the CUDA qualification tests on the device.
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2','-ffp-contract=off',
                    '-Wno-unknown-pragmas','-I'+str(here),'-I'+str(dest),
                    '-I'+str(args.cuda_include.resolve()),'-I'+str(engine/'include'),
                    str(here/'cases.cpp'),'-o',str(exe),'-lm'],check=True)
    subprocess.run([str(exe)],check=True)
