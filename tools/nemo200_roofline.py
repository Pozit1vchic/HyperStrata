"""Summarize non-speculative decode route counts from a saved /v1/trace JSON.

This is a traffic model, not a DRAM hardware counter or a speed prediction.
Only cold MXFP4 routed expert weights are accounted for.
"""
import argparse
import json
import math
from pathlib import Path
import sys

EXPERT_BYTES = 2 * 768 * 4096 * 17 // 32
TOTAL_EXPECTED_ROUTES = 28 * 10

def summarize(trace, bandwidth, target=200):
    if not math.isfinite(bandwidth) or bandwidth <= 0 or not math.isfinite(target) or target <= 0:
        raise ValueError('Bandwidth and target must be positive finite numbers.')
    counts={'tokens':0,'cpu_experts':0,'gpu_experts':0,'dur_ms':0.0}
    excluded=0
    for event in trace.get('events', []):
        if event.get('kind')!='decode_window':
            continue
        if event.get('batch') or event.get('drafts_offered',0) or event.get('drafts_accepted',0):
            excluded+=1
            continue
        n=event.get('tokens')
        c=event.get('cpu_experts')
        g=event.get('gpu_experts')
        t=event.get('dur_ms')
        if any(type(x) is not int or x<0 for x in (n,c,g)) or n==0 or type(t) not in (int,float) or not math.isfinite(t) or t<=0:
            excluded+=1
            continue
        counts['tokens']+=n;counts['cpu_experts']+=c;counts['gpu_experts']+=g;counts['dur_ms']+=t
    if not counts['tokens'] or not counts['cpu_experts']+counts['gpu_experts']:
        raise ValueError('No valid single-sequence non-speculative decode route windows.')
    n=counts['tokens']; c=counts['cpu_experts']; g=counts['gpu_experts']
    calls=c/n
    bpt=calls*EXPERT_BYTES
    return {'windows_excluded':excluded, **counts,
            'window_decode_tps':1000*n/counts['dur_ms'],
            'routes_per_emitted_token':(c+g)/n,
            'expected_routes_per_forward_token':TOTAL_EXPECTED_ROUTES,
            'note':'Counters are per completed trace windows, not hardware bytes; first/last-token and replay effects can differ.',
            'gpu_route_fraction':g/(c+g),
            'cpu_routes_per_emitted_token':calls,
            'packed_bytes_per_expert':EXPERT_BYTES,
            'streaming_model_cpu_weight_bytes_per_token':bpt,
            'streaming_model_target_required_GB_s':bpt*target/1e9,
            'streaming_model_tps_at_given_GB_s':(bandwidth*1e9/bpt) if bpt else None,
            'assumed_bandwidth_GB_s':bandwidth,
            'warning':'Assumes every CPU-routed expert matrix is read from DRAM once for each route. Cache reuse, batching, dense tensors, activations, PCIe, GPU and scheduling are NOT included. Not measured memory bandwidth, not a guaranteed bound or speed.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--bandwidth-gbs',type=float,required=True,help='Measured bandwidth preferred; DDR5-6000 two-channel ideal is 96 decimal GB/s.')
    parser.add_argument('--target',type=float,default=200)
    args=parser.parse_args()
    try:
        x=summarize(json.loads(args.trace.read_text(encoding='utf-8-sig')),args.bandwidth_gbs,args.target)
        print(json.dumps(x,indent=2,allow_nan=False))
    except (OSError,ValueError,TypeError) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        return 2
    return 0
if __name__=='__main__':
    raise SystemExit(main())
