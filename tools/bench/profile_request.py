"""Capture one isolated native request with NVIDIA Nsight. Never a qualification benchmark."""
from pathlib import Path
import json, os, shutil, signal, subprocess, tempfile
import native_matrix as matrix

def parser_args(p):
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--exe',type=Path,help='built HyperStrata executable')
    p.add_argument('--rows',type=int,choices=(19,62,65,512,2048,8192,32768),default=62)
    p.add_argument('--output-tokens',type=int,choices=(8,32,256),default=8)
    p.add_argument('--tool',choices=('nsys','ncu'),default='nsys')
    p.add_argument('--kernel',help='ncu only: an explicit name/regex selected from an initial nsys capture')
    p.add_argument('--launch-skip',type=int,default=0,help='ncu only: skip this many matched launch occurrences; collect one')
    p.add_argument('--nemo-host-profile',action='store_true',help='optional separate host-only Nemo phase timers (profiled timing, not throughput)')
    p.add_argument('--output-dir',type=Path,required=True,help='new output directory; native trace can contain local paths; no uploads')
    p.add_argument('--timeout',type=int,default=1800)
def run(opt):
    with matrix.measurement_lease():
        return _run(opt)

def _run(opt):
    import hyperstrata as h
    from strata_tokenizer import Tokenizer
    if opt.timeout<1:raise ValueError('timeout must be positive')
    if opt.tool=='ncu' and not opt.kernel:raise ValueError('choose one kernel with --kernel from a previous Systems trace')
    if opt.tool=='nsys' and (opt.kernel or opt.launch_skip):raise ValueError('--kernel and --launch-skip are Nsight Compute options')
    if not 0<=opt.launch_skip<=100000:raise ValueError('invalid launch-skip bound')
    if opt.tool=='ncu' and opt.nemo_host_profile:raise ValueError('isolate device metric collection from host profiling')
    tool=shutil.which(opt.tool)
    if not tool:raise ValueError('NVIDIA '+opt.tool+' not on PATH; no trace was run')
    config=opt.config.resolve();src=matrix.ab.load(config);binary=h.native('hyperstrata',opt.exe)
    orig=matrix.ab.local_path(src['exe'],matrix.ab.local_path(src.get('cwd') or config.parent,config.parent))
    matrix.guard([src],[orig,binary]);shape=matrix.shape(src,config)
    if int(shape['ctx'])<opt.rows+opt.output_tokens:raise ValueError('insufficient configured context: unchanged')
    corpus=matrix.Corpus(Tokenizer.from_dir(shape['tokenizer']))
    out=opt.output_dir.resolve();out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='hyper-nsight-') as td:
        tmp=Path(td)
        exe,cwd,args,env,_=matrix._prep(config,binary,tmp)
        # Actual selected link artifact; no model during identity preflight.
        lib_dirs=[matrix.ab.local_path(d,cwd) for d in (src.get('lib_dirs') or [])]
        build=h.executable_build_info(exe,lib_dirs=lib_dirs,env=env)
        env=dict(env,HYPERSTRATA_NVTX='1')
        if opt.nemo_host_profile:
            env.update(STRATA_NEMO_PROFILE='2',HYPERSTRATA_PERF400_TELEMETRY='1')
        ids=corpus.make(opt.rows,1,7)
        tokenfile=tmp/'ids.txt';tokenfile.write_text(','.join(map(str,ids)),encoding='ascii')
        cmd=([tool,'profile','--trace=cuda,nvtx','--cuda-graph-trace=node','--sample=none','--stats=true','--output',str(out/'capture')]
             if opt.tool=='nsys' else [tool,'--section','SpeedOfLight','--section','MemoryWorkloadAnalysis','--section','LaunchStats',
                                          '--kernel-name',opt.kernel,'--launch-skip',str(opt.launch_skip),'--launch-count','1','--export',str(out/'kernel')])
        # Fresh process only. Neither Nsight nor its counters participate in baseline/candidate selection.
        cmd += [str(exe),*args,'--tokens','@'+str(tokenfile),'--max-new',str(opt.output_tokens),'--temperature','0','--top-k','1']
        # A profiler launches the native model as a descendant; merely killing
        # the profiler's PID on timeout can leave the entire model resident.
        from serve import winjob
        proc=winjob.start_contained(cmd,require_job=(os.name=='nt'),env=env,cwd=cwd,
                                    **({'start_new_session':True} if os.name!='nt' else {}))
        try:
            if proc.wait(timeout=opt.timeout):
                raise subprocess.CalledProcessError(proc.returncode,cmd)
        except BaseException:
            if os.name=='nt':
                if not winjob.terminate() and proc.poll() is None:proc.kill()
            else:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            proc.wait(timeout=8)
            raise
    suffix='*.nsys-rep' if opt.tool=='nsys' else '*.ncu-rep'
    if not list(out.glob(suffix)):raise ValueError('profiler returned without the requested report')
    if opt.tool=='nsys':
        import sqlite3
        from nsys_phases import analyze
        database=out/'capture.sqlite'
        if not database.is_file():
            subprocess.run([tool,'export','--type=sqlite','--output',str(database),str(next(out.glob('*.nsys-rep')))],timeout=opt.timeout,check=True)
        try:report=analyze(database)
        except (OSError,ValueError,sqlite3.Error) as e:report={'available':False,'reason':str(e)}
        with (out/'phase-summary.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    if opt.tool=='ncu':
        # The report can contain paths/kernel details; local only. Export
        # actual measured fields with units, not inferred DRAM/SM counters.
        ncu_file=next(out.glob('*.ncu-rep'))
        with (out/'kernel-metrics.csv').open('xb') as f:
            subprocess.run([tool,'--import',str(ncu_file),'--page','raw','--csv'],stdout=f,stderr=subprocess.PIPE,timeout=120,check=True)
    metadata={'schema':'hyperstrata.profile.run.v1','diagnostic_only':True,'native':{
        k:build.get(k) for k in ('schema','product_version','hyper_perf_schema','perf400_abi','source_manifest_sha256')},
        'binary_sha256':matrix.ab.sha_file(exe),'prompt_rows_requested':opt.rows,'output_budget_requested':opt.output_tokens,
        'tool':opt.tool,'cpu_phase_instrumentation':bool(opt.nemo_host_profile),'kernel_filter':opt.kernel if opt.tool=='ncu' else None,
        'launch_skip':opt.launch_skip if opt.tool=='ncu' else None,'scope':'One isolated native request; profiled timing never qualifies throughput.'}
    with (out/'profile-meta.json').open('x',encoding='utf-8') as f:json.dump(metadata,f,indent=2,allow_nan=False);f.write('\n')
    print('Saved local '+opt.tool+' trace:',out);return 0
