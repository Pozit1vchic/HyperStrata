"""Owner-authorized offline tuner handoff. No tuning during initialize, snapshot or serve.
The parent keeps a short-lived, authenticated loopback status/cancel service while the
primary server is fully shut down. Matrix still checks the ordinary lock and ports.
"""
from __future__ import annotations
import contextlib, hashlib, hmac, http.server, json, math, os, re, secrets, signal, subprocess, sys, threading
from pathlib import Path
from hyper_cli_state import state_path

MODES={'quick','full','auto'}
ACTIONS={'start','select','reset','cancel'}
def operation(req):
    if not isinstance(req,dict) or req.get('confirm') is not True:raise ValueError('confirmation required')
    op=req.get('action')
    if op=='start' and req.keys()=={'action','confirm','mode','budget'}:
        mode,budget=req['mode'],req['budget']
        if mode not in MODES or type(budget)!=int or not 30<=budget<=86400:raise ValueError('invalid mode/budget')
        return [f'--{mode}','--budget',str(budget)]
    if op=='select' and req.keys()=={'action','confirm','id'} and re.fullmatch(r's-[0-9a-f]{12}',str(req['id'])):
        return ['--select',req['id']]
    if op=='reset' and req.keys()=={'action','confirm'}:return ['--reset']
    if op=='cancel' and req.keys()=={'action','confirm','run_id'} and re.fullmatch(r'[0-9a-f]{32}',str(req['run_id'])):
        return ['--cancel']
    raise ValueError('invalid operation')
def public(state,base=None):
    from hyper_intelligence import load_public
    result=load_public(state)
    if base and result.get('phase')!='idle' and result.get('base_scope')!=hashlib.sha256(os.fsencode(str(Path(base).resolve()))).hexdigest():
        return dict(schema=1,running=False,phase='idle',progress=None,completed=0,total=0,candidates=[],strategies=[],selected=None,
                    message='No retained tuning report for this active configuration.')
    # Whitelist published fields. In particular do not expose config/report paths or env.
    def safe(obj):
        if not isinstance(obj,dict):return {}
        fields=('decode_tps','prefill_tps','ttft_ms','intertoken_p95_ms','native_load_ms','first_request_ttft_ms','context','largest_tested_input','rss_peak_bytes','vram_peak_mib','gpu_util_pct','cpu_used_cores','prefill_h2d_bytes','decode_h2d_bytes','decode_swap_d2h_bytes','expert_hit_including_streamed','draft_acceptance','repeat_spread','repeats')
        return {k:v for k,v in obj.items() if k in fields and type(v) in (float,int,bool) and (type(v)!=float or math.isfinite(v))}
    view={k:v for k,v in result.items() if k in ('schema','phase','running','run_id','completed','total','progress','elapsed_s','selected','updated_at','eta_s') and (v is None or type(v) in (float,int,bool) or (isinstance(v,str) and re.fullmatch(r'[a-zA-Z0-9._:+ -]{1,160}',v)))}
    # Messages from generated tuner state only; no raw native stderr or absolute paths.
    def note(s):
        return s[:320] if isinstance(s,str) and not re.search(r'[/\\]|[A-Za-z]:|://',s) else ''
    view['message']=note(result.get('message'))
    view['baseline']=safe(result.get('baseline'))
    for key in ('candidates','strategies'):
        view[key]=[{**{k:note(item.get(k)) for k in ('id','label','reason','status') if k in item},'metrics':{**safe(item.get('metrics')), 'delta_pct':safe((item.get('metrics') or {}).get('delta_pct'))},'scope':note(item.get('scope')),'scenario':note(item.get('scenario')),'tradeoffs':safe(item.get('tradeoffs'))} for item in (result.get(key) or [])[:64] if isinstance(item,dict)]
        for raw,row in zip((it for it in (result.get(key) or [])[:64] if isinstance(it,dict)),view[key]):
            knob=raw.get('knob');v=raw.get('value')
            if isinstance(knob,str) and re.fullmatch(r'[a-z-]{1,48}',knob):
                if type(v) is int and 0<v<2**31 or (isinstance(v,str) and re.fullmatch(r'[a-z0-9-]{1,64}',v)) or (isinstance(v,list) and len(v)<=16 and all(isinstance(f,str) and re.fullmatch(r'[a-z0-9-]{1,64}',f) for f in v)):
                    row.update(knob=knob,value=v)
    return view
def origin_config(svc):
    if not getattr(svc,'console_tune_origin',False):return None
    from serve.console_api import preset_origin
    source=preset_origin(svc) or {}
    path=source.get('config')
    if path and os.environ.get('HYPERSTRATA_TUNE_REQUEST') and os.environ.get('HYPERSTRATA_TUNE_URL'):return path
def request(svc,req):
    args=operation(req);op=req['action'];state=state_path()
    src=origin_config(svc)
    if not src:raise ValueError('only a locally owned native config can tune')
    if op=='start':
        # Same nonblocking FIFO used for explicit unload and model switches. Check
        # and mark maintenance under it: a racing first request cannot reload weights.
        if not svc.fifo.acquire(blocking=False):raise ValueError('wait for active requests')
        try:
            if svc.loaded():raise ValueError('unload the model explicitly first')
            with svc.status_lock:
                if svc.live_reqs or svc.status.get('busy') or svc.status.get('queued'):raise ValueError('wait for active requests')
            if not origin_config(svc):raise ValueError('model changed')
            target=Path(os.environ['HYPERSTRATA_TUNE_REQUEST'])
            from hyper_cli_state import atomic
            if target.exists():raise ValueError('maintenance already queued')
            svc.console_tune_wait=True
            try:atomic(target,req)
            except BaseException:svc.console_tune_wait=False;raise
        finally:svc.fifo.release()
        return {'accepted':True,'maintenance_url':os.environ['HYPERSTRATA_TUNE_URL']}
    if op=='cancel':
        from hyper_intelligence import cancel_run
        cancel_run(state,expected_run_id=req['run_id'])
    else:
        import argparse,hyper_intelligence
        root=Path(__file__).resolve().parents[1]
        parser=argparse.ArgumentParser();hyper_intelligence.add_parser(parser.add_subparsers(dest='cmd'));ns=parser.parse_args(['tune','--config',str(src),'--exe',os.environ['HYPERSTRATA_TUNE_EXE'],*args])
        if hyper_intelligence.dispatch(ns,root,state) not in (0,None):raise ValueError('not applied')
    return {**public(state,src),'supported':True}
ASSET_DIR=Path(__file__).resolve().parent/'serve'/'maintenance'
ASSETS={'/':(ASSET_DIR/'index.html','text/html; charset=utf-8'),
        '/ui.js':(ASSET_DIR/'ui.js','application/javascript'),
        '/style.css':(ASSET_DIR/'style.css','text/css; charset=utf-8'),
        '/hyperstrata.ico':(ASSET_DIR.parents[2]/'engine/src/hyper/branding/hyperstrata.ico','image/x-icon')}
class Maintenance:
    def __init__(self):
        self.http=None;self.thread=None;self.nonce=secrets.token_urlsafe(32);self.request=None;self.return_url=None
        self.stage='Waiting for the API to stop';self.finished=False;self.cancelled=False;self.lock=threading.Lock();self.run_id=secrets.token_hex(16);self.child_active=False
    def open(self):
        if self.http:return
        m=self
        class H(http.server.BaseHTTPRequestHandler):
            def setup(self):super().setup();self.connection.settimeout(4)
            def log_message(self,*args):pass
            def resp(self,status,data,mime):
                if isinstance(data,dict):data=json.dumps(data,allow_nan=False)
                b=data if isinstance(data,bytes) else data.encode('utf-8');self.send_response(status);self.send_header('Content-Type',mime)
                self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer')
                self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
                self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
            def valid(self,secret=False):
                from serve.console_api import local_request,local_navigation
                allowed=local_request(self) or (not secret and self.command=='GET' and self.path=='/' and local_navigation(self))
                return allowed and (not secret or hmac.compare_digest(self.headers.get('X-HyperStrata-Session','').encode('utf-8'),m.nonce.encode()))
            def do_GET(self):
                if not self.valid(self.path=='/status'):return self.resp(403,'Forbidden','text/plain')
                if self.path in ASSETS:
                    file,mime=ASSETS[self.path]
                    try:
                        with file.open('rb') as f:data=f.read(512*1024+1)
                    except OSError:return self.resp(503,'Local Console files missing.','text/plain')
                    return self.resp(200,data,mime) if len(data)<=512*1024 else self.resp(503,'','text/plain')
                if self.path!='/status':return self.resp(404,'','text/plain')
                return self.resp(200,m.status(),'application/json')
            def do_POST(self):
                if self.path!='/cancel' or not self.valid(True):return self.resp(403,'Forbidden','text/plain')
                try:
                    n=int(self.headers.get('Content-Length','-1'))
                    if self.headers.get('Transfer-Encoding') or not 0<n<=192 or self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError()
                    j=json.loads(self.rfile.read(n));m.cancel(j['id'])
                except (KeyError,ValueError,TypeError,OSError):return self.resp(409,{'error':'stale run'},'application/json')
                return self.resp(200,{'accepted':True},'application/json')
        # Separate bind from the model/API port, so presence of the page cannot bypass
        # the matrix guard for unrelated GPU workers or servers on model ports.
        self.http=http.server.HTTPServer(('127.0.0.1',0),H)
        # Reserve a port, but do not spin a monitor thread during normal inference.
    def arm(self,tmp,src,env,exe):
        self.open();self.path=tmp/'tune-request.json';self.src=Path(src);self.exe=exe
        env.update(HYPERSTRATA_TUNE_REQUEST=str(self.path),HYPERSTRATA_TUNE_EXE=str(exe),HYPERSTRATA_TUNE_URL=f'http://127.0.0.1:{self.http.server_port}/#{self.nonce}')
    def queued(self):
        ready=self.path.is_file()
        if ready:
            with self.lock:
                if self.thread is None:
                    self.thread=threading.Thread(target=self.http.serve_forever,name='hyper-local-maintenance',daemon=True);self.thread.start()
        return ready
    def take(self,port):
        if not self.queued():return False
        from hyper_cli_state import _json
        req=_json(self.path);self.args=operation(req);self.return_url=f'http://127.0.0.1:{port}/';self.request=req
        return True
    def status(self):
        with self.lock:
            data={};running=self.stage=='Measuring on this machine' and not self.finished
            if running or self.finished:
                with contextlib.suppress(ValueError,OSError,RuntimeError,TypeError):
                    state=public(state_path())
                    if state.get('run_id')==self.run_id:
                        self.child_active=bool(state.get('running'));data=state
            return {**data,'stage':self.stage,'finished':self.finished,'return_url':self.return_url if self.finished else None,'can_cancel':running and self.child_active}
    def cancel(self,run):
        with self.lock:
            if self.finished or not self.child_active or self.run_id!=run:raise ValueError('not this run')
            from hyper_intelligence import cancel_run
            cancel_run(state_path(),expected_run_id=run)
    def execute(self,root):
        from serve.winjob import start_contained
        self.stage='Measuring on this machine'
        kw={'cwd':root,'stdin':subprocess.DEVNULL,'env':dict(os.environ,HYPERSTRATA_TUNE_RUN_ID=self.run_id),'start_new_session':os.name!='nt'}
        proc=start_contained([sys.executable,str(root/'hyperstrata.py'),'tune','--config',str(self.src),'--exe',str(self.exe),*self.args],require_job=os.name=='nt',**kw)
        try:rc=proc.wait()
        finally:
            if proc.poll() is None:
                from serve import winjob
                if os.name=='nt':
                    if not winjob.terminate():proc.terminate()
                else:
                    with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=10)
        self.stage={0:'Measurement finished',130:'Measurement cancelled'}.get(rc,'Measurement failed or was blocked')
        self.finished=True
    def close(self):
        if self.http:
            if self.thread:self.http.shutdown();self.thread.join(timeout=5)
            self.http.server_close();self.http=None
