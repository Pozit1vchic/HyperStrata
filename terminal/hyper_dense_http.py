"""Loopback-only text-completion service for the native CPU reference worker.

Metadata readiness is NOT model readiness: mapped weights/KV last for one
request. Never silently reroute to CUDA/cloud/chat. No framework dependencies.
"""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import select
import socket
import threading
import sys
import time

HTML='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HyperStrata · CPU Completion</title><link rel="stylesheet" href="/style.css"><main><header>HYPERSTRATA <span>CPU / LOCAL</span></header>
<h1>Продолжение текста</h1><p id="model"></p><p>Только текст, жадный выбор следующего токена. Веса открываются на один запрос. Чат-шаблон, инструменты, изображения и CUDA здесь не используются.</p>
<form><label>Начало текста<textarea id="prompt" rows="7" required maxlength="65536" placeholder="Напиши начало фразы…"></textarea></label>
<div><label>Новых токенов <input id="count" type="number" min="1" max="1024" value="64" required></label> <label>Локальный API-ключ, если задан <input id="key" type="password" maxlength="4096" autocomplete="off"></label></div>
<button id="go">Продолжить</button> <button type="button" id="cancel" disabled>Отменить</button></form>
<p id="status" role="status"></p><pre id="result"></pre><small>Остановить сервер: <code id="stop"></code></small></main><script src="/app.js" defer></script></html>'''
CSS='''*{box-sizing:border-box}body{margin:0;background:#111018;color:#f5eef2;font:16px/1.5 system-ui,sans-serif}main{max-width:48rem;margin:auto;padding:2rem 1.25rem}header{font-weight:800;letter-spacing:.13em;color:#ff5878}span,small,p{color:#c1b6c4}span{font-size:.7rem;margin-left:.5rem}textarea,input,button{font:inherit;border:1px solid #625663;border-radius:.45rem;background:#231f29;color:inherit;padding:.45rem .7rem}label{display:block;margin:1rem 0}textarea{display:block;width:100%;margin-top:.4rem}button{cursor:pointer;background:#8c2846}button:disabled{opacity:.55}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#1a1720;padding:1rem;border-radius:.5rem}'''
JS='''const el=id=>document.getElementById(id);let m='',ctrl;
fetch('/health',{redirect:'error'}).then(r=>r.json()).then(v=>{m=v.model;el('model').textContent=m;el('stop').textContent='hyperstrata stop --port '+location.port}).catch(()=>el('status').textContent='Сервер недоступен');
el('cancel').onclick=()=>ctrl?.abort();
document.querySelector('form').onsubmit=async e=>{e.preventDefault();if(ctrl)return;ctrl=new AbortController();el('go').disabled=true;el('cancel').disabled=false;el('status').textContent='Загрузка модели и генерация…';el('result').textContent='';
try{const headers={'Content-Type':'application/json'};if(el('key').value)headers.Authorization='Bearer '+el('key').value;
const r=await fetch('/v1/completions',{method:'POST',headers,body:JSON.stringify({model:m,prompt:el('prompt').value,max_tokens:Number(el('count').value),temperature:0}),signal:ctrl.signal,redirect:'error'});const x=await r.json();if(!r.ok)throw Error(x.error?.message||('HTTP '+r.status));el('result').textContent=x.choices[0].text;el('status').textContent=x.usage.completion_tokens+' токенов · '+x.choices[0].finish_reason;
}catch(e){el('status').textContent=e.name==='AbortError'?'Запрос отменён':e.message}finally{ctrl=null;el('go').disabled=false;el('cancel').disabled=true}};
'''
ASSETS={'/':('text/html',HTML),'/app.js':('text/javascript',JS),'/style.css':('text/css',CSS)}

class _Owner:
    """control_record closes only the owner stream; no PID lookup or taskkill."""
    def __init__(self,event):self.stdin=self;self.event=event
    def close(self):self.event.set()

def serve_dense(model,*,model_id,port=8080,context=None,tokenizer_path=None,open_console=False,console=True):
    from hyper_cli_state import state_path,control_record,open_console as browse
    from hyper_dense_client import generate_dense, dense_executable
    model=Path(os.path.abspath(os.fspath(model)))  # retain HF snapshot filenames for shard discovery
    if not model.is_file():raise ValueError("Selected weights are not a local file.")
    dense_executable()  # static receipt check before advertising a listener
    if type(port)is not int or not 0<=port<=65535:raise ValueError('port must be 0..65535')
    if context is not None and not 1<=context<=1<<20:raise ValueError('invalid native reference context')
    # Never borrow an OpenAI/Anthropic cloud credential. Honor both documented names.
    from serve.server_parts.http_api import api_key_of, explicit_no_key, key_matches
    configured = 'HYPERSTRATA_API_KEY' if 'HYPERSTRATA_API_KEY' in os.environ else 'STRATA_API_KEY'
    raw = os.environ.get(configured)
    if raw is not None and not raw.strip():
        raise ValueError(f'{configured} is set but empty. Set the local key or remove the variable.')
    keys = api_key_of(None if explicit_no_key(raw) else raw)
    finished=threading.Event()
    work=threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version='HyperStrata';sys_version='';timeout=15
        def log_message(self,*args):pass # no prompt, local secret, or URL query logs
        def reply(self,code,value,mime='application/json'):
            body=(json.dumps(value,ensure_ascii=False,allow_nan=False).encode() if mime=='application/json' else value.encode())
            self.send_response(code)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'; object-src 'none'")
            self.send_header('Connection','close');self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError,TimeoutError):pass
        def error(self,code,msg):self.reply(code,dict(error=dict(message=msg)))
        def local(self):
            from serve.console_api import local_request
            if local_request(self):return True
            self.error(403,'Same-origin loopback access only.');return False
        def auth(self):
            if not keys:return True
            hdr=self.headers.get('Authorization','')
            value=hdr[7:].strip() if hdr.lower().startswith('bearer ') else self.headers.get('x-api-key','')
            if key_matches(value,keys):return True
            self.error(401,'Supply the local HyperStrata API key.');return False
        def do_GET(self):
            if not self.local():return
            path=self.path.partition('?')[0]
            if path=='/console/api/v1/tune' and console:
                if not self.auth():return
                self.reply(200,dict(schema=1,supported=False,running=False,phase='unavailable',message='This is the native CPU completion backend, not a CUDA tuning target.'));return
            if path in ASSETS and console:
                mime,value=ASSETS[path];self.reply(200,value,mime);return
            if path=='/health':
                self.reply(200,dict(product='HyperStrata',status='ok',model=model_id,api_key=bool(keys),
                                    backend='dense-cpu-reference',listener_ready=True,model_resident=False,model_lifetime='per_request',in_flight=work.locked()))
                return
            if not self.auth():return
            if path=='/v1/models':
                self.reply(200,{'object':'list','data':[{'id':model_id,'object':'model','owned_by':'local','supports_tools':False}]})
            elif path=='/v1/status':
                self.reply(200,dict(product='HyperStrata',model=model_id,backend='dense-cpu-reference',dialects=['/v1/completions'],
                                    model_lifetime='per_request',context_cap=context,streaming=False,greedy_only=True))
            else:self.error(404,'Native dense CPU reference: use POST /v1/completions, not chat/messages/responses.')
        def do_POST(self):
            if not self.local() or not self.auth():return
            if self.path.partition('?')[0]!='/v1/completions':
                self.error(404,'This backend supports only POST /v1/completions.');return
            if self.headers.get_content_type()!='application/json':
                self.error(415,'Send application/json.');return
            sizes=self.headers.get_all('Content-Length') or []
            if self.headers.get('Transfer-Encoding') or len(sizes)!=1 or not sizes[0].isascii() or not sizes[0].isdigit() or len(sizes[0])>7:
                self.error(400,'Use a single Content-Length, without chunked transfer.');return
            size=int(sizes[0])
            if not 0<size<=256*1024:self.error(413,'Request must fit in 256 KiB.');return
            try:
                raw=self.rfile.read(size)
                if len(raw)!=size:raise ValueError
                doc=json.loads(raw)
                if not isinstance(doc,dict):raise ValueError
                if set(doc)-{'model','prompt','max_tokens','temperature','stream','n'}:raise ValueError
                prompt=doc['prompt'];limit=doc.get('max_tokens',64);temp=doc.get('temperature',0)
                if doc.get('model',model_id)!=model_id or type(prompt)!=str or len(prompt.encode('utf-8'))>256*1024:raise ValueError
                if type(limit)!=int or not 1<=limit<=1024 or doc.get('stream',False) is not False:raise ValueError
                if type(doc.get('n',1))!=int or doc.get('n',1)!=1 or type(temp) not in (int,float) or temp!=0:raise ValueError
            except (KeyError,ValueError,TypeError,RecursionError,OSError):
                self.error(400,'Expected matching model, one UTF-8 prompt, max_tokens 1..1024, greedy temperature=0, no streaming or other sampling options.');return
            if not work.acquire(blocking=False):self.error(429,'One CPU completion is already running.');return
            if finished.is_set():
                work.release();self.error(503,'The owner stopped this server.');return
            cancel=threading.Event();done=threading.Event()
            def watch():
                # Cancel when the owner stops, request expires or HTTP peer
                # disconnects. The generator owns and reaps its child.
                deadline=time.monotonic()+900
                while not done.wait(.25):
                    if finished.is_set() or time.monotonic()>deadline:cancel.set();return
                    try:
                        rd,_,_=select.select([self.connection],[],[],0)
                        if rd and not self.connection.recv(1,socket.MSG_PEEK):cancel.set();return
                    except OSError:cancel.set();return
            thread=threading.Thread(target=watch,daemon=True);thread.start()
            try:
                it=generate_dense(model,prompt,context=context,max_tokens=limit,tokenizer_path=tokenizer_path,cancel=cancel)
                pieces=[];chars=0
                try:
                    while True:
                        try:value=next(it)
                        except StopIteration as ex:
                            info=ex.value;break
                        pieces.append(value);chars+=len(value)
                        if chars>2*1024*1024:raise ValueError('Completion exceeds the text response limit.')
                finally:it.close()
                if cancel.is_set():self.error(503,'Completion cancelled or timed out.');return
                if not isinstance(info,dict) or info.get('finish_reason') not in ('length','stop'):
                    raise RuntimeError('No valid terminal completion record.')
                pt,ct=info['prompt_tokens'],info['completion_tokens']
                self.reply(200,dict(id='cmpl-'+secrets.token_hex(12),object='text_completion',created=int(time.time()),model=model_id,
                                    choices=[dict(index=0,text=''.join(pieces),finish_reason=info['finish_reason'],logprobs=None)],
                                    usage=dict(prompt_tokens=pt,completion_tokens=ct,total_tokens=pt+ct)))
            except (ValueError,RuntimeError,OSError,KeyError,OverflowError,ImportError) as e:
                # The local operator can see detailed loader errors in the server terminal.
                print('HyperStrata dense completion: '+str(e)[:600],file=sys.stderr,flush=True)
                self.error(422 if isinstance(e,ValueError) else 503,'CPU worker rejected or failed this request. Check model layout, tokenizer, context and the local server log.')
            finally:done.set();thread.join(timeout=1);work.release()

    class LimitedServer(ThreadingHTTPServer):
        allow_reuse_address = os.name != 'nt'
        def server_bind(self):
            if os.name=='nt' and hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            super().server_bind()
        # Bound idle connections even on loopback; a stalled HTTP client
        # should not spawn unbounded threads while the CPU worker is busy.
        def __init__(self,*args):
            self.slots=threading.BoundedSemaphore(12)
            super().__init__(*args)
        def process_request(self,request,address):
            if not self.slots.acquire(False):
                self.shutdown_request(request);return
            try:super().process_request(request,address)
            except BaseException:self.slots.release();raise
        def process_request_thread(self,request,address):
            try:super().process_request_thread(request,address)
            finally:self.slots.release()

    with LimitedServer(('127.0.0.1',port),Handler) as server:
        server.timeout=.25
        actual=server.server_address[1]
        with control_record(state_path(),actual,model_id,_Owner(finished),console=console):
            try:
                print(f'HyperStrata CPU text endpoint http://127.0.0.1:{actual} (weights open on each request; no CUDA/chat API)',flush=True)
                if open_console and console:browse(actual)
                while not finished.is_set():server.handle_request()
            except KeyboardInterrupt:pass
            finally:
                finished.set()
                with work:pass  # No next run before the active child is reaped.
    return 0
