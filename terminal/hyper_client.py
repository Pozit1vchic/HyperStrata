"""Per-invocation local coding-client integration. No package installation,
cloud credential reuse, global settings rewrite, or inference probe.
"""
from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

LOCAL_KEY='HYPERSTRATA_API_KEY'
PLACEHOLDER='hyperstrata-local'  # not a secret, only for a server with no API key
CLIENTS=('codex','claude-code','claude','openai','opencode','cline')
RUN_CLIENTS=('codex','claude-code','claude')


def _model_id(value):
    if not isinstance(value,str) or not value.strip() or len(value)>512 or any(ord(c)<32 or ord(c)==127 or 0xD800<=ord(c)<=0xDFFF for c in value):
        raise ValueError('invalid or missing local model ID')
    return value


def _get(port,path,key=None):
    # Direct numeric loopback socket. No proxy lookup, redirect, remote URL,
    # error-body echo or API key in arguments/logs.
    conn=HTTPConnection('127.0.0.1',port,timeout=8)
    headers={'Accept':'application/json','Connection':'close'}
    if key is not None:headers['Authorization']='Bearer '+key
    try:
        conn.request('GET',path,headers=headers)
        response=conn.getresponse()
        if response.status==401:
            raise ValueError('The local API requires its own key. Set HYPERSTRATA_API_KEY (or STRATA_API_KEY) in this terminal; never use a cloud provider key.')
        if response.status!=200:
            raise ValueError(f'Local HyperStrata metadata request {path} returned HTTP {response.status}; no client launched.')
        raw=response.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise ValueError('local metadata exceeds size budget')
        value=json.loads(raw)
        if not isinstance(value,dict):raise ValueError('local metadata is not a JSON object')
        return value
    except (OSError,HTTPException,UnicodeError,json.JSONDecodeError) as e:
        raise ValueError(f'No valid HyperStrata server metadata at http://127.0.0.1:{port}{path}. Start serve first.') from e
    finally:
        conn.close()


def _local_secret(required):
    if not required:return PLACEHOLDER
    key=os.environ.get(LOCAL_KEY) or os.environ.get('STRATA_API_KEY')
    if not key or key.strip().lower()=='none':raise ValueError('Set HYPERSTRATA_API_KEY to one local API key before connecting.')
    key=key.strip()
    if not key or len(key)>4096 or ',' in key or any(not 33<=ord(c)<=126 for c in key):
        raise ValueError('Use one printable ASCII local API key, without commas or whitespace.')
    return key


@dataclass(frozen=True)
class Target:
    port:int
    model:str
    context:int
    output:int
    compact_at:int
    vision:bool
    authenticated:bool|None
    verified:bool
    tools:bool|None=None

    @property
    def root(self):return f'http://127.0.0.1:{self.port}'
    @property
    def base(self):return self.root+'/v1'


def _limits(ctx,output):
    if type(ctx) is not int or not 128<=ctx<=2**31-1:raise ValueError('expected a valid model context; do not guess an unsupported window')
    output=output if output is not None else min(max(4096,ctx//8),ctx//4)
    if type(output) is not int or output<1 or output>=ctx:raise ValueError('--output-cap must fit inside the actual model context')
    # Reserve room for summary/next reply and client-side estimates. This is
    # a client compaction preference; it never alters native max_context.
    cap=max(1,int((ctx-output)*0.72))
    return output,cap


def target(a):
    port=a.port
    if not 1<=port<=65535:raise ValueError('port must be 1..65535')
    if getattr(a,'offline_config',False):
        if not a.model or a.context is None:raise ValueError('--offline-config needs explicit --model and --context')
        model=_model_id(a.model);output,compact=_limits(a.context,a.output_cap)
        return Target(port,model,a.context,output,compact,bool(a.vision),None,False),None
    # /health is the existing unauthenticated, minimal product marker. Send
    # no local key to an arbitrary service on a mistaken port.
    health=_get(port,'/health')
    if health.get('product')!='HyperStrata' or health.get('status')!='ok' or type(health.get('api_key')) is not bool:
        raise ValueError('The selected loopback port does not report a HyperStrata API; no credentials sent.')
    auth=health['api_key'];key=_local_secret(auth)
    status=_get(port,'/v1/status',key if auth else None)
    data=_get(port,'/v1/models',key if auth else None).get('data')
    if status.get('product')!='HyperStrata' or status.get('model')!=health.get('model') or not isinstance(data,list):
        raise ValueError('HyperStrata model changed during metadata read; retry.')
    required={'codex':'/v1/responses','claude':'/v1/messages','claude-code':'/v1/messages'}.get(a.harness,'/v1/chat/completions')
    if not isinstance(status.get('dialects'),list) or required not in status['dialects']:raise ValueError(f'The local server does not advertise {required}.')
    model=_model_id(a.model or status.get('model'))
    row=next((x for x in data if isinstance(x,dict) and x.get('id')==model),None)
    if row is None or row.get('alias_of',row.get('id'))!=status.get('model'):
        raise ValueError('Selected model is not the active served text model or its alias; switch in HyperStrata first.')
    arch=row.get('architecture') or {}
    if not isinstance(arch,dict) or not isinstance(arch.get('output_modalities'),list) or 'text' not in arch['output_modalities']:raise ValueError('selected model is not a text/chat model')
    ctx=row.get('max_context_length') or row.get('context_length')
    if ctx!=health.get('max_context') or ctx!=status.get('cache_max_tokens'):
        raise ValueError('model context metadata disagrees across local endpoints; retry after startup')
    output,compact=_limits(ctx,a.output_cap)
    if getattr(a,'context',None) is not None and a.context!=ctx:raise ValueError('--context cannot override the actual served window')
    vision=isinstance(arch.get('input_modalities'),list) and 'image' in arch['input_modalities']
    tool_caps=row.get('supports_tools')
    return Target(port,model,ctx,output,compact,vision,auth,True,
                  tool_caps if type(tool_caps) is bool else None),key


def _toml(v):
    # JSON basic strings are valid TOML basic strings for these validated IDs;
    # use real Unicode instead of JSON surrogate escapes.
    return json.dumps(v,ensure_ascii=False,separators=(',',':'))


def codex_values(t):
    return {
        'model':t.model,'model_provider':'hyperstrata_local','model_context_window':t.context,
        'model_auto_compact_token_limit':t.compact_at,'model_reasoning_summary':'none',
        'check_for_update_on_startup':False,'web_search':'disabled',
        'analytics.enabled':False,'feedback.enabled':False,'cli_auth_credentials_store':'ephemeral',
        'shell_environment_policy.exclude':[LOCAL_KEY,'STRATA_API_KEY','OPENAI_API_KEY','ANTHROPIC_AUTH_TOKEN','ANTHROPIC_API_KEY'],
        'model_providers.hyperstrata_local.name':'HyperStrata (local)',
        'model_providers.hyperstrata_local.base_url':t.base,
        'model_providers.hyperstrata_local.wire_api':'responses',
        'model_providers.hyperstrata_local.env_key':LOCAL_KEY,
        'model_providers.hyperstrata_local.requires_openai_auth':False,
        'model_providers.hyperstrata_local.supports_websockets':False,
        'model_providers.hyperstrata_local.stream_idle_timeout_ms':600000,
        'model_providers.hyperstrata_local.capabilities.remote_compaction':'unsupported',
    }


def codex_text(t):
    return '\n'.join(f'{k} = {_toml(v)}' for k,v in codex_values(t).items())+'\n'


def claude_env(t):
    env={
        'ANTHROPIC_BASE_URL':t.root,'ANTHROPIC_MODEL':t.model,'ANTHROPIC_DEFAULT_OPUS_MODEL':t.model,
        'ANTHROPIC_DEFAULT_SONNET_MODEL':t.model,'ANTHROPIC_DEFAULT_HAIKU_MODEL':t.model,
        'ANTHROPIC_SMALL_FAST_MODEL':t.model,'CLAUDE_CODE_SUBAGENT_MODEL':t.model,
        'CLAUDE_CODE_MAX_CONTEXT_TOKENS':str(t.context),'CLAUDE_CODE_MAX_OUTPUT_TOKENS':str(t.output),
        'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC':'1','DISABLE_TELEMETRY':'1','DISABLE_AUTOUPDATER':'1',
        'CLAUDE_CODE_DISABLE_AUTO_MEMORY':'1',
    }
    if t.context<=40960:env['CLAUDE_CODE_SIMPLE']='1'
    return env


def opencode_config(t):
    return {'$schema':'https://opencode.ai/config.json','model':f'hyperstrata/{t.model}',
            'share':'disabled','providers':{'hyperstrata':{'package':'@opencode/ai/providers/openai-compatible',
             'name':'HyperStrata (local)','env':[LOCAL_KEY],'settings':{'baseURL':t.base},
             'models':{t.model:{'name':t.model,'type':'chat','capabilities':{'tools':t.tools is True,
              'input':['text','image'] if t.vision else ['text'],'output':['text']},
              'limit':{'context':t.context,'input':t.context-t.output,'output':t.output}}}}}}


def export_payload(t,harness):
    # No actual secret, not even a prefix, in exports. Environment variables
    # are references or explicit placeholders; these files never send a cloud key.
    if harness=='codex':return codex_text(t)
    if harness in ('claude','claude-code'):
        # Anthropic env interpolation is not universally supported. This JSON
        # is a no-secret reference for a shell/IDE, not a settings.json that
        # silently replaces a real credential by a literal variable name.
        spec={'env':claude_env(t),'token_from_environment':LOCAL_KEY,
              'token_target_environment':'ANTHROPIC_AUTH_TOKEN','note':'Resolve the local key in the parent shell; or use hyperstrata client claude-code.'}
    elif harness=='opencode':spec=opencode_config(t)
    elif harness=='cline':
        # Human-readable Cline settings; not a file to install as a VS Code preference.
        spec={'provider':'openai-compatible','base_url':t.base,'model':t.model,'api_key_env':LOCAL_KEY,
              'context_window':t.context,'max_output_tokens':t.output,'supports_images':t.vision,
              'supports_tools':t.tools,'verified_server':t.verified,
              'settings_panel':{'API Provider':'OpenAI Compatible','Base URL':t.base,'Model ID':t.model,
                  'Context Window':t.context,'Max Output Tokens':t.output,'Image Support':t.vision},
              'note':'Copy these fields into Cline. Supply your local key separately. This is not a settings.json import.'}
    else:
        spec={'provider':'openai-compatible','base_url':t.base,'model':t.model,'api_key_env':LOCAL_KEY,
              'context_window':t.context,'max_output_tokens':t.output,'supports_images':t.vision,
              'endpoints':{'chat':t.base+'/chat/completions','responses':t.base+'/responses','models':t.base+'/models'},
              'note':'Use the local API key or hyperstrata-local for a server without a key. This is a settings reference, not a cloud token.'}
    return json.dumps(spec,ensure_ascii=False,indent=2)+'\n'


def export(a):
    t,_=target(a)
    content=export_payload(t,a.harness)
    if a.output:
        path=Path(a.output).expanduser().resolve()
        if not path.parent.is_dir():raise ValueError('export parent directory must exist')
        with path.open('x',encoding='utf-8',newline='\n') as f:f.write(content)
        print(path)
    else:sys.stdout.write(content)
    print(('Verified local API metadata.' if t.verified else 'Offline config: model/context unverified.')+
          ' No key exported. No global client settings modified.',file=sys.stderr)
    return 0


def _client_command(name,explicit=None):
    app='codex' if name=='codex' else 'claude'
    p=Path(explicit).expanduser() if explicit else Path(shutil.which(app) or '')
    if not p.is_file():raise ValueError(f'{app} is not installed/on PATH. Install it yourself or supply --client-exe; nothing was downloaded.')
    p=p.resolve()
    if os.name=='nt':
        if p.suffix.lower()=='.exe':return [str(p)]
        # npm .cmd shims require cmd metacharacter quoting. Execute the actual
        # known JS entry with Node instead; no shell and no injected command.
        if not explicit and p.suffix.lower()=='.cmd':
            entry=p.parent/'node_modules'/('@openai/codex/bin/codex.js' if app=='codex' else '@anthropic-ai/claude-code/cli.js')
            node=p.parent/'node.exe'
            if not node.is_file():node=Path(shutil.which('node.exe') or '')
            if entry.is_file() and node.is_file():return [str(node.resolve()),str(entry.resolve())]
        raise ValueError('Supply the real installed client .exe; arbitrary Windows .cmd/.bat/.ps1 launchers are not executed.')
    if not os.access(p,os.X_OK):raise ValueError('client executable is not executable')
    return [str(p)]


def _isolated_env():
    env=dict(os.environ)
    # Do not let a local provider inherit cloud API credentials/mode/routing,
    # custom telemetry destinations or proxy auth. This is the child only.
    exact={'HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','OPENAI_API_KEY','OPENAI_ACCESS_TOKEN','OPENAI_ORG_ID',
           'OPENAI_PROJECT_ID','OPENAI_BASE_URL','OPENAI_API_BASE','CHATGPT_ACCESS_TOKEN','CODEX_HOME','CLAUDE_CONFIG_DIR',
           'CLAUDE_CODE_OAUTH_TOKEN','HYPERSTRATA_API_KEY','STRATA_API_KEY','STRATA_TELEMETRY_KEY','STRATA_OWNER_ATTEST_KEY'}
    for key in list(env):
        k=key.upper()
        if k in exact or k.startswith(('ANTHROPIC_','CLAUDE_CODE_USE_','CLAUDE_CODE_OAUTH_','OTEL_')):
            env.pop(key,None)
    env['NO_PROXY']='127.0.0.1,localhost,::1'
    return env


def _forward(name,args):
    # Do not let forwarded flags change provider, credential, model or global
    # config directory. User task args, prompts and normal tool/approval flags
    # are still passed as an argv list, with no shell interpolation.
    args=list(args or [])
    if args and args[0]=='--':args=args[1:]
    banned=({'--config','--model','--profile','--oss','--local-provider','--remote','--remote-auth-token',
             '--model-provider','--enable','--disable','-c','-m','-p'} if name=='codex' else
            {'--settings','--setting-sources','--model','--fallback-model','--agent','--agents','--mcp-config',
             '--remote','--remote-control','--teleport','--environment','--plugin-dir','--betas'})
    for arg in args:
        if not isinstance(arg,str) or '\x00' in arg:raise ValueError('invalid forwarded client argument')
        if arg=='--':break  # remaining positionals cannot override routing flags
        flag=arg.split('=',1)[0]
        if flag in banned or (name=='codex' and len(arg)>2 and arg[:2] in ('-c','-m','-p') and not arg.startswith('--')):
            raise ValueError(f'{flag} would override the selected local client profile; choose --model/--port on HyperStrata instead')
    # These are coding invocations, not a launcher for cloud auth, app server,
    # install, update or background login paths. Codex exec is supported.
    if args and args[0] in ('login','logout','auth','app-server','mcp','mcp-server','cloud','update','install','resume','fork'):
        raise ValueError('this isolated launcher starts a fresh local coding session, not account management or a saved session')
    return args


def run(a,forwarded):
    name='codex' if a.harness=='codex' else 'claude-code'
    exe=_client_command(name,a.client_exe)
    args=_forward(name,forwarded)
    t,key=target(a)
    if not t.verified:raise ValueError('client launch requires verified live API metadata')
    if t.tools is False:raise ValueError('Active model template does not advertise complete tool calls. Choose a tool-capable template/model before launching a coding agent, or use ordinary chat.')
    if t.tools is None:print('The server did not report template tool capability; tool calls are unverified.',file=sys.stderr)
    if t.context<8192:raise ValueError('coding clients need more context; choose a served model with at least 8192 tokens')
    cwd=Path(a.cwd or Path.cwd()).expanduser().resolve()
    if not cwd.is_dir():raise ValueError('client working directory does not exist')
    from hyper_owned_state import private_dir
    with tempfile.TemporaryDirectory(prefix='hyperstrata-client-') as name_dir:
        home=private_dir(Path(name_dir));env=_isolated_env()
        if name=='codex':
            env['CODEX_HOME']=str(home)
            env[LOCAL_KEY]=key
            # Both an isolated config file and highest-precedence per-command
            # -c overrides; project config cannot silently select a cloud model.
            (home/'config.toml').write_text(codex_text(t),encoding='utf-8')
            opts=[]
            for k,v in codex_values(t).items():opts+=['-c',f'{k}={_toml(v)}']
            command=[*exe,*opts,*args]
        else:
            env.update(claude_env(t),CLAUDE_CONFIG_DIR=str(home),ANTHROPIC_AUTH_TOKEN=key)
            command=[*exe,'--setting-sources','user','--model',t.model,*args]
        print(f'{name} → {t.root}, model={t.model}, context={t.context}. Temporary isolated client home; no cloud inference credentials supplied or global config changes.',file=sys.stderr,flush=True)
        # Keep the caller's terminal/stdio and approval/sandbox defaults. A
        # client failure is a failure, never an automatic cloud fallback.
        return subprocess.call(command,cwd=cwd,env=env,shell=False)
