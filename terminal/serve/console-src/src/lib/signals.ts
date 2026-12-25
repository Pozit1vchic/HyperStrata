import {derived,writable,get} from 'svelte/store';
import {connection,snapshot} from './state';
import {json,hdr} from './api';
import {obj,str,errorText,type Obj} from './types';
export type Mark='idle'|'waiting'|'loading'|'prefill'|'decode'|'reasoning'|'tuning'|'ready'|'error'|'unloaded'|'offline';
export const tuning=writable<Obj>({}),tuneError=writable('');
let timer:ReturnType<typeof setTimeout>, ac:AbortController|null=null,users=0,epoch=0;
function plan(ms:number){clearTimeout(timer);if(users&& !document.hidden)timer=setTimeout(()=>void refreshTune(),ms)}
export async function refreshTune(){if(!users||document.hidden||get(connection).state!=='online'){plan(3000);return}
 if(ac)return; const c=ac=new AbortController(),life=epoch,timeout=setTimeout(()=>c.abort(),5000);
 try{const x=obj(await json('/console/api/v1/tune',undefined,c.signal));if(life===epoch){tuning.set(x);tuneError.set('')}}catch(e){if(life===epoch){tuning.set({});tuneError.set(errorText(e))}}finally{clearTimeout(timeout);if(ac===c)ac=null;if(life===epoch)plan(get(tuning).running?1600:13000)}}
export function monitorTune(){users++;const visible=()=>{clearTimeout(timer);if(document.hidden){ac?.abort();return}void refreshTune()};let key='';const unsub=derived([connection,snapshot],([$c,$s])=>$c.state+'|'+str(obj($s.status).model)).subscribe(next=>{if(key===next)return;key=next;epoch++;ac?.abort();ac=null;tuning.set({});tuneError.set('');if(!document.hidden)plan(50)});document.addEventListener('visibilitychange',visible);return()=>{users--;unsub();document.removeEventListener('visibilitychange',visible);if(!users){epoch++;clearTimeout(timer);ac?.abort();ac=null}}}
export async function tuneAction(payload:Obj){const headers=hdr(true);headers.set('X-HyperStrata-Action','tune');const r=await fetch('/console/api/v1/tune',{method:'POST',headers,body:JSON.stringify({...payload,confirm:true}),credentials:'same-origin',redirect:'error',cache:'no-store'});if(!r.ok){let detail=r.statusText;try{const b=obj(await r.json());detail=str(obj(b.error).message)||str(b.message)||detail}catch{}throw Error(r.status+' '+detail)}const x=obj(await r.json());if(payload.action==='start'&&x.accepted===true&&typeof x.maintenance_url==='string'){const u=new URL(x.maintenance_url);if(u.protocol!=='http:'||u.hostname!=='127.0.0.1'||!u.port||u.username||u.password||u.pathname!=='/'||u.search||!u.hash)throw Error('Invalid local handoff URL');location.assign(u.href);return}await refreshTune()}
export const modelAction=writable<'loading'|'error'|null>(null);
let previous='';let successUntil=0;
export const markState=derived([snapshot,connection,tuning,modelAction],([$s,$c,$tu,$a],set)=>{
 const s=obj($s.status),p=str(s.phase).toLowerCase(),state=str(s.state);
 let result:Mark=$c.state==='offline'||$c.state==='auth'?'offline':$c.state!=='online'?'waiting':($tu.running===true?'tuning':state==='error'||$a==='error'?'error':state==='loading'||$a==='loading'?'loading':state==='generating'&&/reason|think/.test(p)?'reasoning':state==='generating'?'decode':state==='reading'?'prefill':s.loaded===false?'unloaded':state==='idle'?'idle':'waiting');
 const id=str(s.model);
 if(result==='idle'&&['loading','unloaded'].includes(previous))successUntil=Date.now()+650;
 if(result!=='idle')successUntil=0;
 previous=result;
 if(result==='idle'&&id&&Date.now()<successUntil){set('ready');const timer=setTimeout(()=>set('idle'),successUntil-Date.now());return()=>clearTimeout(timer)}set(result);
},'waiting' as Mark);
