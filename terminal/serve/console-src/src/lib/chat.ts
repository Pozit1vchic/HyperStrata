import {get,writable} from 'svelte/store';
import {read,write} from './db';
import {request,sse} from './api';
import {arr,obj,str,num,uuid,errorText,type Obj} from './types';
export interface Attachment{name:string;url?:string;text?:string}
export interface Message{id:string;role:'user'|'assistant';content:string;reasoning?:string;attachments?:Attachment[];tools?:Obj[];timings?:Obj;usage?:Obj;elapsed?:number;partial?:boolean;model?:string;error?:string;phase?:'waiting'|'reasoning'|'decode';deliveryMs?:number;firstDeltaMs?:number;strategy?:string;requestId?:string;multi?:boolean}
export interface Conversation{id:string;title:string;updated:number;system:string;messages:Message[];parent?:string;settings?:Record<string,string>}
export const chats=writable<Conversation[]>([]),active=writable(''),generating=writable('');
let ready=false;let ac:AbortController|null=null;let saveTimer:ReturnType<typeof setTimeout>|null=null;
export async function initChats(){if(ready)return;ready=true;const original=await read<Conversation[]>('chats',[]);const rows=Array.isArray(original)?original.filter(x=>x&&typeof x.id==='string'&&Array.isArray(x.messages)).slice(0,40):[];const current=get(chats);const merged=[...current,...rows.filter(r=>!current.some(c=>c.id===r.id))].slice(0,40);chats.set(merged);if(!get(active))active.set(merged[0]?.id??'');}
function save(){if(saveTimer)clearTimeout(saveTimer);saveTimer=setTimeout(()=>{void write('chats',get(chats));},200)}
function put(c:Conversation,persist=true){if(!persist){chats.update(rows=>rows.map(x=>x.id===c.id?c:x));return;}chats.update(rows=>{const next=[c,...rows.filter(x=>x.id!==c.id)].slice(0,40);let bytes=0;return next.filter(x=>{bytes+=JSON.stringify(x).length*2;return bytes<=24*1024*1024||x.id===c.id;});});save();}
export function createChat(parent?:Conversation,messages:Message[]=[]){const c:Conversation={id:uuid(),title:messages.find(m=>m.role==='user')?.content.slice(0,64)||'',updated:Date.now(),system:parent?.system??'',messages:[...messages],parent:parent?.id,settings:{...parent?.settings}};put(c);active.set(c.id);return c;}
export function removeChat(id:string){if(get(generating)===id)return;chats.update(v=>v.filter(c=>c.id!==id));if(get(active)===id)active.set(get(chats)[0]?.id??'');save();}
export function changeSystem(c:Conversation,system:string){put({...c,system,updated:Date.now()});}
export function stopChat(){ac?.abort();}
function contextWindow(messages:Message[],limit:number){
 if(!limit)return messages;let n=0;
 for(let i=messages.length-1;i>=0;i--){if(messages[i].role==='user'&&++n===limit)return messages.slice(i);}
 return messages;
}
function outbound(m:Message):Obj{
 const images=(m.attachments??[]).filter(a=>a.url);const files=(m.attachments??[]).filter(a=>typeof a.text==='string');
 const content=[m.content,...files.map(f=>'[File: '+f.name+']\n'+f.text+'\n[/File]')].filter(Boolean).join('\n\n');
 return {role:m.role,content:images.length?[{type:'text',text:content},...images.map(a=>({type:'image_url',image_url:{url:a.url}}))]:content,
   ...(m.role==='assistant'&&m.reasoning?{reasoning_content:m.reasoning}:{})};
}
export function attachmentText(m:Message){return (m.attachments??[]).map(a=>a.text!==undefined?'\n\n['+a.name+']\n'+a.text:'\n\n[Image: '+a.name+']').join('');}
function nativeTimings(t:Obj):Obj{const perf=obj(t.hyperstrata_perf400);const has=perf.schema==='hyperstrata.perf400.request.v1';
 return {predicted_per_second:has?num(perf.native_committed_tokens_per_s):(num(t.predicted_n)??0)>=2?num(t.predicted_per_second):null,prompt_per_second:has?(perf.vision_rows?null:num(perf.native_fresh_rows_per_s)):num(t.prompt_per_second),ttft_ms:num(t.ttft_ms)??num(perf.queue_to_first_engine_token_ms)};}
export async function submit(c:Conversation,model:string,parameters:Obj,user?:Message){
 if(ac)return;const ms=user?[...c.messages,user]:[...c.messages];
 if(ms.length>=299||JSON.stringify({system:c.system,messages:ms}).length*2>20*1024*1024)throw new Error('message_limit');
 const relevant=contextWindow(ms,Number(c.settings?.turns)||0);
 const outgoing:Obj[]=relevant.map(outbound);if(c.system?.trim())outgoing.unshift({role:'system',content:c.system});
 const msg:Message={id:uuid(),role:'assistant',content:'',model,partial:true,phase:'waiting'};
 const item={...c,title:c.title||ms.find(m=>m.role==='user')?.content.slice(0,64)||user?.attachments?.[0]?.name||'',updated:Date.now(),messages:[...ms,msg]};
 put(item);const controller=new AbortController();ac=controller;generating.set(item.id);
 let stamp=0,lastReason:number|null=null,firstReason:number|null=null;const start=performance.now();
 try{
  const r=await request('/v1/chat/completions',{model,messages:outgoing,stream:true,stream_options:{include_usage:true},hyperstrata_chat_metrics:true,...parameters},controller.signal);
  const done=await sse(r,(data)=>{
   const event=obj(data);if(event.error)throw new Error(str(obj(event.error).message)||'Engine stream error');
   if(event.id){if(msg.requestId&&msg.requestId!==event.id)throw new Error('mixed_stream');msg.requestId=str(event.id);}
   if(typeof event.hyperstrata_active_strategy==='string'&&/^s-[0-9a-f]{12}$/.test(event.hyperstrata_active_strategy))msg.strategy=event.hyperstrata_active_strategy;
   if(event.hyperstrata_metrics_scope==='multi_round')msg.multi=true;
   if(event.timings&&!msg.multi){const raw=obj(event.timings),h=obj(obj(raw.hyperstrata_perf400).hsd);
    msg.timings=nativeTimings(raw);
    // Only name a native path when this request actually verified rows; a requested preset != applied.
    if((num(h.verified_rows)??0)>0)msg.strategy=[msg.strategy,'HSD · verify'].filter(Boolean).join(' / ');}
   if(event.usage)msg.usage=obj(event.usage);
   const choice=obj(arr(event.choices)[0]),delta=obj(choice.delta),content=str(delta.content),reason=str(delta.reasoning_content),toolsDelta=arr(delta.tool_calls);
   const now=performance.now();if((content||reason||toolsDelta.length)&&msg.firstDeltaMs===undefined)msg.firstDeltaMs=now-start;
   if(reason){msg.phase='reasoning';firstReason??=now;lastReason=now;if(lastReason>firstReason)msg.deliveryMs=lastReason-firstReason;}
   if(content||toolsDelta.length)msg.phase='decode';
   msg.content+=content;msg.reasoning=(msg.reasoning??'')+reason;
   if((msg.content.length+(msg.reasoning?.length??0))*2>1024*1024)throw new Error('message_limit');
   for(const raw of toolsDelta){const d=obj(raw);const i=Number(d.index);if(!Number.isInteger(i)||i<0||i>63)continue;const tools=msg.tools??(msg.tools=[]);const old=obj(tools[i]),fn=obj(old.function),v=obj(d.function);tools[i]={id:str(d.id)||old.id,type:str(d.type)||old.type,function:{name:str(fn.name)+str(v.name),arguments:(str(fn.arguments)+str(v.arguments)).slice(0,200000)}};}
   if(now-stamp>75){stamp=now;msg.elapsed=(stamp-start)/1000;put({...item,messages:[...ms,{...msg}]},false);}
  });if(!done)throw new Error('partial');msg.partial=false;
 }catch(e){msg.error=controller.signal.aborted?'stopped':errorText(e);msg.partial=true;}
 finally{msg.elapsed=(performance.now()-start)/1000;put({...item,messages:[...ms,{...msg}]});generating.set('');ac=null;}
}
