import {get,writable,derived} from 'svelte/store';
import {read,write} from './db';
import {json,HttpError} from './api';
import {obj,num,arr,errorText,type Obj} from './types';
import en from '../i18n/en.json';import ru from '../i18n/ru.json';
export type Section='overview'|'playground'|'studio'|'models'|'engine'|'hardware'|'benchmarks'|'api'|'logs'|'settings';
export const sections:Section[]=['overview','playground','studio','models','engine','hardware','benchmarks','api','logs','settings'];
export const defaults={language:'en',motion:true,zoom:100,decodeGoal:400,prefillGoal:10000,period:300,collapsed:false,interval:1000};
export type Prefs=typeof defaults;
export const prefs=writable<Prefs>({...defaults});
export const t=derived(prefs,p=>(key:string)=>((p.language==='ru'?ru:en) as Record<string,string>)[key]??(en as Record<string,string>)[key]??key);
export async function initialize(){const saved=obj(await read('prefs',{}));prefs.update(p=>({...p,language:saved.language==='ru'?'ru':'en',motion:typeof saved.motion==='boolean'?saved.motion:p.motion,zoom:Math.min(140,Math.max(80,num(saved.zoom)??100)),decodeGoal:Math.max(1,num(saved.decodeGoal)??400),prefillGoal:Math.max(1,num(saved.prefillGoal)??10000),period:[60,300,900,3600].includes(num(saved.period)??0)?Number(saved.period):300,collapsed:saved.collapsed===true,interval:[1000,2000,5000].includes(num(saved.interval)??0)?Number(saved.interval):1000}));}
export function updatePrefs(p:Partial<Prefs>){prefs.update(v=>{const next={...v,...p};void write('prefs',next);return next})}
export const snapshot=writable<Obj>({});
export const connection=writable<{state:'connecting'|'online'|'offline'|'auth';message:string;last:number|null}>({state:'connecting',message:'',last:null});
export const samples=writable<Sample[]>([]);
export interface Sample {at:number;decode:number|null;prefill:number|null;gpu:number|null;vram:number|null;cpu:number|null;ram:number|null;diskRead:number|null;diskWrite:number|null}
let timer:ReturnType<typeof setTimeout>|null=null;let abort:AbortController|null=null;let stop=false;let lastAt=0;
function plan(ms:number){if(timer)clearTimeout(timer);if(!stop)timer=setTimeout(()=>void poll(),ms);}
async function poll(){if(stop||document.hidden){plan(5000);return;}if(abort)return;const ac=new AbortController();abort=ac;const timeout=setTimeout(()=>ac.abort(),8000);try{const s=obj(await json('/console/api/v1/snapshot',undefined,ac.signal));if(s.schema!=='hyperstrata.console.snapshot.v1')throw new Error('Unsupported snapshot schema');const at=num(s.sampled_at)??Date.now()/1000;const m=obj(s.metrics),h=obj(s.hardware),gpu=obj(arr(h.gpus)[0]);snapshot.set(s);connection.set({state:'online',message:'',last:Date.now()});if(at<lastAt-2){samples.set([]);lastAt=0;}if(at>lastAt){lastAt=at;const p:Sample={at,decode:num(m.live_decode_tps),prefill:num(m.live_prefill_tps),gpu:num(gpu.util),vram:num(gpu.mem_used),cpu:num(h.cpu_percent),ram:num(h.ram_used_bytes),diskRead:num(h.disk_read_mb_s),diskWrite:num(h.disk_write_mb_s)};samples.update(v=>{const next=[...v,p];let i=0;while(i<next.length&&next[i].at<at-3600)i++;return next.slice(Math.max(i,next.length-3601));});}}catch(e){if(!stop){snapshot.set({});connection.update(v=>({state:e instanceof HttpError&&e.status===401?'auth':'offline',message:errorText(e),last:v.last}));}}finally{clearTimeout(timeout);abort=null;if(!stop)plan(get(connection).state==='online'?get(prefs).interval:5000);}}
export function refresh(){if(timer)clearTimeout(timer);if(!abort&&!stop)void poll();}
export function startPolling(){stop=false;const visible=()=>{if(!document.hidden)refresh()};document.addEventListener('visibilitychange',visible);refresh();return()=>{stop=true;abort?.abort();if(timer)clearTimeout(timer);document.removeEventListener('visibilitychange',visible)}}
