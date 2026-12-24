// External API data is treated as unknown; a strict record view avoids unsafe assumptions.
export type Json = null|boolean|number|string|Json[]|{[k:string]:Json};
export type Obj = Record<string,unknown>;
export const obj=(v:unknown):Obj=>v!==null&&typeof v==='object'&&!Array.isArray(v)?v as Obj:{};
export const arr=(v:unknown):unknown[]=>Array.isArray(v)?v:[];
export const str=(v:unknown):string=>typeof v==='string'?v:'';
export const num=(v:unknown):number|null=>typeof v==='number'&&Number.isFinite(v)?v:null;
export const path=(v:unknown,...p:string[]):unknown=>p.reduce<unknown>((x,k)=>obj(x)[k],v);
export const first=(...vs:unknown[]):unknown=>vs.find(v=>v!==null&&v!==undefined);
export const fmt=(v:unknown,digits=1):string=>{const n=num(v);return n===null?'N/A':new Intl.NumberFormat(undefined,{maximumFractionDigits:digits}).format(n);};
export const txt=(v:unknown):string=>v===null||v===undefined?'N/A':typeof v==='string'?v:typeof v==='number'?fmt(v):typeof v==='boolean'?(v?'✓':'×'):JSON.stringify(v);
export const gib=(v:unknown):string=>{const n=num(v);return n===null?'N/A':`${fmt(n/2**30,2)} GiB`;};
export const pct=(v:unknown):string=>num(v)===null?'N/A':`${fmt(v,1)}%`;
export const unit=(v:unknown,u:string,d=1):string=>num(v)===null?'N/A':`${fmt(v,d)} ${u}`;
export const elapsed=(v:unknown):string=>{const n=num(v);if(n===null||n<0)return 'N/A';const s=Math.floor(n);return `${Math.floor(s/3600).toString().padStart(2,'0')}:${Math.floor(s/60%60).toString().padStart(2,'0')}:${(s%60).toString().padStart(2,'0')}`};
export const errorText=(e:unknown)=>e instanceof Error?e.message:String(e);
export const uuid=()=>globalThis.crypto?.randomUUID?.()??`${Date.now()}-${Math.random().toString(36).slice(2)}`;
