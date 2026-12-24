// Local-only data. IndexedDB, bounded by collections, no key persistence.
import {writable} from 'svelte/store';
export const dbError=writable('');
let dbPromise:Promise<IDBDatabase>|null=null;let clearing=false;
function db():Promise<IDBDatabase>{
 if(!dbPromise) dbPromise=new Promise((resolve,reject)=>{
 try { const r=indexedDB.open('hyperstrata-console',1); r.onupgradeneeded=()=>{if(!r.result.objectStoreNames.contains('kv'))r.result.createObjectStore('kv');};r.onsuccess=()=>{const d=r.result;d.onversionchange=()=>{d.close();dbPromise=null};resolve(d)};r.onerror=()=>reject(r.error);r.onblocked=()=>reject(new Error('IndexedDB blocked')); }
 catch(e){reject(e)}
 });
 return dbPromise;
}
export async function read<T>(key:string,fallback:T):Promise<T>{try{const d=await db();return await new Promise<T>((resolve,reject)=>{const t=d.transaction('kv','readonly');const r=t.objectStore('kv').get(key);r.onsuccess=()=>resolve((r.result??fallback) as T);r.onerror=()=>reject(r.error);});}catch(e){dbError.set(String(e));return fallback;}}
export async function write<T>(key:string,value:T):Promise<void>{try{if(clearing)return;const plain=JSON.parse(JSON.stringify(value));const d=await db();if(clearing)return;await new Promise<void>((resolve,reject)=>{const t=d.transaction('kv','readwrite');t.objectStore('kv').put(plain,key);t.oncomplete=()=>resolve();t.onerror=()=>reject(t.error);t.onabort=()=>reject(t.error);});}catch(e){dbError.set(String(e));}}
export async function clearData():Promise<void>{clearing=true;try{const d=await db();await new Promise<void>((resolve,reject)=>{const t=d.transaction('kv','readwrite');t.objectStore('kv').clear();t.oncomplete=()=>resolve();t.onerror=()=>reject(t.error);});}catch(e){clearing=false;dbError.set(String(e));throw e;}}
